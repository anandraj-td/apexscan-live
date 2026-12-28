import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import config
import scanner

app = FastAPI(title="Arovik AR Terminal", version="4.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SCAN_CACHE: Dict[str, Dict[str, Any]] = {}
SCAN_STATUS: Dict[str, Dict[str, Any]] = {
    "1d": {"running": False, "progress": "Idle", "done": 0, "total": 0},
    "1wk": {"running": False, "progress": "Idle", "done": 0, "total": 0},
    "1mo": {"running": False, "progress": "Idle", "done": 0, "total": 0},
}
SCAN_LOCK = threading.Lock()


def run_full_scan_job(interval: str, min_score: int = config.DEFAULT_MIN_SCORE, strict_regime: bool = True):
    period = config.PERIOD_MAP.get(interval, "2y")
    regime = scanner.get_nifty_regime_and_rs(interval=interval, period=period)

    def _update_progress(msg: str, total: int):
        with SCAN_LOCK:
            SCAN_STATUS[interval]["progress"] = msg
            SCAN_STATUS[interval]["total"] = total

    universe = scanner.get_liquid_universe(on_progress=_update_progress)
    chunks = [universe[i : i + config.SCAN_CHUNK_SIZE] for i in range(0, len(universe), config.SCAN_CHUNK_SIZE)]
    total_chunks = max(1, len(chunks))

    funnel = {"liquid": 0, "stage2": 0, "trigger": 0}
    results, done_count, done_batches = [], 0, 0

    try:
        with ThreadPoolExecutor(max_workers=config.SCAN_WORKERS) as executor:
            futures = [
                executor.submit(
                    scanner.scan_batch,
                    c, interval, period, min_score,
                    regime["trend"], regime["bench_ret"], strict_regime,
                )
                for c in chunks
            ]
            for fut in as_completed(futures):
                c_len, b_res, b_fun = fut.result()
                done_batches += 1
                done_count += c_len
                results.extend(b_res)
                for k in funnel:
                    funnel[k] += b_fun[k]

                results.sort(key=lambda x: (1 if x.get("is_multibagger") else 0, x["score"]), reverse=True)
                SCAN_CACHE[interval] = {
                    "timestamp": time.time(),
                    "data": {
                        "timestamp": scanner.now_ist_str(),
                        "interval": interval,
                        "cached": False,
                        "regime": regime,
                        "funnel": dict(funnel),
                        "total_scanned": done_count,
                        "matches": len(results),
                        "results": list(results),
                    },
                }
                with SCAN_LOCK:
                    SCAN_STATUS[interval]["done"] = done_count
                    SCAN_STATUS[interval]["progress"] = f"Batch {done_batches}/{total_chunks} ({done_count}/{len(universe)} liquid)"
    finally:
        with SCAN_LOCK:
            SCAN_STATUS[interval]["running"] = False
            SCAN_STATUS[interval]["progress"] = "Complete"


def trigger_background_scan(interval: str, force: bool = False, min_score: int = config.DEFAULT_MIN_SCORE, strict_regime: bool = True):
    with SCAN_LOCK:
        status = SCAN_STATUS.get(interval, {"running": False})
        cache_entry = SCAN_CACHE.get(interval)
        is_fresh = cache_entry and (time.time() - cache_entry["timestamp"] < config.SCAN_CACHE_TTL)
        if status["running"] or (is_fresh and not force):
            return
        SCAN_STATUS[interval]["running"] = True
        SCAN_STATUS[interval]["progress"] = "Queued..."

    threading.Thread(target=run_full_scan_job, args=(interval, min_score, strict_regime), daemon=True).start()


@app.on_event("startup")
def on_startup():
    trigger_background_scan("1d", force=True)


@app.get("/api/regime")
def regime_endpoint(interval: str = Query("1d")):
    return scanner.get_nifty_regime_and_rs(interval=interval, period=config.PERIOD_MAP.get(interval, "2y"))


@app.get("/api/quotes")
def quotes_endpoint(symbols: str = Query("")):
    return scanner.fetch_live_quotes(symbols.split(","))


@app.get("/api/check")
def check_ticker_endpoint(
    symbol: str = Query(..., description="Ticker e.g. RELIANCE, NVDA, GOLD"),
    market: str = Query("IN", description="IN, US, or COMMODITY"),
    interval: str = Query("1d", description="1d, 1wk, or 1mo"),
):
    return scanner.analyze_single_ticker(symbol, market=market.upper(), interval=interval)


@app.get("/api/scan")
def scan_endpoint(
    interval: str = Query("1d"),
    min_score: int = Query(config.DEFAULT_MIN_SCORE),
    strict_regime: bool = Query(True),
    force: bool = Query(False),
):
    if interval not in ("1d", "1wk", "1mo"):
        interval = "1d"
    if force or interval not in SCAN_CACHE:
        trigger_background_scan(interval, force=force, min_score=min_score, strict_regime=strict_regime)

    cache_entry = SCAN_CACHE.get(interval)
    status = SCAN_STATUS[interval]
    if cache_entry:
        payload = dict(cache_entry["data"])
        payload.update({"cached": True, "scanning": status["running"], "progress": status["progress"]})
        return payload

    return {
        "timestamp": scanner.now_ist_str(),
        "interval": interval,
        "cached": False,
        "scanning": status["running"],
        "progress": status["progress"],
        "regime": {"trend": "SCANNING", "nifty_ltp": None, "bias": "WAIT"},
        "funnel": {"liquid": 0, "stage2": 0, "trigger": 0},
        "total_scanned": status["total"],
        "matches": 0,
        "results": [],
    }


@app.get("/")
def dashboard():
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "index.html")
    return FileResponse(template_path)