import json
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import psycopg2
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel

import backtest
import config
import journal
import scanner

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

journal.init_db()
backtest.init_backtest_db()

ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "").strip().lower()
BACKTEST_STATE: Dict[str, Any] = {"running": False, "progress": "Idle", "last_error": ""}
BT_LOCK = threading.Lock()


# --- PostgreSQL Scan History & Latest Snapshot (`scan_runs`) ---
def _get_scan_conn():
    if not DATABASE_URL:
        return None
    return psycopg2.connect(DATABASE_URL)


def init_scan_db() -> bool:
    conn = _get_scan_conn()
    if conn is None:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_runs (
                    id SERIAL PRIMARY KEY,
                    timeframe VARCHAR(8) NOT NULL,
                    scanned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    trigger_type VARCHAR(16) DEFAULT 'auto',
                    universe_count INT NOT NULL DEFAULT 0,
                    scanned_count INT NOT NULL DEFAULT 0,
                    regime_json JSONB DEFAULT '{}'::jsonb,
                    funnel_json JSONB DEFAULT '{}'::jsonb,
                    results_json JSONB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_scan_runs_tf_time
                ON scan_runs (timeframe, scanned_at DESC);
                """
            )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        return False
    finally:
        conn.close()


def save_scan_run(
    timeframe: str,
    trigger_type: str,
    universe_count: int,
    scanned_count: int,
    regime: Dict[str, Any],
    funnel: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> None:
    conn = _get_scan_conn()
    if conn is None:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO scan_runs
                    (timeframe, trigger_type, universe_count, scanned_count, regime_json, funnel_json, results_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    timeframe,
                    trigger_type,
                    int(universe_count),
                    int(scanned_count),
                    json.dumps(regime or {}),
                    json.dumps(funnel or {}),
                    json.dumps(results or []),
                ),
            )
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        conn.close()


def load_latest_scan_cache_from_db() -> None:
    """Hydrates in-memory SCAN_CACHE from the newest row per timeframe in Postgres."""
    conn = _get_scan_conn()
    if conn is None:
        return
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            for tf in ("1d", "1wk", "1mo"):
                cur.execute(
                    """
                    SELECT * FROM scan_runs
                    WHERE timeframe = %s
                    ORDER BY scanned_at DESC
                    LIMIT 1;
                    """,
                    (tf,),
                )
                row = cur.fetchone()
                if not row:
                    continue
                scanned_at = row["scanned_at"]
                ts_str = (
                    scanned_at.astimezone(config.IST).strftime("%Y-%m-%d %H:%M:%S IST")
                    if scanned_at
                    else scanner.now_ist_str()
                )
                results = row["results_json"] if isinstance(row["results_json"], list) else []
                regime = row["regime_json"] if isinstance(row["regime_json"], dict) else {}
                funnel = row["funnel_json"] if isinstance(row["funnel_json"], dict) else {}
                SCAN_CACHE[tf] = {
                    "timestamp": scanned_at.timestamp() if scanned_at else time.time(),
                    "data": {
                        "timestamp": ts_str,
                        "interval": tf,
                        "cached": True,
                        "regime": regime,
                        "funnel": funnel,
                        "total_scanned": int(row.get("scanned_count") or 0),
                        "matches": len(results),
                        "results": results,
                    },
                }
    except Exception:
        pass
    finally:
        conn.close()


def require_admin(request: Request) -> str:
    email = require_auth(request)
    if not ADMIN_EMAIL or email != ADMIN_EMAIL:
        raise HTTPException(status_code=403, detail="Admin access only.")
    return email


app = FastAPI(
    title="Arovik AR Terminal",
    version="4.6.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALLOWED_USERS_FILE = os.path.join(BASE_DIR, "allowed_users.txt")
COOKIE_NAME = "ar_session"

ACTIVE_SESSIONS: Dict[str, str] = {}
SESSION_LOCK = threading.Lock()

JOURNAL_LTP_CACHE: Dict[str, Any] = {"timestamp": 0.0, "prices": {}}
JOURNAL_LTP_TTL = 900  # 15 minutes

SCAN_CACHE: Dict[str, Dict[str, Any]] = {}
SCAN_STATUS: Dict[str, Dict[str, Any]] = {
    "1d": {"running": False, "progress": "Idle", "done": 0, "total": 0},
    "1wk": {"running": False, "progress": "Idle", "done": 0, "total": 0},
    "1mo": {"running": False, "progress": "Idle", "done": 0, "total": 0},
}
ALL_SCAN_STATE: Dict[str, Any] = {"running": False, "progress": "Idle"}
SCAN_LOCK = threading.Lock()
LAST_AUTO_SLOT_RUN: Set[str] = set()

init_scan_db()
load_latest_scan_cache_from_db()


class LoginRequest(BaseModel):
    email: str


def load_allowed_emails() -> Set[str]:
    if not os.path.exists(ALLOWED_USERS_FILE):
        return set()
    emails: Set[str] = set()
    with open(ALLOWED_USERS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip().lower()
            if clean and not clean.startswith("#"):
                emails.add(clean)
    return emails


def get_valid_session_email(request: Request) -> Optional[str]:
    raw = request.cookies.get(COOKIE_NAME)
    if not raw or ":" not in raw:
        return None
    email, token = raw.split(":", 1)
    email = email.strip().lower()
    with SESSION_LOCK:
        expected = ACTIVE_SESSIONS.get(email)
    if expected and secrets.compare_digest(expected, token):
        return email
    return None


def require_auth(request: Request) -> str:
    email = get_valid_session_email(request)
    if not email:
        raise HTTPException(
            status_code=401,
            detail="Session expired or signed in from another device.",
        )
    return email


def run_full_scan_job(
    interval: str,
    min_score: int = config.DEFAULT_MIN_SCORE,
    strict_regime: bool = True,
    trigger_type: str = "auto",
):
    period = config.PERIOD_MAP.get(interval, "2y")
    regime = scanner.get_nifty_regime_and_rs(interval=interval, period=period)

    def _update_progress(msg: str, total: int):
        with SCAN_LOCK:
            SCAN_STATUS[interval]["progress"] = msg
            SCAN_STATUS[interval]["total"] = total
            ALL_SCAN_STATE["progress"] = f"[{interval.upper()}] {msg}"

    # Uses daily_liquid for 1d and htf_liquid for 1wk/1mo
    universe = scanner.get_liquid_universe(on_progress=_update_progress, interval=interval)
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
                    regime.get("nifty_ext", 0.0),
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
                    msg = f"Batch {done_batches}/{total_chunks} ({done_count}/{len(universe)} liquid)"
                    SCAN_STATUS[interval]["progress"] = msg
                    ALL_SCAN_STATE["progress"] = f"[{interval.upper()}] {msg}"

        save_scan_run(
            timeframe=interval,
            trigger_type=trigger_type,
            universe_count=len(universe),
            scanned_count=done_count,
            regime=regime,
            funnel=dict(funnel),
            results=list(results),
        )
        print(f"[SCAN SUMMARY] tf={interval} | trigger={trigger_type} | universe={len(universe)} | scanned={done_count} | funnel={funnel} | hits={len(results)}")

        if results:
            journal.log_triggered_setups(results)

        price_map = {r["ticker"]: r["ltp"] for r in results if "ticker" in r and "ltp" in r}
        open_trades = journal.get_journal_summary().get("open_trades") or []
        missing_open = [
            str(t.get("ticker", "")).strip().upper()
            for t in open_trades
            if t.get("ticker") and t.get("ticker") not in price_map
        ]
        if missing_open:
            try:
                q_data = scanner.fetch_live_quotes(missing_open)
                q_map = q_data.get("quotes", {}) if isinstance(q_data, dict) else {}
                for sym in missing_open:
                    val = q_map.get(sym, {}).get("ltp")
                    if val is not None:
                        price_map[sym] = float(val)
            except Exception:
                pass
        if price_map:
            journal.update_open_trades(price_map)
    finally:
        with SCAN_LOCK:
            SCAN_STATUS[interval]["running"] = False
            SCAN_STATUS[interval]["progress"] = "Complete"


def run_all_timeframes_job(
    min_score: int = config.DEFAULT_MIN_SCORE,
    strict_regime: bool = True,
    trigger_type: str = "auto",
):
    with SCAN_LOCK:
        ALL_SCAN_STATE["running"] = True
    try:
        for tf in ("1d", "1wk", "1mo"):
            with SCAN_LOCK:
                SCAN_STATUS[tf]["running"] = True
                SCAN_STATUS[tf]["progress"] = f"Queued ({tf})..."
                ALL_SCAN_STATE["progress"] = f"Scanning {tf.upper()}..."
            run_full_scan_job(tf, min_score=min_score, strict_regime=strict_regime, trigger_type=trigger_type)
    finally:
        with SCAN_LOCK:
            ALL_SCAN_STATE["running"] = False
            ALL_SCAN_STATE["progress"] = "All timeframes complete"


def trigger_all_scans(
    force: bool = False,
    min_score: int = config.DEFAULT_MIN_SCORE,
    trigger_type: str = "auto",
) -> bool:
    with SCAN_LOCK:
        if ALL_SCAN_STATE["running"]:
            return False
        all_fresh = all(
            tf in SCAN_CACHE and (time.time() - SCAN_CACHE[tf]["timestamp"] < config.SCAN_CACHE_TTL)
            for tf in ("1d", "1wk", "1mo")
        )
        if all_fresh and not force:
            return False
        ALL_SCAN_STATE["running"] = True
        ALL_SCAN_STATE["progress"] = "Starting 1d → 1wk → 1mo..."

    threading.Thread(
        target=run_all_timeframes_job,
        args=(min_score, True, trigger_type),
        daemon=True,
    ).start()
    return True


def _auto_scan_scheduler():
    slots = getattr(config, "AUTO_SCAN_SLOTS_IST", [(7, 0), (10, 0), (12, 0), (14, 0), (15, 10), (18, 0)])
    holidays = getattr(config, "NSE_HOLIDAYS", set())

    while True:
        try:
            now_ist = datetime.now(config.IST)
            date_str = now_ist.strftime("%Y-%m-%d")

            if now_ist.weekday() < 5 and date_str not in holidays:
                for hh, mm in slots:
                    slot_key = f"{date_str} {hh:02d}:{mm:02d}"
                    if now_ist.hour == hh and now_ist.minute == mm and slot_key not in LAST_AUTO_SLOT_RUN:
                        LAST_AUTO_SLOT_RUN.add(slot_key)
                        started = trigger_all_scans(force=True, trigger_type="auto")
                        print(f"[AUTO-SCAN] Slot {slot_key} IST -> started={started}")
        except Exception as e:
            print(f"[AUTO-SCAN ERROR] {e}")
        time.sleep(30)


@app.on_event("startup")
def on_startup():
    threading.Thread(target=_auto_scan_scheduler, daemon=True).start()


# --- Auth Endpoints ---
@app.post("/api/login")
def login_endpoint(body: LoginRequest, response: Response):
    email = body.email.strip().lower()
    allowed = load_allowed_emails()
    if email not in allowed:
        raise HTTPException(status_code=403, detail="This email is not authorized.")

    token = secrets.token_urlsafe(32)
    with SESSION_LOCK:
        ACTIVE_SESSIONS[email] = token

    response.set_cookie(
        key=COOKIE_NAME,
        value=f"{email}:{token}",
        httponly=True,
        samesite="lax",
        max_age=86400 * 7,
    )
    return {"ok": True, "email": email}


@app.post("/api/logout")
def logout_endpoint(request: Request, response: Response):
    raw = request.cookies.get(COOKIE_NAME)
    if raw and ":" in raw:
        email, token = raw.split(":", 1)
        email = email.strip().lower()
        with SESSION_LOCK:
            if ACTIVE_SESSIONS.get(email) == token:
                ACTIVE_SESSIONS.pop(email, None)
    response.delete_cookie(COOKIE_NAME)
    return {"ok": True}


# --- Protected API Endpoints ---
@app.get("/api/regime")
def regime_endpoint(interval: str = Query("1d"), _user: str = Depends(require_auth)):
    return scanner.get_nifty_regime_and_rs(interval=interval, period=config.PERIOD_MAP.get(interval, "2y"))


@app.get("/api/quotes")
def quotes_endpoint(symbols: str = Query(""), _user: str = Depends(require_auth)):
    return scanner.fetch_live_quotes(symbols.split(","))


@app.get("/api/chart")
def chart_endpoint(
    symbol: str = Query(..., description="Ticker e.g. SCPL, RELIANCE, NVDA"),
    market: str = Query("IN", description="IN, US, or COMMODITY"),
    interval: str = Query("1d", description="1d, 1wk, or 1mo"),
    _user: str = Depends(require_auth),
):
    return scanner.get_chart_data(symbol, market=market.upper(), interval=interval)


@app.get("/api/check")
def check_ticker_endpoint(
    symbol: str = Query(..., description="Ticker e.g. RELIANCE, NVDA, GOLD"),
    market: str = Query("IN", description="IN, US, or COMMODITY"),
    interval: str = Query("1d", description="1d, 1wk, or 1mo"),
    _user: str = Depends(require_auth),
):
    return scanner.analyze_single_ticker(symbol, market=market.upper(), interval=interval)


@app.get("/api/journal")
def journal_endpoint(_user: str = Depends(require_auth)):
    data = journal.get_journal_summary()
    open_trades = data.get("open_trades") or []

    if open_trades:
        tickers = list({str(t.get("ticker", "")).strip().upper() for t in open_trades if t.get("ticker")})
        now = time.time()
        prices = JOURNAL_LTP_CACHE["prices"]

        if (now - JOURNAL_LTP_CACHE["timestamp"] >= JOURNAL_LTP_TTL) or any(sym not in prices for sym in tickers):
            try:
                q_data = scanner.fetch_live_quotes(tickers)
                q_map = q_data.get("quotes", {}) if isinstance(q_data, dict) else {}
                new_prices = {}
                for sym in tickers:
                    val = q_map.get(sym, {}).get("ltp")
                    if val is not None:
                        new_prices[sym] = round(float(val), 2)
                if new_prices:
                    JOURNAL_LTP_CACHE["prices"] = new_prices
                    JOURNAL_LTP_CACHE["timestamp"] = now
                    prices = new_prices
            except Exception:
                pass

        for t in open_trades:
            sym = str(t.get("ticker", "")).strip().upper()
            ltp = prices.get(sym)
            entry = float(t.get("entry") or 0)
            t["ltp"] = ltp
            if ltp is not None and entry > 0:
                t["unrealized_pct"] = round(((ltp - entry) / entry) * 100.0, 2)
            else:
                t["unrealized_pct"] = 0.0

    return data


@app.post("/api/scan/force")
def force_scan_endpoint(
    min_score: int = Query(config.DEFAULT_MIN_SCORE),
    _admin: str = Depends(require_admin),
):
    started = trigger_all_scans(force=True, min_score=min_score, trigger_type="manual")
    if not started:
        return JSONResponse(
            status_code=409,
            content={
                "started": False,
                "message": "Scanning is already in progress. Please try again after some time.",
            },
        )
    return {"started": True, "message": "Manual rescan started (1d → 1wk → 1mo)."}


@app.get("/api/scan-all")
def scan_all_endpoint(
    min_score: int = Query(config.DEFAULT_MIN_SCORE),
    _user: str = Depends(require_auth),
):
    if not SCAN_CACHE:
        load_latest_scan_cache_from_db()

    # Cross-check open positions by ticker across ALL timeframes
    open_map: Dict[str, Dict[str, Any]] = {}
    try:
        open_trades = journal.get_journal_summary().get("open_trades") or []
        for t in open_trades:
            tk = str(t.get("ticker", "")).strip().upper()
            if tk:
                open_map[tk] = t
    except Exception:
        pass

    combined = []
    regime = {
        "trend": "SCANNING" if ALL_SCAN_STATE["running"] else "NO DATA",
        "nifty_ltp": None,
        "bias": "WAIT",
    }
    total_scanned = 0
    latest_ts = scanner.now_ist_str()

    for tf in ("1d", "1wk", "1mo"):
        entry = SCAN_CACHE.get(tf)
        if entry:
            d = entry["data"]
            if tf == "1d":
                regime = d["regime"]
                total_scanned = d["total_scanned"]
                latest_ts = d["timestamp"]
            for s in d["results"]:
                if s.get("score", 0) >= min_score:
                    item = dict(s)
                    item["timeframe"] = tf
                    tk = str(item.get("ticker", "")).strip().upper()
                    pos = open_map.get(tk)
                    if pos:
                        item["in_position"] = True
                        item["position_status"] = "TRAIL" if pos.get("t1_reached") else "OPEN"
                        item["position_tf"] = str(pos.get("timeframe", "")).upper()
                        item["position_entry"] = pos.get("entry")
                    else:
                        item["in_position"] = False
                    combined.append(item)

    return {
        "timestamp": latest_ts,
        "scanning": ALL_SCAN_STATE["running"],
        "progress": ALL_SCAN_STATE["progress"],
        "regime": regime,
        "total_scanned": total_scanned,
        "matches": len(combined),
        "results": combined,
    }


@app.get("/api/me")
def me_endpoint(user: str = Depends(require_auth)):
    return {"email": user, "is_admin": bool(ADMIN_EMAIL and user == ADMIN_EMAIL)}


@app.post("/api/backtest/run")
def run_backtest_endpoint(_admin: str = Depends(require_admin)):
    with BT_LOCK:
        if BACKTEST_STATE["running"]:
            return {"started": False, "status": BACKTEST_STATE}
        BACKTEST_STATE["running"] = True
        BACKTEST_STATE["progress"] = "Starting Nifty 500 backtest..."
        BACKTEST_STATE["last_error"] = ""

    def _job():
        try:
            def _prog(msg: str):
                with BT_LOCK:
                    BACKTEST_STATE["progress"] = msg
            backtest.run_nifty500_backtest(test_years=3, min_score=config.DEFAULT_MIN_SCORE, on_progress=_prog)
            with BT_LOCK:
                BACKTEST_STATE["progress"] = "Complete"
        except Exception as e:
            with BT_LOCK:
                BACKTEST_STATE["last_error"] = str(e)
                BACKTEST_STATE["progress"] = "Error"
        finally:
            with BT_LOCK:
                BACKTEST_STATE["running"] = False

    threading.Thread(target=_job, daemon=True).start()
    return {"started": True, "status": BACKTEST_STATE}


@app.get("/api/backtest/status")
def backtest_status_endpoint(_admin: str = Depends(require_admin)):
    with BT_LOCK:
        return dict(BACKTEST_STATE)


@app.get("/api/backtest/report")
def backtest_report_endpoint(_admin: str = Depends(require_admin)):
    return backtest.get_latest_backtest_report()


@app.get("/")
def dashboard(request: Request):
    if not get_valid_session_email(request):
        return FileResponse(os.path.join(BASE_DIR, "templates", "login.html"))
    return FileResponse(os.path.join(BASE_DIR, "templates", "index.html"))