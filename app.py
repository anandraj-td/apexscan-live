import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional, Set

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

import backtest
import config
import journal
import scanner

journal.init_db()
backtest.init_backtest_db()

ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "").strip().lower()
BACKTEST_STATE: Dict[str, Any] = {"running": False, "progress": "Idle", "last_error": ""}
BT_LOCK = threading.Lock()


def require_admin(request: Request) -> str:
    email = require_auth(request)
    if not ADMIN_EMAIL or email != ADMIN_EMAIL:
        raise HTTPException(status_code=403, detail="Admin access only.")
    return email


# Disable auto-generated /docs, /redoc, /openapi.json so routes aren't exposed publicly
app = FastAPI(
    title="Arovik AR Terminal",
    version="4.4.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALLOWED_USERS_FILE = os.path.join(BASE_DIR, "allowed_users.txt")
COOKIE_NAME = "ar_session"

# Single active session per email: { "xyd@gmail.com": "secure_random_token" }
ACTIVE_SESSIONS: Dict[str, str] = {}
SESSION_LOCK = threading.Lock()

# In-memory LTP cache for open journal positions (never saved to DB)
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


def run_full_scan_job(interval: str, min_score: int = config.DEFAULT_MIN_SCORE, strict_regime: bool = True):
    period = config.PERIOD_MAP.get(interval, "2y")
    regime = scanner.get_nifty_regime_and_rs(interval=interval, period=period)

    def _update_progress(msg: str, total: int):
        with SCAN_LOCK:
            SCAN_STATUS[interval]["progress"] = msg
            SCAN_STATUS[interval]["total"] = total
            ALL_SCAN_STATE["progress"] = f"[{interval.upper()}] {msg}"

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
                    regime.get("nifty_ext",0.0),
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

        # --- Performance Log: record new In-Buy-Zone triggers & close open hits ---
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


def run_all_timeframes_job(min_score: int = config.DEFAULT_MIN_SCORE, strict_regime: bool = True):
    ALL_SCAN_STATE["running"] = True
    try:
        for tf in ("1d", "1wk", "1mo"):
            with SCAN_LOCK:
                SCAN_STATUS[tf]["running"] = True
                SCAN_STATUS[tf]["progress"] = f"Queued ({tf})..."
                ALL_SCAN_STATE["progress"] = f"Scanning {tf.upper()}..."
            run_full_scan_job(tf, min_score=min_score, strict_regime=strict_regime)
    finally:
        ALL_SCAN_STATE["running"] = False
        ALL_SCAN_STATE["progress"] = "All timeframes complete"


def trigger_all_scans(force: bool = False, min_score: int = config.DEFAULT_MIN_SCORE):
    with SCAN_LOCK:
        if ALL_SCAN_STATE["running"]:
            return
        all_fresh = all(
            tf in SCAN_CACHE and (time.time() - SCAN_CACHE[tf]["timestamp"] < config.SCAN_CACHE_TTL)
            for tf in ("1d", "1wk", "1mo")
        )
        if all_fresh and not force:
            return
        ALL_SCAN_STATE["running"] = True
        ALL_SCAN_STATE["progress"] = "Starting 1d → 1wk → 1mo..."

    threading.Thread(target=run_all_timeframes_job, args=(min_score, True), daemon=True).start()


@app.on_event("startup")
def on_startup():
    pass
    #trigger_all_scans(force=True)


# --- Auth Endpoints ---
@app.post("/api/login")
def login_endpoint(body: LoginRequest, response: Response):
    email = body.email.strip().lower()
    allowed = load_allowed_emails()
    if email not in allowed:
        raise HTTPException(status_code=403, detail="This email is not authorized.")

    token = secrets.token_urlsafe(32)
    with SESSION_LOCK:
        # Overwriting kicks out any previous session using the same email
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

        # Refresh if cache is older than 15 minutes or a new open ticker is missing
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


@app.get("/api/scan-all")
def scan_all_endpoint(
    min_score: int = Query(config.DEFAULT_MIN_SCORE),
    force: bool = Query(False),
    _user: str = Depends(require_auth),
):
    if force or not all(tf in SCAN_CACHE for tf in ("1d", "1wk", "1mo")):
        trigger_all_scans(force=force, min_score=min_score)

    combined = []
    regime = {"trend": "SCANNING", "nifty_ltp": None, "bias": "WAIT"}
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
