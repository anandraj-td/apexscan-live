#hi
import io
import os
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

app = FastAPI(title="Arovik AR Terminal", version="3.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IST = ZoneInfo("Asia/Kolkata")

# Fallback universe if local EQUITY_L.csv and live NSE URL are both unavailable
DEFAULT_UNIVERSE = [
    "ANGELONE.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS", "TATAPOWER.NS",
    "HCLTECH.NS", "FEDERALBNK.NS", "BEL.NS", "LT.NS", "SUNPHARMA.NS",
    "DRREDDY.NS", "MARUTI.NS", "M&M.NS", "BAJFINANCE.NS", "BHARTIARTL.NS",
]

# Separate 15-minute cache per timeframe (1d, 1wk, 1mo)
SCAN_CACHE: Dict[str, Dict[str, Any]] = {}
CACHE_TTL_SECONDS = 900  # 15 minutes

# Background worker status tracker so the UI never hangs or times out
SCAN_STATUS: Dict[str, Dict[str, Any]] = {
    "1d": {"running": False, "progress": "Idle", "done": 0, "total": 0},
    "1wk": {"running": False, "progress": "Idle", "done": 0, "total": 0},
    "1mo": {"running": False, "progress": "Idle", "done": 0, "total": 0},
}
SCAN_LOCK = threading.Lock()

# None = scan ALL active NSE EQ stocks from EQUITY_L.csv
DEFAULT_SCAN_LIMIT: Optional[int] = None


def now_ist_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def get_all_nse_symbols(limit: Optional[int] = DEFAULT_SCAN_LIMIT) -> List[str]:
    """Reads all active NSE EQ symbols from local EQUITY_L.csv in GitHub first."""
    local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "EQUITY_L.csv")
    if os.path.exists(local_path):
        try:
            df = pd.read_csv(local_path)
            df.columns = [c.strip() for c in df.columns]
            if "SERIES" in df.columns:
                df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            syms = [f"{str(s).strip()}.NS" for s in df["SYMBOL"].dropna().tolist() if str(s).strip()]
            if syms:
                return syms[:limit] if limit else syms
        except Exception:
            pass

    # Fallback: try live NSE URL if local file isn't present
    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200 and "SYMBOL" in r.text:
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [c.strip() for c in df.columns]
            if "SERIES" in df.columns:
                df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            syms = [f"{str(s).strip()}.NS" for s in df["SYMBOL"].dropna().tolist() if str(s).strip()]
            if syms:
                return syms[:limit] if limit else syms
    except Exception:
        pass
    return DEFAULT_UNIVERSE


def fetch_ohlcv(symbol: str, interval: str = "1d", period: str = "2y") -> pd.DataFrame:
    df = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
        multi_level_index=False,
        progress=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    return df.dropna().copy()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    # ATR (14) & ATR (50) for VCP volatility contraction check
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ATR50"] = tr.ewm(alpha=1 / 50, adjust=False).mean()

    # Volume metrics
    df["VOL_SMA20"] = vol.rolling(20).mean()
    df["RVOL"] = vol / df["VOL_SMA20"].replace(0, np.nan)

    # Consolidation range (previous 20 bars excluding current)
    df["PREV_HIGH20"] = high.shift(1).rolling(20).max()
    df["PREV_LOW20"] = low.shift(1).rolling(20).min()
    df["RANGE_PCT20"] = (df["PREV_HIGH20"] - df["PREV_LOW20"]) / df["PREV_LOW20"].replace(0, np.nan) * 100

    return df


def get_nifty_regime_and_rs(interval: str = "1d", period: str = "2y") -> Dict[str, Any]:
    """Computes Nifty 50 (^NSEI) trend regime and benchmark return for Relative Strength."""
    df = fetch_ohlcv("^NSEI", interval=interval, period=period)
    if df.empty or len(df) < 25:
        return {"trend": "SIDEWAYS", "nifty_ltp": None, "bias": "SELECTIVE", "bench_ret": 0.0}

    df = compute_indicators(df)
    last = df.iloc[-1]
    ltp = round(float(last["Close"]), 2)
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])

    # Lookback for RS: 60 bars on 1d, 13 bars (~1 qtr) on 1wk, 6 bars (~6 mo) on 1mo
    rs_lookback = 60 if interval == "1d" else (13 if interval == "1wk" else 6)
    if len(df) > rs_lookback:
        bench_ret = float((df["Close"].iloc[-1] / df["Close"].iloc[-1 - rs_lookback]) - 1.0)
    else:
        bench_ret = 0.0

    if ltp > ema20 and ema20 > ema50:
        return {"trend": "UPTREND", "nifty_ltp": ltp, "bias": "LONG ONLY", "bench_ret": round(bench_ret * 100, 2)}
    elif ltp < ema20 and ema20 < ema50:
        return {"trend": "DOWNTREND", "nifty_ltp": ltp, "bias": "CASH / DEFENSIVE", "bench_ret": round(bench_ret * 100, 2)}
    else:
        return {"trend": "SIDEWAYS", "nifty_ltp": ltp, "bias": "HIGH CONVICTION ONLY", "bench_ret": round(bench_ret * 100, 2)}


def detect_bullish_candle(row: pd.Series, prev: pd.Series) -> Optional[str]:
    o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
    body = abs(c - o)
    rng = max(h - l, 1e-6)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    if lower_wick >= 2 * body and upper_wick <= 0.3 * rng and c > o:
        return "Hammer"
    if c > o and prev["Close"] < prev["Open"] and c >= prev["Open"] and o <= prev["Close"]:
        return "Bullish Engulfing"
    return None


def analyze_stock_df(
    symbol: str,
    df: pd.DataFrame,
    interval: str,
    capital: float,
    risk_pct: float,
    min_score: int,
    market_trend: str,
    bench_ret_pct: float,
    strict_regime: bool,
) -> Optional[Dict[str, Any]]:
    min_bars = 205 if interval == "1d" else (60 if interval == "1wk" else 30)
    if df is None or df.empty or len(df) < min_bars:
        return None

    df = compute_indicators(df.copy())
    last = df.iloc[-1]
    prev = df.iloc[-2]

    ltp = float(last["Close"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    ema200 = float(last["EMA200"])
    atr14 = float(last["ATR14"]) if not np.isnan(last["ATR14"]) else ltp * 0.02
    atr50 = float(last["ATR50"]) if not np.isnan(last["ATR50"]) else atr14
    rvol = float(last["RVOL"]) if not np.isnan(last["RVOL"]) else 1.0
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0
    vol_sma = float(last["VOL_SMA20"]) if not np.isnan(last["VOL_SMA20"]) else 0.0

    # --- LAYER 1: Market Regime Gate ---
    if strict_regime and market_trend == "DOWNTREND":
        return None

    # --- LAYER 2: Liquidity & Price Gate (>= Rs 100, >= Rs 10 Cr daily avg turnover) ---
    avg_turnover_cr = (ltp * vol_sma) / 1e7
    min_turnover = 10.0 if interval == "1d" else (40.0 if interval == "1wk" else 150.0)
    if ltp < 100 or avg_turnover_cr < min_turnover:
        return None

    # --- LAYER 3: Stage 2 Trend Gate (Close > 50 EMA > 200 EMA & rising 50 EMA) ---
    ema50_lookback = 20 if interval == "1d" else (8 if interval == "1wk" else 3)
    ema50_rising = len(df) > ema50_lookback and ema50 > float(df["EMA50"].iloc[-1 - ema50_lookback])
    stage2_ok = (ltp > ema50) and (ema50 > ema200) and ema50_rising
    if not stage2_ok:
        return None

    # --- LAYER 4: Relative Strength vs Nifty 50 ---
    rs_lookback = 60 if interval == "1d" else (13 if interval == "1wk" else 6)
    stock_ret_pct = float(((ltp / float(df["Close"].iloc[-1 - rs_lookback])) - 1.0) * 100) if len(df) > rs_lookback else 0.0
    rs_diff = round(stock_ret_pct - bench_ret_pct, 2)
    rs_outperform = rs_diff > 0

    # --- ENTRY TRIGGERS (Only 2 Clean Structures) ---
    rng = max(float(last["High"] - last["Low"]), 1e-6)
    close_pos = (ltp - float(last["Low"])) / rng
    range_pct = float(last["RANGE_PCT20"]) if not np.isnan(last["RANGE_PCT20"]) else 99.0

    # Trigger A: VCP / Tight Range Breakout
    vcp_contracting = atr14 < atr50
    range_bo = (range_pct <= 12.0) and (ltp > float(last["PREV_HIGH20"])) and (close_pos >= 0.70)
    vcp_breakout = range_bo and (rvol >= 1.5)

    # Trigger B: 20/50 EMA Pullback Reversal
    near_ema20 = abs(ltp - ema20) / ema20 <= 0.015
    near_ema50 = abs(ltp - ema50) / ema50 <= 0.015
    bull_candle = detect_bullish_candle(last, prev)
    vol_expand = float(last["Volume"]) > float(prev["Volume"]) or rvol >= 1.2
    ema_pullback = (near_ema20 or near_ema50) and (bull_candle is not None) and vol_expand

    if not (vcp_breakout or ema_pullback):
        return None

    # --- CONFLUENCE SCORING (0-100, No Base Padding) ---
    score = 0
    tags: List[str] = ["Stage 2 Uptrend"]
    score += 25

    if rs_outperform:
        tags.append(f"RS +{rs_diff}%")
        score += 20

    if vcp_breakout:
        tags.append("VCP Squeeze Breakout" if vcp_contracting else "Tight Range Breakout")
        score += 25
        if rvol >= 1.5:
            tags.append(f"RVOL {rvol:.1f}x")
            score += 15
        if 50 <= rsi <= 70:
            score += 15
    elif ema_pullback:
        zone = "20 EMA" if near_ema20 else "50 EMA"
        tags.append(f"{zone} Pullback ({bull_candle})")
        score += 25
        if vol_expand:
            tags.append("Vol Expanding")
            score += 15
        if 40 <= rsi <= 60:
            score += 15

    score = min(score, 100)
    if score < min_score:
        return None

    # --- TRADE STRUCTURING (1:2 R:R Target 1 + 20 EMA Trail) ---
    entry = round(float(last["High"]) * 1.001, 2)
    sl = round(min(float(last["Low"]), entry - 1.5 * atr14), 2)
    risk_per_share = max(entry - sl, entry * 0.005)
    t1 = round(entry + 2.0 * risk_per_share, 2)
    max_risk_amt = capital * (risk_pct / 100.0)
    qty = max(1, int(max_risk_amt // risk_per_share))

    alignment = "WITH TREND" if market_trend == "UPTREND" else "SELECTIVE"

    return {
        "ticker": symbol.replace(".NS", ""),
        "ltp": round(ltp, 2),
        "direction": "LONG",
        "timeframe": interval,
        "signals": tags,
        "score": score,
        "rvol": round(rvol, 2),
        "rsi": round(rsi, 1),
        "rs_diff": rs_diff,
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t2_note": "Trail 50% w/ 20 EMA",
        "rr": "1:2.0+",
        "qty": qty,
        "alignment": alignment,
    }


def run_full_scan_job(
    interval: str,
    capital: float = 500000.0,
    risk_pct: float = 1.0,
    min_score: int = 65,
    strict_regime: bool = True,
):
    # Full lookbacks preserved for longer-term chart structure
    period_map = {"1d": "2y", "1wk": "5y", "1mo": "max"}
    period = period_map.get(interval, "2y")

    raw_universe = get_all_nse_symbols(limit=DEFAULT_SCAN_LIMIT)
    regime = get_nifty_regime_and_rs(interval=interval, period=period)

    # --- FAST PRE-FILTER (5d Daily check drops penny/illiquid stocks upfront) ---
    with SCAN_LOCK:
        SCAN_STATUS[interval] = {
            "running": True,
            "progress": f"Pre-filtering liquidity on {len(raw_universe)} stocks...",
            "done": 0,
            "total": len(raw_universe),
        }

    liquid_universe: List[str] = []
    pre_chunk = 200
    for i in range(0, len(raw_universe), pre_chunk):
        sub = raw_universe[i : i + pre_chunk]
        try:
            quick = yf.download(
                tickers=sub,
                period="5d",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if quick is not None and not quick.empty:
                for sym in sub:
                    try:
                        df_q = quick[sym].dropna() if isinstance(quick.columns, pd.MultiIndex) else quick.dropna()
                        if df_q.empty:
                            continue
                        last_c = float(df_q["Close"].iloc[-1])
                        avg_v = float(df_q["Volume"].mean())
                        # Looser 5 Cr floor here so borderline liquid names aren't missed
                        if last_c >= 100 and (last_c * avg_v) / 1e7 >= 5.0:
                            liquid_universe.append(sym)
                    except Exception:
                        continue
        except Exception:
            liquid_universe.extend(sub)

    universe = liquid_universe if liquid_universe else raw_universe
    chunk_size = 100
    total_chunks = max(1, (len(universe) + chunk_size - 1) // chunk_size)

    results = []
    try:
        for idx, i in enumerate(range(0, len(universe), chunk_size), start=1):
            chunk = universe[i : i + chunk_size]
            try:
                batch = yf.download(
                    tickers=chunk,
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                )
                if batch is not None and not batch.empty:
                    for sym in chunk:
                        try:
                            if len(chunk) > 1 and isinstance(batch.columns, pd.MultiIndex):
                                if sym not in batch.columns.get_level_values(0):
                                    continue
                                df = batch[sym].dropna().copy()
                            else:
                                df = batch.dropna().copy()

                            setup = analyze_stock_df(
                                symbol=sym,
                                df=df,
                                interval=interval,
                                capital=capital,
                                risk_pct=risk_pct,
                                min_score=min_score,
                                market_trend=regime["trend"],
                                bench_ret_pct=regime["bench_ret"],
                                strict_regime=strict_regime,
                            )
                            if setup:
                                results.append(setup)
                        except Exception:
                            continue
            except Exception:
                continue

            done_count = min(i + len(chunk), len(universe))
            results.sort(key=lambda x: x["score"], reverse=True)
            SCAN_CACHE[interval] = {
                "timestamp": time.time(),
                "data": {
                    "timestamp": now_ist_str(),
                    "interval": interval,
                    "cached": False,
                    "regime": regime,
                    "total_scanned": done_count,
                    "matches": len(results),
                    "results": list(results),
                },
            }

            with SCAN_LOCK:
                SCAN_STATUS[interval]["done"] = done_count
                SCAN_STATUS[interval]["progress"] = f"Batch {idx}/{total_chunks} ({done_count}/{len(universe)} liquid)"

            time.sleep(0.25)
    finally:
        with SCAN_LOCK:
            SCAN_STATUS[interval]["running"] = False
            SCAN_STATUS[interval]["progress"] = "Complete"


def trigger_background_scan(
    interval: str,
    force: bool = False,
    capital: float = 500000.0,
    risk_pct: float = 1.0,
    min_score: int = 65,
    strict_regime: bool = True,
) -> bool:
    with SCAN_LOCK:
        status = SCAN_STATUS.get(interval, {"running": False})
        cache_entry = SCAN_CACHE.get(interval)
        is_fresh = cache_entry and (time.time() - cache_entry["timestamp"] < CACHE_TTL_SECONDS)
        if status["running"] or (is_fresh and not force):
            return False
        SCAN_STATUS[interval]["running"] = True
        SCAN_STATUS[interval]["progress"] = "Queued..."

    t = threading.Thread(
        target=run_full_scan_job,
        args=(interval, capital, risk_pct, min_score, strict_regime),
        daemon=True,
    )
    t.start()
    return True


@app.on_event("startup")
def on_startup():
    # Automatically begin scanning all NSE EQ stocks on server boot
    trigger_background_scan("1d", force=True)


@app.get("/api/regime")
def regime_endpoint(interval: str = Query("1d")):
    period_map = {"1d": "2y", "1wk": "5y", "1mo": "max"}
    return get_nifty_regime_and_rs(interval=interval, period=period_map.get(interval, "2y"))


@app.get("/api/scan")
def scan_endpoint(
    interval: str = Query("1d", description="1d, 1wk, or 1mo"),
    capital: float = Query(500000.0),
    risk_pct: float = Query(1.0),
    min_score: int = Query(65),
    strict_regime: bool = Query(True),
    force: bool = Query(False, description="Trigger a fresh background scan"),
):
    if interval not in ("1d", "1wk", "1mo"):
        interval = "1d"

    if force or interval not in SCAN_CACHE:
        trigger_background_scan(
            interval,
            force=force,
            capital=capital,
            risk_pct=risk_pct,
            min_score=min_score,
            strict_regime=strict_regime,
        )

    cache_entry = SCAN_CACHE.get(interval)
    status = SCAN_STATUS.get(interval, {"running": False, "progress": "Idle", "done": 0, "total": 0})

    if cache_entry:
        payload = dict(cache_entry["data"])
        payload["cached"] = True
        payload["scanning"] = status["running"]
        payload["progress"] = status["progress"]
        return payload

    # First boot before any batch finishes: return immediately with live progress
    return {
        "timestamp": now_ist_str(),
        "interval": interval,
        "cached": False,
        "scanning": status["running"],
        "progress": status["progress"],
        "regime": {"trend": "SCANNING", "nifty_ltp": None, "bias": "WAIT"},
        "total_scanned": status["total"],
        "matches": 0,
        "results": [],
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Arovik AR Terminal</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; }
    body { background: #0b0f19; color: #e2e8f0; padding: 14px; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 8px; }
    h1 { font-size: 16px; font-weight: 700; color: #38bdf8; white-space: nowrap; }
    .controls { display: flex; gap: 6px; align-items: center; }
    select { background: #131b2e; color: #e2e8f0; border: 1px solid #334155; padding: 7px 8px; border-radius: 8px; font-size: 12px; font-weight: 600; }
    button { background: #2563eb; color: #fff; border: none; padding: 8px 12px; border-radius: 8px; font-size: 12px; font-weight: 600; }
    .regime { background: #131b2e; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; font-size: 13px; }
    .status { font-size: 11px; color: #94a3b8; margin-bottom: 12px; display: flex; justify-content: space-between; }
    .badge { padding: 4px 8px; border-radius: 6px; font-weight: 700; font-size: 11px; }
    .long { background: rgba(34,197,94,0.18); color: #4ade80; }
    .short { background: rgba(239,68,68,0.18); color: #f87171; }
    .neutral { background: rgba(234,179,8,0.18); color: #facc15; }
    .card { background: #131b2e; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    .card-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .ticker { font-size: 16px; font-weight: 700; }
    .ltp { font-size: 14px; color: #94a3b8; margin-left: 6px; }
    .signals { font-size: 12px; color: #38bdf8; margin-bottom: 10px; line-height: 1.4; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 12px; }
    .box { background: #0b0f19; padding: 8px; border-radius: 8px; text-align: center; }
    .label { color: #64748b; font-size: 10px; margin-bottom: 2px; }
    .val { font-weight: 700; font-size: 13px; }
    .meta { margin-top: 8px; font-size: 11px; color: #94a3b8; display: flex; justify-content: space-between; }
    .loading { text-align: center; padding: 40px 10px; color: #94a3b8; font-size: 14px; }
  </style>
</head>
<body>
  <div class="header">
    <h1>⚡ Arovik AR Terminal</h1>
    <div class="controls">
      <select id="tf" onchange="loadScan(false)">
        <option value="1d" selected>Daily (1d)</option>
        <option value="1wk">Weekly (1wk)</option>
        <option value="1mo">Monthly (1mo)</option>
      </select>
      <button onclick="loadScan(true)">Rescan</button>
    </div>
  </div>
  <div id="regime" class="regime">Loading Nifty 50 regime...</div>
  <div id="status" class="status"></div>
  <div id="list" class="loading">Starting background scan across NSE...</div>

  <script>
    let pollTimer = null;

    async function loadScan(force = false) {
      if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
      const tf = document.getElementById('tf').value;
      const list = document.getElementById('list');
      try {
        const res = await fetch(`/api/scan?interval=${tf}&capital=500000&risk_pct=1.0&min_score=65&strict_regime=true&force=${force}`);
        const data = await res.json();
        const r = data.regime;
        const rClass = r.trend === 'UPTREND' ? 'long' : r.trend === 'DOWNTREND' ? 'short' : 'neutral';
        const ltpText = r.nifty_ltp ? `₹${r.nifty_ltp}` : '...';
        document.getElementById('regime').innerHTML = `
          <div><strong>NIFTY 50:</strong> ${ltpText} <span class="badge ${rClass}">${r.trend}</span></div>
          <div style="font-size:11px;color:#94a3b8;">${data.matches}/${data.total_scanned} matches</div>
        `;
        if (data.scanning) {
          document.getElementById('status').innerHTML = `
            <span>Scanning: ${data.progress}</span>
            <span>Auto-refreshing...</span>
          `;
          pollTimer = setTimeout(() => loadScan(false), 6000);
        } else {
          document.getElementById('status').innerHTML = `
            <span>Updated: ${data.timestamp} (${data.interval})</span>
            <span>${data.cached ? 'Cached (15m)' : 'Fresh Scan'}</span>
          `;
        }
        if (!data.results.length) {
          list.innerHTML = data.scanning
            ? `<div class="loading">Scanning NSE stocks in background...<br/>${data.progress}</div>`
            : '<div class="loading">No setups passed all 4 Option A safety gates.</div>';
          return;
        }
        list.innerHTML = data.results.map(s => `
          <div class="card">
            <div class="card-top">
              <div><span class="ticker">${s.ticker}</span><span class="ltp">₹${s.ltp}</span></div>
              <span class="badge long">LONG • ${s.score}/100</span>
            </div>
            <div class="signals">${s.signals.join(' · ')}</div>
            <div class="grid">
              <div class="box"><div class="label">ENTRY</div><div class="val">₹${s.entry}</div></div>
              <div class="box"><div class="label">STOP LOSS</div><div class="val" style="color:#f87171;">₹${s.sl}</div></div>
              <div class="box"><div class="label">TARGET 1 (50%)</div><div class="val" style="color:#4ade80;">₹${s.t1}</div></div>
              <div class="box"><div class="label">QTY (1% Risk)</div><div class="val">${s.qty}</div></div>
              <div class="box"><div class="label">RS vs NIFTY</div><div class="val" style="color:${s.rs_diff >= 0 ? '#4ade80' : '#f87171'};">${s.rs_diff >= 0 ? '+' : ''}${s.rs_diff}%</div></div>
              <div class="box"><div class="label">RUNNER (50%)</div><div class="val" style="color:#38bdf8;font-size:11px;">20 EMA</div></div>
            </div>
            <div class="meta">
              <span>RVOL: ${s.rvol}x | RSI: ${s.rsi}</span>
              <span>${s.alignment}</span>
            </div>
          </div>
        `).join('');
      } catch (e) {
        list.innerHTML = '<div class="loading" style="color:#f87171;">Error loading live scan. Tap Rescan to retry.</div>';
      }
    }
    loadScan(false);
  </script>
</body>
</html>"""