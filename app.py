import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

app = FastAPI(title="Arovik AR Terminal", version="3.7.0")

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

# Separate 15-minute result cache per timeframe (1d, 1wk, 1mo)
SCAN_CACHE: Dict[str, Dict[str, Any]] = {}
CACHE_TTL_SECONDS = 900  # 15 minutes

# 24-hour cache for liquid NSE symbols so Rescan / 1wk / 1mo skip the 2,459-stock pre-filter
LIQUID_CACHE: Dict[str, Any] = {"timestamp": 0.0, "symbols": []}
LIQUID_CACHE_TTL = 86400  # 24 hours

# Daily cache for previous session closing prices to compute +/- pts and % change quickly
PREV_CLOSE_CACHE: Dict[str, Any] = {"date": "", "closes": {}}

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


def extract_ticker_df(batch: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Safely extracts a single ticker DataFrame regardless of yfinance MultiIndex level order."""
    if batch is None or batch.empty:
        return pd.DataFrame()
    if isinstance(batch.columns, pd.MultiIndex):
        lvl0 = batch.columns.get_level_values(0)
        lvl1 = batch.columns.get_level_values(1)
        if sym in lvl0:
            return batch[sym].dropna().copy()
        elif sym in lvl1:
            return batch.xs(sym, axis=1, level=1).dropna().copy()
        return pd.DataFrame()
    return batch.dropna().copy()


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


def get_nifty_regime_and_rs(interval: str = "1d", period: str = "2y") -> Dict[str, Any]:
    """Computes Nifty 50 (^NSEI) trend regime and benchmark return for Relative Strength."""
    df = fetch_ohlcv("^NSEI", interval=interval, period=period)
    if df.empty or len(df) < 25:
        return {"trend": "SIDEWAYS", "nifty_ltp": None, "bias": "SELECTIVE", "bench_ret": 0.0}

    close = df["Close"]
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ltp = round(float(close.iloc[-1]), 2)

    rs_lookback = 60 if interval == "1d" else (13 if interval == "1wk" else 6)
    if len(df) > rs_lookback:
        bench_ret = float((close.iloc[-1] / close.iloc[-1 - rs_lookback]) - 1.0)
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

    if lower_wick >= 1.8 * body and upper_wick <= 0.35 * rng and c >= o:
        return "Hammer"
    if c > o and prev["Close"] < prev["Open"] and c >= prev["Open"] and o <= prev["Close"]:
        return "Bullish Engulfing"
    if c > o and (c - o) / rng >= 0.65:
        return "Strong Bullish"
    return None


def find_chart_target(
    df: pd.DataFrame,
    entry: float,
    sl: float,
    prev_high20: float,
    prev_low20: float,
) -> Tuple[float, str]:
    """Finds nearest real chart resistance (swing high) above entry, or measured move on breakout."""
    risk = max(entry - sl, entry * 0.005)
    min_target = entry + 1.5 * risk
    fallback_t1 = entry + 2.0 * risk

    # Look back up to 120 bars for clean pivot swing highs (3 bars each side)
    highs = df["High"].tail(120).values
    swing_highs: List[float] = []
    for i in range(3, len(highs) - 3):
        val = float(highs[i])
        if val > entry and val == max(highs[i - 3 : i + 4]):
            if val >= min_target:
                swing_highs.append(val)

    if swing_highs:
        return round(min(swing_highs), 2), "Swing High"

    # If no overhead swing high (blue-sky / 52W breakout), project 20-bar box height upward
    box_height = max(prev_high20 - prev_low20, 0.0)
    if box_height > 0:
        mm_target = prev_high20 + box_height
        if mm_target >= min_target:
            return round(mm_target, 2), "Measured Move"

    return round(fallback_t1, 2), "1:2 R:R"


def analyze_stock_df(
    symbol: str,
    df: pd.DataFrame,
    interval: str,
    min_score: int,
    market_trend: str,
    bench_ret_pct: float,
    strict_regime: bool,
    funnel: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    min_bars = 205 if interval == "1d" else (60 if interval == "1wk" else 30)
    if df is None or df.empty or len(df) < min_bars:
        return None

    # --- LAYER 1: Market Regime Gate ---
    if strict_regime and market_trend == "DOWNTREND":
        return None

    close = df["Close"]
    vol = df["Volume"]
    ltp = float(close.iloc[-1])

    # --- LAYER 2 (Fast Exit): Liquidity & Price Gate before computing full indicators ---
    vol_sma_series = vol.rolling(20).mean()
    vol_sma = float(vol_sma_series.iloc[-1]) if not np.isnan(vol_sma_series.iloc[-1]) else 0.0
    avg_turnover_cr = (ltp * vol_sma) / 1e7
    min_turnover = 10.0 if interval == "1d" else (40.0 if interval == "1wk" else 150.0)
    if ltp < 100 or avg_turnover_cr < min_turnover:
        return None
    if funnel is not None:
        funnel["liquid"] += 1

    # --- LAYER 3 (Fast Exit): Stage 2 Trend Gate (Close > 50 EMA > 200 EMA & rising 50 EMA) ---
    ema50_series = close.ewm(span=50, adjust=False).mean()
    ema200_series = close.ewm(span=200, adjust=False).mean()
    ema50 = float(ema50_series.iloc[-1])
    ema200 = float(ema200_series.iloc[-1])
    ema50_lookback = 20 if interval == "1d" else (8 if interval == "1wk" else 3)
    ema50_rising = len(df) > ema50_lookback and ema50 > float(ema50_series.iloc[-1 - ema50_lookback])
    if not ((ltp > ema50) and (ema50 > ema200) and ema50_rising):
        return None
    if funnel is not None:
        funnel["stage2"] += 1

    # --- Only compute heavier indicators for stocks that passed Stage 2 ---
    high = df["High"]
    low = df["Low"]
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_val = float((100 - (100 / (1 + rs))).iloc[-1])
    rsi = rsi_val if not np.isnan(rsi_val) else 50.0

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14_val = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    atr50_val = float(tr.ewm(alpha=1 / 50, adjust=False).mean().iloc[-1])
    atr14 = atr14_val if not np.isnan(atr14_val) else ltp * 0.02
    atr50 = atr50_val if not np.isnan(atr50_val) else atr14

    rvol_series = vol / vol_sma_series.replace(0, np.nan)
    rvol_live = float(rvol_series.iloc[-1]) if not np.isnan(rvol_series.iloc[-1]) else 1.0
    rvol_prev = float(rvol_series.iloc[-2]) if not np.isnan(rvol_series.iloc[-2]) else 1.0
    effective_rvol = max(rvol_live, rvol_prev)

    prev_high20 = float(high.shift(1).rolling(20).max().iloc[-1])
    prev_low20 = float(low.shift(1).rolling(20).min().iloc[-1])
    range_pct = ((prev_high20 - prev_low20) / prev_low20 * 100) if prev_low20 > 0 else 99.0

    last = df.iloc[-1]
    prev = df.iloc[-2]

    # --- LAYER 4: Relative Strength vs Nifty 50 ---
    rs_lookback = 60 if interval == "1d" else (13 if interval == "1wk" else 6)
    stock_ret_pct = float(((ltp / float(close.iloc[-1 - rs_lookback])) - 1.0) * 100) if len(df) > rs_lookback else 0.0
    rs_diff = round(stock_ret_pct - bench_ret_pct, 2)
    rs_outperform = rs_diff > 0

    # --- ENTRY TRIGGERS (Balanced for Live & Partial Candles) ---
    rng = max(float(last["High"] - last["Low"]), 1e-6)
    close_pos = (ltp - float(last["Low"])) / rng

    vcp_contracting = atr14 < atr50
    range_bo = (range_pct <= 15.0) and (ltp > prev_high20) and (close_pos >= 0.60)
    vcp_breakout = range_bo and (effective_rvol >= 1.2)

    near_ema20 = abs(ltp - ema20) / ema20 <= 0.025
    near_ema50 = abs(ltp - ema50) / ema50 <= 0.025
    bull_candle = detect_bullish_candle(last, prev) or detect_bullish_candle(prev, df.iloc[-3])
    vol_expand = (effective_rvol >= 1.05) or (float(last["Volume"]) > float(prev["Volume"]))
    ema_pullback = (near_ema20 or near_ema50) and (bull_candle is not None) and vol_expand

    if not (vcp_breakout or ema_pullback):
        return None
    if funnel is not None:
        funnel["trigger"] += 1

    # --- CONFLUENCE SCORING (0-100) ---
    score = 25
    tags: List[str] = ["Stage 2 Uptrend"]

    if rs_outperform:
        tags.append(f"RS +{rs_diff}%")
        score += 20

    if vcp_breakout:
        tags.append("VCP Squeeze Breakout" if vcp_contracting else "Tight Range Breakout")
        score += 25
        if effective_rvol >= 1.5:
            tags.append(f"RVOL {effective_rvol:.1f}x")
            score += 15
        elif effective_rvol >= 1.2:
            tags.append(f"RVOL {effective_rvol:.1f}x")
            score += 10
        if 48 <= rsi <= 72:
            score += 15
    elif ema_pullback:
        zone = "20 EMA" if near_ema20 else "50 EMA"
        tags.append(f"{zone} Pullback ({bull_candle})")
        score += 25
        if vol_expand:
            tags.append("Vol Expanding")
            score += 15
        if 38 <= rsi <= 65:
            score += 15

    score = min(score, 100)
    if score < min_score:
        return None

    # --- TRADE STRUCTURING (Chart-Based Target 1 + 20 EMA Exit Price) ---
    entry = round(float(last["High"]) * 1.001, 2)
    sl = round(min(float(last["Low"]), entry - 1.5 * atr14), 2)
    t1, t1_source = find_chart_target(df, entry, sl, prev_high20, prev_low20)

    alignment = "WITH TREND" if market_trend == "UPTREND" else "SELECTIVE"

    return {
        "ticker": symbol.replace(".NS", ""),
        "ltp": round(ltp, 2),
        "direction": "LONG",
        "timeframe": interval,
        "signals": tags,
        "score": score,
        "rvol": round(effective_rvol, 2),
        "rsi": round(rsi, 1),
        "rs_diff": rs_diff,
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t1_source": t1_source,
        "ema20": round(ema20, 2),
        "alignment": alignment,
    }


def _prefilter_chunk(sub: List[str]) -> List[str]:
    passed: List[str] = []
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
                    df_q = extract_ticker_df(quick, sym)
                    if df_q.empty:
                        continue
                    last_c = float(df_q["Close"].iloc[-1])
                    avg_v = float(df_q["Volume"].mean())
                    if last_c >= 100 and (last_c * avg_v) / 1e7 >= 1.0:
                        passed.append(sym)
                except Exception:
                    continue
    except Exception:
        return sub
    return passed


def get_liquid_universe(interval: str) -> List[str]:
    """Returns cached 24h liquid NSE universe so Rescan / 1wk / 1mo skip pre-filtering."""
    if LIQUID_CACHE["symbols"] and (time.time() - LIQUID_CACHE["timestamp"] < LIQUID_CACHE_TTL):
        return LIQUID_CACHE["symbols"]

    raw_universe = get_all_nse_symbols(limit=DEFAULT_SCAN_LIMIT)
    pre_chunk = 150
    chunks = [raw_universe[i : i + pre_chunk] for i in range(0, len(raw_universe), pre_chunk)]
    total_pre = len(chunks)
    liquid_universe: List[str] = []

    with SCAN_LOCK:
        SCAN_STATUS[interval]["progress"] = f"Pre-filtering {len(raw_universe)} stocks (cached 24h)..."
        SCAN_STATUS[interval]["total"] = len(raw_universe)

    completed = 0
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(_prefilter_chunk, c) for c in chunks]
        for fut in as_completed(futures):
            completed += 1
            liquid_universe.extend(fut.result())
            with SCAN_LOCK:
                SCAN_STATUS[interval]["progress"] = f"Pre-filter {completed}/{total_pre} ({len(liquid_universe)} liquid)"

    final_list = liquid_universe if liquid_universe else raw_universe
    LIQUID_CACHE["timestamp"] = time.time()
    LIQUID_CACHE["symbols"] = final_list
    return final_list


def _scan_batch(
    chunk: List[str],
    interval: str,
    period: str,
    min_score: int,
    market_trend: str,
    bench_ret_pct: float,
    strict_regime: bool,
):
    batch_results = []
    batch_funnel = {"liquid": 0, "stage2": 0, "trigger": 0}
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
                    df = extract_ticker_df(batch, sym)
                    if df.empty:
                        continue
                    setup = analyze_stock_df(
                        symbol=sym,
                        df=df,
                        interval=interval,
                        min_score=min_score,
                        market_trend=market_trend,
                        bench_ret_pct=bench_ret_pct,
                        strict_regime=strict_regime,
                        funnel=batch_funnel,
                    )
                    if setup:
                        batch_results.append(setup)
                except Exception:
                    continue
    except Exception:
        pass
    return len(chunk), batch_results, batch_funnel


def run_full_scan_job(
    interval: str,
    min_score: int = 55,
    strict_regime: bool = True,
):
    # Full lookbacks preserved for longer-term chart structure
    period_map = {"1d": "2y", "1wk": "5y", "1mo": "max"}
    period = period_map.get(interval, "2y")

    regime = get_nifty_regime_and_rs(interval=interval, period=period)
    universe = get_liquid_universe(interval)

    chunk_size = 100
    chunks = [universe[i : i + chunk_size] for i in range(0, len(universe), chunk_size)]
    total_chunks = max(1, len(chunks))

    funnel = {"liquid": 0, "stage2": 0, "trigger": 0}
    results = []
    done_count = 0
    done_batches = 0

    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(
                    _scan_batch,
                    chunk,
                    interval,
                    period,
                    min_score,
                    regime["trend"],
                    regime["bench_ret"],
                    strict_regime,
                )
                for chunk in chunks
            ]
            for fut in as_completed(futures):
                c_len, b_res, b_fun = fut.result()
                done_batches += 1
                done_count += c_len
                results.extend(b_res)
                funnel["liquid"] += b_fun["liquid"]
                funnel["stage2"] += b_fun["stage2"]
                funnel["trigger"] += b_fun["trigger"]

                results.sort(key=lambda x: x["score"], reverse=True)
                SCAN_CACHE[interval] = {
                    "timestamp": time.time(),
                    "data": {
                        "timestamp": now_ist_str(),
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


def trigger_background_scan(
    interval: str,
    force: bool = False,
    min_score: int = 55,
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
        args=(interval, min_score, strict_regime),
        daemon=True,
    )
    t.start()
    return True


def _get_prev_closes(yf_syms: List[str]) -> Dict[str, float]:
    """Fetches yesterday's closing price once per day for fast 1-second quote diffs."""
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    if PREV_CLOSE_CACHE["date"] != today_str:
        PREV_CLOSE_CACHE["date"] = today_str
        PREV_CLOSE_CACHE["closes"] = {}

    missing = [s for s in yf_syms if s not in PREV_CLOSE_CACHE["closes"]]
    if missing:
        try:
            hist = yf.download(
                tickers=missing,
                period="5d",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if hist is not None and not hist.empty:
                for sym in missing:
                    try:
                        df_h = extract_ticker_df(hist, sym)
                        if len(df_h) >= 2:
                            PREV_CLOSE_CACHE["closes"][sym] = float(df_h["Close"].iloc[-2])
                    except Exception:
                        continue
        except Exception:
            pass
    return PREV_CLOSE_CACHE["closes"]


@app.on_event("startup")
def on_startup():
    # Automatically begin scanning all NSE EQ stocks on server boot
    trigger_background_scan("1d", force=True)


@app.get("/api/regime")
def regime_endpoint(interval: str = Query("1d")):
    period_map = {"1d": "2y", "1wk": "5y", "1mo": "max"}
    return get_nifty_regime_and_rs(interval=interval, period=period_map.get(interval, "2y"))


@app.get("/api/quotes")
def quotes_endpoint(symbols: str = Query("", description="Comma-separated NSE tickers without .NS")):
    """Lightweight live-quote endpoint: NIFTY 50, intraday trend, and +/- pts vs previous close."""
    raw_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    yf_syms = ["^NSEI"] + [f"{s}.NS" for s in raw_syms]
    prev_closes = _get_prev_closes(yf_syms)

    quotes: Dict[str, Dict[str, Any]] = {}
    nifty_trend: Optional[str] = None

    try:
        data = yf.download(
            tickers=yf_syms,
            period="1d",
            interval="1m",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is not None and not data.empty:
            for yf_sym in yf_syms:
                try:
                    df_q = extract_ticker_df(data, yf_sym)
                    if df_q.empty:
                        continue
                    last_c = float(df_q["Close"].iloc[-1])
                    prev_c = prev_closes.get(yf_sym)
                    chg = round(last_c - prev_c, 2) if prev_c else 0.0
                    pct = round((chg / prev_c) * 100, 2) if prev_c else 0.0

                    key = "NIFTY50" if yf_sym == "^NSEI" else yf_sym.replace(".NS", "")
                    quotes[key] = {"ltp": round(last_c, 2), "chg": chg, "pct": pct}

                    if yf_sym == "^NSEI":
                        if len(df_q) >= 50:
                            c = df_q["Close"]
                            e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
                            e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
                            if last_c > e20 and e20 > e50:
                                nifty_trend = "BULLISH"
                            elif last_c < e20 and e20 < e50:
                                nifty_trend = "BEARISH"
                            else:
                                nifty_trend = "SIDEWAYS"
                        else:
                            nifty_trend = "BULLISH" if pct > 0.25 else ("BEARISH" if pct < -0.25 else "SIDEWAYS")
                except Exception:
                    continue
    except Exception:
        pass
    return {"timestamp": now_ist_str(), "quotes": quotes, "nifty_trend": nifty_trend}


@app.get("/api/scan")
def scan_endpoint(
    interval: str = Query("1d", description="1d, 1wk, or 1mo"),
    min_score: int = Query(55),
    strict_regime: bool = Query(True),
    force: bool = Query(False, description="Trigger a fresh background scan"),
):
    if interval not in ("1d", "1wk", "1mo"):
        interval = "1d"

    if force or interval not in SCAN_CACHE:
        trigger_background_scan(
            interval,
            force=force,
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

    return {
        "timestamp": now_ist_str(),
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
    .regime { background: #131b2e; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; font-size: 13px; gap: 6px; }
    .funnel { font-size: 11px; color: #64748b; margin-bottom: 6px; display: flex; justify-content: space-between; }
    .status { font-size: 11px; color: #94a3b8; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }
    .clock { color: #38bdf8; font-weight: 600; font-variant-numeric: tabular-nums; }
    .badge { padding: 4px 8px; border-radius: 6px; font-weight: 700; font-size: 11px; }
    .long { background: rgba(34,197,94,0.18); color: #4ade80; }
    .short { background: rgba(239,68,68,0.18); color: #f87171; }
    .neutral { background: rgba(234,179,8,0.18); color: #facc15; }
    .card { background: #131b2e; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    .card-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 8px; }
    .ticker-wrap { display: flex; align-items: baseline; flex-wrap: wrap; gap: 5px; }
    .ticker { font-size: 16px; font-weight: 700; }
    .ltp { font-size: 14px; color: #e2e8f0; font-variant-numeric: tabular-nums; transition: color 0.3s ease; }
    .chg { font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; }
    .tick-up { color: #4ade80 !important; }
    .tick-down { color: #f87171 !important; }
    .signals { font-size: 12px; color: #38bdf8; margin-bottom: 10px; line-height: 1.4; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 12px; }
    .box { background: #0b0f19; padding: 8px; border-radius: 8px; text-align: center; }
    .box-wide { grid-column: span 2; }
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
  <div id="funnel" class="funnel"></div>
  <div id="status" class="status">
    <span id="scan-msg">Initializing...</span>
    <span id="live-clock" class="clock">--:--:-- IST</span>
  </div>
  <div id="list" class="loading">Starting background scan across NSE...</div>

  <script>
    let pollTimer = null;
    let activeTickers = [];
    let lastPrices = {};
    let quoteInFlight = false;

    function startLiveClock() {
      const el = document.getElementById('live-clock');
      const update = () => {
        const now = new Date().toLocaleTimeString('en-IN', {
          timeZone: 'Asia/Kolkata',
          hour12: false,
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit'
        });
        el.textContent = `${now} IST`;
      };
      update();
      setInterval(update, 1000);
    }

    function applyPriceUpdate(el, key, newVal) {
      if (!el || newVal === undefined || newVal === null) return;
      const oldVal = lastPrices[key];
      el.textContent = `₹${newVal}`;
      if (oldVal !== undefined && newVal !== oldVal) {
        const cls = newVal > oldVal ? 'tick-up' : 'tick-down';
        el.classList.remove('tick-up', 'tick-down');
        void el.offsetWidth;
        el.classList.add(cls);
        setTimeout(() => el.classList.remove(cls), 700);
      }
      lastPrices[key] = newVal;
    }

    function applyChange(el, chg, pct) {
      if (!el || chg === undefined || chg === null) return;
      const sign = chg >= 0 ? '+' : '';
      el.textContent = `${sign}${chg} (${sign}${pct}%)`;
      el.style.color = chg > 0 ? '#4ade80' : chg < 0 ? '#f87171' : '#94a3b8';
    }

    async function refreshLivePrices() {
      if (quoteInFlight || !activeTickers.length) return;
      quoteInFlight = true;
      try {
        const res = await fetch(`/api/quotes?symbols=${activeTickers.join(',')}`);
        const data = await res.json();
        const q = data.quotes || {};
        if (q.NIFTY50) {
          applyPriceUpdate(document.getElementById('nifty-ltp'), 'NIFTY50', q.NIFTY50.ltp);
          applyChange(document.getElementById('nifty-chg'), q.NIFTY50.chg, q.NIFTY50.pct);
        }
        activeTickers.forEach(sym => {
          if (q[sym]) {
            applyPriceUpdate(document.getElementById(`ltp-${sym}`), sym, q[sym].ltp);
            applyChange(document.getElementById(`chg-${sym}`), q[sym].chg, q[sym].pct);
          }
        });
        if (data.nifty_trend) {
          const bEl = document.getElementById('nifty-badge');
          if (bEl) {
            bEl.textContent = data.nifty_trend;
            bEl.className = 'badge ' + (
              data.nifty_trend === 'BULLISH' ? 'long' :
              data.nifty_trend === 'BEARISH' ? 'short' : 'neutral'
            );
          }
        }
      } catch (e) {
        // Keep last displayed values if a single poll drops
      } finally {
        quoteInFlight = false;
      }
    }

    async function loadScan(force = false) {
      if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
      const tf = document.getElementById('tf').value;
      const list = document.getElementById('list');
      try {
        const res = await fetch(`/api/scan?interval=${tf}&min_score=55&strict_regime=true&force=${force}`);
        const data = await res.json();
        const r = data.regime;
        const f = data.funnel || { liquid: 0, stage2: 0, trigger: 0 };
        const rClass = r.trend === 'UPTREND' ? 'long' : r.trend === 'DOWNTREND' ? 'short' : 'neutral';
        const ltpText = r.nifty_ltp ? `₹${r.nifty_ltp}` : '...';
        if (r.nifty_ltp) lastPrices['NIFTY50'] = r.nifty_ltp;

        document.getElementById('regime').innerHTML = `
          <div style="display:flex;align-items:baseline;flex-wrap:wrap;gap:4px;">
            <strong>NIFTY 50:</strong>
            <span id="nifty-ltp" class="ltp">${ltpText}</span>
            <span id="nifty-chg" class="chg"></span>
            <span id="nifty-badge" class="badge ${rClass}">${r.trend}</span>
          </div>
          <div style="font-size:11px;color:#94a3b8;white-space:nowrap;">${data.matches}/${data.total_scanned}</div>
        `;
        document.getElementById('funnel').innerHTML = `
          <span>Funnel: Liquid ${f.liquid} → Stage 2: ${f.stage2} → Trigger: ${f.trigger}</span>
          <span>Score ≥ 55</span>
        `;

        const scanMsg = document.getElementById('scan-msg');
        if (data.scanning) {
          scanMsg.textContent = `Scanning: ${data.progress}`;
          pollTimer = setTimeout(() => loadScan(false), 5000);
        } else {
          scanMsg.textContent = `Scan: ${data.timestamp} (${data.interval}) • ${data.cached ? 'Cached (15m)' : 'Fresh'}`;
        }

        if (!data.results.length) {
          activeTickers = [];
          list.innerHTML = data.scanning
            ? `<div class="loading">Scanning NSE stocks in background...<br/>${data.progress}</div>`
            : '<div class="loading">No setups passed all Option A safety gates.</div>';
          return;
        }

        activeTickers = data.results.map(s => s.ticker);
        data.results.forEach(s => { lastPrices[s.ticker] = s.ltp; });

        list.innerHTML = data.results.map(s => `
          <div class="card">
            <div class="card-top">
              <div class="ticker-wrap">
                <span class="ticker">${s.ticker}</span>
                <span id="ltp-${s.ticker}" class="ltp">₹${s.ltp}</span>
                <span id="chg-${s.ticker}" class="chg"></span>
              </div>
              <span class="badge long">LONG • ${s.score}/100</span>
            </div>
            <div class="signals">${s.signals.join(' · ')}</div>
            <div class="grid">
              <div class="box"><div class="label">ENTRY</div><div class="val">₹${s.entry}</div></div>
              <div class="box"><div class="label">STOP LOSS</div><div class="val" style="color:#f87171;">₹${s.sl}</div></div>
              <div class="box"><div class="label">TARGET 1 • ${s.t1_source || '1:2 R:R'}</div><div class="val" style="color:#4ade80;">₹${s.t1}</div></div>
              <div class="box"><div class="label">RS vs NIFTY</div><div class="val" style="color:${s.rs_diff >= 0 ? '#4ade80' : '#f87171'};">${s.rs_diff >= 0 ? '+' : ''}${s.rs_diff}%</div></div>
              <div class="box box-wide"><div class="label">RUNNER (50%) • EXIT BELOW</div><div class="val" style="color:#38bdf8;font-size:13px;">₹${s.ema20}</div></div>
            </div>
            <div class="meta">
              <span>RVOL: ${s.rvol}x | RSI: ${s.rsi}</span>
              <span>${s.alignment}</span>
            </div>
          </div>
        `).join('');

        refreshLivePrices();
      } catch (e) {
        list.innerHTML = '<div class="loading" style="color:#f87171;">Error loading live scan. Tap Rescan to retry.</div>';
      }
    }

    startLiveClock();
    setInterval(refreshLivePrices, 1000);
    loadScan(false);
  </script>
</body>
</html>"""