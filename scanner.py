import gc
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

import config
from indicators import (
    analyze_stock_df,
    compute_indicators,
    detect_unusual_accumulation,
    evaluate_signals,
    find_chart_target,
)
from strategies.daily import analyze_daily
from strategies.weekly import analyze_weekly
from strategies.monthly import analyze_monthly


LIQUID_CACHE: Dict[str, Any] = {
    "timestamp": 0.0,
    "symbols": [],
    "daily": [],
    "htf": [],
}
PREV_CLOSE_CACHE: Dict[str, Any] = {"date": "", "closes": {}}
FUNDAMENTAL_CACHE: Dict[str, Any] = {}
CHART_CACHE: Dict[str, Any] = {}
CHART_CACHE_TTL = 300  # 5 minutes


def now_ist_str() -> str:
    return datetime.now(config.IST).strftime("%Y-%m-%d %H:%M:%S IST")


def extract_ticker_df(batch: pd.DataFrame, sym: str) -> pd.DataFrame:
    if batch is None or batch.empty:
        return pd.DataFrame()
    if isinstance(batch.columns, pd.MultiIndex):
        lvl0 = batch.columns.get_level_values(0)
        lvl1 = batch.columns.get_level_values(1)
        if sym in lvl0:
            return batch[sym].dropna().copy()
        if sym in lvl1:
            return batch.xs(sym, axis=1, level=1).dropna().copy()
        return pd.DataFrame()
    return batch.dropna().copy()


def get_all_nse_symbols(limit: Optional[int] = config.DEFAULT_SCAN_LIMIT) -> List[str]:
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

    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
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
    return config.DEFAULT_UNIVERSE


def get_multibagger_profile(yf_sym: str, mb_tech_ready: bool = False) -> Dict[str, Any]:
    now = time.time()
    cached = FUNDAMENTAL_CACHE.get(yf_sym)
    if cached and (now - cached["ts"] < config.FUNDAMENTAL_CACHE_TTL):
        data = dict(cached["data"])
        data["is_multibagger"] = (data["mb_score"] >= 75) or (data["mb_score"] >= 50 and mb_tech_ready)
        return data

    profile: Dict[str, Any] = {"is_multibagger": False, "mb_score": 0, "mb_tags": [], "mcap_cr": None}
    try:
        info = yf.Ticker(yf_sym).info or {}
        mcap = info.get("marketCap")
        roe = info.get("returnOnEquity")
        rev_g = info.get("revenueGrowth")
        earn_g = info.get("earningsGrowth")
        dte = info.get("debtToEquity")

        score = 0
        tags: List[str] = []

        if mcap:
            mcap_cr = round(mcap / 1e7, 0)
            profile["mcap_cr"] = int(mcap_cr)
            if 500 <= mcap_cr <= config.MB_MAX_MCAP_CR:
                score += 25
                tags.append(f"MCap ₹{int(mcap_cr)}Cr")

        if roe is not None and (roe * 100) >= config.MB_MIN_ROE_PCT:
            score += 25
            tags.append(f"ROE {roe * 100:.1f}%")

        if rev_g is not None and (rev_g * 100) >= config.MB_MIN_REV_GROWTH_PCT:
            score += 25
            tags.append(f"Sales +{rev_g * 100:.0f}%")
        elif earn_g is not None and (earn_g * 100) >= config.MB_MIN_REV_GROWTH_PCT:
            score += 20
            tags.append(f"Profit +{earn_g * 100:.0f}%")

        if dte is not None and dte <= config.MB_MAX_DEBT_TO_EQUITY:
            score += 25
            tags.append("Low Debt")

        profile["mb_score"] = score
        profile["mb_tags"] = tags
        profile["is_multibagger"] = (score >= 75) or (score >= 50 and mb_tech_ready)
    except Exception:
        pass

    FUNDAMENTAL_CACHE[yf_sym] = {"ts": now, "data": profile}
    return profile


def get_nifty_regime_and_rs(interval: str = "1d", period: str = "2y") -> Dict[str, Any]:
    df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, multi_level_index=False, progress=False)
    if df is None or df.empty or len(df) < 25:
        return {"trend": "SIDEWAYS", "nifty_ltp": None, "bias": "SELECTIVE", "bench_ret": 0.0, "nifty_ext": 0.0}

    close = df["Close"].dropna()
    high = df["High"].dropna()
    low = df["Low"].dropna()
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ltp = round(float(close.iloc[-1]), 2)

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    nifty_ext = round((ltp - ema20) / atr14, 2) if atr14 > 0 else 0.0

    rs_lb = config.RS_LOOKBACK_MAP.get(interval, 60)
    bench_ret = float((close.iloc[-1] / close.iloc[-1 - rs_lb]) - 1.0) if len(close) > rs_lb else 0.0

    del df
    gc.collect()

    if ltp > ema20 and ema20 > ema50:
        bias = "OVEREXTENDED — SKIP 1D" if (interval == "1d" and nifty_ext >= config.MAX_NIFTY_EXT_ATR) else "LONG ONLY"
        return {"trend": "UPTREND", "nifty_ltp": ltp, "bias": bias, "bench_ret": round(bench_ret * 100, 2), "nifty_ext": nifty_ext}
    if ltp < ema20 and ema20 < ema50:
        return {"trend": "DOWNTREND", "nifty_ltp": ltp, "bias": "CASH / DEFENSIVE", "bench_ret": round(bench_ret * 100, 2), "nifty_ext": nifty_ext}
    return {"trend": "SIDEWAYS", "nifty_ltp": ltp, "bias": "HIGH CONVICTION ONLY", "bench_ret": round(bench_ret * 100, 2), "nifty_ext": nifty_ext}


def _prefilter_chunk(sub: List[str]) -> Tuple[List[str], List[str]]:
    """
    Single 6mo daily download pass returning two universes:
      - daily_passed: Lane A (20D liquidity) OR Lane B (accumulation + 3D turnover bypass)
      - htf_passed:   90D median turnover floor OR 6mo turnover burst (keeps quiet VCP bases)
    """
    daily_passed: List[str] = []
    htf_passed: List[str] = []
    quick = None
    pf_period = getattr(config, "PREFILTER_PERIOD", "6mo")
    htf_min_price = getattr(config, "PREFILTER_HTF_MIN_PRICE", 50.0)
    htf_min_turnover = getattr(config, "PREFILTER_HTF_MIN_TURNOVER_CR", 0.5)

    try:
        quick = yf.download(
            tickers=sub,
            period=pf_period,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=False,
            progress=False,
        )
        if quick is not None and not quick.empty:
            for sym in sub:
                try:
                    df_q = extract_ticker_df(quick, sym)
                    if df_q.empty:
                        continue
                    last_c = float(df_q["Close"].iloc[-1])
                    vol = df_q["Volume"]
                    close = df_q["Close"]

                    avg_v20 = float(vol.tail(20).mean())
                    turnover_cr = (last_c * avg_v20) / 1e7
                    turnover_recent_cr = (last_c * float(vol.tail(3).mean())) / 1e7

                    lane_a = (last_c >= config.PREFILTER_MIN_PRICE) and (turnover_cr >= config.PREFILTER_MIN_TURNOVER_CR)
                    lane_b = False
                    if not lane_a and last_c >= 20.0 and (turnover_cr >= 0.5 or turnover_recent_cr >= 1.0):
                        lane_b, _ = detect_unusual_accumulation(df_q)

                    is_daily = lane_a or lane_b
                    if is_daily:
                        daily_passed.append(sym)

                    if is_daily:
                        htf_passed.append(sym)
                    elif last_c >= htf_min_price:
                        daily_turnover_s = (close * vol) / 1e7
                        median_90d = float(daily_turnover_s.tail(90).median())
                        burst_6m = float(daily_turnover_s.max())
                        if median_90d >= htf_min_turnover or burst_6m >= (config.PREFILTER_MIN_TURNOVER_CR * 2.0):
                            htf_passed.append(sym)

                    del df_q
                except Exception:
                    continue
    except Exception as e:
        print(f"[PREFILTER CHUNK ERROR] {e}")
        return sub, sub
    finally:
        if quick is not None:
            del quick
        gc.collect()
    return daily_passed, htf_passed


def get_liquid_universe(
    on_progress: Optional[Callable[[str, int], None]] = None,
    interval: str = "1d",
) -> List[str]:
    if LIQUID_CACHE["daily"] and (time.time() - LIQUID_CACHE["timestamp"] < config.LIQUID_CACHE_TTL):
        return LIQUID_CACHE["daily"] if interval == "1d" else LIQUID_CACHE["htf"]

    raw_universe = get_all_nse_symbols()
    chunks = [
        raw_universe[i : i + config.PREFILTER_CHUNK_SIZE]
        for i in range(0, len(raw_universe), config.PREFILTER_CHUNK_SIZE)
    ]
    if on_progress:
        on_progress(f"Pre-filtering {len(raw_universe)} stocks (6mo dual-universe, cached 24h)...", len(raw_universe))

    daily_liquid: List[str] = []
    htf_liquid: List[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=config.PREFILTER_WORKERS) as executor:
        for fut in as_completed([executor.submit(_prefilter_chunk, c) for c in chunks]):
            done += 1
            d_part, h_part = fut.result()
            daily_liquid.extend(d_part)
            htf_liquid.extend(h_part)
            if on_progress:
                on_progress(
                    f"Pre-filter {done}/{len(chunks)} (1d: {len(daily_liquid)} | HTF: {len(htf_liquid)})",
                    len(raw_universe),
                )

    final_daily = daily_liquid if daily_liquid else raw_universe
    final_htf = htf_liquid if htf_liquid else final_daily
    LIQUID_CACHE["timestamp"] = time.time()
    LIQUID_CACHE["symbols"] = final_daily
    LIQUID_CACHE["daily"] = final_daily
    LIQUID_CACHE["htf"] = final_htf
    print(f"[PREFILTER SUMMARY] raw={len(raw_universe)} | daily_liquid={len(final_daily)} | htf_liquid={len(final_htf)}")
    return final_daily if interval == "1d" else final_htf


def scan_batch(
    chunk: List[str],
    interval: str,
    period: str,
    min_score: int,
    market_trend: str,
    bench_ret_pct: float,
    strict_regime: bool,
    nifty_ext: float = 0.0,
):
    results, funnel = [], {"liquid": 0, "stage2": 0, "trigger": 0}
    batch = None
    try:
        batch = yf.download(tickers=chunk, period=period, interval=interval, auto_adjust=True, group_by="ticker", threads=False, progress=False)
        if batch is not None and not batch.empty:
            for sym in chunk:
                try:
                    df = extract_ticker_df(batch, sym)
                    if df.empty:
                        continue
                    if interval == "1d":
                        setup = analyze_daily(sym, df, min_score, market_trend, bench_ret_pct, strict_regime, nifty_ext=nifty_ext, funnel=funnel)
                    elif interval == "1wk":
                        setup = analyze_weekly(sym, df, min_score, market_trend, bench_ret_pct, strict_regime, funnel=funnel)
                    else:
                        setup = analyze_monthly(sym, df, min_score, market_trend, bench_ret_pct, strict_regime, funnel=funnel)
                    if setup:
                        c_s = df["Close"]
                        setup.setdefault("ema20", round(float(c_s.ewm(span=20, adjust=False).mean().iloc[-1]), 2))
                        setup.setdefault("ema50", round(float(c_s.ewm(span=50, adjust=False).mean().iloc[-1]), 2))
                        setup.update(get_multibagger_profile(sym, mb_tech_ready=setup.get("mb_tech_ready", False)))
                        results.append(setup)
                    del df
                except Exception:
                    continue
    except Exception as e:
        print(f"[SCAN CHUNK ERROR] tf={interval} size={len(chunk)}: {e}")
        return 0, results, funnel
    finally:
        if batch is not None:
            del batch
        gc.collect()
    return len(chunk), results, funnel


def get_prev_closes(yf_syms: List[str]) -> Dict[str, float]:
    today_str = datetime.now(config.IST).strftime("%Y-%m-%d")
    if PREV_CLOSE_CACHE["date"] != today_str:
        PREV_CLOSE_CACHE["date"] = today_str
        PREV_CLOSE_CACHE["closes"] = {}

    missing = [s for s in yf_syms if s not in PREV_CLOSE_CACHE["closes"]]
    if missing:
        hist = None
        try:
            hist = yf.download(tickers=missing, period="5d", interval="1d", auto_adjust=True, group_by="ticker", threads=False, progress=False)
            if hist is not None and not hist.empty:
                for sym in missing:
                    try:
                        df_h = extract_ticker_df(hist, sym)
                        if len(df_h) >= 2:
                            PREV_CLOSE_CACHE["closes"][sym] = float(df_h["Close"].iloc[-2])
                        del df_h
                    except Exception:
                        continue
        except Exception:
            pass
        finally:
            if hist is not None:
                del hist
            gc.collect()
    return PREV_CLOSE_CACHE["closes"]


def fetch_live_quotes(symbols: List[str]) -> Dict[str, Any]:
    raw_syms = [s.strip().upper() for s in symbols if s.strip()]
    yf_syms = ["^NSEI"] + [f"{s}.NS" for s in raw_syms]
    prev_closes = get_prev_closes(yf_syms)
    quotes: Dict[str, Dict[str, Any]] = {}
    nifty_trend: Optional[str] = None
    data = None

    try:
        data = yf.download(tickers=yf_syms, period="1d", interval="1m", auto_adjust=True, group_by="ticker", threads=False, progress=False)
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
                            nifty_trend = "BULLISH" if (last_c > e20 > e50) else ("BEARISH" if (last_c < e20 < e50) else "SIDEWAYS")
                        else:
                            nifty_trend = "BULLISH" if pct > 0.25 else ("BEARISH" if pct < -0.25 else "SIDEWAYS")
                    del df_q
                except Exception:
                    continue
    except Exception:
        pass
    finally:
        if data is not None:
            del data
        gc.collect()
    return {"timestamp": now_ist_str(), "quotes": quotes, "nifty_trend": nifty_trend}


def resolve_symbol(raw_symbol: str, market: str = "IN") -> Tuple[str, str, str, str]:
    sym = raw_symbol.strip().upper()
    if market == "COMMODITY" or sym in config.COMMODITY_MAP:
        yf_sym = config.COMMODITY_MAP.get(sym, sym)
        return yf_sym, sym, "$", "^GSPC"
    if market == "US":
        return sym, sym, "$", "^GSPC"
    if not sym.endswith((".NS", ".BO")) and not sym.startswith("^"):
        return f"{sym}.NS", sym, "₹", "^NSEI"
    return sym, sym.replace(".NS", "").replace(".BO", ""), "₹", "^NSEI"


def get_chart_data(raw_symbol: str, market: str = "IN", interval: str = "1d") -> Dict[str, Any]:
    """Returns OHLCV candles + EMA 20/50 series for Lightweight Charts modal."""
    if interval not in ("1d", "1wk", "1mo"):
        interval = "1d"
    yf_sym, disp_sym, currency, _ = resolve_symbol(raw_symbol, market)
    cache_key = f"{yf_sym}|{interval}"
    now = time.time()
    cached = CHART_CACHE.get(cache_key)
    if cached and (now - cached["ts"] < CHART_CACHE_TTL):
        return cached["data"]

    period_map = {"1d": "1y", "1wk": "3y", "1mo": "10y"}
    period = period_map.get(interval, "1y")
    df = None
    try:
        df = yf.download(yf_sym, period=period, interval=interval, auto_adjust=True, multi_level_index=False, progress=False)
        if df is None or df.empty:
            return {"error": f"No chart data available for {disp_sym} ({interval})."}
        df = df.dropna().copy()
        close = df["Close"]
        ema20_s = close.ewm(span=20, adjust=False).mean()
        ema50_s = close.ewm(span=50, adjust=False).mean()

        candles, volume, ema20, ema50 = [], [], [], []
        for idx, row in df.iterrows():
            dt_str = idx.strftime("%Y-%m-%d")
            o = round(float(row["Open"]), 2)
            h = round(float(row["High"]), 2)
            l = round(float(row["Low"]), 2)
            c = round(float(row["Close"]), 2)
            v = float(row["Volume"]) if "Volume" in row and pd.notna(row["Volume"]) else 0.0
            candles.append({"time": dt_str, "open": o, "high": h, "low": l, "close": c})
            volume.append({
                "time": dt_str,
                "value": v,
                "color": "rgba(74, 222, 128, 0.35)" if c >= o else "rgba(248, 113, 113, 0.35)",
            })
            ema20.append({"time": dt_str, "value": round(float(ema20_s.loc[idx]), 2)})
            ema50.append({"time": dt_str, "value": round(float(ema50_s.loc[idx]), 2)})

        payload = {
            "ticker": disp_sym,
            "yf_symbol": yf_sym,
            "currency": currency,
            "interval": interval,
            "candles": candles,
            "volume": volume,
            "ema20": ema20,
            "ema50": ema50,
        }
        CHART_CACHE[cache_key] = {"ts": now, "data": payload}
        return payload
    except Exception as e:
        return {"error": f"Chart error for {disp_sym}: {e}"}
    finally:
        if df is not None:
            del df
        gc.collect()


def analyze_single_ticker(raw_symbol: str, market: str = "IN", interval: str = "1d") -> Dict[str, Any]:
    yf_sym, disp_sym, currency, bench_sym = resolve_symbol(raw_symbol, market)
    period = config.PERIOD_MAP.get(interval, "2y")

    df = yf.download(yf_sym, period=period, interval=interval, auto_adjust=True, multi_level_index=False, progress=False)
    if df is None or df.empty or len(df) < 30:
        return {"error": f"No data found for '{raw_symbol}' ({market}). Check ticker spelling."}
    df = df.dropna().copy()

    close = df["Close"]
    ltp = float(close.iloc[-1])

    bench_df = yf.download(bench_sym, period=period, interval=interval, auto_adjust=True, multi_level_index=False, progress=False)
    rs_lb = config.RS_LOOKBACK_MAP.get(interval, 60)
    bench_ret_pct = 0.0
    if bench_df is not None and not bench_df.empty and len(bench_df) > rs_lb:
        bc = bench_df["Close"].dropna()
        bench_ret_pct = float(((bc.iloc[-1] / bc.iloc[-1 - rs_lb]) - 1.0) * 100)
    if bench_df is not None:
        del bench_df

    stock_ret_pct = float(((ltp / float(close.iloc[-1 - rs_lb])) - 1.0) * 100) if len(df) > rs_lb else 0.0
    rs_diff = round(stock_ret_pct - bench_ret_pct, 2)

    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema200_s = close.ewm(span=200, adjust=False).mean()
    ema50 = float(ema50_s.iloc[-1])
    ema200 = float(ema200_s.iloc[-1])
    slope_lb = config.EMA50_SLOPE_LOOKBACK_MAP.get(interval, 20)
    ema50_rising = len(df) > slope_lb and ema50 > float(ema50_s.iloc[-1 - slope_lb])
    is_stage2 = (ltp > ema50) and (ema50 > ema200) and ema50_rising

    ind = compute_indicators(df, interval=interval)
    score, tags = evaluate_signals(df, ltp, ema50, ind, rs_diff)

    is_accum, accum_tags = detect_unusual_accumulation(df)
    if is_accum:
        score = min(100, score + 15) if tags else 0
        tags = (tags if tags else ["Watchlist"]) + accum_tags

    last = df.iloc[-1]
    entry = round(float(last["High"]) * 1.001, 2)
    sl = round(min(float(last["Low"]), entry - 1.5 * ind["atr14"]), 2)
    t1, t1_source = find_chart_target(df, entry, sl, ind["prev_high20"], ind["prev_low20"])

    prev_c = float(close.iloc[-2]) if len(close) >= 2 else ltp
    chg = round(ltp - prev_c, 2)
    pct = round((chg / prev_c) * 100, 2) if prev_c else 0.0

    del df
    gc.collect()

    full_ema_stack = ltp > ind["ema20"] > ema50 > ema200
    mb_tech_ready = full_ema_stack and ind["adx"] >= config.MB_MIN_ADX and ind["roc_6m"] >= config.MB_MIN_ROC_PCT
    mb_profile = (
        get_multibagger_profile(yf_sym, mb_tech_ready=mb_tech_ready)
        if market != "COMMODITY"
        else {"is_multibagger": False, "mb_score": 0, "mb_tags": [], "mcap_cr": None}
    )

    trend_label = "STAGE 2 UPTREND" if is_stage2 else ("BELOW 50/200 EMA" if ltp < ema50 and ltp < ema200 else "CONSOLIDATING / MIXED")

    res = {
        "ticker": disp_sym,
        "yf_symbol": yf_sym,
        "market": market,
        "currency": currency,
        "interval": interval,
        "ltp": round(ltp, 2),
        "chg": chg,
        "pct": pct,
        "trend": trend_label,
        "is_stage2": is_stage2,
        "signals": tags if tags else ["No active trigger right now (Watchlist / Hold)"],
        "score": score,
        "rvol": round(ind["effective_rvol"], 2),
        "rsi": round(ind["rsi"], 1),
        "adx": ind["adx"],
        "roc_6m": ind["roc_6m"],
        "rs_diff": rs_diff,
        "bench_label": "NIFTY" if bench_sym == "^NSEI" else "S&P 500",
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t1_source": t1_source,
        "ema20": round(ind["ema20"], 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
    }
    res.update(mb_profile)
    return res