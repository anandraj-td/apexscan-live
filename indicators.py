from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config


def detect_unusual_accumulation(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Flags sustained unusual price + volume expansion over 10, 15, or 30 trading days
    compared to the stock's prior 60-day baseline.
    """
    if df is None or len(df) < 90:
        return False, []

    close = df["Close"]
    vol = df["Volume"]

    base_price = float(close.iloc[-90:-30].mean())
    base_vol = float(vol.iloc[-90:-30].mean())
    if base_price <= 0 or base_vol <= 0 or np.isnan(base_price) or np.isnan(base_vol):
        return False, []

    windows = [
        (10, 1.8, 8.0),   # 10D: avg vol >= 1.8x, avg price >= +8%
        (15, 1.7, 10.0),  # 15D: avg vol >= 1.7x, avg price >= +10%
        (30, 1.5, 15.0),  # 30D: avg vol >= 1.5x, avg price >= +15%
    ]

    tags: List[str] = []
    for days, min_vol_mult, min_price_pct in windows:
        avg_p = float(close.iloc[-days:].mean())
        avg_v = float(vol.iloc[-days:].mean())
        vol_mult = avg_v / base_vol
        price_pct = ((avg_p - base_price) / base_price) * 100.0

        if vol_mult >= min_vol_mult and price_pct >= min_price_pct:
            tags.append(f"{days}D Surge (Vol {vol_mult:.1f}x, Avg +{price_pct:.0f}%)")

    return bool(tags), tags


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
    risk = max(entry - sl, entry * 0.005)
    min_target = entry + 1.5 * risk
    fallback_t1 = entry + 2.0 * risk

    highs = df["High"].tail(120).values
    swing_highs: List[float] = []
    for i in range(3, len(highs) - 3):
        val = float(highs[i])
        if val > entry and val == max(highs[i - 3 : i + 4]) and val >= min_target:
            swing_highs.append(val)

    if swing_highs:
        return round(min(swing_highs), 2), "Swing High"

    box_height = max(prev_high20 - prev_low20, 0.0)
    if box_height > 0:
        mm_target = prev_high20 + box_height
        if mm_target >= min_target:
            return round(mm_target, 2), "Measured Move"

    return round(fallback_t1, 2), "1:2 R:R"


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    try:
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        tr = pd.concat(
            [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
        plus_di = 100 * (plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
        adx_val = float(dx.ewm(alpha=1 / period, adjust=False).mean().iloc[-1])
        return round(adx_val, 1) if not np.isnan(adx_val) else 0.0
    except Exception:
        return 0.0


def compute_indicators(df: pd.DataFrame, interval: str = "1d") -> Dict[str, Any]:
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    vol_sma_series = vol.rolling(20).mean()

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ltp = float(close.iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_val = float((100 - (100 / (1 + rs))).iloc[-1])
    rsi = rsi_val if not np.isnan(rsi_val) else 50.0

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14_val = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    atr50_val = float(tr.ewm(alpha=1 / 50, adjust=False).mean().iloc[-1])
    atr14 = atr14_val if not np.isnan(atr14_val) else ltp * 0.02
    atr50 = atr50_val if not np.isnan(atr50_val) else atr14

    rvol_series = vol / vol_sma_series.replace(0, np.nan)
    rvol_live = float(rvol_series.iloc[-1]) if not np.isnan(rvol_series.iloc[-1]) else 1.0
    rvol_prev = float(rvol_series.iloc[-2]) if not np.isnan(rvol_series.iloc[-2]) else 1.0

    prev_high20 = float(high.shift(1).rolling(20).max().iloc[-1])
    prev_low20 = float(low.shift(1).rolling(20).min().iloc[-1])
    range_pct = ((prev_high20 - prev_low20) / prev_low20 * 100) if prev_low20 > 0 else 99.0

    adx = compute_adx(high, low, close, period=14)
    roc_lb = config.ROC_LOOKBACK_MAP.get(interval, 125)
    roc_6m = (
        round(float(((ltp / float(close.iloc[-1 - roc_lb])) - 1.0) * 100), 1)
        if len(df) > roc_lb
        else 0.0
    )

    return {
        "ema20": ema20,
        "rsi": rsi,
        "atr14": atr14,
        "atr50": atr50,
        "adx": adx,
        "roc_6m": roc_6m,
        "effective_rvol": max(rvol_live, rvol_prev),
        "prev_high20": prev_high20,
        "prev_low20": prev_low20,
        "range_pct": range_pct,
    }


def evaluate_signals(
    df: pd.DataFrame,
    ltp: float,
    ema50: float,
    ind: Dict[str, Any],
    rs_diff: float,
) -> Tuple[int, List[str]]:
    last, prev = df.iloc[-1], df.iloc[-2]
    rng = max(float(last["High"] - last["Low"]), 1e-6)
    close_pos = (ltp - float(last["Low"])) / rng

    vcp_contracting = ind["atr14"] < ind["atr50"]
    vcp_breakout = (
        (ind["range_pct"] <= config.MAX_RANGE_PCT)
        and (ltp > ind["prev_high20"])
        and (close_pos >= 0.60)
        and (ind["effective_rvol"] >= config.VCP_MIN_RVOL)
    )

    near_ema20 = abs(ltp - ind["ema20"]) / ind["ema20"] <= config.EMA_PROXIMITY_PCT
    near_ema50 = abs(ltp - ema50) / ema50 <= config.EMA_PROXIMITY_PCT
    bull_candle = detect_bullish_candle(last, prev) or detect_bullish_candle(prev, df.iloc[-3])
    vol_expand = (ind["effective_rvol"] >= config.PULLBACK_MIN_RVOL) or (
        float(last["Volume"]) > float(prev["Volume"])
    )
    ema_pullback = (near_ema20 or near_ema50) and (bull_candle is not None) and vol_expand

    lb_52w = min(len(df) - 1, 252)
    high_52w = float(df["High"].iloc[-1 - lb_52w : -1].max()) if lb_52w > 20 else ind["prev_high20"]
    breakout_52w = (
        high_52w > 0
        and ltp >= high_52w * (1.0 - config.HIGH_52W_PROXIMITY_PCT)
        and close_pos >= 0.60
        and ind["effective_rvol"] >= config.HIGH_52W_MIN_RVOL
    )

    is_up_day = float(last["Close"]) > float(prev["Close"])
    lookback_slice = df.iloc[-1 - config.POCKET_PIVOT_LOOKBACK : -1]
    down_days = lookback_slice[lookback_slice["Close"] < lookback_slice["Open"]]
    max_down_vol = float(down_days["Volume"].max()) if not down_days.empty else 0.0
    pocket_pivot = (
        is_up_day
        and max_down_vol > 0
        and float(last["Volume"]) > max_down_vol
        and (near_ema20 or near_ema50 or ltp > ind["prev_high20"])
    )

    if not (vcp_breakout or ema_pullback or breakout_52w or pocket_pivot):
        return 0, []

    score = 25
    tags: List[str] = ["Stage 2 Uptrend"]
    if rs_diff > 0:
        tags.append(f"RS +{rs_diff}%")
        score += 20

    if vcp_breakout:
        tags.append("VCP Squeeze Breakout" if vcp_contracting else "Tight Range Breakout")
        score += 25
        if ind["effective_rvol"] >= 1.5:
            tags.append(f"RVOL {ind['effective_rvol']:.1f}x")
            score += 15
        elif ind["effective_rvol"] >= 1.2:
            tags.append(f"RVOL {ind['effective_rvol']:.1f}x")
            score += 10
        if 48 <= ind["rsi"] <= 72:
            score += 15
    elif ema_pullback:
        zone = "20 EMA" if near_ema20 else "50 EMA"
        tags.append(f"{zone} Pullback ({bull_candle})")
        score += 25
        if vol_expand:
            tags.append("Vol Expanding")
            score += 15
        if 38 <= ind["rsi"] <= 65:
            score += 15

    if breakout_52w:
        tags.append("52W High Breakout")
        score += 15

    if pocket_pivot:
        tags.append("Pocket Pivot")
        score += 15

    if ind["adx"] >= config.MB_MIN_ADX:
        tags.append(f"ADX {ind['adx']}")

    return min(score, 100), tags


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
    min_bars = config.MIN_BARS_MAP.get(interval, 205)
    if df is None or df.empty or len(df) < min_bars:
        return None
    if strict_regime and market_trend == "DOWNTREND":
        return None

    close, vol = df["Close"], df["Volume"]
    ltp = float(close.iloc[-1])

    vol_sma = float(vol.rolling(20).mean().iloc[-1])
    if np.isnan(vol_sma):
        vol_sma = 0.0
    avg_turnover_cr = (ltp * vol_sma) / 1e7

    # --- Two-Lane Gate: Standard Liquid OR Unusual 10D/15D/30D Accumulation ---
    is_accum, accum_tags = detect_unusual_accumulation(df)
    std_ok = (ltp >= config.MIN_PRICE) and (
        avg_turnover_cr >= config.MIN_TURNOVER_CR_MAP.get(interval, 10.0)
    )
    accum_ok = is_accum and (ltp >= 20.0) and (avg_turnover_cr >= 1.0)
    if not (std_ok or accum_ok):
        return None
    if funnel is not None:
        funnel["liquid"] += 1

    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema200_s = close.ewm(span=200, adjust=False).mean()
    ema50, ema200 = float(ema50_s.iloc[-1]), float(ema200_s.iloc[-1])
    lookback = config.EMA50_SLOPE_LOOKBACK_MAP.get(interval, 20)
    ema50_rising = len(df) > lookback and ema50 > float(ema50_s.iloc[-1 - lookback])
    if not ((ltp > ema50) and (ema50 > ema200) and ema50_rising):
        return None
    if funnel is not None:
        funnel["stage2"] += 1

    ind = compute_indicators(df, interval=interval)
    rs_lb = config.RS_LOOKBACK_MAP.get(interval, 60)
    stock_ret_pct = (
        float(((ltp / float(close.iloc[-1 - rs_lb])) - 1.0) * 100) if len(df) > rs_lb else 0.0
    )
    rs_diff = round(stock_ret_pct - bench_ret_pct, 2)

    score, tags = evaluate_signals(df, ltp, ema50, ind, rs_diff)
    if not tags:
        return None

    if is_accum:
        score = min(100, score + 15)
        tags.extend(accum_tags)

    if funnel is not None:
        funnel["trigger"] += 1
    if score < min_score:
        return None

    # --- Time-Aware Reference Candle Lock ---
    now = datetime.now(config.IST)
    last_bar_date = df.index[-1].date()
    before_close = (now.hour, now.minute) < (15, 30)

    is_live_forming = False
    if interval == "1d":
        is_live_forming = (last_bar_date == now.date()) and before_close
    elif interval == "1wk":
        is_live_forming = (
            last_bar_date.isocalendar()[:2] == now.date().isocalendar()[:2]
            and (now.weekday() < 4 or (now.weekday() == 4 and before_close))
        )
    elif interval == "1mo":
        is_live_forming = (last_bar_date.year, last_bar_date.month) == (now.year, now.month)

    ref_bar = df.iloc[-2] if (is_live_forming and len(df) >= 2) else df.iloc[-1]
    entry = round(float(ref_bar["High"]) * 1.001, 2)
    sl = round(min(float(ref_bar["Low"]), entry - 1.5 * ind["atr14"]), 2)
    t1, t1_source = find_chart_target(df, entry, sl, ind["prev_high20"], ind["prev_low20"])

    # --- Extended Check ---
    dist_pct = ((ltp - entry) / entry) * 100 if entry > 0 else 0.0
    max_chase = 3.0 if interval == "1d" else 5.0

    if dist_pct < 0:
        buy_note = f"Wait to buy above ₹{entry} (SL ₹{sl})."
    elif dist_pct <= max_chase:
        buy_note = f"In Buy Zone (+{dist_pct:.1f}% above ₹{entry}) — valid entry."
    else:
        buy_note = (
            f"Extended (+{dist_pct:.1f}% above ₹{entry} pivot) — "
            f"wait for pullback near 20 EMA (₹{round(ind['ema20'], 2)})."
        )

    full_ema_stack = ltp > ind["ema20"] > ema50 > ema200
    mb_tech_ready = (
        full_ema_stack
        and ind["adx"] >= config.MB_MIN_ADX
        and ind["roc_6m"] >= config.MB_MIN_ROC_PCT
    )

    return {
        "ticker": symbol.replace(".NS", ""),
        "ltp": round(ltp, 2),
        "direction": "LONG",
        "timeframe": interval,
        "signals": tags,
        "buy_note": buy_note,
        "score": score,
        "rvol": round(ind["effective_rvol"], 2),
        "rsi": round(ind["rsi"], 1),
        "adx": ind["adx"],
        "roc_6m": ind["roc_6m"],
        "mb_tech_ready": mb_tech_ready,
        "rs_diff": rs_diff,
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t1_source": t1_source,
        "ema20": round(ind["ema20"], 2),
        "alignment": "WITH TREND" if market_trend == "UPTREND" else "SELECTIVE",
    }