from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config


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


def compute_indicators(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes heavier technical indicators once for stocks passing Stage 2."""
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    vol_sma_series = vol.rolling(20).mean()

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])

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
    ltp = float(close.iloc[-1])
    atr14 = atr14_val if not np.isnan(atr14_val) else ltp * 0.02
    atr50 = atr50_val if not np.isnan(atr50_val) else atr14

    rvol_series = vol / vol_sma_series.replace(0, np.nan)
    rvol_live = float(rvol_series.iloc[-1]) if not np.isnan(rvol_series.iloc[-1]) else 1.0
    rvol_prev = float(rvol_series.iloc[-2]) if not np.isnan(rvol_series.iloc[-2]) else 1.0

    prev_high20 = float(high.shift(1).rolling(20).max().iloc[-1])
    prev_low20 = float(low.shift(1).rolling(20).min().iloc[-1])
    range_pct = ((prev_high20 - prev_low20) / prev_low20 * 100) if prev_low20 > 0 else 99.0

    return {
        "ema20": ema20,
        "rsi": rsi,
        "atr14": atr14,
        "atr50": atr50,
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
    """
    Scores all active setup triggers:
      1. VCP / Tight Range Breakout
      2. 20/50 EMA Pullback + Bullish Candle
      3. 52W High Breakout
      4. Pocket Pivot
    """
    last, prev = df.iloc[-1], df.iloc[-2]
    rng = max(float(last["High"] - last["Low"]), 1e-6)
    close_pos = (ltp - float(last["Low"])) / rng

    # --- Pattern 1: VCP / Tight Range Breakout ---
    vcp_contracting = ind["atr14"] < ind["atr50"]
    vcp_breakout = (
        (ind["range_pct"] <= config.MAX_RANGE_PCT)
        and (ltp > ind["prev_high20"])
        and (close_pos >= 0.60)
        and (ind["effective_rvol"] >= config.VCP_MIN_RVOL)
    )

    # --- Pattern 2: 20 / 50 EMA Pullback ---
    near_ema20 = abs(ltp - ind["ema20"]) / ind["ema20"] <= config.EMA_PROXIMITY_PCT
    near_ema50 = abs(ltp - ema50) / ema50 <= config.EMA_PROXIMITY_PCT
    bull_candle = detect_bullish_candle(last, prev) or detect_bullish_candle(prev, df.iloc[-3])
    vol_expand = (ind["effective_rvol"] >= config.PULLBACK_MIN_RVOL) or (
        float(last["Volume"]) > float(prev["Volume"])
    )
    ema_pullback = (near_ema20 or near_ema50) and (bull_candle is not None) and vol_expand

    # --- Pattern 3: 52W High Breakout ---
    lb_52w = min(len(df) - 1, 252)
    high_52w = float(df["High"].iloc[-1 - lb_52w : -1].max()) if lb_52w > 20 else ind["prev_high20"]
    breakout_52w = (
        high_52w > 0
        and ltp >= high_52w * (1.0 - config.HIGH_52W_PROXIMITY_PCT)
        and close_pos >= 0.60
        and ind["effective_rvol"] >= config.HIGH_52W_MIN_RVOL
    )

    # --- Pattern 4: Pocket Pivot ---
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

    # Layer 2 (Fast Exit): Liquidity
    vol_sma = float(vol.rolling(20).mean().iloc[-1])
    if np.isnan(vol_sma):
        vol_sma = 0.0
    avg_turnover_cr = (ltp * vol_sma) / 1e7
    if ltp < config.MIN_PRICE or avg_turnover_cr < config.MIN_TURNOVER_CR_MAP.get(interval, 10.0):
        return None
    if funnel is not None:
        funnel["liquid"] += 1

    # Layer 3 (Fast Exit): Stage 2 Trend
    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema200_s = close.ewm(span=200, adjust=False).mean()
    ema50, ema200 = float(ema50_s.iloc[-1]), float(ema200_s.iloc[-1])
    lookback = config.EMA50_SLOPE_LOOKBACK_MAP.get(interval, 20)
    ema50_rising = len(df) > lookback and ema50 > float(ema50_s.iloc[-1 - lookback])
    if not ((ltp > ema50) and (ema50 > ema200) and ema50_rising):
        return None
    if funnel is not None:
        funnel["stage2"] += 1

    # Layer 4: Indicators & Relative Strength
    ind = compute_indicators(df)
    rs_lb = config.RS_LOOKBACK_MAP.get(interval, 60)
    stock_ret_pct = (
        float(((ltp / float(close.iloc[-1 - rs_lb])) - 1.0) * 100) if len(df) > rs_lb else 0.0
    )
    rs_diff = round(stock_ret_pct - bench_ret_pct, 2)

    score, tags = evaluate_signals(df, ltp, ema50, ind, rs_diff)
    if not tags:
        return None
    if funnel is not None:
        funnel["trigger"] += 1
    if score < min_score:
        return None

    last = df.iloc[-1]
    entry = round(float(last["High"]) * 1.001, 2)
    sl = round(min(float(last["Low"]), entry - 1.5 * ind["atr14"]), 2)
    t1, t1_source = find_chart_target(df, entry, sl, ind["prev_high20"], ind["prev_low20"])

    return {
        "ticker": symbol.replace(".NS", ""),
        "ltp": round(ltp, 2),
        "direction": "LONG",
        "timeframe": interval,
        "signals": tags,
        "score": score,
        "rvol": round(ind["effective_rvol"], 2),
        "rsi": round(ind["rsi"], 1),
        "rs_diff": rs_diff,
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t1_source": t1_source,
        "ema20": round(ind["ema20"], 2),
        "alignment": "WITH TREND" if market_trend == "UPTREND" else "SELECTIVE",
    }