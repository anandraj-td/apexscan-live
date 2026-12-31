# Daily (1d) locked strategy: 20 EMA pullback only, Nifty nx < 2.5, W-EMA20 uptrend, ADX >= 25, RVOL >= 1.2, EMA50 close SL.

from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config
from indicators import (
    compute_indicators,
    detect_unusual_accumulation,
    evaluate_signals,
    find_chart_target,
)

MAX_NIFTY_EXT_ATR = getattr(config, "MAX_NIFTY_EXT_ATR", 2.5)
MIN_ADX = getattr(config, "MB_MIN_ADX", 25.0)
MIN_RVOL = getattr(config, "BT_MIN_RVOL", 1.2)
CATASTROPHE_SL_PCT = getattr(config, "CATASTROPHE_SL_PCT", 0.12)


def _compute_n2_sweep(
    df: pd.DataFrame,
    i: int,
    atr14: float,
    rvol_live: float,
    pivot_l: int = 3,
    pivot_r: int = 3,
    lookback: int = 60,
) -> Dict[str, Any]:
    """NEXUS #2 liquidity sweep & failed-breakout check (zero look-ahead)."""
    if i < lookback + pivot_l + pivot_r + 5 or atr14 <= 0:
        return {"state": "NONE", "dir": "NONE", "depth": 0.0, "reclaim": 0.0}

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)

    start_p = max(pivot_l, i - lookback)
    end_p = i - pivot_r - 1

    last_swing_low = None
    last_swing_high = None
    for p in range(end_p, start_p - 1, -1):
        if last_swing_low is None and lows[p] <= np.min(lows[p - pivot_l : p + pivot_r + 1]):
            last_swing_low = float(lows[p])
        if last_swing_high is None and highs[p] >= np.max(highs[p - pivot_l : p + pivot_r + 1]):
            last_swing_high = float(highs[p])
        if last_swing_low is not None and last_swing_high is not None:
            break

    def _bar_sweep(idx: int):
        o, h, l, c = opens[idx], highs[idx], lows[idx], closes[idx]
        rng = max(h - l, 1e-6)
        lower_wick = (min(o, c) - l) / rng
        upper_wick = (h - max(o, c)) / rng

        if last_swing_low is not None and l < last_swing_low and c > last_swing_low:
            depth = (last_swing_low - l) / atr14
            reclaim = (c - last_swing_low) / atr14
            if depth >= 0.05 and lower_wick >= 0.35:
                return ("DOWN", round(depth, 2), round(reclaim, 2))

        if last_swing_high is not None and h > last_swing_high and c < last_swing_high:
            depth = (h - last_swing_high) / atr14
            reclaim = (last_swing_high - c) / atr14
            if depth >= 0.05 and upper_wick >= 0.35:
                return ("UP", round(depth, 2), round(reclaim, 2))

        return (None, 0.0, 0.0)

    for lag in (1, 2):
        s_dir, s_depth, s_rec = _bar_sweep(i - lag)
        if s_dir == "DOWN" and last_swing_low is not None and closes[i] > last_swing_low:
            return {"state": "RECLAIM_CONF", "dir": "DOWN", "depth": s_depth, "reclaim": s_rec}
        if s_dir == "UP" and last_swing_high is not None and closes[i] < last_swing_high:
            return {"state": "RECLAIM_CONF", "dir": "UP", "depth": s_depth, "reclaim": s_rec}

    s_dir, s_depth, s_rec = _bar_sweep(i)
    if s_dir is not None and rvol_live >= 1.2:
        return {"state": "SWEEP_DET", "dir": s_dir, "depth": s_depth, "reclaim": s_rec}

    return {"state": "NONE", "dir": "NONE", "depth": 0.0, "reclaim": 0.0}


def _compute_zv(df: pd.DataFrame, i: int) -> float:
    """NEXUS #4 robust 60-session log-volume Z-score for Tier-A sizing."""
    if i < 65:
        return 0.0
    vols = df["Volume"].to_numpy(dtype=float)
    lv_cur = float(np.log(max(vols[i], 1.0)))
    lv_hist = np.log(np.maximum(vols[i - 60 : i], 1.0))
    med = float(np.median(lv_hist))
    mad = float(np.median(np.abs(lv_hist - med)))
    if mad <= 1e-9:
        return 0.0
    return round(float(np.clip((lv_cur - med) / (1.4826 * mad), -5.0, 5.0)), 2)


def analyze_daily(
    symbol: str,
    df: pd.DataFrame,
    min_score: int,
    market_trend: str,
    bench_ret_pct: float,
    strict_regime: bool,
    nifty_ext: float = 0.0,
    funnel: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Locked daily (1d) swing strategy."""
    if df is None or df.empty or len(df) < 252:
        return None

    # 1) Market Regime & Nifty Extension (nx < 2.5)
    if strict_regime and market_trend != "UPTREND":
        return None
    if strict_regime and nifty_ext >= MAX_NIFTY_EXT_ATR:
        return None

    close, vol = df["Close"], df["Volume"]
    ltp = float(close.iloc[-1])

    # 2) Two-Lane Liquidity Gate
    vol_sma = float(vol.rolling(20).mean().iloc[-1])
    if np.isnan(vol_sma):
        vol_sma = 0.0
    avg_turnover_cr = (ltp * vol_sma) / 1e7

    is_accum, accum_tags = detect_unusual_accumulation(df)
    std_ok = (ltp >= config.MIN_PRICE) and (
        avg_turnover_cr >= config.MIN_TURNOVER_CR_MAP.get("1d", 10.0)
    )
    accum_ok = is_accum and (ltp >= 20.0) and (avg_turnover_cr >= 1.0)
    if not (std_ok or accum_ok):
        return None
    if funnel is not None:
        funnel["liquid"] += 1

    # 3) Weekly Uptrend Filter (last completed Friday close > W-EMA20)
    wk_close = close.resample("W-FRI").last().dropna()
    if len(wk_close) < 21:
        return None
    wk_ema20 = wk_close.ewm(span=20, adjust=False).mean()
    wk_uptrend = (wk_close > wk_ema20).shift(1).reindex(df.index, method="ffill").fillna(False)
    if not bool(wk_uptrend.iloc[-1]):
        return None

    # 4) Daily Stage 2 Filter
    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema200_s = close.ewm(span=200, adjust=False).mean()
    ema50, ema200 = float(ema50_s.iloc[-1]), float(ema200_s.iloc[-1])
    slope_lb = config.EMA50_SLOPE_LOOKBACK_MAP.get("1d", 20)
    ema50_rising = len(df) > slope_lb and ema50 > float(ema50_s.iloc[-1 - slope_lb])
    if not ((ltp > ema50) and (ema50 > ema200) and ema50_rising):
        return None
    if funnel is not None:
        funnel["stage2"] += 1

    # 5) Indicators, RVOL >= 1.2 & ADX >= 25
    ind = compute_indicators(df, interval="1d")
    if ind["effective_rvol"] < MIN_RVOL:
        return None
    if ind["adx"] < MIN_ADX:
        return None

    rs_lb = config.RS_LOOKBACK_MAP.get("1d", 60)
    stock_ret_pct = float(((ltp / float(close.iloc[-1 - rs_lb])) - 1.0) * 100) if len(df) > rs_lb else 0.0
    rs_diff = round(stock_ret_pct - bench_ret_pct, 2)

    score, tags = evaluate_signals(df, ltp, ema50, ind, rs_diff)
    if not tags:
        return None

    # Strictly 20 EMA pullback, exclude Pocket & Bullish Engulfing
    tags_str = ", ".join(tags)
    if "20 EMA" not in tags_str or "Pocket" in tags_str or "Bullish Engulfing" in tags_str:
        return None

    if is_accum:
        score = min(100, score + 15)
        tags.extend(accum_tags)

    if funnel is not None:
        funnel["trigger"] += 1
    if score < min_score:
        return None

    # 6) Time-Aware Reference Candle Lock
    now = datetime.now(config.IST)
    last_bar_date = df.index[-1].date()
    before_close = (now.hour, now.minute) < (15, 30)
    is_live_forming = (last_bar_date == now.date()) and before_close
    sig_idx = len(df) - 2 if (is_live_forming and len(df) >= 2) else len(df) - 1
    ref_bar = df.iloc[sig_idx]

    entry = round(float(ref_bar["High"]) * 1.001, 2)
    atr_sl = round(min(float(ref_bar["Low"]), entry - 2.0 * ind["atr14"]), 2)
    t1, t1_source = find_chart_target(df.iloc[: sig_idx + 1], entry, atr_sl, ind["prev_high20"], ind["prev_low20"])

    # Exclude Swing High targets
    if t1_source == "Swing High":
        return None

    # Exclude failed upside breakout sweeps (NEXUS #2)
    n2 = _compute_n2_sweep(df, sig_idx, float(ind["atr14"]), float(ind["effective_rvol"]))
    if n2["dir"] == "UP" and n2["state"] == "RECLAIM_CONF":
        return None

    # Closing-basis SL reference matches SL_MODE="EMA50_CLOSE"
    sl = round(ema50, 2)
    if entry <= 0 or t1 <= entry:
        return None

    # NEXUS #4 volume Z-score for Tier-A sizing flag
    zv = _compute_zv(df, sig_idx)
    tier_tag = "TIER-A (zv>=1.0)" if zv >= 1.0 else "BASE"
    tags.append(f"N1(nx={nifty_ext:.1f})")
    tags.append(f"N4P(zv={zv})")
    if n2["state"] != "NONE":
        tags.append(f"N2_{n2['dir']}_{n2['state']}")

    # Buy Zone Check (max 3% chase on 1d)
    dist_pct = ((ltp - entry) / entry) * 100.0
    if dist_pct < 0:
        buy_note = f"Wait to buy above ₹{entry} (EMA50 SL ₹{sl}, -12% hard stop)."
    elif dist_pct <= 3.0:
        buy_note = f"In Buy Zone (+{dist_pct:.1f}% above ₹{entry}) — {tier_tag}."
    else:
        buy_note = f"Extended (+{dist_pct:.1f}% above ₹{entry}) — wait for pullback near 20 EMA (₹{round(ind['ema20'], 2)})."

    full_ema_stack = ltp > ind["ema20"] > ema50 > ema200
    mb_tech_ready = full_ema_stack and ind["adx"] >= config.MB_MIN_ADX and ind["roc_6m"] >= config.MB_MIN_ROC_PCT

    return {
        "ticker": symbol.replace(".NS", ""),
        "ltp": round(ltp, 2),
        "direction": "LONG",
        "timeframe": "1d",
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