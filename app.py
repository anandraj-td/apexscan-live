from datetime import datetime
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

app = FastAPI(title="ApexScan Quant Live Backend", version="1.0.0")

# Allow your local HTML file / frontend to call this API without CORS errors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Default NSE F&O / Watchlist universe (add or remove any .NS symbol)
DEFAULT_UNIVERSE = [
    "ANGELONE.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS", "TATAPOWER.NS",
    "HCLTECH.NS", "FEDERALBNK.NS", "BEL.NS", "LT.NS", "SUNPHARMA.NS",
    "DRREDDY.NS", "MARUTI.NS", "M&M.NS", "BAJFINANCE.NS", "BHARTIARTL.NS",
]


def fetch_ohlcv(symbol: str, interval: str = "1d", period: str = "1y") -> pd.DataFrame:
    """
    Fetches split- and dividend-adjusted OHLCV data for an NSE symbol.
    auto_adjust=True ensures corporate actions (like ANGELONE's 10:1 split)
    are properly reflected across all historical candles.
    """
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
    df = df.dropna().copy()
    return df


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

    # ATR (14)
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # Volume metrics
    df["VOL_SMA20"] = vol.rolling(20).mean()
    df["RVOL"] = vol / df["VOL_SMA20"].replace(0, np.nan)

    # Consolidation range (previous 20 bars excluding current)
    df["PREV_HIGH20"] = high.shift(1).rolling(20).max()
    df["PREV_LOW20"] = low.shift(1).rolling(20).min()
    df["RANGE_PCT20"] = (df["PREV_HIGH20"] - df["PREV_LOW20"]) / df["PREV_LOW20"].replace(0, np.nan) * 100

    return df


def get_nifty_regime() -> Dict[str, Any]:
    """Determines broad market trend using Nifty 50 (^NSEI) relative to 20 & 50 EMA."""
    df = fetch_ohlcv("^NSEI", interval="1d", period="6mo")
    if df.empty or len(df) < 55:
        return {"trend": "SIDEWAYS", "nifty_ltp": None, "bias": "BOTH / SELECTIVE"}

    df = compute_indicators(df)
    last = df.iloc[-1]
    ltp = round(float(last["Close"]), 2)
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])

    if ltp > ema20 and ema20 > ema50:
        return {"trend": "UPTREND", "nifty_ltp": ltp, "bias": "LONG ONLY"}
    elif ltp < ema20 and ema20 < ema50:
        return {"trend": "DOWNTREND", "nifty_ltp": ltp, "bias": "SHORT ONLY"}
    else:
        return {"trend": "SIDEWAYS", "nifty_ltp": ltp, "bias": "BOTH / SELECTIVE"}


def detect_candlestick(row: pd.Series, prev: pd.Series) -> Optional[str]:
    o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
    body = abs(c - o)
    rng = max(h - l, 1e-6)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    if lower_wick >= 2 * body and upper_wick <= 0.3 * rng and c > o:
        return "Hammer"
    if upper_wick >= 2 * body and lower_wick <= 0.3 * rng and c < o:
        return "Shooting Star"
    if c > o and prev["Close"] < prev["Open"] and c >= prev["Open"] and o <= prev["Close"]:
        return "Bullish Engulfing"
    if c < o and prev["Close"] > prev["Open"] and o >= prev["Close"] and c <= prev["Open"]:
        return "Bearish Engulfing"
    return None


def analyze_stock(
    symbol: str,
    interval: str,
    period: str,
    capital: float,
    risk_pct: float,
    min_score: int,
    market_trend: str,
    strict_regime: bool,
) -> Optional[Dict[str, Any]]:
    df = fetch_ohlcv(symbol, interval=interval, period=period)
    if df.empty or len(df) < 60:
        return None

    df = compute_indicators(df)
    last = df.iloc[-1]
    prev = df.iloc[-2]

    ltp = float(last["Close"])
    atr = float(last["ATR14"]) if not np.isnan(last["ATR14"]) else ltp * 0.02
    rvol = float(last["RVOL"]) if not np.isnan(last["RVOL"]) else 1.0
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0
    vol_sma = float(last["VOL_SMA20"]) if not np.isnan(last["VOL_SMA20"]) else 0

    # Stage 1 liquidity & price pre-filter
    if ltp < 50 or vol_sma < 100_000:
        return None

    tags: List[str] = []
    score = 40  # baseline

    # 1. Trend & Moving Average signals
    bullish_trend = last["EMA20"] > last["EMA50"]
    golden_cross = prev["EMA50"] <= prev["EMA200"] and last["EMA50"] > last["EMA200"]
    death_cross = prev["EMA50"] >= prev["EMA200"] and last["EMA50"] < last["EMA200"]

    if golden_cross:
        tags.append("Golden Crossover")
        score += 20
    elif death_cross:
        tags.append("Death Crossover")
        score += 20

    # 2. Candlestick pattern
    candle = detect_candlestick(last, prev)
    if candle:
        tags.append(candle)
        score += 15

    # 3. Volume Breakout (>= 2.0x avg) & close in top/bottom 25%
    rng = max(float(last["High"] - last["Low"]), 1e-6)
    close_pos = (ltp - float(last["Low"])) / rng
    vol_breakout = rvol >= 2.0 and (close_pos >= 0.75 or close_pos <= 0.25)
    if vol_breakout:
        tags.append("Volume Breakout")
        score += 15

    # 4. Volume-Price Action (VPA)
    vpa_bull = rvol >= 1.5 and last["Close"] > last["Open"] and close_pos >= 0.65
    vpa_bear = rvol >= 1.5 and last["Close"] < last["Open"] and close_pos <= 0.35
    if vpa_bull or vpa_bear:
        tags.append("VPA Confirmed")
        score += 10

    # 5. Range Breakout (prior 20-bar tight range <= 12%)
    range_pct = float(last["RANGE_PCT20"]) if not np.isnan(last["RANGE_PCT20"]) else 99
    range_bo_long = range_pct <= 12 and ltp > float(last["PREV_HIGH20"])
    range_bo_short = range_pct <= 12 and ltp < float(last["PREV_LOW20"])
    if range_bo_long or range_bo_short:
        tags.append("Range Breakout")
        score += 15

    # 6. Retest Reversal (near 20 EMA within +/- 1.5%)
    near_ema20 = abs(ltp - float(last["EMA20"])) / float(last["EMA20"]) <= 0.015
    if near_ema20 and candle in ("Hammer", "Bullish Engulfing", "Shooting Star", "Bearish Engulfing"):
        tags.append("Retest Reversal")
        score += 15

    # 7. Fibonacci Swing Support & Extension Targets (last 60 bars)
    swing_low = float(df["Low"].iloc[-60:].min())
    swing_high = float(df["High"].iloc[-60:].max())
    swing_range = max(swing_high - swing_low, 1e-6)
    fib_382 = swing_high - 0.382 * swing_range
    fib_618 = swing_high - 0.618 * swing_range
    fib_ext_1272 = swing_high + 0.272 * swing_range
    fib_ext_1618 = swing_high + 0.618 * swing_range

    in_fib_zone = fib_618 <= ltp <= fib_382
    if in_fib_zone:
        tags.append("Fib Golden Zone")
        score += 10

    score = min(score, 100)
    if score < min_score:
        return None

    # Determine direction
    is_long = (
        bullish_trend
        or range_bo_long
        or golden_cross
        or candle in ("Hammer", "Bullish Engulfing")
    ) and not (death_cross or range_bo_short)
    direction = "LONG" if is_long else "SHORT"

    # Market regime alignment check
    if market_trend == "UPTREND":
        alignment = "WITH TREND" if direction == "LONG" else "COUNTER-TREND"
    elif market_trend == "DOWNTREND":
        alignment = "WITH TREND" if direction == "SHORT" else "COUNTER-TREND"
    else:
        alignment = "SELECTIVE"

    if strict_regime and alignment == "COUNTER-TREND":
        return None

    # Trade structuring (Entry, SL, Fib/R:R Targets)
    if direction == "LONG":
        entry = round(float(last["High"]) * 1.001, 2)
        sl = round(min(float(last["Low"]), entry - 1.5 * atr), 2)
        risk_per_share = max(entry - sl, entry * 0.005)
        t1 = round(max(entry + 1.5 * risk_per_share, fib_ext_1272 if fib_ext_1272 > entry else 0), 2)
        t2 = round(max(entry + 2.5 * risk_per_share, fib_ext_1618 if fib_ext_1618 > t1 else 0), 2)
    else:
        entry = round(float(last["Low"]) * 0.999, 2)
        sl = round(max(float(last["High"]), entry + 1.5 * atr), 2)
        risk_per_share = max(sl - entry, entry * 0.005)
        t1 = round(entry - 1.5 * risk_per_share, 2)
        t2 = round(entry - 2.5 * risk_per_share, 2)

    rr = round(abs(t2 - entry) / risk_per_share, 2)
    max_risk_amt = capital * (risk_pct / 100.0)
    qty = max(1, int(max_risk_amt // risk_per_share))

    # Last 30 candles for frontend chart rendering
    candles = []
    for idx, r in df.tail(30).iterrows():
        candles.append({
            "date": idx.strftime("%Y-%m-%d"),
            "open": round(float(r["Open"]), 2),
            "high": round(float(r["High"]), 2),
            "low": round(float(r["Low"]), 2),
            "close": round(float(r["Close"]), 2),
            "volume": int(r["Volume"]),
        })

    return {
        "ticker": symbol.replace(".NS", ""),
        "ltp": round(ltp, 2),
        "direction": direction,
        "timeframe": interval,
        "signals": tags if tags else ["Trend Setup"],
        "score": score,
        "rvol": round(rvol, 2),
        "rsi": round(rsi, 1),
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "rr": f"1:{rr}",
        "qty": qty,
        "alignment": alignment,
        "fib_zone": {"fib_382": round(fib_382, 2), "fib_618": round(fib_618, 2)},
        "candles": candles,
        "rationale": f"{', '.join(tags) if tags else 'Trend continuation'} | RVOL {rvol:.2f}x | RSI {rsi:.1f}",
    }


@app.get("/api/regime")
def regime_endpoint():
    return get_nifty_regime()


@app.get("/api/scan")
def scan_endpoint(
    interval: str = Query("1d", description="15m, 1h, 1d, 1wk"),
    capital: float = Query(500000.0),
    risk_pct: float = Query(1.0),
    min_score: int = Query(50),
    strict_regime: bool = Query(True),
    symbols: Optional[str] = Query(None, description="Comma-separated NSE symbols without .NS"),
):
    period_map = {"15m": "60d", "1h": "730d", "1d": "1y", "1wk": "5y"}
    period = period_map.get(interval, "1y")

    universe = (
        [f"{s.strip().upper()}.NS" for s in symbols.split(",") if s.strip()]
        if symbols
        else DEFAULT_UNIVERSE
    )

    regime = get_nifty_regime()
    results = []

    for sym in universe:
        try:
            setup = analyze_stock(
                symbol=sym,
                interval=interval,
                period=period,
                capital=capital,
                risk_pct=risk_pct,
                min_score=min_score,
                market_trend=regime["trend"],
                strict_regime=strict_regime,
            )
            if setup:
                results.append(setup)
        except Exception:
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "regime": regime,
        "total_scanned": len(universe),
        "matches": len(results),
        "results": results,
    }
    @app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ApexScan Quant Live</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; }
    body { background: #0b0f19; color: #e2e8f0; padding: 14px; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
    h1 { font-size: 18px; font-weight: 700; color: #38bdf8; }
    button { background: #2563eb; color: #fff; border: none; padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; }
    .regime { background: #131b2e; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; font-size: 13px; }
    .badge { padding: 4px 8px; border-radius: 6px; font-weight: 700; font-size: 11px; }
    .long { background: rgba(34,197,94,0.18); color: #4ade80; }
    .short { background: rgba(239,68,68,0.18); color: #f87171; }
    .neutral { background: rgba(234,179,8,0.18); color: #facc15; }
    .card { background: #131b2e; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    .card-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .ticker { font-size: 16px; font-weight: 700; }
    .ltp { font-size: 14px; color: #94a3b8; margin-left: 6px; }
    .signals { font-size: 12px; color: #38bdf8; margin-bottom: 10px; }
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
    <h1>⚡ ApexScan Live</h1>
    <button onclick="loadScan()">Refresh</button>
  </div>
  <div id="regime" class="regime">Loading Nifty 50 regime...</div>
  <div id="list" class="loading">Scanning live NSE stocks... (takes ~15–25s)</div>

  <script>
    async function loadScan() {
      const list = document.getElementById('list');
      list.innerHTML = '<div class="loading">Scanning live NSE stocks...</div>';
      try {
        const res = await fetch('/api/scan?interval=1d&capital=500000&risk_pct=1.0&min_score=50&strict_regime=true');
        const data = await res.json();
        const r = data.regime;
        const rClass = r.trend === 'UPTREND' ? 'long' : r.trend === 'DOWNTREND' ? 'short' : 'neutral';
        document.getElementById('regime').innerHTML = `
          <div><strong>NIFTY 50:</strong> ₹${r.nifty_ltp} <span class="badge ${rClass}">${r.trend}</span></div>
          <div style="font-size:11px;color:#94a3b8;">${data.matches}/${data.total_scanned} matches</div>
        `;
        if (!data.results.length) {
          list.innerHTML = '<div class="loading">No setups matched current filters.</div>';
          return;
        }
        list.innerHTML = data.results.map(s => `
          <div class="card">
            <div class="card-top">
              <div><span class="ticker">${s.ticker}</span><span class="ltp">₹${s.ltp}</span></div>
              <span class="badge ${s.direction === 'LONG' ? 'long' : 'short'}">${s.direction} • ${s.score}/100</span>
            </div>
            <div class="signals">${s.signals.join(' · ')}</div>
            <div class="grid">
              <div class="box"><div class="label">ENTRY</div><div class="val">₹${s.entry}</div></div>
              <div class="box"><div class="label">STOP LOSS</div><div class="val" style="color:#f87171;">₹${s.sl}</div></div>
              <div class="box"><div class="label">R:R</div><div class="val" style="color:#38bdf8;">${s.rr}</div></div>
              <div class="box"><div class="label">TARGET 1</div><div class="val" style="color:#4ade80;">₹${s.t1}</div></div>
              <div class="box"><div class="label">TARGET 2</div><div class="val" style="color:#4ade80;">₹${s.t2}</div></div>
              <div class="box"><div class="label">QTY (1% Risk)</div><div class="val">${s.qty}</div></div>
            </div>
            <div class="meta">
              <span>RVOL: ${s.rvol}x | RSI: ${s.rsi}</span>
              <span>${s.alignment}</span>
            </div>
          </div>
        `).join('');
      } catch (e) {
        list.innerHTML = '<div class="loading" style="color:#f87171;">Error loading live scan. Pull to refresh.</div>';
      }
    }
    loadScan();
  </script>
</body>
</html>"""