import gc
import io
import os
import pickle
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor
import requests
import yfinance as yf

import config
from indicators import (
    compute_indicators,
    detect_unusual_accumulation,
    evaluate_signals,
    find_chart_target,
)

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
ESTIMATED_ROUNDTRIP_COST_PCT = 0.30
MAX_HOLD_DAYS = 30          # run_id=19 setting (30D outperformed 60D adaptive)
BT_CHUNK_SIZE = 50          # 10 parallel batches; safe for Render 512MB RAM
MIN_ADX = 25.0              # v11 filter: set to 0.0 to revert to v10
REQUIRE_STRONG_BULLISH = False
CAP_T1_RR = None            # Keep uncapped (proven better than 2R cap in run_id=13)

# v14 Chart-First Stop-Loss & Adaptive Exit Mode:
# "EMA20_CLOSE" = exit on daily Close < EMA20 (with -12% catastrophe hard stop)
# "EMA50_CLOSE" = exit on daily Close < EMA50 (with -12% catastrophe hard stop)
# "SWING_LOW"   = hard intraday SL at prev_low20 * 0.99
# "ATR"         = original v11 baseline: min(ref_bar Low, entry_above - 2.0 * ATR14)
SL_MODE = "EMA50_CLOSE"
CATASTROPHE_SL_PCT = 0.12   # 12% hard safety stop for closing-basis modes
ADAPTIVE_EXIT = True        # 3-Pillar Adaptive Exit System (set False for static EMA50_CLOSE + hard T1)

# Local disk cache (zero logic impact; avoids re-downloading 500 stocks on repeat runs)
CACHE_DIR = "/tmp"
CACHE_TTL_HOURS = 12

# NEXUS #3: Official NSE sector index mapping
SECTOR_INDEX_MAP = {
    "Information Technology": "^CNXIT",
    "Financial Services": "^NSEBANK",
    "Healthcare": "^CNXPHARMA",
    "Automobile and Auto Components": "^CNXAUTO",
    "Fast Moving Consumer Goods": "^CNXFMCG",
    "Metals & Mining": "^CNXMETAL",
    "Oil Gas & Consumable Fuels": "^CNXENERGY",
    "Power": "^CNXENERGY",
    "Realty": "^CNXREALTY",
    "Construction": "^CNXINFRA",
    "Construction Materials": "^CNXINFRA",
    "Capital Goods": "^CNXINFRA",
    "Media Entertainment & Publication": "^CNXMEDIA",
}


def _get_conn():
    if not DATABASE_URL:
        return None
    return psycopg2.connect(DATABASE_URL)


def init_backtest_db() -> bool:
    """Auto-creates/migrates backtest_runs and backtest_trades tables in Neon Postgres."""
    conn = _get_conn()
    if conn is None:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS backtest_runs (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(128) NOT NULL,
                    universe_count INT NOT NULL DEFAULT 0,
                    test_years INT NOT NULL DEFAULT 3,
                    min_score INT NOT NULL DEFAULT 90,
                    total_trades INT NOT NULL DEFAULT 0,
                    win_rate NUMERIC(6, 2) DEFAULT 0,
                    avg_win NUMERIC(8, 2) DEFAULT 0,
                    avg_loss NUMERIC(8, 2) DEFAULT 0,
                    expectancy NUMERIC(8, 2) DEFAULT 0,
                    max_consec_losses INT DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );

                ALTER TABLE backtest_runs ALTER COLUMN name TYPE VARCHAR(128);

                CREATE TABLE IF NOT EXISTS backtest_trades (
                    id SERIAL PRIMARY KEY,
                    run_id INT NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
                    ticker VARCHAR(32) NOT NULL,
                    signal_date DATE,
                    entry_date DATE NOT NULL,
                    exit_date DATE NOT NULL,
                    status VARCHAR(16) NOT NULL,
                    score INT NOT NULL,
                    entry_above NUMERIC(12, 2),
                    entry_price NUMERIC(12, 2) NOT NULL,
                    sl NUMERIC(12, 2) NOT NULL,
                    t1 NUMERIC(12, 2) NOT NULL,
                    t1_source VARCHAR(32) DEFAULT '',
                    ema20 NUMERIC(12, 2),
                    exit_price NUMERIC(12, 2) NOT NULL,
                    pnl_pct NUMERIC(8, 2) NOT NULL,
                    rvol NUMERIC(8, 2),
                    rsi NUMERIC(6, 2),
                    adx NUMERIC(6, 2),
                    rs_diff NUMERIC(8, 2),
                    signals TEXT DEFAULT ''
                );

                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS signal_date DATE;
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS entry_above NUMERIC(12, 2);
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS t1_source VARCHAR(32) DEFAULT '';
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS ema20 NUMERIC(12, 2);
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS rvol NUMERIC(8, 2);
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS rsi NUMERIC(6, 2);
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS adx NUMERIC(6, 2);
                ALTER TABLE backtest_trades ADD COLUMN IF NOT EXISTS rs_diff NUMERIC(8, 2);
                """
            )
        conn.commit()
        return True
    except Exception as e:
        conn.rollback()
        print(f"[backtest] init_backtest_db error: {e}", flush=True)
        return False
    finally:
        conn.close()


def get_nifty500_symbols() -> List[str]:
    """Loads official Nifty 500 list from local repo CSV first; excludes only Series == 'RR'."""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for fname in ("ind_nifty500list.csv", "MW-NIFTY-500.csv"):
        local_n500 = os.path.join(base_dir, fname)
        if os.path.exists(local_n500):
            try:
                df = pd.read_csv(local_n500)
                df.columns = [str(c).strip() for c in df.columns]
                sym_col = next(
                    (c for c in df.columns if c.upper() in ("SYMBOL", "TICKER")),
                    None,
                )
                if sym_col:
                    if "Series" in df.columns:
                        df = df[df["Series"].astype(str).str.strip().str.upper() != "RR"]
                    syms = [
                        f"{str(s).strip().upper()}.NS"
                        for s in df[sym_col].dropna().tolist()
                        if str(s).strip()
                        and not str(s).strip().upper().startswith(("NIFTY", "DUMMY"))
                    ]
                    if len(syms) >= 400:
                        return list(dict.fromkeys(syms))
            except Exception as e:
                print(f"[backtest] Failed reading local {fname}: {e}", flush=True)

    url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        if r.status_code == 200 and "Symbol" in r.text:
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [str(c).strip() for c in df.columns]
            if "Series" in df.columns:
                df = df[df["Series"].astype(str).str.strip().str.upper() != "RR"]
            syms = [
                f"{str(s).strip().upper()}.NS"
                for s in df["Symbol"].dropna().tolist()
                if str(s).strip()
            ]
            if len(syms) >= 400:
                return list(dict.fromkeys(syms))
    except Exception as e:
        print(f"[backtest] NSE fallback fetch error: {e}", flush=True)

    return config.DEFAULT_UNIVERSE


def get_sector_mapping() -> Dict[str, str]:
    """Reads symbol -> Industry mapping from local Nifty 500 CSV."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for fname in ("ind_nifty500list.csv", "MW-NIFTY-500.csv"):
        path = os.path.join(base_dir, fname)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                df.columns = [str(c).strip() for c in df.columns]
                if "Symbol" in df.columns and "Industry" in df.columns:
                    return {
                        f"{str(r['Symbol']).strip().upper()}.NS": str(r["Industry"]).strip()
                        for _, r in df.dropna(subset=["Symbol", "Industry"]).iterrows()
                    }
            except Exception as e:
                print(f"[backtest] Sector map read error ({fname}): {e}", flush=True)
    return {}


def load_delivery_map(min_date: str) -> Dict[str, pd.Series]:
    """Loads nse_delivery_daily from Neon Postgres in a single query."""
    conn = _get_conn()
    if conn is None:
        return {}
    try:
        df = pd.read_sql(
            """
            SELECT trade_date, ticker, deliv_pct
            FROM nse_delivery_daily
            WHERE trade_date >= %s
            ORDER BY ticker, trade_date;
            """,
            conn,
            params=(min_date,),
        )
        if df.empty:
            return {}
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["deliv_pct"] = pd.to_numeric(df["deliv_pct"], errors="coerce")
        df = df.dropna(subset=["deliv_pct"])

        out: Dict[str, pd.Series] = {}
        for ticker, grp in df.groupby("ticker"):
            out[f"{ticker}.NS"] = grp.set_index("trade_date")["deliv_pct"]
        print(f"[backtest] Loaded delivery series for {len(out)} stocks", flush=True)
        return out
    except Exception as e:
        print(f"[backtest] load_delivery_map error: {e}", flush=True)
        return {}
    finally:
        conn.close()


def _extract_df(batch: pd.DataFrame, sym: str) -> pd.DataFrame:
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


def _load_or_download_stocks(
    symbols: List[str],
    period: str,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, pd.DataFrame]:
    """Caches downloaded OHLCV data in /tmp for CACHE_TTL_HOURS to skip repeat Yahoo calls."""
    cache_path = os.path.join(CACHE_DIR, f"nifty500_bt_cache_{period}.pkl")
    if os.path.exists(cache_path):
        age_hrs = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        if age_hrs < CACHE_TTL_HOURS:
            try:
                if on_progress:
                    on_progress(f"Loading cached market data ({age_hrs:.1f}h old)...")
                with open(cache_path, "rb") as f:
                    cached = pickle.load(f)
                if isinstance(cached, dict) and len(cached) >= 100:
                    return cached
            except Exception as e:
                print(f"[backtest] Cache read error (re-downloading): {e}", flush=True)

    data: Dict[str, pd.DataFrame] = {}
    chunks = [symbols[i : i + BT_CHUNK_SIZE] for i in range(0, len(symbols), BT_CHUNK_SIZE)]
    for idx, chunk in enumerate(chunks, start=1):
        if on_progress:
            on_progress(f"Downloading batch {idx}/{len(chunks)} ({min(idx * BT_CHUNK_SIZE, len(symbols))}/{len(symbols)} stocks)...")
        batch = None
        try:
            batch = yf.download(
                tickers=chunk,
                period=period,
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if batch is not None and not batch.empty:
                for sym in chunk:
                    try:
                        df_s = _extract_df(batch, sym)
                        if not df_s.empty:
                            data[sym] = df_s
                    except Exception:
                        continue
        except Exception as e:
            print(f"[backtest] Batch {idx}/{len(chunks)} download error: {e}", flush=True)
        finally:
            if batch is not None:
                del batch
            gc.collect()

    if data:
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(data, f)
            print(f"[backtest] Cached {len(data)} stocks to {cache_path}", flush=True)
        except Exception as e:
            print(f"[backtest] Cache write error: {e}", flush=True)

    return data


def compute_engine3_compression(df: pd.DataFrame, i: int, rs_slope: float, nifty_up: bool) -> dict:
    """
    NEXUS Engine 3 — Compression Intelligence (direction-neutral score + separate bias).
    Uses only bars up to index i (no look-ahead).
    """
    if i < 120:
        return {"comp_score": 0.0, "bias_score": 0.0, "bias": "NEUTRAL"}

    sub = df.iloc[i - 120 : i + 1]
    close = sub["Close"].to_numpy(dtype=float)
    high = sub["High"].to_numpy(dtype=float)
    low = sub["Low"].to_numpy(dtype=float)
    vol = sub["Volume"].to_numpy(dtype=float)

    # 1) ATR(14) percentile in prior 100 sessions (25%)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr14_s = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    atr_win = atr14_s[-101:-1]  # prior 100 sessions
    atrp = float(np.mean(atr_win <= atr14_s[-1])) if len(atr_win) == 100 else 0.5
    s_atrp = np.clip((1.0 - atrp) * 100.0, 0.0, 100.0)

    # 2) BBW(20, 2) percentile in prior 100 sessions (25%)
    c_s = pd.Series(close)
    mid = c_s.rolling(20).mean()
    std = c_s.rolling(20).std()
    bbw_s = ((2.0 * 2.0 * std) / mid.replace(0, np.nan)).to_numpy()
    bbw_cur = bbw_s[-1]
    bbw_win = bbw_s[-101:-1]
    valid_bbw = bbw_win[~np.isnan(bbw_win)]
    bbwp = float(np.mean(valid_bbw <= bbw_cur)) if (not np.isnan(bbw_cur) and len(valid_bbw) >= 50) else 0.5
    s_bbwp = np.clip((1.0 - bbwp) * 100.0, 0.0, 100.0)

    # 3) Range Contraction: (HH10 - LL10) / (HH60 - LL60) (25%)
    hh10, ll10 = float(np.max(high[-10:])), float(np.min(low[-10:]))
    hh60, ll60 = float(np.max(high[-60:])), float(np.min(low[-60:]))
    rng60 = max(hh60 - ll60, 1e-6)
    rc = (hh10 - ll10) / rng60
    s_rc = float(np.clip((1.0 - rc) / 0.70, 0.0, 1.0) * 100.0)

    # 4) Volume Dry-Up: MedianVol(5) / MedianVol(20) (15%)
    mv5 = float(np.median(vol[-5:]))
    mv20 = float(np.median(vol[-20:]))
    vd = (mv5 / mv20) if mv20 > 0 else 1.0
    s_vd = float(np.clip((1.20 - vd) / 0.70, 0.0, 1.0) * 100.0)

    # 5) Improving Relative Strength (10%)
    s_rs = float(np.clip((rs_slope + 2.0) / 8.0, 0.0, 1.0) * 100.0)

    comp_score = round(0.25 * s_atrp + 0.25 * s_bbwp + 0.25 * s_rc + 0.15 * s_vd + 0.10 * s_rs, 1)

    # --- Separate Directional Bias (-100 to +100) ---
    range_loc = (close[-1] - ll60) / rng60  # 0 = bottom, 1 = top
    ll20 = float(np.min(low[-20:-10]))
    hh20 = float(np.max(high[-20:-10]))
    struct = 1.0 if (ll10 > ll20 and hh10 >= hh20) else (-1.0 if (hh10 < hh20 and ll10 <= ll20) else 0.0)
    mkt = 1.0 if nifty_up else -1.0

    bias_score = round(
        np.clip(
            35.0 * np.tanh(rs_slope / 5.0)
            + 25.0 * (2.0 * range_loc - 1.0)
            + 25.0 * struct
            + 15.0 * mkt,
            -100.0,
            100.0,
        ),
        1,
    )
    bias = "BULLISH" if bias_score >= 25 else ("BEARISH" if bias_score <= -25 else "NEUTRAL")

    return {"comp_score": comp_score, "bias_score": bias_score, "bias": bias}


def compute_nexus1_structure(
    df: pd.DataFrame,
    i: int,
    ema20_i: float,
    atr14: float,
    entry_above: float,
    ema50_arr: np.ndarray,
    ema200_arr: np.ndarray,
    nifty_ext_i: float,
    breadth_i: float,
) -> dict:
    """
    NEXUS #1 — Market Structure & Regime Intelligence (zero look-ahead, 0-100 score).
    Uses only bars up to index i (prior 60D high strictly excludes bar i).
    """
    if i < 65 or atr14 <= 0:
        return {"score": 50, "nx": 0.0, "br": 50, "rm": 0.0, "age": 0}

    lo_i = float(df["Low"].iloc[i])
    cl_i = float(df["Close"].iloc[i])

    # 1) Index Regime Quality (30%): Nifty extension (nx) + market breadth (% > 20 EMA)
    nx = round(float(nifty_ext_i), 1)
    # Sweet spot for Nifty pullback continuation: 0.0 to +1.5 ATR above 20 EMA
    if nx <= 1.5:
        s_nx = float(np.clip(100.0 - abs(nx - 0.75) * 28.0, 20.0, 100.0))
    else:
        s_nx = float(np.clip(100.0 - (nx - 1.5) * 40.0, 0.0, 100.0))
    br = int(round(float(np.clip(breadth_i, 0.0, 100.0))))
    s_regime = 0.55 * s_nx + 0.45 * br

    # 2) Pullback Geometry (30%): Low touching 20 EMA zone + strong close back above it
    pb_l = (lo_i - ema20_i) / atr14
    pb_c = (cl_i - ema20_i) / atr14
    s_pbl = float(np.clip(100.0 - abs(pb_l + 0.15) * 55.0, 0.0, 100.0))
    s_pbc = float(np.clip((pb_c + 0.5) / 1.3 * 100.0, 0.0, 100.0))
    s_geom = 0.55 * s_pbl + 0.45 * s_pbc

    # 3) Structural Overhead Room (25%): ATR headroom to prior 60D swing high
    hh60_prior = float(np.max(df["High"].iloc[i - 60 : i].to_numpy(dtype=float)))
    rm = round((hh60_prior - entry_above) / atr14, 1)
    # Open air (rm <= 0) or wide room (rm >= 3 ATR) scores well; tight ceiling scores lower
    if rm <= 0.0:
        s_room = 95.0
    else:
        s_room = float(np.clip(rm / 3.5 * 100.0, 15.0, 100.0))

    # 4) Trend Freshness (15%): consecutive sessions where EMA50 > EMA200
    age = 0
    for k in range(i, max(0, i - 252), -1):
        if ema50_arr[k] > ema200_arr[k]:
            age += 1
        else:
            break
    # Sweet spot: 20 to 120 sessions; gently penalize very late runs > 160 sessions
    if age <= 120:
        s_age = float(np.clip(age / 40.0 * 100.0, 30.0, 100.0))
    else:
        s_age = float(np.clip(100.0 - (age - 120) * 0.6, 20.0, 100.0))

    comp = int(round(0.30 * s_regime + 0.30 * s_geom + 0.25 * s_room + 0.15 * s_age))
    return {"score": comp, "nx": nx, "br": br, "rm": rm, "age": age}


def compute_nexus2_sweep(
    df: pd.DataFrame,
    i: int,
    atr14: float,
    rvol_live: float,
    pivot_l: int = 3,
    pivot_r: int = 3,
    lookback: int = 60,
) -> dict:
    """
    NEXUS #2 — Liquidity Sweep & Failed Breakdown / Breakout Detection.
    Uses only pivots confirmed at least `pivot_r` bars prior to bar `i` (zero look-ahead).
    Separates (1) sweep detected and (2) reclaim confirmed.
    """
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
        if last_swing_low is None:
            win_l = lows[p - pivot_l : p + pivot_r + 1]
            if lows[p] <= np.min(win_l):
                last_swing_low = float(lows[p])
        if last_swing_high is None:
            win_h = highs[p - pivot_l : p + pivot_r + 1]
            if highs[p] >= np.max(win_h):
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
        prev_idx = i - lag
        s_dir, s_depth, s_rec = _bar_sweep(prev_idx)
        if s_dir == "DOWN" and last_swing_low is not None and closes[i] > last_swing_low:
            return {"state": "RECLAIM_CONF", "dir": "DOWN", "depth": s_depth, "reclaim": s_rec}
        if s_dir == "UP" and last_swing_high is not None and closes[i] < last_swing_high:
            return {"state": "RECLAIM_CONF", "dir": "UP", "depth": s_depth, "reclaim": s_rec}

    s_dir, s_depth, s_rec = _bar_sweep(i)
    if s_dir is not None and rvol_live >= 1.2:
        return {"state": "SWEEP_DET", "dir": s_dir, "depth": s_depth, "reclaim": s_rec}

    return {"state": "NONE", "dir": "NONE", "depth": 0.0, "reclaim": 0.0}


def compute_nexus4_part_abs(
    df: pd.DataFrame,
    i: int,
    atr14: float,
    deliv_series: Optional[pd.Series] = None,
) -> dict:
    """
    NEXUS #4 — Participation Intelligence (Engine 1) + Absorption Intelligence (Engine 2).
    Uses only bars up to index i (prior windows strictly exclude bar i for baselines).
    Includes optional NSE Delivery% + 60-session robust Z-score as supporting evidence.
    """
    if i < 65 or atr14 <= 0:
        return {
            "rvol_m": 1.0,
            "zv": 0.0,
            "zval": 0.0,
            "pud10": 0.0,
            "pud20": 0.0,
            "pers": 0,
            "da": 0.0,
            "rec": 0.5,
            "deliv_pct": None,
            "dz": None,
        }

    eps = 1e-6
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    vols = df["Volume"].to_numpy(dtype=float)

    def _robust_z(cur_val: float, hist: np.ndarray) -> float:
        valid = hist[np.isfinite(hist)]
        if len(valid) < 20:
            return 0.0
        med = float(np.median(valid))
        mad = float(np.median(np.abs(valid - med)))
        if mad <= 1e-9:
            return 0.0
        return float(np.clip((cur_val - med) / (1.4826 * mad), -5.0, 5.0))

    # --- Engine 1: Participation Intelligence ---
    v_cur = max(vols[i], 0.0)
    v_prev20 = vols[i - 20 : i]
    med_v20 = float(np.median(v_prev20)) if len(v_prev20) == 20 else 0.0
    rvol_m = (v_cur / med_v20) if med_v20 > 0 else 1.0

    # Robust volume anomaly (60-session prior window on log volume)
    lv_cur = float(np.log(max(v_cur, 1.0)))
    lv_hist = np.log(np.maximum(vols[i - 60 : i], 1.0))
    zv = round(_robust_z(lv_cur, lv_hist), 2)

    # Traded-value anomaly (Close * Volume)
    tval = closes[i - 60 : i + 1] * vols[i - 60 : i + 1]
    lval_cur = float(np.log(max(tval[-1], 1.0)))
    lval_hist = np.log(np.maximum(tval[:-1], 1.0))
    zval = round(_robust_z(lval_cur, lval_hist), 2)

    # Up/Down participation imbalance (close-to-close sign) over 10D & 20D
    def _pud(win: int) -> float:
        c_now = closes[i - win + 1 : i + 1]
        c_prv = closes[i - win : i]
        v_win = vols[i - win + 1 : i + 1]
        v_tot = float(np.sum(v_win))
        if v_tot <= 0:
            return 0.0
        up_v = float(np.sum(v_win[c_now > c_prv]))
        dn_v = float(np.sum(v_win[c_now < c_prv]))
        return round((up_v - dn_v) / v_tot, 2)

    pud10 = _pud(10)
    pud20 = _pud(20)

    # Persistence: count of bars in last 5 sessions with prior-median RVOL >= 1.2
    pers = 0
    for k in range(i - 4, i + 1):
        mv = float(np.median(vols[k - 20 : k]))
        if mv > 0 and (vols[k] / mv) >= 1.2:
            pers += 1

    # --- Engine 2: Absorption Intelligence ---
    o, h, l, c = opens[i], highs[i], lows[i], closes[i]
    dp = max(0.0, o - c) / atr14
    da = round(rvol_m / (dp + 0.05), 2)
    rec = round((c - l) / (h - l + eps), 2)

    # Optional NSE Delivery% + 60-session robust Z-score (timezone-safe date alignment)
    deliv_pct = None
    dz = None
    if deliv_series is not None and not deliv_series.empty:
        dt_i = (
            pd.Timestamp(df.index[i]).tz_localize(None).normalize()
            if getattr(df.index[i], "tzinfo", None)
            else pd.Timestamp(df.index[i]).normalize()
        )
        d_idx = deliv_series.index
        if getattr(d_idx, "tz", None) is not None:
            d_idx = d_idx.tz_localize(None)
        d_s = pd.Series(deliv_series.to_numpy(dtype=float), index=d_idx.normalize())
        d_up_to = d_s.loc[d_s.index <= dt_i]
        if dt_i in d_up_to.index and len(d_up_to) >= 21:
            v_dt = d_up_to.loc[dt_i]
            deliv_pct = round(float(v_dt.iloc[-1] if isinstance(v_dt, pd.Series) else v_dt), 1)
            hist_vals = d_up_to.loc[d_up_to.index < dt_i].tail(60).to_numpy(dtype=float)
            dz = round(_robust_z(deliv_pct, hist_vals), 2)

    return {
        "rvol_m": round(rvol_m, 2),
        "zv": zv,
        "zval": zval,
        "pud10": pud10,
        "pud20": pud20,
        "pers": pers,
        "da": da,
        "rec": rec,
        "deliv_pct": deliv_pct,
        "dz": dz,
    }


def precompute_nexus3_rlr(
    stock_data: Dict[str, pd.DataFrame],
    nifty_close: pd.Series,
    period: str,
) -> Tuple[Dict[str, Dict[str, Any]], pd.Series]:
    """
    NEXUS #3 — Relative Leadership Rotation (zero look-ahead, cross-sectional).
    Returns ({sym: {"score": Series, "src": str}}, market_breadth_20ema Series).
    """
    sector_map = get_sector_mapping()
    unique_idx_tickers = sorted(set(SECTOR_INDEX_MAP.values()))

    sector_closes: Dict[str, pd.Series] = {}
    try:
        sec_batch = yf.download(
            tickers=unique_idx_tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        for sec_t in unique_idx_tickers:
            try:
                s_df = _extract_df(sec_batch, sec_t)
                if not s_df.empty and "Close" in s_df.columns:
                    sector_closes[sec_t] = s_df["Close"].dropna()
            except Exception:
                continue
        del sec_batch
    except Exception as e:
        print(f"[backtest] Sector index download error: {e}", flush=True)

    idx = nifty_close.index
    nifty_close = nifty_close.reindex(idx).ffill()
    close_dict = {sym: df["Close"].reindex(idx).ffill() for sym, df in stock_data.items()}
    close_df = pd.DataFrame(close_dict, index=idx)

    n_ratio = close_df.div(nifty_close, axis=0)
    rs_n5 = n_ratio.pct_change(5) * 100.0
    rs_n20 = n_ratio.pct_change(20) * 100.0
    rs_n60 = n_ratio.pct_change(60) * 100.0
    rs_n5_imp = rs_n5 - rs_n5.shift(5)

    r_n20 = rs_n20.rank(axis=1, pct=True) * 100.0
    r_n60 = rs_n60.rank(axis=1, pct=True) * 100.0
    r_n5i = rs_n5_imp.rank(axis=1, pct=True) * 100.0

    ema20_df = close_df.ewm(span=20, adjust=False).mean()
    above_ema20 = (close_df > ema20_df).astype(float)
    market_breadth = (above_ema20.mean(axis=1) * 100.0).round(1)

    rs_s20_dict: Dict[str, pd.Series] = {}
    breadth_dict: Dict[str, pd.Series] = {}
    src_dict: Dict[str, str] = {}

    ind_groups: Dict[str, List[str]] = {}
    for sym in close_df.columns:
        ind_name = sector_map.get(sym, "UNMAPPED")
        ind_groups.setdefault(ind_name, []).append(sym)

    for ind_name, syms in ind_groups.items():
        grp_breadth = above_ema20[syms].mean(axis=1) * 100.0
        sec_ticker = SECTOR_INDEX_MAP.get(ind_name)

        if sec_ticker and sec_ticker in sector_closes:
            sec_c = sector_closes[sec_ticker].reindex(idx).ffill()
            sec_src = "IDX"
        elif len(syms) >= 3:
            sec_c = close_df[syms].mean(axis=1)
            sec_src = "PEER"
        else:
            sec_c = nifty_close
            sec_src = "MKT"

        for sym in syms:
            s_ratio = close_df[sym] / sec_c.replace(0, np.nan)
            rs_s20_dict[sym] = s_ratio.pct_change(20) * 100.0
            breadth_dict[sym] = grp_breadth
            src_dict[sym] = sec_src

    r_s20 = pd.DataFrame(rs_s20_dict, index=idx).rank(axis=1, pct=True) * 100.0
    breadth_df = pd.DataFrame(breadth_dict, index=idx)

    n3_score_df = (
        0.25 * r_n20
        + 0.25 * r_s20
        + 0.20 * r_n60
        + 0.15 * r_n5i
        + 0.15 * breadth_df
    ).round(1)

    result: Dict[str, Dict[str, Any]] = {}
    for sym in n3_score_df.columns:
        result[sym] = {"score": n3_score_df[sym].dropna(), "src": src_dict[sym]}

    del (
        close_df, ema20_df, above_ema20, n_ratio,
        rs_n5, rs_n20, rs_n60, rs_n5_imp,
        r_n20, r_n60, r_n5i, r_s20, breadth_df, n3_score_df,
    )
    gc.collect()
    return result, market_breadth


def _simulate_stock(
    sym: str,
    df: pd.DataFrame,
    nifty_close: pd.Series,
    nifty_ema20: pd.Series,
    nifty_ema50: pd.Series,
    nifty_ext_s: pd.Series,
    market_breadth_s: pd.Series,
    min_score: int,
    n3_data: Optional[Dict[str, Any]] = None,
    deliv_series: Optional[pd.Series] = None,
) -> List[Dict[str, Any]]:
    trades: List[Dict[str, Any]] = []
    if df is None or len(df) < 260:
        return trades

    close = df["Close"]
    ema20_s = close.ewm(span=20, adjust=False).mean()
    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema200_s = close.ewm(span=200, adjust=False).mean()
    vol_avg20_s = df["Volume"].rolling(20).mean()
    rvol_arr = (df["Volume"] / vol_avg20_s.replace(0, np.nan)).to_numpy()

    lows = df["Low"].to_numpy()
    highs = df["High"].to_numpy()
    closes = close.to_numpy()
    vols = df["Volume"].to_numpy()
    vavg20 = vol_avg20_s.to_numpy()
    ema20_arr = ema20_s.to_numpy()
    ema50_arr = ema50_s.to_numpy()
    ema200_arr = ema200_s.to_numpy()

    nifty_up_mask = (
        (nifty_close > nifty_ema20) & (nifty_ema20 > nifty_ema50)
    ).reindex(df.index).fillna(True)

    wk_close = close.resample("W-FRI").last().dropna()
    wk_ema20 = wk_close.ewm(span=20, adjust=False).mean()
    wk_uptrend = (wk_close > wk_ema20).shift(1).reindex(df.index, method="ffill").fillna(False)

    i = 252
    n = len(df)
    while i < n - 2:
        dt = df.index[i]

        if not bool(nifty_up_mask.iloc[i]):
            i += 1
            continue

        nx_val = float(nifty_ext_s.loc[dt]) if dt in nifty_ext_s.index and pd.notna(nifty_ext_s.loc[dt]) else 0.0
        if nx_val >= 2.5:
            i += 1
            continue

        if not bool(wk_uptrend.iloc[i]):
            i += 1
            continue

        ltp = float(closes[i])
        e50 = float(ema50_arr[i])
        e200 = float(ema200_arr[i])
        e50_prev = float(ema50_arr[i - 20])
        if not ((ltp > e50) and (e50 > e200) and (e50 > e50_prev)):
            i += 1
            continue

        r_live = float(rvol_arr[i]) if pd.notna(rvol_arr[i]) else 1.0
        r_prev = float(rvol_arr[i - 1]) if pd.notna(rvol_arr[i - 1]) else 1.0
        if max(r_live, r_prev) < 1.2:
            i += 1
            continue

        df_slice = df.iloc[: i + 1]
        ind = compute_indicators(df_slice, interval="1d")

        if ind["effective_rvol"] < 1.2:
            i += 1
            continue

        if ind["adx"] < MIN_ADX:
            i += 1
            continue

        stock_ret = ((ltp / float(closes[i - 60])) - 1.0) * 100.0
        bench_ret = 0.0
        if dt in nifty_close.index:
            idx_pos = nifty_close.index.get_loc(dt)
            if isinstance(idx_pos, int) and idx_pos >= 60:
                bench_ret = ((float(nifty_close.iloc[idx_pos]) / float(nifty_close.iloc[idx_pos - 60])) - 1.0) * 100.0
        rs_diff = round(stock_ret - bench_ret, 2)

        score, tags = evaluate_signals(df_slice, ltp, e50, ind, rs_diff)
        if not tags:
            i += 1
            continue

        tags_str = ", ".join(tags)
        if "20 EMA" not in tags_str or "Pocket" in tags_str or "Bullish Engulfing" in tags_str:
            i += 1
            continue

        if REQUIRE_STRONG_BULLISH and "Hammer" in tags_str:
            i += 1
            continue

        is_accum, accum_tags = detect_unusual_accumulation(df_slice)
        if is_accum:
            score = min(100, score + 15)
            tags.extend(accum_tags)

        if score < min_score:
            i += 1
            continue

        ref_bar = df.iloc[i]
        entry_above = round(float(ref_bar["High"]) * 1.001, 2)
        atr_sl = round(min(float(ref_bar["Low"]), entry_above - 2.0 * ind["atr14"]), 2)

        if SL_MODE == "SWING_LOW":
            sl = round(float(ind["prev_low20"]) * 0.99, 2)
        elif SL_MODE in ("EMA20_CLOSE", "EMA50_CLOSE"):
            sl = round(entry_above * (1.0 - CATASTROPHE_SL_PCT), 2)
        else:
            sl = atr_sl

        t1, t1_source = find_chart_target(df_slice, entry_above, atr_sl, ind["prev_high20"], ind["prev_low20"])

        if t1_source == "Swing High":
            i += 1
            continue

        if entry_above <= sl or t1 <= entry_above:
            i += 1
            continue

        if CAP_T1_RR is not None:
            rr_cap_t1 = round(entry_above + CAP_T1_RR * (entry_above - atr_sl), 2)
            if t1 > rr_cap_t1:
                t1 = rr_cap_t1
                t1_source = f"1:{int(CAP_T1_RR)} R:R Cap"

        next_bar = df.iloc[i + 1]
        next_open = float(next_bar["Open"])
        next_high = float(next_bar["High"])

        if next_high < entry_above:
            i += 1
            continue

        entry_price = round(max(next_open, entry_above), 2)
        dist_pct = ((entry_price - entry_above) / entry_above) * 100.0
        if dist_pct > 3.0:
            i += 1
            continue

        if t1 <= entry_price:
            i += 1
            continue

        n2 = compute_nexus2_sweep(df, i, float(ind["atr14"]), float(ind["effective_rvol"]))
        if n2["dir"] == "UP" and n2["state"] == "RECLAIM_CONF":
            i += 1
            continue

        ema50_entry = float(ema50_arr[i])
        risk_per_share = max(entry_price - ema50_entry, 2.0 * float(ind["atr14"]))
        if risk_per_share <= 0:
            risk_per_share = entry_price * 0.05

        exit_idx = min(i + 1 + MAX_HOLD_DAYS, n - 1)
        status = "TIME_EXIT"
        exit_price = float(closes[exit_idx])

        max_r_seen = 0.0
        runner_mode = False
        be_armed = False
        trail_ema20_armed = False
        runner_floor = t1

        for j in range(i + 2, min(i + 1 + MAX_HOLD_DAYS + 1, n)):
            lo = float(lows[j])
            hi = float(highs[j])
            cl = float(closes[j])
            vol_j = float(vols[j])
            va_j = vavg20[j]
            vavg_j = float(va_j) if pd.notna(va_j) and va_j > 0 else vol_j
            rvol_j = vol_j / vavg_j if vavg_j > 0 else 1.0
            e20_j = float(ema20_arr[j])
            e50_j = float(ema50_arr[j])

            if lo <= sl:
                status = "SL_HIT"
                exit_price = sl
                exit_idx = j
                break

            curr_r = (hi - entry_price) / risk_per_share
            if curr_r > max_r_seen:
                max_r_seen = curr_r

            if ADAPTIVE_EXIT:
                if max_r_seen >= 1.0:
                    be_armed = True
                if max_r_seen >= 1.5:
                    trail_ema20_armed = True

                if not runner_mode and hi >= t1:
                    if rvol_j >= 1.2 and cl >= e20_j:
                        runner_mode = True
                        runner_floor = t1
                    else:
                        status = "T1_HIT"
                        exit_price = t1
                        exit_idx = j
                        break

                if runner_mode:
                    if cl < e20_j or cl < runner_floor:
                        status = "T1_RUNNER"
                        exit_price = max(cl, runner_floor) if lo <= runner_floor else cl
                        exit_idx = j
                        break
                    continue

                if trail_ema20_armed and cl < e20_j:
                    status = "TRAIL_EMA20"
                    exit_price = cl
                    exit_idx = j
                    break
            else:
                if hi >= t1:
                    status = "T1_HIT"
                    exit_price = t1
                    exit_idx = j
                    break

            if SL_MODE == "EMA20_CLOSE" and cl < e20_j:
                status = "SL_HIT"
                exit_price = cl
                exit_idx = j
                break
            elif SL_MODE == "EMA50_CLOSE" and cl < e50_j:
                status = "SL_HIT"
                exit_price = cl
                exit_idx = j
                break

        raw_pnl = ((exit_price - entry_price) / entry_price) * 100.0
        net_pnl = round(raw_pnl - ESTIMATED_ROUNDTRIP_COST_PCT, 2)

        rs_prev10 = ((float(closes[i - 10]) / float(closes[i - 70])) - 1.0) * 100.0 if i >= 70 else 0.0
        rs_slope = rs_diff - rs_prev10
        e3 = compute_engine3_compression(df, i, rs_slope, bool(nifty_up_mask.iloc[i]))

        # NEXUS #1 shadow log
        nx_val = float(nifty_ext_s.loc[dt]) if dt in nifty_ext_s.index and pd.notna(nifty_ext_s.loc[dt]) else 0.0
        br_val = float(market_breadth_s.loc[dt]) if dt in market_breadth_s.index and pd.notna(market_breadth_s.loc[dt]) else 50.0
        n1 = compute_nexus1_structure(
            df, i, float(ema20_arr[i]), float(ind["atr14"]), entry_above,
            ema50_arr, ema200_arr, nx_val, br_val,
        )
        n1_tag = f"N1(s={n1['score']},nx={n1['nx']},br={n1['br']},rm={n1['rm']},age={n1['age']})"

        n2_tag = (
            f"N2_{n2['dir']}_{n2['state']} (d={n2['depth']}, r={n2['reclaim']})"
            if n2["state"] != "NONE"
            else "N2_NONE"
        )

        n3_tag = "N3_NA"
        if n3_data and "score" in n3_data and dt in n3_data["score"].index:
            n3_val = float(n3_data["score"].loc[dt])
            n3_tag = f"N3_RLR {n3_val:.1f} ({n3_data.get('src', 'MKT')})"

        n4 = compute_nexus4_part_abs(df, i, float(ind["atr14"]), deliv_series=deliv_series)
        d_str = f",d={n4['deliv_pct']},dz={n4['dz']}" if n4["deliv_pct"] is not None else ""
        n4_tag = f"N4P(zv={n4['zv']},p20={n4['pud20']},pr={n4['pers']}{d_str}) N4A(da={n4['da']},rc={n4['rec']})"

        signals_str = f"E3_COMP {e3['comp_score']} ({e3['bias']} {e3['bias_score']:+.0f}), {n1_tag}, {n2_tag}, {n3_tag}, {n4_tag}, {', '.join(tags)}"

        trades.append(
            {
                "ticker": sym.replace(".NS", ""),
                "signal_date": df.index[i].date(),
                "entry_date": df.index[i + 1].date(),
                "exit_date": df.index[exit_idx].date(),
                "status": status,
                "score": int(score),
                "entry_above": entry_above,
                "entry_price": entry_price,
                "sl": round(float(ema20_arr[i]) if SL_MODE == "EMA20_CLOSE" else (float(ema50_arr[i]) if SL_MODE == "EMA50_CLOSE" else sl), 2),
                "t1": t1,
                "t1_source": t1_source,
                "ema20": round(ind["ema20"], 2),
                "exit_price": round(exit_price, 2),
                "pnl_pct": net_pnl,
                "rvol": round(ind["effective_rvol"], 2),
                "rsi": round(ind["rsi"], 1),
                "adx": ind["adx"],
                "rs_diff": rs_diff,
                "signals": signals_str[:250],
            }
        )
        i = exit_idx + 1

    return trades


def run_nifty500_backtest(
    test_years: int = 3,
    min_score: int = config.DEFAULT_MIN_SCORE,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Runs Nifty 500 daily backtest and saves summary + trades into Neon Postgres."""
    init_backtest_db()
    symbols = get_nifty500_symbols()
    period = f"{test_years + 1}y"

    if on_progress:
        on_progress(f"Downloading NIFTY 50 benchmark ({len(symbols)} stocks loaded)...")

    nifty_df = yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, multi_level_index=False, progress=False)
    nifty_close = nifty_df["Close"].dropna()
    nifty_high = nifty_df["High"].reindex(nifty_close.index).ffill()
    nifty_low = nifty_df["Low"].reindex(nifty_close.index).ffill()
    nifty_ema20 = nifty_close.ewm(span=20, adjust=False).mean()
    nifty_ema50 = nifty_close.ewm(span=50, adjust=False).mean()

    prev_nc = nifty_close.shift(1).fillna(nifty_close)
    nifty_tr = pd.concat(
        [
            nifty_high - nifty_low,
            (nifty_high - prev_nc).abs(),
            (nifty_low - prev_nc).abs(),
        ],
        axis=1,
    ).max(axis=1)
    nifty_atr14 = nifty_tr.ewm(alpha=1 / 14, adjust=False).mean()
    nifty_ext_s = ((nifty_close - nifty_ema20) / nifty_atr14.replace(0, np.nan)).fillna(0.0)
    del nifty_df, nifty_high, nifty_low, prev_nc, nifty_tr, nifty_atr14
    gc.collect()

    stock_data = _load_or_download_stocks(symbols, period, on_progress=on_progress)

    if on_progress:
        on_progress("Precomputing NEXUS #3 RLR & Market Breadth...")
    nexus3_map, market_breadth_s = precompute_nexus3_rlr(stock_data, nifty_close, period)

    if on_progress:
        on_progress("Loading NSE Delivery% history from Neon...")
    min_dt = str(nifty_close.index.min().date())
    delivery_map = load_delivery_map(min_dt)

    all_trades: List[Dict[str, Any]] = []
    total_loaded = len(stock_data)
    for idx, (sym, df_s) in enumerate(stock_data.items(), start=1):
        if on_progress and (idx % 25 == 0 or idx == total_loaded):
            on_progress(f"Simulating {idx}/{total_loaded} stocks...")
        try:
            all_trades.extend(
                _simulate_stock(
                    sym,
                    df_s,
                    nifty_close,
                    nifty_ema20,
                    nifty_ema50,
                    nifty_ext_s,
                    market_breadth_s,
                    min_score,
                    n3_data=nexus3_map.get(sym),
                    deliv_series=delivery_map.get(sym),
                )
            )
        except Exception as e:
            print(f"[backtest] {sym} error: {e}", flush=True)
            continue

    del stock_data, nexus3_map, delivery_map
    gc.collect()

    all_trades.sort(key=lambda t: t["entry_date"])
    pnls = [t["pnl_pct"] for t in all_trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    total = len(pnls)
    win_rate = round((len(wins) / total) * 100.0, 2) if total else 0.0
    avg_win = round(sum(wins) / len(wins), 2) if wins else 0.0
    avg_loss = round(sum(losses) / len(losses), 2) if losses else 0.0
    expectancy = round(sum(pnls) / total, 2) if total else 0.0

    max_consec = 0
    curr_consec = 0
    for p in pnls:
        if p <= 0:
            curr_consec += 1
            max_consec = max(max_consec, curr_consec)
        else:
            curr_consec = 0

    exit_tag = "ADAPT3" if ADAPTIVE_EXIT else "STATIC"
    run_label = f"Nifty 500 v14 ({test_years}Y, 20EMA, W-EMA20, ADX>={int(MIN_ADX)}, SL={SL_MODE}, {exit_tag}, {MAX_HOLD_DAYS}D)"

    run_id = None
    conn = _get_conn()
    if conn is not None:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO backtest_runs
                        (name, universe_count, test_years, min_score, total_trades, win_rate, avg_win, avg_loss, expectancy, max_consec_losses)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        run_label,
                        len(symbols),
                        test_years,
                        min_score,
                        total,
                        win_rate,
                        avg_win,
                        avg_loss,
                        expectancy,
                        max_consec,
                    ),
                )
                run_id = cur.fetchone()[0]

                if all_trades:
                    args = [
                        (
                            run_id, t["ticker"], t["signal_date"], t["entry_date"], t["exit_date"],
                            t["status"], t["score"], t["entry_above"], t["entry_price"],
                            t["sl"], t["t1"], t["t1_source"], t["ema20"], t["exit_price"],
                            t["pnl_pct"], t["rvol"], t["rsi"], t["adx"], t["rs_diff"], t["signals"],
                        )
                        for t in all_trades
                    ]
                    cur.executemany(
                        """
                        INSERT INTO backtest_trades
                            (run_id, ticker, signal_date, entry_date, exit_date, status, score,
                             entry_above, entry_price, sl, t1, t1_source, ema20, exit_price,
                             pnl_pct, rvol, rsi, adx, rs_diff, signals)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);
                        """,
                        args,
                    )
            conn.commit()
            print(f"[backtest] Saved run_id={run_id} ({total} trades, {len(symbols)} stocks)", flush=True)
        except Exception as e:
            conn.rollback()
            print(f"[backtest] DB save error: {e}", flush=True)
        finally:
            conn.close()

    return {
        "run_id": run_id,
        "total_trades": total,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "max_consec_losses": max_consec,
    }


def get_latest_backtest_report(limit_trades: int = 300) -> Dict[str, Any]:
    """Fetches the latest backtest run and its full trade rows from Neon Postgres."""
    conn = _get_conn()
    if conn is None:
        return {"has_report": False, "run": None, "trades": []}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM backtest_runs ORDER BY created_at DESC LIMIT 1;")
            run_row = cur.fetchone()
            if not run_row:
                return {"has_report": False, "run": None, "trades": []}

            run_data = dict(run_row)
            for k in ("win_rate", "avg_win", "avg_loss", "expectancy"):
                if run_data.get(k) is not None:
                    run_data[k] = float(run_data[k])
            if run_data.get("created_at"):
                run_data["created_at"] = run_data["created_at"].astimezone(config.IST).strftime("%Y-%m-%d %H:%M IST")

            cur.execute(
                "SELECT * FROM backtest_trades WHERE run_id = %s ORDER BY entry_date DESC LIMIT %s;",
                (run_data["id"], limit_trades),
            )
            trades = []
            for r in cur.fetchall():
                d = dict(r)
                for k in ("entry_above", "entry_price", "sl", "t1", "ema20", "exit_price", "pnl_pct", "rvol", "rsi", "adx", "rs_diff"):
                    if d.get(k) is not None:
                        d[k] = float(d[k])
                for dk in ("signal_date", "entry_date", "exit_date"):
                    if d.get(dk) is not None:
                        d[dk] = str(d[dk])
                trades.append(d)

            return {"has_report": True, "run": run_data, "trades": trades}
    except Exception:
        return {"has_report": False, "run": None, "trades": []}
    finally:
        conn.close()