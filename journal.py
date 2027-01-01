import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
import yfinance as yf
from psycopg2.extras import RealDictCursor

import config

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
ESTIMATED_ROUNDTRIP_COST_PCT = 0.30  # Brokerage, STT, stamp duty, slippage
MAX_HOLD_DAYS = {"1d": 30, "1wk": 84, "1mo": 180}
CAT_STOP_PCT = {"1d": 0.12, "1wk": 0.18, "1mo": 0.25}


def _get_conn():
    if not DATABASE_URL:
        return None
    return psycopg2.connect(DATABASE_URL)


def _fetch_period_high(ticker: str, start_dt: datetime, end_dt: datetime) -> Optional[float]:
    """Fetches highest intraday High from yfinance between start_dt and end_dt (inclusive)."""
    try:
        sym = ticker if (ticker.endswith(".NS") or ticker.endswith(".BO") or "^" in ticker) else f"{ticker}.NS"
        start_str = start_dt.astimezone(config.IST).strftime("%Y-%m-%d")
        end_str = (end_dt.astimezone(config.IST) + timedelta(days=1)).strftime("%Y-%m-%d")
        df = yf.download(sym, start=start_str, end=end_str, interval="1d", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        high_col = df["High"]
        if hasattr(high_col, "iloc") and getattr(high_col, "ndim", 1) > 1:
            val = float(high_col.max().max())
        else:
            val = float(high_col.max())
        return round(val, 2) if val > 0 else None
    except Exception:
        return None


def _get_completed_bar_emas(ticker: str, timeframe: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Returns (last_completed_close, ema20, ema50) for the given ticker and timeframe.
    Automatically excludes the currently forming candle if the bar hasn't closed yet.
    """
    try:
        sym = ticker if (ticker.endswith(".NS") or ticker.endswith(".BO") or "^" in ticker) else f"{ticker}.NS"
        period_map = {"1d": "1y", "1wk": "3y", "1mo": "max"}
        period = period_map.get(timeframe, "1y")
        df = yf.download(sym, period=period, interval=timeframe, auto_adjust=True, multi_level_index=False, progress=False)
        if df is None or df.empty or len(df) < 25:
            return None, None, None

        close = df["Close"].dropna()
        if close.empty:
            return None, None, None

        now_ist = datetime.now(config.IST)
        last_ts = close.index[-1]
        last_date = last_ts.date() if hasattr(last_ts, "date") else None

        # Drop in-progress candle so EMA50_EXIT / TRAIL_EXIT only evaluate on completed closes
        drop_last = False
        if last_date is not None:
            if timeframe == "1d":
                if last_date == now_ist.date() and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute < 35)):
                    drop_last = True
            elif timeframe == "1wk":
                if last_ts.isocalendar()[:2] == now_ist.isocalendar()[:2]:
                    if now_ist.weekday() < 4 or (now_ist.weekday() == 4 and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute < 35))):
                        drop_last = True
            elif timeframe == "1mo":
                if last_date.year == now_ist.year and last_date.month == now_ist.month:
                    drop_last = True

        if drop_last and len(close) >= 2:
            close = close.iloc[:-1]

        if len(close) < 20:
            return None, None, None

        last_close = float(close.iloc[-1])
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1]) if len(close) >= 50 else None
        return round(last_close, 2), round(ema20, 2), (round(ema50, 2) if ema50 is not None else None)
    except Exception:
        return None, None, None


def backfill_missing_max_high() -> int:
    """
    Finds any position (OPEN or closed) where max_high IS NULL,
    fetches the highest price from entry date till now (OPEN) or exit date (closed),
    and updates max_high and max_gain_pct in Postgres.
    """
    if not DATABASE_URL:
        return 0
    conn = _get_conn()
    if conn is None:
        return 0
    updated = 0
    now_ist = datetime.now(config.IST)
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM signal_journal WHERE max_high IS NULL;")
            rows = cur.fetchall()
            if not rows:
                return 0

            for r in rows:
                ticker = r["ticker"]
                entry = float(r["entry"])
                status = r["status"]
                opened_at = r["opened_at"] or now_ist
                end_dt = now_ist if status == "OPEN" else (r["exit_at"] or now_ist)

                fetched_high = _fetch_period_high(ticker, opened_at, end_dt)
                candidates = [entry]
                if fetched_high is not None:
                    candidates.append(fetched_high)
                if status != "OPEN" and r.get("exit_price") is not None:
                    candidates.append(float(r["exit_price"]))

                cur_high = round(max(candidates), 2)
                max_gain_pct = round(((cur_high - entry) / entry) * 100.0, 2) if entry > 0 else 0.0

                cur.execute(
                    """
                    UPDATE signal_journal
                    SET max_high = %s, max_gain_pct = %s
                    WHERE id = %s;
                    """,
                    (cur_high, max_gain_pct, r["id"]),
                )
                updated += 1
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        conn.close()
    return updated


def init_db() -> bool:
    """Auto-creates and migrates the signal_journal table on startup."""
    conn = _get_conn()
    if conn is None:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_journal (
                    id SERIAL PRIMARY KEY,
                    ticker VARCHAR(32) NOT NULL,
                    timeframe VARCHAR(8) NOT NULL,
                    status VARCHAR(16) NOT NULL DEFAULT 'OPEN',
                    score INT NOT NULL,
                    signals TEXT NOT NULL,
                    entry NUMERIC(12, 2) NOT NULL,
                    sl NUMERIC(12, 2) NOT NULL,
                    t1 NUMERIC(12, 2) NOT NULL,
                    t1_source VARCHAR(32) DEFAULT '',
                    ema20 NUMERIC(12, 2),
                    max_high NUMERIC(12, 2),
                    max_gain_pct NUMERIC(8, 2),
                    t1_reached BOOLEAN NOT NULL DEFAULT FALSE,
                    active_sl NUMERIC(12, 2),
                    opened_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    exit_price NUMERIC(12, 2),
                    exit_at TIMESTAMPTZ,
                    pnl_pct NUMERIC(8, 2)
                );
                ALTER TABLE signal_journal
                    ADD COLUMN IF NOT EXISTS max_high NUMERIC(12, 2);
                ALTER TABLE signal_journal
                    ADD COLUMN IF NOT EXISTS max_gain_pct NUMERIC(8, 2);
                ALTER TABLE signal_journal
                    ADD COLUMN IF NOT EXISTS t1_reached BOOLEAN NOT NULL DEFAULT FALSE;
                ALTER TABLE signal_journal
                    ADD COLUMN IF NOT EXISTS active_sl NUMERIC(12, 2);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_open_signal
                ON signal_journal (ticker, timeframe)
                WHERE status = 'OPEN';
                """
            )
        conn.commit()
    except Exception:
        conn.rollback()
        return False
    finally:
        conn.close()

    backfill_missing_max_high()
    return True


def log_triggered_setups(setups: List[Dict[str, Any]]) -> int:
    """
    Inserts Score >= 90 setups that are currently 'In Buy Zone' as OPEN.
    Skips duplicates automatically via the partial unique index.
    """
    if not setups or not DATABASE_URL:
        return 0
    conn = _get_conn()
    if conn is None:
        return 0
    inserted = 0
    try:
        with conn.cursor() as cur:
            for s in setups:
                buy_note = str(s.get("buy_note", ""))
                if s.get("score", 0) < 90 or "In Buy Zone" not in buy_note:
                    continue
                signals_str = ", ".join(s.get("signals", []))
                entry_val = float(s["entry"])
                sl_val = float(s["sl"])
                cur.execute(
                    """
                    INSERT INTO signal_journal
                        (ticker, timeframe, status, score, signals, entry, sl, t1, t1_source, ema20, max_high, max_gain_pct, t1_reached, active_sl)
                    VALUES (%s, %s, 'OPEN', %s, %s, %s, %s, %s, %s, %s, %s, %s, FALSE, %s)
                    ON CONFLICT (ticker, timeframe) WHERE status = 'OPEN' DO NOTHING;
                    """,
                    (
                        s["ticker"],
                        s.get("timeframe", "1d"),
                        int(s["score"]),
                        signals_str,
                        entry_val,
                        sl_val,
                        float(s["t1"]),
                        str(s.get("t1_source", "")),
                        float(s.get("ema20", 0.0)),
                        round(entry_val, 2),
                        0.0,
                        round(sl_val, 2),
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        conn.close()
    return inserted


def update_open_trades(price_map: Dict[str, float]) -> int:
    """
    Checks all OPEN trades using the 3 locked exit rules:
      1. CAT_STOP   : Intraday/LTP hard floor (-12% 1d, -18% 1wk, -25% 1mo)
      2. EMA50_EXIT : Completed candle close < EMA50 (before T1 is reached)
      3. TRAIL_EXIT : After T1 hit -> stepped ratchet floor (BE+0.3% -> T1 at T1+0.5R)
                      and completed candle close < EMA20.
    Also closes on TIME_EXIT if age_days >= MAX_HOLD_DAYS[tf].
    """
    if not price_map or not DATABASE_URL:
        return 0
    conn = _get_conn()
    if conn is None:
        return 0
    closed = 0
    now_ist = datetime.now(config.IST)
    ema_cache: Dict[Tuple[str, str], Tuple[Optional[float], Optional[float], Optional[float]]] = {}

    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM signal_journal WHERE status = 'OPEN';")
            rows = cur.fetchall()

            for r in rows:
                ticker = r["ticker"]
                if ticker not in price_map:
                    continue

                ltp = float(price_map[ticker])
                entry = float(r["entry"])
                init_sl = float(r["sl"])
                t1 = float(r["t1"])
                tf = r["timeframe"]
                opened_at = r["opened_at"]
                age_days = (now_ist - opened_at).days if opened_at else 0

                # Track peak favorable high (MFE)
                prev_high = float(r["max_high"]) if r.get("max_high") is not None else entry
                cur_high = round(max(prev_high, ltp), 2)
                max_gain_pct = round(((cur_high - entry) / entry) * 100.0, 2) if entry > 0 else 0.0

                # Load current trailing state
                t1_reached = bool(r.get("t1_reached") or False)
                prev_active_sl = float(r["active_sl"]) if r.get("active_sl") is not None else init_sl
                active_sl = prev_active_sl

                # --- Stepped Profit Ratchet (only moves UP) ---
                be_floor = round(entry * (1.0 + ESTIMATED_ROUNDTRIP_COST_PCT / 100.0), 2)
                t1_span = max(0.0, t1 - entry)
                ratchet_trigger = round(t1 + 0.5 * t1_span, 2)

                if cur_high >= t1:
                    t1_reached = True
                    active_sl = max(active_sl, be_floor)
                if t1_reached and t1_span > 0 and cur_high >= ratchet_trigger:
                    active_sl = max(active_sl, round(t1, 2))
                active_sl = round(active_sl, 2)

                # --- Fetch completed candle close + EMA20 / EMA50 (cached per ticker/tf) ---
                cache_key = (ticker, tf)
                if cache_key not in ema_cache:
                    ema_cache[cache_key] = _get_completed_bar_emas(ticker, tf)
                last_close, live_ema20, live_ema50 = ema_cache[cache_key]

                # --- Rule Evaluation (priority order) ---
                cat_pct = CAT_STOP_PCT.get(tf, 0.12)
                cat_sl = round(entry * (1.0 - cat_pct), 2)

                new_status = None
                exit_price = round(ltp, 2)

                # 1. Catastrophe Hard Stop (immediate on LTP)
                if ltp <= cat_sl:
                    new_status = "CAT_STOP"
                    exit_price = round(ltp, 2)
                # 2. Trailing Phase (after T1 is reached)
                elif t1_reached:
                    if ltp <= active_sl:
                        new_status = "TRAIL_EXIT"
                        exit_price = round(ltp, 2)
                    elif last_close is not None and live_ema20 is not None and last_close < live_ema20:
                        new_status = "TRAIL_EXIT"
                        exit_price = round(last_close, 2)
                # 3. Pre-T1 Phase (completed candle close < EMA50)
                else:
                    if last_close is not None and live_ema50 is not None and last_close < live_ema50:
                        new_status = "EMA50_EXIT"
                        exit_price = round(last_close, 2)

                # 4. Time Exit fallback
                if new_status is None and age_days >= MAX_HOLD_DAYS.get(tf, 30):
                    new_status = "TIME_EXIT"
                    exit_price = round(ltp, 2)

                if new_status:
                    raw_pnl = ((exit_price - entry) / entry) * 100.0 if entry > 0 else 0.0
                    net_pnl = round(raw_pnl - ESTIMATED_ROUNDTRIP_COST_PCT, 2)
                    cur.execute(
                        """
                        UPDATE signal_journal
                        SET status = %s, exit_price = %s, exit_at = NOW(), pnl_pct = %s,
                            max_high = %s, max_gain_pct = %s,
                            t1_reached = %s, active_sl = %s
                        WHERE id = %s;
                        """,
                        (new_status, exit_price, net_pnl, cur_high, max_gain_pct, t1_reached, active_sl, r["id"]),
                    )
                    closed += 1
                else:
                    state_changed = (
                        (r.get("max_high") is None)
                        or (cur_high > prev_high)
                        or (t1_reached != bool(r.get("t1_reached") or False))
                        or (active_sl != prev_active_sl)
                    )
                    if state_changed:
                        cur.execute(
                            """
                            UPDATE signal_journal
                            SET max_high = %s, max_gain_pct = %s,
                                t1_reached = %s, active_sl = %s
                            WHERE id = %s;
                            """,
                            (cur_high, max_gain_pct, t1_reached, active_sl, r["id"]),
                        )
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        conn.close()
    return closed


def get_journal_summary(limit_closed: int = 100) -> Dict[str, Any]:
    """Returns KPI stats, open trades, and recent closed trades."""
    empty = {
        "enabled": bool(DATABASE_URL),
        "kpis": {
            "total_open": 0,
            "total_closed": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "expectancy": 0.0,
        },
        "open_trades": [],
        "closed_trades": [],
    }
    backfill_missing_max_high()

    conn = _get_conn()
    if conn is None:
        return empty
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM signal_journal WHERE status = 'OPEN' ORDER BY opened_at DESC;")
            open_rows = [dict(r) for r in cur.fetchall()]

            cur.execute(
                "SELECT * FROM signal_journal WHERE status != 'OPEN' ORDER BY exit_at DESC LIMIT %s;",
                (limit_closed,),
            )
            closed_rows = [dict(r) for r in cur.fetchall()]

        for r in open_rows + closed_rows:
            for k in ("entry", "sl", "t1", "ema20", "max_high", "max_gain_pct", "active_sl", "exit_price", "pnl_pct"):
                if r.get(k) is not None:
                    r[k] = float(r[k])
            if r.get("opened_at"):
                r["opened_at"] = r["opened_at"].astimezone(config.IST).strftime("%Y-%m-%d %H:%M IST")
            if r.get("exit_at"):
                r["exit_at"] = r["exit_at"].astimezone(config.IST).strftime("%Y-%m-%d %H:%M IST")

        pnls = [r["pnl_pct"] for r in closed_rows if r.get("pnl_pct") is not None]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        total_closed = len(pnls)
        win_rate = round((len(wins) / total_closed) * 100.0, 1) if total_closed else 0.0
        avg_win = round(sum(wins) / len(wins), 2) if wins else 0.0
        avg_loss = round(sum(losses) / len(losses), 2) if losses else 0.0
        expectancy = round(sum(pnls) / total_closed, 2) if total_closed else 0.0

        return {
            "enabled": True,
            "kpis": {
                "total_open": len(open_rows),
                "total_closed": total_closed,
                "win_rate": win_rate,
                "avg_win": avg_win,
                "avg_loss": avg_loss,
                "expectancy": expectancy,
            },
            "open_trades": open_rows,
            "closed_trades": closed_rows,
        }
    except Exception:
        return empty
    finally:
        conn.close()