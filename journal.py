import os
from datetime import datetime
from typing import Any, Dict, List

import psycopg2
from psycopg2.extras import RealDictCursor

import config

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
ESTIMATED_ROUNDTRIP_COST_PCT = 0.30  # Brokerage, STT, stamp duty, slippage
MAX_HOLD_DAYS = {"1d": 30, "1wk": 84, "1mo": 180}


def _get_conn():
    if not DATABASE_URL:
        return None
    return psycopg2.connect(DATABASE_URL)


def init_db() -> bool:
    """Auto-creates the signal_journal table on startup if it doesn't exist."""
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
                    opened_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    exit_price NUMERIC(12, 2),
                    exit_at TIMESTAMPTZ,
                    pnl_pct NUMERIC(8, 2)
                );
                ALTER TABLE signal_journal
                    ADD COLUMN IF NOT EXISTS max_high NUMERIC(12, 2);
                ALTER TABLE signal_journal
                    ADD COLUMN IF NOT EXISTS max_gain_pct NUMERIC(8, 2);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_open_signal
                ON signal_journal (ticker, timeframe)
                WHERE status = 'OPEN';
                """
            )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        return False
    finally:
        conn.close()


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
                cur.execute(
                    """
                    INSERT INTO signal_journal
                        (ticker, timeframe, status, score, signals, entry, sl, t1, t1_source, ema20, max_high, max_gain_pct)
                    VALUES (%s, %s, 'OPEN', %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (ticker, timeframe) WHERE status = 'OPEN' DO NOTHING;
                    """,
                    (
                        s["ticker"],
                        s.get("timeframe", "1d"),
                        int(s["score"]),
                        signals_str,
                        entry_val,
                        float(s["sl"]),
                        float(s["t1"]),
                        str(s.get("t1_source", "")),
                        float(s.get("ema20", 0.0)),
                        round(entry_val, 2),
                        0.0,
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
    Checks all OPEN trades against latest LTPs, tracks peak favorable high (MFE),
    and closes them on SL_HIT, T1_HIT, or TIME_EXIT.
    """
    if not price_map or not DATABASE_URL:
        return 0
    conn = _get_conn()
    if conn is None:
        return 0
    closed = 0
    now_ist = datetime.now(config.IST)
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
                sl = float(r["sl"])
                t1 = float(r["t1"])
                tf = r["timeframe"]
                opened_at = r["opened_at"]
                age_days = (now_ist - opened_at).days if opened_at else 0

                prev_high = float(r["max_high"]) if r.get("max_high") is not None else entry
                cur_high = round(max(prev_high, ltp), 2)
                max_gain_pct = round(((cur_high - entry) / entry) * 100.0, 2) if entry > 0 else 0.0
                made_new_high = (r.get("max_high") is None) or (cur_high > prev_high)

                new_status = None
                if ltp <= sl:
                    new_status = "SL_HIT"
                elif ltp >= t1:
                    new_status = "T1_HIT"
                elif age_days >= MAX_HOLD_DAYS.get(tf, 20):
                    new_status = "TIME_EXIT"

                if new_status:
                    raw_pnl = ((ltp - entry) / entry) * 100.0 if entry > 0 else 0.0
                    net_pnl = round(raw_pnl - ESTIMATED_ROUNDTRIP_COST_PCT, 2)
                    cur.execute(
                        """
                        UPDATE signal_journal
                        SET status = %s, exit_price = %s, exit_at = NOW(), pnl_pct = %s,
                            max_high = %s, max_gain_pct = %s
                        WHERE id = %s;
                        """,
                        (new_status, round(ltp, 2), net_pnl, cur_high, max_gain_pct, r["id"]),
                    )
                    closed += 1
                elif made_new_high:
                    cur.execute(
                        """
                        UPDATE signal_journal
                        SET max_high = %s, max_gain_pct = %s
                        WHERE id = %s;
                        """,
                        (cur_high, max_gain_pct, r["id"]),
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
            for k in ("entry", "sl", "t1", "ema20", "max_high", "max_gain_pct", "exit_price", "pnl_pct"):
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