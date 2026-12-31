import io
import os
import sys
import time
from datetime import date, timedelta

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
import requests

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
BACKFILL_YEARS = 3  # Set to 4 if you want full 4Y coverage matching yFinance
SLEEP_SECONDS = 1.8  # Polite throttle so NSE does not drop connections

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
}


def get_nifty500_tickers() -> set[str]:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for fname in ("ind_nifty500list.csv", "MW-NIFTY-500.csv"):
        path = os.path.join(base_dir, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [str(c).strip() for c in df.columns]
            sym_col = next((c for c in df.columns if c.upper() in ("SYMBOL", "TICKER")), None)
            if sym_col:
                if "Series" in df.columns:
                    df = df[df["Series"].astype(str).str.strip().str.upper() != "RR"]
                return {str(s).strip().upper() for s in df[sym_col].dropna().tolist() if str(s).strip()}
    raise FileNotFoundError("Could not find ind_nifty500list.csv or MW-NIFTY-500.csv in this folder.")


def init_delivery_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS nse_delivery_daily (
                trade_date DATE NOT NULL,
                ticker VARCHAR(32) NOT NULL,
                ttl_trd_qty BIGINT,
                deliv_qty BIGINT,
                deliv_pct NUMERIC(6, 2),
                turnover_lacs NUMERIC(14, 2),
                PRIMARY KEY (trade_date, ticker)
            );
            CREATE INDEX IF NOT EXISTS idx_nse_deliv_ticker_date
                ON nse_delivery_daily (ticker, trade_date);
            """
        )
    conn.commit()


def fetch_delivery_csv(d: date, n500_set: set[str]) -> list[tuple]:
    ds = d.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ds}.csv"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
    except Exception as e:
        print(f"  [{d}] network error: {e}", flush=True)
        return []

    if r.status_code != 200 or "SYMBOL" not in r.text:
        return []

    df = pd.read_csv(io.StringIO(r.text), dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    required = ("SYMBOL", "SERIES", "DATE1", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER", "TURNOVER_LACS")
    if not all(col in df.columns for col in required):
        return []

    for col in required:
        df[col] = df[col].astype(str).str.strip()

    df = df[(df["SERIES"] == "EQ") & (df["SYMBOL"].isin(n500_set))].copy()
    if df.empty:
        return []

    df["trade_date"] = pd.to_datetime(df["DATE1"], format="%d-%b-%Y", errors="coerce").dt.date
    df = df[df["trade_date"] == d]
    if df.empty:
        return []

    for col in ("TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER", "TURNOVER_LACS"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["DELIV_QTY", "DELIV_PER"])
    return [
        (
            row.trade_date,
            row.SYMBOL,
            int(row.TTL_TRD_QNTY) if pd.notna(row.TTL_TRD_QNTY) else None,
            int(row.DELIV_QTY),
            round(float(row.DELIV_PER), 2),
            round(float(row.TURNOVER_LACS), 2) if pd.notna(row.TURNOVER_LACS) else None,
        )
        for row in df.itertuples(index=False)
    ]


def main():
    if not DATABASE_URL:
        print("Error: DATABASE_URL env var is not set.", flush=True)
        sys.exit(1)

    n500_set = get_nifty500_tickers()
    print(f"[delivery] Loaded {len(n500_set)} Nifty 500 tickers.", flush=True)

    conn = psycopg2.connect(DATABASE_URL)
    init_delivery_table(conn)

    # Fetch dates already saved so script is safely resumable
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT trade_date FROM nse_delivery_daily;")
        existing_dates = {r[0] for r in cur.fetchall()}

    end_date = date.today()
    start_date = end_date - timedelta(days=int(BACKFILL_YEARS * 365))

    # Build list of weekday dates to fetch
    if "--today-only" in sys.argv:
        target_dates = [end_date] if end_date.weekday() < 5 else []
    else:
        target_dates = []
        cur_d = start_date
        while cur_d <= end_date:
            if cur_d.weekday() < 5 and cur_d not in existing_dates:
                target_dates.append(cur_d)
            cur_d += timedelta(days=1)

    print(f"[delivery] {len(target_dates)} trading-day candidates to fetch...", flush=True)
    saved_days = 0
    for idx, d in enumerate(target_dates, start=1):
        rows = fetch_delivery_csv(d, n500_set)
        if rows:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO nse_delivery_daily
                        (trade_date, ticker, ttl_trd_qty, deliv_qty, deliv_pct, turnover_lacs)
                    VALUES %s
                    ON CONFLICT (trade_date, ticker) DO NOTHING;
                    """,
                    rows,
                )
            conn.commit()
            saved_days += 1
            if saved_days % 20 == 0 or idx == len(target_dates):
                print(f"[delivery] {idx}/{len(target_dates)} | saved {d} ({len(rows)} rows)", flush=True)
        time.sleep(SLEEP_SECONDS)

    conn.close()
    print(f"[delivery] Done. Newly ingested days: {saved_days}", flush=True)


if __name__ == "__main__":
    main()