from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# --- Timeframe & Lookback Settings ---
PERIOD_MAP = {"1d": "2y", "1wk": "5y", "1mo": "max"}
MIN_BARS_MAP = {"1d": 205, "1wk": 60, "1mo": 30}
RS_LOOKBACK_MAP = {"1d": 60, "1wk": 13, "1mo": 6}
EMA50_SLOPE_LOOKBACK_MAP = {"1d": 20, "1wk": 8, "1mo": 3}

# --- Cache TTLs (seconds) ---
SCAN_CACHE_TTL = 900       # 15 minutes
LIQUID_CACHE_TTL = 86400   # 24 hours

# --- Performance / Threading ---
PREFILTER_CHUNK_SIZE = 150
PREFILTER_WORKERS = 2
PREFILTER_MIN_PRICE = 100.0
PREFILTER_MIN_TURNOVER_CR = 1.0

SCAN_CHUNK_SIZE = 100
SCAN_WORKERS = 3
DEFAULT_SCAN_LIMIT = None  # None = scan all NSE EQ stocks from EQUITY_L.csv

# --- Strategy / Option A Safety Rules ---
MIN_PRICE = 100.0
MIN_TURNOVER_CR_MAP = {"1d": 10.0, "1wk": 40.0, "1mo": 150.0}
DEFAULT_MIN_SCORE = 55
MAX_RANGE_PCT = 15.0
VCP_MIN_RVOL = 1.2
PULLBACK_MIN_RVOL = 1.05
EMA_PROXIMITY_PCT = 0.025  # 2.5%

# --- Additional Pattern Thresholds ---
HIGH_52W_PROXIMITY_PCT = 0.02   # Within 2% of 52-week / 252-bar high
HIGH_52W_MIN_RVOL = 1.25
POCKET_PIVOT_LOOKBACK = 10      # Must beat highest down-day volume in last 10 bars

# --- Fallback Universe ---
DEFAULT_UNIVERSE = [
    "ANGELONE.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS", "TATAPOWER.NS",
    "HCLTECH.NS", "FEDERALBNK.NS", "BEL.NS", "LT.NS", "SUNPHARMA.NS",
    "DRREDDY.NS", "MARUTI.NS", "M&M.NS", "BAJFINANCE.NS", "BHARTIARTL.NS",
]
# --- Individual Ticker Lookup Shortcuts ---
COMMODITY_MAP = {
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "CRUDE": "CL=F",
    "OIL": "CL=F",
    "NATGAS": "NG=F",
    "COPPER": "HG=F",
}