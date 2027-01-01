from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# --- Timeframe & Lookback Settings ---
PERIOD_MAP = {"1d": "2y", "1wk": "5y", "1mo": "10y"}  # 10y avoids giant DataFrames on 1mo
MIN_BARS_MAP = {"1d": 205, "1wk": 60, "1mo": 30}
RS_LOOKBACK_MAP = {"1d": 60, "1wk": 13, "1mo": 6}
EMA50_SLOPE_LOOKBACK_MAP = {"1d": 20, "1wk": 8, "1mo": 3}
ROC_LOOKBACK_MAP = {"1d": 125, "1wk": 26, "1mo": 6}  # ~6-month momentum

MAX_NIFTY_EXT_ATR = 2.5
BT_MIN_RVOL = 1.2
CATASTROPHE_SL_PCT = 0.12

# --- Cache TTLs (seconds) ---
SCAN_CACHE_TTL = 900           # 15 minutes
LIQUID_CACHE_TTL = 86400       # 24 hours
FUNDAMENTAL_CACHE_TTL = 86400  # 24 hours

# --- Auto-Scan Schedule (IST, Mon–Fri only) ---
AUTO_SCAN_SLOTS_IST = [
    (7, 0),    # 07:00 AM - Pre-market baseline refresh
    (10, 0),   # 10:00 AM - Post-open settle
    (12, 0),   # 12:00 PM - Midday momentum
    (14, 0),   # 02:00 PM - Afternoon confirmation
    (15, 10),  # 03:10 PM - Final live entry scan (before 03:30 PM close)
    (18, 0),   # 06:00 PM - Post-close confirmed daily candle
]

# Add NSE holidays in YYYY-MM-DD format
NSE_HOLIDAYS = {
    "2027-01-26",  # Republic Day
}

# --- Performance / Threading (Tuned for Render 512MB RAM) ---
PREFILTER_PERIOD = "6mo"
PREFILTER_CHUNK_SIZE = 50
PREFILTER_WORKERS = 1
PREFILTER_MIN_PRICE = 100.0
PREFILTER_MIN_TURNOVER_CR = 1.0
PREFILTER_HTF_MIN_PRICE = 50.0
PREFILTER_HTF_MIN_TURNOVER_CR = 0.5

SCAN_CHUNK_SIZE = 40
SCAN_WORKERS = 1
DEFAULT_SCAN_LIMIT = None  # None = scan all NSE EQ stocks from EQUITY_L.csv

# --- Strategy / Option A Safety Rules ---
MIN_PRICE = 100.0
MIN_TURNOVER_CR_MAP = {"1d": 10.0, "1wk": 40.0, "1mo": 150.0}
DEFAULT_MIN_SCORE = 90         # Strictly ultra-high-conviction setups only
MAX_RANGE_PCT = 15.0
VCP_MIN_RVOL = 1.2
PULLBACK_MIN_RVOL = 1.05
EMA_PROXIMITY_PCT = 0.025  # 2.5%

# --- Additional Pattern Thresholds ---
HIGH_52W_PROXIMITY_PCT = 0.02   # Within 2% of 52-week / 252-bar high
HIGH_52W_MIN_RVOL = 1.25
POCKET_PIVOT_LOOKBACK = 10      # Must beat highest down-day volume in last 10 bars

# --- Multibagger Technical & Fundamental Filters ---
MB_MIN_ADX = 25.0               # Strong trending regime
MB_MIN_ROC_PCT = 30.0           # >= +30% 6-month momentum
MB_MAX_MCAP_CR = 30000.0        # Small & Mid-Cap runway (< ₹30,000 Cr)
MB_MIN_ROE_PCT = 15.0           # Return on Equity >= 15%
MB_MIN_REV_GROWTH_PCT = 15.0    # YoY Revenue / Profit Growth >= 15%
MB_MAX_DEBT_TO_EQUITY = 60.0    # yfinance reports D/E as % (60 = 0.60x)

# --- Individual Ticker Lookup Shortcuts ---
COMMODITY_MAP = {
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "CRUDE": "CL=F",
    "OIL": "CL=F",
    "NATGAS": "NG=F",
    "COPPER": "HG=F",
}

# --- Fallback Universe ---
DEFAULT_UNIVERSE = [
    "ANGELONE.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS", "TATAPOWER.NS",
    "HCLTECH.NS", "FEDERALBNK.NS", "BEL.NS", "LT.NS", "SUNPHARMA.NS",
    "DRREDDY.NS", "MARUTI.NS", "M&M.NS", "BAJFINANCE.NS", "BHARTIARTL.NS",
]