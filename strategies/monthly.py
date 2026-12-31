# Monthly (1mo) strategy wrapper — runs existing untouched indicators.analyze_stock_df logic.

from typing import Any, Dict, Optional

import pandas as pd

from indicators import analyze_stock_df


def analyze_monthly(
    symbol: str,
    df: pd.DataFrame,
    min_score: int,
    market_trend: str,
    bench_ret_pct: float,
    strict_regime: bool,
    funnel: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Monthly (1mo) strategy wrapper — keeps existing untouched logic."""
    return analyze_stock_df(
        symbol=symbol,
        df=df,
        interval="1mo",
        min_score=min_score,
        market_trend=market_trend,
        bench_ret_pct=bench_ret_pct,
        strict_regime=strict_regime,
        funnel=funnel,
    )