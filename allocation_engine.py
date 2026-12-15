import numpy as np
import pandas as pd


def compute_regime_allocation(constituent_df: pd.DataFrame, total_equity: float) -> dict:
    """
    Computes target portfolio deployment (up to 100% / 98.5% net of friction buffer)
    from constituent breadth and trend alignment.

    constituent_df columns required on the signal date:
      ['symbol', 'close', 'ema_20', 'sma_50', 'turnover_20d_cr']
    """
    if constituent_df.empty or total_equity <= 0:
        return {
            "regime": "NO_DATA",
            "breadth_above_50sma": 0.0,
            "breadth_above_20ema": 0.0,
            "exposure": 0.0,
            "exposure_pct": 0.0,
            "max_positions": 0,
            "deployable_capital": 0.0,
            "slot_capital": 0.0,
        }

    valid = constituent_df.dropna(subset=["close", "ema_20", "sma_50"]).copy()
    if valid.empty:
        return {
            "regime": "NO_DATA",
            "breadth_above_50sma": 0.0,
            "breadth_above_20ema": 0.0,
            "exposure": 0.0,
            "exposure_pct": 0.0,
            "max_positions": 0,
            "deployable_capital": 0.0,
            "slot_capital": 0.0,
        }

    above_50 = float((valid["close"] > valid["sma_50"]).mean() * 100.0)
    above_20 = float((valid["close"] > valid["ema_20"]).mean() * 100.0)

    # Strong regime -> up to 100% deployment (98.5% leaves a 1.5% buffer for charges/slippage)
    if above_50 >= 60.0 and above_20 >= 55.0:
        regime = "STRONG_BULL"
        exposure = 0.985
        max_positions = 16
    elif above_50 >= 45.0:
        regime = "MODERATE_UPTREND"
        exposure = 0.70
        max_positions = 14
    elif above_50 >= 30.0:
        regime = "CHOPPY"
        exposure = 0.35
        max_positions = 7
    else:
        regime = "RISK_OFF"
        exposure = 0.0
        max_positions = 0

    deployable_capital = round(total_equity * exposure, 2)
    slot_capital = round(deployable_capital / max_positions, 2) if max_positions > 0 else 0.0

    return {
        "regime": regime,
        "breadth_above_50sma": round(above_50, 2),
        "breadth_above_20ema": round(above_20, 2),
        "exposure": exposure,
        "exposure_pct": round(exposure * 100.0, 1),
        "max_positions": max_positions,
        "deployable_capital": deployable_capital,
        "slot_capital": slot_capital,
    }
