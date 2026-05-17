"""峰谷识别：基于 scipy.signal.find_peaks。"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def detect_peaks(price: pd.Series,
                 distance: int = 5,
                 prominence: float = None) -> Tuple[pd.Series, pd.Series]:
    """
    返回 (peaks, troughs)：DatetimeIndex -> 价格。
    distance: 两个峰之间的最小间隔
    prominence: 峰显著度 (默认 = std)
    """
    arr = price.values.astype(float)
    if prominence is None:
        prominence = float(np.std(arr)) * 0.5

    peaks, _ = find_peaks(arr, distance=distance, prominence=prominence)
    troughs, _ = find_peaks(-arr, distance=distance, prominence=prominence)

    peak_s = pd.Series(arr[peaks], index=price.index[peaks])
    trough_s = pd.Series(arr[troughs], index=price.index[troughs])
    return peak_s, trough_s


def recent_extremes(price: pd.Series, lookback: int = 60) -> dict:
    """近 N 天的最高 / 最低点。"""
    tail = price.iloc[-lookback:]
    if tail.empty:
        return {}
    hi_idx = tail.idxmax()
    lo_idx = tail.idxmin()
    return {
        "high_value": float(tail.max()),
        "high_date": str(hi_idx.date()) if hasattr(hi_idx, "date") else str(hi_idx),
        "low_value": float(tail.min()),
        "low_date": str(lo_idx.date()) if hasattr(lo_idx, "date") else str(lo_idx),
        "current": float(price.iloc[-1]),
        "from_high_pct": float((price.iloc[-1] / tail.max() - 1) * 100),
        "from_low_pct": float((price.iloc[-1] / tail.min() - 1) * 100),
    }
