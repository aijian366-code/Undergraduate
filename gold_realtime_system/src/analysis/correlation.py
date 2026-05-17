"""关联分析：滚动相关系数、事件冲击。"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.config import RISK_CFG


def align_series(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """按公共日期对齐两个序列。"""
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return df


def rolling_correlation(price: pd.Series, factor: pd.Series,
                        window: int = RISK_CFG.rolling_corr_window) -> pd.Series:
    """对收益率做滚动相关系数 (Pearson)。"""
    df = align_series(price, factor)
    if df.empty:
        return pd.Series(dtype=float)
    ra = np.log(df["a"] / df["a"].shift(1))
    rb = np.log(df["b"] / df["b"].shift(1))
    return ra.rolling(window, min_periods=max(2, window // 2)).corr(rb).dropna()


def correlation_matrix(series_dict: Dict[str, pd.Series],
                       use_returns: bool = True) -> pd.DataFrame:
    """多因子相关矩阵。"""
    df = pd.concat({k: v for k, v in series_dict.items()}, axis=1).dropna()
    if use_returns:
        df = np.log(df / df.shift(1)).dropna()
    return df.corr()


def event_impact(price: pd.Series, event_date: pd.Timestamp,
                 window: int = 5) -> dict:
    """
    事件冲击分析：返回事件前后 [window] 天累计收益。
    用于"重大事件即时响应"分析。
    """
    if event_date not in price.index:
        loc = price.index.searchsorted(event_date)
        if loc >= len(price):
            return {}
        event_date = price.index[loc]

    idx = price.index.get_loc(event_date)
    pre = price.iloc[max(0, idx - window): idx]
    post = price.iloc[idx: min(len(price), idx + window + 1)]
    if pre.empty or post.empty:
        return {}
    pre_ret = (pre.iloc[-1] / pre.iloc[0] - 1) if len(pre) > 1 else 0.0
    post_ret = (post.iloc[-1] / post.iloc[0] - 1) if len(post) > 1 else 0.0
    return {
        "event_date": str(event_date.date()),
        "pre_return_%": float(pre_ret * 100),
        "post_return_%": float(post_ret * 100),
        "shock_%": float((post_ret - pre_ret) * 100),
    }
