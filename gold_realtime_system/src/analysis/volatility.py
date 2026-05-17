"""波动率分析：日内 / 滚动 / 年化波动率。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def intraday_amplitude(df: pd.DataFrame) -> pd.Series:
    """日内振幅 = (high - low) / open"""
    return ((df["high"] - df["low"]) / df["open"].replace(0, np.nan)).fillna(0)


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).fillna(0)


def rolling_volatility(close: pd.Series, window: int = 20,
                       annualize: bool = True) -> pd.Series:
    """已实现波动率 (滚动 std)。年化系数=sqrt(252)。"""
    lr = log_returns(close)
    vol = lr.rolling(window, min_periods=2).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol.fillna(0)


def realtime_volatility(close: pd.Series, lookback: int = 5) -> float:
    """实时短期波动率：最近 lookback 个收益的 std (年化)。"""
    if len(close) < 2:
        return 0.0
    lr = np.log(close / close.shift(1)).dropna()
    if lr.empty:
        return 0.0
    tail = lr.iloc[-lookback:]
    return float(tail.std() * np.sqrt(252))


def vol_quantile(rolling_vol: pd.Series, q: float = 0.95) -> float:
    """历史波动率分位数 (用于风险阈值)。"""
    return float(rolling_vol.quantile(q))


def vol_regime(rolling_vol: pd.Series, q: float = 0.95) -> pd.Series:
    """标记波动率高位区间 (1=高波动, 0=正常)。"""
    th = vol_quantile(rolling_vol, q)
    return (rolling_vol >= th).astype(int)
