"""特征工程：技术指标、滞后特征、收益率、波动率。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_CFG


# ---------- 基础技术指标 ----------
def sma(series: pd.Series, w: int) -> pd.Series:
    return series.rolling(w, min_periods=1).mean()


def ema(series: pd.Series, w: int) -> pd.Series:
    return series.ewm(span=w, adjust=False).mean()


def rsi(close: pd.Series, w: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(w, min_periods=1).mean()
    avg_loss = loss.rolling(w, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger(close: pd.Series, w: int = 20, n_std: float = 2.0):
    mid = sma(close, w)
    std = close.rolling(w, min_periods=1).std().fillna(0)
    upper = mid + n_std * std
    lower = mid - n_std * std
    return mid, upper, lower


def atr(df: pd.DataFrame, w: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(w, min_periods=1).mean()


# ---------- 收益率 / 波动率 ----------
def log_return(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).fillna(0)


def realized_vol(log_ret: pd.Series, w: int) -> pd.Series:
    """已实现波动率（窗口标准差，年化以 sqrt(252) 缩放）。"""
    return log_ret.rolling(w, min_periods=1).std() * np.sqrt(252)


# ---------- 主入口 ----------
def build_features(df: pd.DataFrame, cfg=FEATURE_CFG) -> pd.DataFrame:
    """根据 OHLCV (+可选 DXY/Oil) 构建完整特征矩阵。"""
    out = df.copy()
    close = out["close"]

    # 移动平均
    for w in cfg.ma_windows:
        out[f"ma_{w}"] = sma(close, w)
    for w in cfg.ema_windows:
        out[f"ema_{w}"] = ema(close, w)

    # RSI
    out[f"rsi_{cfg.rsi_window}"] = rsi(close, cfg.rsi_window)

    # MACD
    macd_line, signal_line, hist = macd(close)
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist

    # 布林带
    mid, up, lo = bollinger(close, cfg.bb_window, cfg.bb_std)
    out["bb_mid"] = mid
    out["bb_upper"] = up
    out["bb_lower"] = lo
    out["bb_width"] = (up - lo) / mid.replace(0, np.nan)

    # ATR
    out[f"atr_{cfg.atr_window}"] = atr(out, cfg.atr_window)

    # 收益率与波动率
    lr = log_return(close)
    out["log_ret"] = lr
    for w in cfg.vol_windows:
        out[f"vol_{w}"] = realized_vol(lr, w)

    # 日内振幅
    out["amplitude"] = (out["high"] - out["low"]) / out["open"].replace(0, np.nan)

    # ---------- 外部因子 (Oil) ----------
    if "oil" in out.columns:
        out["oil_log_ret"] = log_return(out["oil"])
        out["oil_ma_20"] = sma(out["oil"], 20)
        out["oil_change_5"] = out["oil"].pct_change(5).fillna(0)
        out["corr_gold_oil_30"] = lr.rolling(30, min_periods=10).corr(out["oil_log_ret"]).fillna(0)

    return out.bfill().fillna(0)


def make_supervised(features: pd.DataFrame,
                    target_col: str = "close",
                    n_lag: int = 20,
                    horizon: int = 1) -> pd.DataFrame:
    """
    构造监督学习样本：用过去 n_lag 步特征预测未来 horizon 步目标。
    返回扁平化矩阵 (适用于 XGBoost)。
    """
    df = features.copy()
    cols = [c for c in df.columns if c != "volume"]

    lagged = {}
    for c in cols:
        for k in range(1, n_lag + 1):
            lagged[f"{c}_lag{k}"] = df[c].shift(k)

    sup = pd.DataFrame(lagged, index=df.index)
    sup[f"y_{horizon}"] = df[target_col].shift(-horizon)
    return sup.dropna()
