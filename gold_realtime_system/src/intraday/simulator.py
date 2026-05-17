"""
极短期 (Intraday) 数据模拟与预测。

由于公开免费数据源大多只有日线，针对几分钟/几小时的预测，
本模块基于**日线数据校准的几何布朗运动 (GBM)** 合成分钟级 tick 序列：

    dS_t = mu * S_t * dt + sigma * S_t * dW_t

- mu, sigma 由历史日线对数收益估计后年化 → 拆到分钟尺度
- 在已有最新真实日线收盘价上向后/向前合成分钟 tick
- 用于演示 5min / 15min / 1h / 4h 预测模型的训练和评估

**注意**：合成数据仅用于演示极短期建模框架。
真实生产场景应接入交易所的 tick 流 (如 OKX/Binance/Coinbase 等支持 BTCUSD/XAUUSD)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------- 校准 ----------
@dataclass
class GBMParams:
    mu_daily: float       # 日均对数收益
    sigma_daily: float    # 日 σ
    last_price: float     # 最近真实收盘价
    last_date: pd.Timestamp


def calibrate_from_daily(close: pd.Series, lookback: int = 252) -> GBMParams:
    """从日线收盘估算 GBM 参数。lookback ≈ 1 个交易年。"""
    s = close.tail(lookback).astype(float)
    log_ret = np.log(s / s.shift(1)).dropna()
    return GBMParams(
        mu_daily=float(log_ret.mean()),
        sigma_daily=float(log_ret.std()),
        last_price=float(s.iloc[-1]),
        last_date=s.index[-1],
    )


# ---------- 合成 tick ----------
def simulate_minutes(params: GBMParams,
                     minutes: int = 60 * 24 * 5,
                     freq_str: str = "1min",
                     start_time: Optional[pd.Timestamp] = None,
                     seed: Optional[int] = 42) -> pd.DataFrame:
    """
    生成 minutes 个 GBM 步长的合成 OHLC 序列。
    - minutes: 模拟多少分钟的 tick
    - freq_str: pandas 频率字符串 (1min / 5min / 15min / 1H / 4H)
    """
    if seed is not None:
        np.random.seed(seed)

    minutes_per_day = 60 * 24
    dt = 1.0 / minutes_per_day                          # 1 分钟 = 1/1440 日
    mu = params.mu_daily
    sigma = params.sigma_daily

    drift = (mu - 0.5 * sigma ** 2) * dt
    diff = sigma * np.sqrt(dt)

    z = np.random.randn(minutes)
    log_ret = drift + diff * z
    log_price = np.log(params.last_price) + np.cumsum(log_ret)
    price = np.exp(log_price)

    if start_time is None:
        start_time = params.last_date + pd.Timedelta(minutes=1)
    idx = pd.date_range(start_time, periods=minutes, freq="1min")
    s = pd.Series(price, index=idx, name="price")

    # 重采样到目标频率，得到 OHLC + volume(伪)
    rs = s.resample(freq_str).agg(["first", "max", "min", "last"])
    rs.columns = ["open", "high", "low", "close"]
    rs["volume"] = 0
    rs.dropna(inplace=True)
    return rs


def simulate_history(params: GBMParams,
                     bars: int = 2000,
                     freq_str: str = "5min",
                     end_time: Optional[pd.Timestamp] = None,
                     seed: Optional[int] = 7) -> pd.DataFrame:
    """
    生成 **历史方向** 的合成 OHLC，用于训练/回测极短期模型。
    返回 bars 根 K 线，截止到 end_time (默认: now)。
    """
    if seed is not None:
        np.random.seed(seed)

    if end_time is None:
        end_time = pd.Timestamp.utcnow().tz_localize(None).floor("min")

    freq = pd.Timedelta(freq_str.replace("min", "min").replace("H", "h"))
    if freq.seconds == 0 and freq.days == 0:
        freq = pd.Timedelta(minutes=5)
    minutes_each = max(1, freq.seconds // 60 + freq.days * 24 * 60)

    dt = minutes_each / (60.0 * 24.0)
    mu = params.mu_daily
    sigma = params.sigma_daily
    drift = (mu - 0.5 * sigma ** 2) * dt
    diff = sigma * np.sqrt(dt)

    # 倒推：从 last_price 向前生成 bars 根
    z = np.random.randn(bars)
    log_ret = drift + diff * z
    # 累计回到过去 (从右到左)
    log_price = np.log(params.last_price) - np.cumsum(log_ret[::-1])[::-1]
    close = np.exp(log_price)

    # 简易 OHLC: open = 上一根 close; high/low = close ± 半个 step 的范围
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    rng = sigma * np.sqrt(dt) * close * 0.5
    high = np.maximum(open_, close) + np.abs(np.random.randn(bars)) * rng
    low = np.minimum(open_, close) - np.abs(np.random.randn(bars)) * rng

    end = end_time
    idx = pd.date_range(end=end, periods=bars, freq=freq_str)
    df = pd.DataFrame({
        "open":   open_,
        "high":   high,
        "low":    low,
        "close":  close,
        "volume": 0,
    }, index=idx)
    return df


# ---------- 公共入口 ----------
def make_intraday_dataset(daily_close: pd.Series,
                          freq_str: str = "5min",
                          bars: int = 2000) -> pd.DataFrame:
    """从日线生成可训练的 intraday OHLC。"""
    p = calibrate_from_daily(daily_close)
    df = simulate_history(p, bars=bars, freq_str=freq_str)
    logger.info("Intraday 数据合成: freq=%s, bars=%d, 价区间 [%.2f, %.2f]",
                freq_str, len(df), df["close"].min(), df["close"].max())
    return df
