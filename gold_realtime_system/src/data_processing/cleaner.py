"""数据清洗：去重、缺失填充、异常值处理、时间序列对齐。"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """按 index 去重，保留最后一条。"""
    n0 = len(df)
    df = df[~df.index.duplicated(keep="last")]
    if len(df) < n0:
        logger.info("去重: %d -> %d", n0, len(df))
    return df


def fill_missing(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
    """缺失值填充：默认前向填充，再后向兜底。"""
    miss = df.isna().sum().sum()
    if miss > 0:
        df = df.ffill().bfill() if method == "ffill" else df.bfill().ffill()
        logger.info("填充缺失值: %d 个 (%s)", miss, method)
    return df


def detect_outliers_iqr(s: pd.Series, k: float = 3.0) -> pd.Series:
    """基于 IQR 的异常值检测（仅标记，不删）。"""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return (s < lo) | (s > hi)


def winsorize(df: pd.DataFrame, cols=None, k: float = 5.0) -> pd.DataFrame:
    """对极端异常值做缩尾，避免严重失真。"""
    cols = cols or [c for c in ["open", "high", "low", "close", "oil"]
                    if c in df.columns]
    out = df.copy()
    total = 0
    for c in cols:
        if c not in out.columns:
            continue
        mask = detect_outliers_iqr(out[c], k=k)
        if mask.any():
            lo, hi = out[c].quantile(0.001), out[c].quantile(0.999)
            out.loc[out[c] < lo, c] = lo
            out.loc[out[c] > hi, c] = hi
            total += int(mask.sum())
    if total:
        logger.info("缩尾异常值总计: %d", total)
    return out


def align_business_days(df: pd.DataFrame) -> pd.DataFrame:
    """按交易日 (B 频率) reindex 后前向填充，得到稳定时间轴。"""
    if df.empty:
        return df
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="B")
    df = df.reindex(full_idx).ffill()
    df.index.name = "date"
    return df


def clean_ohlcv(df: pd.DataFrame, align_bdays: bool = True) -> pd.DataFrame:
    """OHLCV 清洗主入口。"""
    df = remove_duplicates(df)
    df = fill_missing(df)
    df = winsorize(df)
    if align_bdays:
        df = align_business_days(df)
    df = fill_missing(df)
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """简易数据质量报告。"""
    return {
        "rows": len(df),
        "date_range": (str(df.index.min()), str(df.index.max())),
        "missing": df.isna().sum().to_dict(),
        "negative_prices": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
    }
