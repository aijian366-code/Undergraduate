"""加载本地 XAU CSV：分号分隔。
原版 6 列: Date;Open;High;Low;Close;Volume
新版 7 列: date;open;high;low;close;volume;oil
两种格式自动兼容。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.config import RAW_CSV
from src.utils.logger import get_logger

logger = get_logger(__name__)

CORE_COLS = ["open", "high", "low", "close", "volume"]
EXTRA_COLS = ["oil"]


def load_xau_csv(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    读取并解析 XAU 日线 CSV (兼容旧的 6 列 / 新的 7 列含 oil)。

    Returns
    -------
    pd.DataFrame
        index = DatetimeIndex (date)
        columns = open, high, low, close, volume [, oil]
    """
    p = Path(path) if path else RAW_CSV
    if not p.exists():
        raise FileNotFoundError(f"原始 CSV 不存在: {p}")

    df = pd.read_csv(p, sep=";")
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df.columns:
        raise ValueError(f"CSV 缺少 date 列, 实际列: {df.columns.tolist()}")

    df["date"] = pd.to_datetime(df["date"], format="%Y.%m.%d %H:%M", errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()

    # 丢弃旧版本残留的 dxy 列 (历史遗留)
    if "dxy" in df.columns:
        df = df.drop(columns=["dxy"])

    cols_present = [c for c in CORE_COLS + EXTRA_COLS if c in df.columns]
    for c in cols_present:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    has_oil = "oil" in df.columns
    logger.info("加载 XAU CSV 完成: %s 行, 日期 %s ~ %s, 含 oil=%s",
                len(df), df.index.min(), df.index.max(), has_oil)
    return df[cols_present]


if __name__ == "__main__":
    d = load_xau_csv()
    print(d.tail())
    print(d.describe())
