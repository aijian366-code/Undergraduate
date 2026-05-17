"""
历史数据回放模拟器：把 CSV 历史按时间顺序"放出来"，模拟实时数据流。
- Streamlit 端通过 session_state 维护当前进度索引
- 支持倍速 (speed_x) 和起点设置
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.config import DEFAULT_REPLAY_SPEED
from src.data_collection.csv_loader import load_xau_csv
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ReplaySimulator:
    """
    历史回放：每次 step() 推进一定数量行；
    上层定时器 (st_autorefresh) 决定推进频率，speed_x 控制每次推进步长。
    """
    df: pd.DataFrame = field(default_factory=load_xau_csv)
    start_index: int = 0
    speed_x: float = DEFAULT_REPLAY_SPEED
    cursor: int = 0

    def __post_init__(self):
        self.cursor = max(0, min(self.start_index, len(self.df) - 1))

    @property
    def total(self) -> int:
        return len(self.df)

    @property
    def progress(self) -> float:
        return self.cursor / max(1, self.total - 1)

    def reset(self, start: int = 0):
        self.cursor = start

    def current_window(self, lookback: int = 200) -> pd.DataFrame:
        """返回截止到当前 cursor 的回顾窗口（用于绘图）。"""
        end = max(1, self.cursor + 1)
        start = max(0, end - lookback)
        return self.df.iloc[start:end].copy()

    def all_so_far(self) -> pd.DataFrame:
        """返回从开头到当前位置的全部数据（用于训练/分析）。"""
        return self.df.iloc[: self.cursor + 1].copy()

    def step(self) -> pd.Series:
        """前进 speed_x 步，返回当前 K 线。"""
        step_n = max(1, int(self.speed_x))
        self.cursor = min(self.cursor + step_n, self.total - 1)
        return self.df.iloc[self.cursor]

    def is_finished(self) -> bool:
        return self.cursor >= self.total - 1
