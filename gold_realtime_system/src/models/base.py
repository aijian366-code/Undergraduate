"""模型抽象基类：所有预测模型实现统一接口。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR


class BaseModel(ABC):
    name: str = "base"

    def __init__(self):
        self.is_fitted: bool = False
        self.history: list = []

    @abstractmethod
    def fit(self, series: pd.Series, **kwargs) -> "BaseModel":
        ...

    @abstractmethod
    def predict(self, steps: int = 1) -> np.ndarray:
        ...

    def predict_with_ci(self, steps: int = 1, alpha: float = 0.05):
        """默认无置信区间，子类可覆盖。"""
        pred = self.predict(steps)
        return pred, None, None

    # ----------- 持久化 -----------
    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path else MODELS_DIR / f"{self.name}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseModel":
        return joblib.load(path)
