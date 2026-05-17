"""ARIMA / SARIMA：优先 pmdarima.auto_arima，缺失时回退 statsmodels grid。"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import ARIMA_CFG
from src.models.base import BaseModel
from src.utils.logger import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

try:
    import pmdarima as pm
    _HAS_PMDARIMA = True
except Exception:
    _HAS_PMDARIMA = False
    logger.info("pmdarima 不可用，将使用 statsmodels grid search")

from statsmodels.tsa.statespace.sarimax import SARIMAX


class ARIMAModel(BaseModel):
    name = "arima"

    def __init__(self, cfg=ARIMA_CFG):
        super().__init__()
        self.cfg = cfg
        self.model = None
        self.last_train_value: Optional[float] = None
        self.order: Tuple[int, int, int] = (1, 1, 1)
        self.seasonal_order = (0, 0, 0, 0)

    # ---------- 自动定阶 ----------
    def _auto_order(self, series: pd.Series):
        if _HAS_PMDARIMA:
            m = pm.auto_arima(series,
                              seasonal=self.cfg.seasonal,
                              m=self.cfg.m if self.cfg.seasonal else 1,
                              max_p=self.cfg.max_p,
                              max_q=self.cfg.max_q,
                              max_d=self.cfg.max_d,
                              information_criterion=self.cfg.information_criterion,
                              suppress_warnings=True,
                              error_action="ignore",
                              stepwise=True)
            order = m.order
            seasonal_order = getattr(m, "seasonal_order", (0, 0, 0, 0))
            return order, seasonal_order
        # fallback: 简易 grid search by AIC
        best_aic = np.inf
        best_order = (1, 1, 1)
        for p in range(self.cfg.max_p + 1):
            for q in range(self.cfg.max_q + 1):
                for d in range(self.cfg.max_d + 1):
                    try:
                        m = SARIMAX(series, order=(p, d, q),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False).fit(disp=False)
                        if m.aic < best_aic:
                            best_aic = m.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue
        return best_order, (0, 0, 0, 0)

    # ---------- fit ----------
    def fit(self, series: pd.Series, **kwargs) -> "ARIMAModel":
        series = series.astype(float).dropna()
        self.last_train_value = float(series.iloc[-1])
        try:
            self.order, self.seasonal_order = self._auto_order(series)
            logger.info("ARIMA order=%s seasonal_order=%s", self.order, self.seasonal_order)
            self.model = SARIMAX(series,
                                 order=self.order,
                                 seasonal_order=self.seasonal_order,
                                 enforce_stationarity=False,
                                 enforce_invertibility=False).fit(disp=False)
            self.is_fitted = True
        except Exception as e:
            logger.error("ARIMA 拟合失败: %s; 使用 (1,1,1) 兜底", e)
            self.order = (1, 1, 1)
            self.model = SARIMAX(series, order=(1, 1, 1)).fit(disp=False)
            self.is_fitted = True
        return self

    # ---------- predict ----------
    def predict(self, steps: int = 1) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        fc = self.model.get_forecast(steps=steps)
        return np.asarray(fc.predicted_mean)

    def predict_with_ci(self, steps: int = 1, alpha: float = 0.05):
        fc = self.model.get_forecast(steps=steps)
        mean = np.asarray(fc.predicted_mean)
        ci = fc.conf_int(alpha=alpha).values
        return mean, ci[:, 0], ci[:, 1]
