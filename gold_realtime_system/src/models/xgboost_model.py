"""XGBoost 多步预测：预测**对数收益率**而非绝对价格，避免树模型外推局限。"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import XGB_CFG
from src.data_processing.feature_engineering import build_features
from src.models.base import BaseModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


class XGBoostModel(BaseModel):
    """
    XGBoost 回归预测下一步对数收益率 r_{t+h} = log(P_{t+h}/P_t)
    再用 P_{t+h} = P_t * exp(r) 还原绝对价格。
    """
    name = "xgboost"

    def __init__(self, cfg=XGB_CFG, horizon: int = 1):
        super().__init__()
        self.cfg = cfg
        self.horizon = horizon
        self.model: Optional[xgb.XGBRegressor] = None
        self.feature_cols: list = []
        self.last_features: Optional[pd.DataFrame] = None
        self.last_close: Optional[float] = None

    # ---------- 特征构造 ----------
    def _make_lag_matrix(self, features: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
        base = features.copy()
        # 用收益率/指标的滞后，避免直接用绝对价格做特征
        cols = ["log_ret", "macd_hist", "rsi_14",
                "vol_5", "vol_20", "amplitude"]
        # 如果存在外部因子原油，把它的收益率也作为滞后特征
        if "oil_log_ret" in base.columns:
            cols.append("oil_log_ret")
        cols = [c for c in cols if c in base.columns]

        out = pd.DataFrame(index=base.index)
        for c in cols:
            for k in range(1, self.cfg.n_lag + 1):
                out[f"{c}_lag{k}"] = base[c].shift(k)

        # 当前指标 (尽量是相对量)
        for c in ["rsi_14", "macd_hist", "bb_width",
                  "corr_gold_oil_30", "oil_change_5"]:
            if c in base.columns:
                out[c] = base[c]
        # 价格相对均线偏离 (相对量)
        if {"close", "ma_20", "ma_60"}.issubset(base.columns):
            out["close_vs_ma20"] = base["close"] / base["ma_20"] - 1
            out["close_vs_ma60"] = base["close"] / base["ma_60"] - 1
        if {"ma_5", "ma_20"}.issubset(base.columns):
            out["ma5_vs_ma20"] = base["ma_5"] / base["ma_20"] - 1

        if with_target:
            future_close = base["close"].shift(-self.horizon)
            out["y"] = np.log(future_close / base["close"])
            out = out.dropna()
        else:
            out = out.dropna()
        return out

    # ---------- fit ----------
    def fit(self, df: pd.DataFrame, **kwargs) -> "XGBoostModel":
        if isinstance(df, pd.Series):
            df = df.to_frame("close")
            for c in ["open", "high", "low", "volume"]:
                if c not in df.columns:
                    df[c] = df["close"]
        feats = build_features(df)
        self.last_features = feats
        self.last_close = float(feats["close"].iloc[-1])

        sup = self._make_lag_matrix(feats, with_target=True)
        if sup.empty:
            raise ValueError("XGBoost 监督样本为空，数据量不足")

        y = sup.pop("y").values
        X = sup.values
        self.feature_cols = sup.columns.tolist()

        n = len(X)
        split = int(n * 0.85)
        X_tr, X_va = X[:split], X[split:]
        y_tr, y_va = y[:split], y[split:]

        self.model = xgb.XGBRegressor(
            n_estimators=self.cfg.n_estimators,
            learning_rate=self.cfg.learning_rate,
            max_depth=self.cfg.max_depth,
            subsample=self.cfg.subsample,
            colsample_bytree=self.cfg.colsample_bytree,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=self.cfg.early_stopping_rounds,
        )
        self.model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        self.is_fitted = True
        logger.info("XGBoost 训练完成 (目标=log return): n=%d, features=%d",
                    n, len(self.feature_cols))
        return self

    # ---------- predict ----------
    def predict(self, steps: int = 1, df: Optional[pd.DataFrame] = None) -> np.ndarray:
        """返回未来 steps 个绝对价格。"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        feats = build_features(df) if df is not None else self.last_features
        sup = self._make_lag_matrix(feats, with_target=False)
        cur_price = float(feats["close"].iloc[-1])
        if sup.empty:
            return np.array([cur_price] * steps)

        X_last = sup.iloc[[-1]].values
        # 模型输出 log return
        ret = float(self.model.predict(X_last)[0])
        # 多步：直接重复使用同一收益率（简化的多步外推）
        prices = []
        p = cur_price
        for _ in range(steps):
            p = p * np.exp(ret)
            prices.append(p)
        return np.asarray(prices)
