"""
极短期 (intraday) 快速预测模型：Ridge / Naive / EMA-趋势 / 轻量 LSTM。

设计目标
--------
- 训练秒级完成，推理毫秒级
- 支持 5min / 15min / 1H / 4H 等多种 K 线频率
- 都返回点估计 + 置信区间 (基于历史残差分位数)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


# ---------- 通用：滞后特征 ----------
def _lag_matrix(close: np.ndarray, n_lag: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """构造滞后特征：(n_samples, n_lag) -> y_{t+1} 的对数收益。"""
    log_ret = np.diff(np.log(close))
    if len(log_ret) <= n_lag + 1:
        return np.empty((0, n_lag)), np.empty(0)
    X, y = [], []
    for i in range(n_lag, len(log_ret)):
        X.append(log_ret[i - n_lag: i])
        y.append(log_ret[i])
    return np.asarray(X), np.asarray(y)


# ---------- 模型 1: Naive (随机游走基准) ----------
class NaiveModel:
    name = "Naive"

    def fit(self, close: np.ndarray):
        self.last_price = float(close[-1])
        self.last_close_history = close.copy()
        return self

    def predict(self, steps: int = 1) -> np.ndarray:
        return np.full(steps, self.last_price, dtype=float)

    def residual_std(self) -> float:
        # 使用历史 1 步收益 std 作为残差 std
        if len(self.last_close_history) < 3:
            return self.last_price * 0.001
        lr = np.diff(np.log(self.last_close_history))
        return float(np.std(lr) * self.last_price)


# ---------- 模型 2: EMA 趋势 ----------
class EMAModel:
    """
    用快/慢 EMA 估计当前漂移 (µ)，按 µ 滚动外推。
    """
    name = "EMA-Trend"

    def __init__(self, fast: int = 5, slow: int = 20):
        self.fast = fast
        self.slow = slow

    def fit(self, close: np.ndarray):
        self.history = close.copy()
        self.last_price = float(close[-1])
        s = pd.Series(close)
        ema_f = s.ewm(span=self.fast, adjust=False).mean()
        ema_s = s.ewm(span=self.slow, adjust=False).mean()
        # 当前漂移：每步对数收益期望
        self.mu = float(np.log(ema_f.iloc[-1] / ema_s.iloc[-1])) / max(self.slow, 1)
        # 残差: 历史价格与 EMA 短线偏差
        diff = (s - ema_f).iloc[-min(60, len(s)):]
        self._resid_std = float(diff.std()) if len(diff) > 1 else self.last_price * 0.001
        return self

    def predict(self, steps: int = 1) -> np.ndarray:
        out = []
        p = self.last_price
        for _ in range(steps):
            p = p * float(np.exp(self.mu))
            out.append(p)
        return np.asarray(out)

    def residual_std(self) -> float:
        return self._resid_std


# ---------- 模型 3: Ridge (滞后回归) ----------
class RidgeModel:
    name = "Ridge"

    def __init__(self, n_lag: int = 30, alpha: float = 1.0):
        self.n_lag = n_lag
        self.alpha = alpha
        self.model: Optional[Ridge] = None
        self.last_price: float = 0.0
        self.last_window: Optional[np.ndarray] = None
        self._resid_std: float = 0.0

    def fit(self, close: np.ndarray):
        X, y = _lag_matrix(close, self.n_lag)
        if len(X) == 0:
            raise ValueError("Ridge 数据不足")
        self.model = Ridge(alpha=self.alpha, random_state=42)
        self.model.fit(X, y)
        # 校准残差 std (in-sample)
        pred = self.model.predict(X)
        self._resid_std = float(np.std(y - pred))
        # 缓存最新窗口和价格用于推理
        log_ret = np.diff(np.log(close))
        self.last_window = log_ret[-self.n_lag:].copy()
        self.last_price = float(close[-1])
        return self

    def predict(self, steps: int = 1) -> np.ndarray:
        out = []
        win = self.last_window.copy()
        p = self.last_price
        for _ in range(steps):
            r = float(self.model.predict(win.reshape(1, -1))[0])
            p = p * float(np.exp(r))
            out.append(p)
            win = np.concatenate([win[1:], [r]])
        return np.asarray(out)

    def residual_std(self) -> float:
        # 转换为价格单位
        return self._resid_std * self.last_price


# ---------- 通用：带 CI 的预测 ----------
def predict_with_ci(model, steps: int = 1,
                    z: float = 1.96) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    返回 (点预测, 下界, 上界)。
    上下界基于残差标准差 × √step × z (近似 GBM)。
    """
    pt = model.predict(steps)
    sigma = model.residual_std()
    lo = pt.copy()
    hi = pt.copy()
    for i in range(steps):
        band = z * sigma * np.sqrt(i + 1)
        lo[i] = pt[i] - band
        hi[i] = pt[i] + band
    return pt, lo, hi


# ---------- 评估 ----------
@dataclass
class IntradayEvalRow:
    model: str
    mae: float
    rmse: float
    mape: float
    dir_acc: float
    fit_ms: float
    predict_ms: float


def walk_forward_eval(model_factory, close: np.ndarray,
                      train_size: int, test_size: int) -> dict:
    """
    expanding-window walk-forward：每步重训(成本可接受时)，
    返回单步预测的全部指标 + 真实/预测序列用于绘图。
    """
    import time
    if len(close) < train_size + test_size + 5:
        raise ValueError("intraday 数据不足做 walk-forward")
    preds = []
    actuals = []
    t_fits, t_preds = [], []
    for i in range(test_size):
        train = close[: train_size + i]
        actual_next = close[train_size + i]
        m = model_factory()
        t0 = time.perf_counter()
        m.fit(train)
        t_fits.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        p = float(m.predict(1)[0])
        t_preds.append((time.perf_counter() - t0) * 1000)
        preds.append(p)
        actuals.append(float(actual_next))
    actuals = np.asarray(actuals)
    preds = np.asarray(preds)
    mae = float(np.mean(np.abs(actuals - preds)))
    rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
    mape = float(np.mean(np.abs((actuals - preds) / np.maximum(actuals, 1e-8))) * 100)
    if len(actuals) > 1:
        true_dir = np.sign(np.diff(actuals))
        # 预测方向：用 pred[t] 相对前一天 actual[t-1]
        pred_dir = np.sign(np.diff(np.concatenate([[actuals[0]], preds[1:]])))
        dir_acc = float(np.mean(true_dir == pred_dir))
    else:
        dir_acc = 0.0
    return {
        "actual": actuals,
        "pred": preds,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "dir_acc": dir_acc,
        "fit_ms_avg": float(np.mean(t_fits)),
        "predict_ms_avg": float(np.mean(t_preds)),
    }
