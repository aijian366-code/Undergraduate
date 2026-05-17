"""
PyTorch LSTM 序列模型：用滑窗的对数收益率预测下一步对数收益率，再还原为绝对价格。
这样可避免训练集与测试集价格区间不同导致的外推失败。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import LSTM_CFG, MODELS_DIR
from src.models.base import BaseModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


class _LSTMNet(nn.Module):
    def __init__(self, input_size: int = 1,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 horizon: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            dropout=dropout if num_layers > 1 else 0.0,
                            batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, horizon),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def _make_sequences(arr: np.ndarray, seq_len: int, horizon: int):
    X, y = [], []
    for i in range(len(arr) - seq_len - horizon + 1):
        X.append(arr[i: i + seq_len])
        y.append(arr[i + seq_len: i + seq_len + horizon])
    if not X:
        return np.empty((0, seq_len, 1)), np.empty((0, horizon))
    return np.asarray(X), np.asarray(y)


class LSTMModel(BaseModel):
    name = "lstm"

    def __init__(self, cfg=LSTM_CFG):
        super().__init__()
        self.cfg = cfg
        self.net: Optional[_LSTMNet] = None
        self.ret_mean: float = 0.0
        self.ret_std: float = 1.0
        self.last_window_ret: Optional[np.ndarray] = None  # 标准化后的对数收益序列
        self.last_price: float = 0.0
        self.device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    # ---------- 标准化 ----------
    def _fit_norm(self, x: np.ndarray) -> np.ndarray:
        self.ret_mean = float(x.mean())
        self.ret_std = float(x.std() + 1e-8)
        return (x - self.ret_mean) / self.ret_std

    def _norm(self, x: np.ndarray) -> np.ndarray:
        return (x - self.ret_mean) / self.ret_std

    def _denorm(self, x: np.ndarray) -> np.ndarray:
        return x * self.ret_std + self.ret_mean

    # ---------- fit ----------
    def fit(self, series: pd.Series, **kwargs) -> "LSTMModel":
        prices = np.asarray(series.astype(float).values, dtype=np.float64)
        if len(prices) < self.cfg.seq_len + self.cfg.horizon + 10:
            raise ValueError("数据量不足以训练 LSTM")

        # 转换为对数收益
        log_ret = np.diff(np.log(prices)).astype(np.float32)
        norm = self._fit_norm(log_ret).astype(np.float32)

        X, y = _make_sequences(norm.reshape(-1, 1), self.cfg.seq_len, self.cfg.horizon)
        if len(X) == 0:
            raise ValueError("生成序列为空")
        y = y.reshape(len(y), -1)

        split = int(len(X) * 0.85)
        X_tr, X_va = X[:split], X[split:]
        y_tr, y_va = y[:split], y[split:]

        ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        loader = DataLoader(ds_tr, batch_size=self.cfg.batch_size, shuffle=True)

        self.net = _LSTMNet(input_size=1,
                            hidden_size=self.cfg.hidden_size,
                            num_layers=self.cfg.num_layers,
                            dropout=self.cfg.dropout,
                            horizon=self.cfg.horizon).to(self.device)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        for epoch in range(self.cfg.epochs):
            self.net.train()
            tot = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
                tot += loss.item() * xb.size(0)
            tr_loss = tot / max(1, len(ds_tr))

            with torch.no_grad():
                self.net.eval()
                if len(X_va) > 0:
                    p = self.net(torch.from_numpy(X_va).to(self.device)).cpu().numpy()
                    val = float(np.mean((p - y_va) ** 2))
                else:
                    val = tr_loss
            if val < best_val:
                best_val = val
            self.history.append({"epoch": epoch, "train": tr_loss, "val": val})
            if (epoch + 1) % 5 == 0:
                logger.info("LSTM epoch=%d train=%.6f val=%.6f", epoch + 1, tr_loss, val)

        self.last_window_ret = norm[-self.cfg.seq_len:].astype(np.float32)
        self.last_price = float(prices[-1])
        self.is_fitted = True
        return self

    # ---------- predict ----------
    def predict(self, steps: int = 1) -> np.ndarray:
        """返回未来 steps 个绝对价格 (利用对数收益还原)。"""
        if not self.is_fitted or self.net is None:
            raise RuntimeError("Model not fitted")
        self.net.eval()
        window = np.asarray(self.last_window_ret, dtype=np.float32).reshape(-1)
        prices = []
        cur_price = self.last_price
        with torch.no_grad():
            for _ in range(steps):
                x = torch.from_numpy(window.reshape(1, -1, 1)).to(self.device)
                p_norm = float(self.net(x).cpu().numpy().flatten()[0])
                # 反标准化得到对数收益，再换算到价格
                ret = self._denorm(np.array([p_norm]))[0]
                cur_price = cur_price * float(np.exp(ret))
                prices.append(cur_price)
                # 滚动窗口推进
                window = np.concatenate([window[1:], np.array([p_norm], dtype=np.float32)])
        return np.asarray(prices)

    def update_window(self, recent_prices: np.ndarray):
        """实时推理时刷新最后窗口 (传入的是绝对价格)。"""
        prices = np.asarray(recent_prices, dtype=np.float64).reshape(-1)
        if len(prices) < 2:
            return
        log_ret = np.diff(np.log(prices)).astype(np.float32)
        norm = self._norm(log_ret).astype(np.float32)
        if len(norm) >= self.cfg.seq_len:
            self.last_window_ret = norm[-self.cfg.seq_len:]
        else:
            old = self.last_window_ret if self.last_window_ret is not None else np.zeros(self.cfg.seq_len, dtype=np.float32)
            need = self.cfg.seq_len - len(norm)
            self.last_window_ret = np.concatenate([old[-need:], norm])
        self.last_price = float(prices[-1])

    # ---------- 持久化 ----------
    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path else MODELS_DIR / f"{self.name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "state_dict": self.net.state_dict() if self.net else None,
            "ret_mean": self.ret_mean,
            "ret_std": self.ret_std,
            "last_window_ret": self.last_window_ret,
            "last_price": self.last_price,
            "cfg": self.cfg.__dict__,
        }
        torch.save(state, path)
        return path

    def load_state(self, path: Path) -> "LSTMModel":
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.ret_mean = state["ret_mean"]
        self.ret_std = state["ret_std"]
        self.last_window_ret = state["last_window_ret"]
        self.last_price = state["last_price"]
        self.net = _LSTMNet(input_size=1,
                            hidden_size=self.cfg.hidden_size,
                            num_layers=self.cfg.num_layers,
                            dropout=self.cfg.dropout,
                            horizon=self.cfg.horizon).to(self.device)
        self.net.load_state_dict(state["state_dict"])
        self.is_fitted = True
        return self
