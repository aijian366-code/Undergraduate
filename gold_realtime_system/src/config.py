"""
全局配置：路径、模型超参、阈值、yfinance 符号映射等。
所有模块从这里读取配置，避免硬编码。
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List


# ---------- 路径 ----------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CACHE_DIR: Path = DATA_DIR / "cache"
MODELS_DIR: Path = PROJECT_ROOT / "models_saved"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# 原始 CSV
RAW_CSV: Path = RAW_DATA_DIR / "XAU_1d_data.csv"
PROCESSED_CSV: Path = PROCESSED_DATA_DIR / "xau_processed.csv"
FEATURES_CSV: Path = PROCESSED_DATA_DIR / "xau_features.csv"

# 确保目录存在
for _d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, CACHE_DIR, MODELS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- yfinance 符号映射 ----------
SYMBOLS: Dict[str, str] = {
    "GOLD": "GC=F",        # 黄金期货
    "DXY": "DX-Y.NYB",     # 美元指数
    "OIL": "CL=F",         # WTI 原油
    "TNX": "^TNX",         # 10 年期美债收益率
    "VIX": "^VIX",         # 波动率指数 (恐慌指数)
}

EXTERNAL_FACTORS: List[str] = ["DXY", "OIL", "TNX", "VIX"]


# ---------- 模型超参 ----------
@dataclass
class ARIMAConfig:
    seasonal: bool = False
    m: int = 5
    max_p: int = 5
    max_q: int = 5
    max_d: int = 2
    information_criterion: str = "aic"


@dataclass
class LSTMConfig:
    seq_len: int = 60          # 滑窗长度
    horizon: int = 1           # 单步预测
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 30
    device: str = "cpu"        # 默认 CPU；如需 GPU 改为 "cuda"


@dataclass
class XGBConfig:
    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 5
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    early_stopping_rounds: int = 30
    n_lag: int = 20            # 滞后特征数


@dataclass
class FeatureConfig:
    ma_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 60])
    ema_windows: List[int] = field(default_factory=lambda: [12, 26])
    rsi_window: int = 14
    bb_window: int = 20
    bb_std: float = 2.0
    atr_window: int = 14
    vol_windows: List[int] = field(default_factory=lambda: [5, 20])


# ---------- 风控阈值 ----------
@dataclass
class RiskConfig:
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    intraday_amplitude_threshold: float = 0.02   # 日内振幅 2%
    vol_quantile_alarm: float = 0.95             # 95 分位
    bb_break_pct: float = 0.0                    # 布林带突破容忍度
    rolling_corr_window: int = 30


# ---------- 实例化 ----------
ARIMA_CFG = ARIMAConfig()
LSTM_CFG = LSTMConfig()
XGB_CFG = XGBConfig()
FEATURE_CFG = FeatureConfig()
RISK_CFG = RiskConfig()


# ---------- 实时刷新 ----------
REALTIME_REFRESH_SEC: int = 5      # 仪表盘刷新间隔
YFINANCE_CACHE_TTL: int = 30       # yfinance 拉取缓存 TTL（秒）
DEFAULT_REPLAY_SPEED: float = 5.0  # 历史回放倍速
