"""
风险预警引擎：基于阈值/统计/技术指标的多规则告警。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List

import numpy as np
import pandas as pd

from src.config import RISK_CFG
from src.data_processing.feature_engineering import build_features
from src.analysis.volatility import rolling_volatility, vol_quantile


SEVERITY_LEVELS = {"INFO": 0, "WARN": 1, "HIGH": 2, "CRITICAL": 3}


@dataclass
class Alert:
    timestamp: str
    rule: str
    severity: str       # INFO / WARN / HIGH / CRITICAL
    message: str
    metric_value: float
    threshold: float

    def to_dict(self):
        return asdict(self)


class RiskEngine:
    """实时风险评估引擎，输入近期 OHLCV，输出告警列表。"""

    def __init__(self, cfg=RISK_CFG):
        self.cfg = cfg
        self.alerts: List[Alert] = []

    # ----------- 评估 -----------
    def evaluate(self, df: pd.DataFrame) -> List[Alert]:
        """对最近一行（K 线）做风险评估。返回当次新增告警列表。"""
        if df is None or df.empty:
            return []
        feats = build_features(df)
        last = feats.iloc[-1]
        ts = str(last.name)
        new_alerts: List[Alert] = []

        # 规则 1: RSI 超买/超卖
        rsi_v = float(last.get("rsi_14", 50.0))
        if rsi_v >= self.cfg.rsi_overbought:
            new_alerts.append(Alert(ts, "RSI_OVERBOUGHT", "WARN",
                                    f"RSI={rsi_v:.1f} 超买，回调风险升高",
                                    rsi_v, self.cfg.rsi_overbought))
        elif rsi_v <= self.cfg.rsi_oversold:
            new_alerts.append(Alert(ts, "RSI_OVERSOLD", "WARN",
                                    f"RSI={rsi_v:.1f} 超卖，反弹机会显现",
                                    rsi_v, self.cfg.rsi_oversold))

        # 规则 2: 布林带突破
        close = float(last["close"])
        bu, bl = float(last["bb_upper"]), float(last["bb_lower"])
        if close > bu * (1 + self.cfg.bb_break_pct):
            new_alerts.append(Alert(ts, "BB_BREAK_UP", "HIGH",
                                    f"价格 {close:.2f} 突破布林带上轨 {bu:.2f}",
                                    close, bu))
        elif close < bl * (1 - self.cfg.bb_break_pct):
            new_alerts.append(Alert(ts, "BB_BREAK_DOWN", "HIGH",
                                    f"价格 {close:.2f} 跌破布林带下轨 {bl:.2f}",
                                    close, bl))

        # 规则 3: 日内振幅过大
        amp = float(last.get("amplitude", 0.0))
        if amp > self.cfg.intraday_amplitude_threshold:
            new_alerts.append(Alert(ts, "HIGH_AMPLITUDE", "HIGH",
                                    f"日内振幅 {amp*100:.2f}% 超阈值 {self.cfg.intraday_amplitude_threshold*100:.2f}%",
                                    amp, self.cfg.intraday_amplitude_threshold))

        # 规则 4: 波动率高位
        rv = rolling_volatility(feats["close"], window=20)
        if not rv.empty:
            cur_v = float(rv.iloc[-1])
            th = vol_quantile(rv.dropna(), self.cfg.vol_quantile_alarm)
            if cur_v >= th and th > 0:
                new_alerts.append(Alert(ts, "VOL_HIGH_REGIME",
                                        "CRITICAL" if cur_v > th * 1.2 else "HIGH",
                                        f"年化波动率 {cur_v*100:.2f}% 处于历史 {self.cfg.vol_quantile_alarm*100:.0f}% 分位",
                                        cur_v, th))

        # 规则 5: MACD 急剧反转
        if len(feats) >= 3:
            h0, h1 = float(feats["macd_hist"].iloc[-2]), float(feats["macd_hist"].iloc[-1])
            if h0 * h1 < 0:
                direction = "看涨" if h1 > 0 else "看跌"
                new_alerts.append(Alert(ts, "MACD_REVERSAL", "INFO",
                                        f"MACD 柱由负转正/正转负 ({direction})",
                                        h1, 0.0))

        self.alerts.extend(new_alerts)
        return new_alerts

    def history(self, top_n: int = 50) -> pd.DataFrame:
        if not self.alerts:
            return pd.DataFrame(columns=["timestamp", "rule", "severity", "message",
                                         "metric_value", "threshold"])
        return pd.DataFrame([a.to_dict() for a in self.alerts[-top_n:]])

    def reset(self):
        self.alerts.clear()
