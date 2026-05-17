"""
交易决策支持：5 维连续评分 + 多因子置信度 → 7 档行动等级 + 风险提示。

评分组件 (每项 ∈ [-1, 1])
------------------------
1. MA 趋势   : tanh((ma5 - ma20) / ma20 * 80)
2. MACD     : tanh(macd_hist / atr * 8)
3. RSI      : (50 - rsi) / 15, 截断到 [-1, 1]
4. 趋势斜率 : tanh(20 日 OLS 斜率 / 当前价 * 800)
5. 模型     : tanh((predicted - current) / current * 150)

合计 score ∈ [-1, 1]。

置信度 (∈ [0.20, 0.95])
-----------------------
- 行动信号 (BUY/SELL/LEAN_*): sigmoid(|score|*12 - 0.8) + (一致性 - 0.5)*0.30
    一致性 = Σ(同向有效因子 |c|) / Σ(|c|)
    有效因子 < 3 时再 -0.05
- HOLD 核心区 (|score|<0.04): 0.20 + 0.65*exp(-|score|*35)
    score=0 → 0.85, score=0.02 → 0.52, score=0.04 → 0.36

行动等级 (balanced 阈值)
------------------------
score ≥  0.30  → STRONG_BUY  (action=BUY)
score ∈ [+0.10, +0.30) → BUY
score ∈ [+0.04, +0.10) → LEAN_BUY  (action=HOLD)
score ∈ [-0.04, +0.04] → HOLD
score ∈ (-0.10, -0.04) → LEAN_SELL (action=HOLD)
score ∈ (-0.30, -0.10] → SELL
score ≤ -0.30 → STRONG_SELL (action=SELL)

conservative 阈值 ×1.5；aggressive 阈值 ×0.7
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Tuple, List

import numpy as np
import pandas as pd

from src.data_processing.feature_engineering import build_features


@dataclass
class Signal:
    timestamp: str
    action: str          # BUY / HOLD / SELL  (向后兼容)
    tier: str            # STRONG_BUY / BUY / LEAN_BUY / HOLD / LEAN_SELL / SELL / STRONG_SELL
    confidence: float
    score: float
    components: Dict[str, float]
    consensus: Tuple[int, int]   # (同向有效因子数, 总有效因子数)
    rationale: str
    target_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    risk_level: str

    def to_dict(self):
        d = asdict(self)
        d["consensus"] = list(self.consensus)
        return d


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class SignalEngine:
    """5 维连续评分 + 一致性加权置信度 + 7 档行动等级。"""

    _BASE_TH = (0.30, 0.10, 0.04)  # STRONG / NORMAL / LEAN  (balanced 基准)

    def __init__(self, risk_appetite: str = "balanced"):
        self.risk_appetite = risk_appetite

    # ---------- 组件 ----------
    @staticmethod
    def _ma_score(feats: pd.DataFrame) -> float:
        if {"ma_5", "ma_20"}.difference(feats.columns):
            return 0.0
        ma5 = float(feats["ma_5"].iloc[-1])
        ma20 = float(feats["ma_20"].iloc[-1])
        if ma20 <= 0:
            return 0.0
        return float(np.tanh((ma5 - ma20) / ma20 * 80))

    @staticmethod
    def _macd_score(feats: pd.DataFrame) -> float:
        if "macd_hist" not in feats.columns or len(feats) < 2:
            return 0.0
        hist = float(feats["macd_hist"].iloc[-1])
        atr = float(feats.get("atr_14", pd.Series([1.0])).iloc[-1])
        if atr <= 0:
            atr = 1.0
        return float(np.tanh(hist / atr * 8))

    @staticmethod
    def _rsi_score(feats: pd.DataFrame) -> float:
        if "rsi_14" not in feats.columns:
            return 0.0
        r = float(feats["rsi_14"].iloc[-1])
        return float(np.clip((50 - r) / 15, -1.0, 1.0))

    @staticmethod
    def _trend_slope_score(feats: pd.DataFrame, window: int = 20) -> float:
        close = feats["close"].astype(float)
        if len(close) < window:
            return 0.0
        y = close.iloc[-window:].values
        x = np.arange(window)
        slope = float(np.polyfit(x, y, 1)[0])
        cur = float(close.iloc[-1])
        if cur <= 0:
            return 0.0
        rel = slope / cur
        return float(np.tanh(rel * 800))

    @staticmethod
    def _model_score(feats: pd.DataFrame, predicted: Optional[float]) -> float:
        if predicted is None:
            return 0.0
        cur = float(feats["close"].iloc[-1])
        if cur <= 0:
            return 0.0
        delta_pct = (predicted - cur) / cur
        return float(np.tanh(delta_pct * 150))

    # ---------- 一致性 ----------
    @staticmethod
    def _consensus(comp_signed: List[float], action_sign: int,
                   eps: float = 0.05) -> Tuple[int, int, float]:
        """统计与目标方向 (action_sign ∈ {-1, +1}) 一致的有效因子。
        action_sign==0 时按 score 主方向回退。
        返回 (同向数, 有效数, 加权一致性 ∈ [0,1])。"""
        active = [c for c in comp_signed if abs(c) > eps]
        if not active:
            return 0, 0, 0.5
        if action_sign == 0:
            action_sign = 1 if sum(active) > 0 else -1
        agree = sum(1 for c in active if c * action_sign > 0)
        magn_total = sum(abs(c) for c in active)
        magn_agree = sum(abs(c) for c in active if c * action_sign > 0)
        ratio = magn_agree / magn_total if magn_total > 0 else 0.5
        return agree, len(active), ratio

    # ---------- 分级 ----------
    def _thresholds(self) -> Tuple[float, float, float]:
        scale = {"conservative": 1.5, "balanced": 1.0, "aggressive": 0.7}.get(
            self.risk_appetite, 1.0)
        return tuple(t * scale for t in self._BASE_TH)

    def _classify_tier(self, score: float) -> Tuple[str, str]:
        strong, normal, lean = self._thresholds()
        if score >= strong:
            return "BUY", "STRONG_BUY"
        if score >= normal:
            return "BUY", "BUY"
        if score >= lean:
            return "HOLD", "LEAN_BUY"
        if score > -lean:
            return "HOLD", "HOLD"
        if score > -normal:
            return "HOLD", "LEAN_SELL"
        if score > -strong:
            return "SELL", "SELL"
        return "SELL", "STRONG_SELL"

    # ---------- 置信度 ----------
    @staticmethod
    def _confidence(score: float, ratio: float, n_active: int,
                    tier: str) -> float:
        s = abs(score)
        if tier == "HOLD":
            base = 0.20 + 0.65 * float(np.exp(-s * 35))
            return float(np.clip(base, 0.20, 0.95))
        base = _sigmoid(s * 12 - 0.8)
        bonus = (ratio - 0.5) * 0.30
        penalty = -0.05 if n_active < 3 else 0.0
        return float(np.clip(base + bonus + penalty, 0.20, 0.95))

    # ---------- 主入口 ----------
    def generate(self, df: pd.DataFrame,
                 predicted_price: Optional[float] = None) -> Signal:
        feats = build_features(df)
        if feats.empty:
            return Signal(str(pd.Timestamp.now()), "HOLD", "HOLD",
                          0.0, 0.0, {}, (0, 0), "数据不足",
                          None, None, None, "LOW")

        ma_s = self._ma_score(feats)
        macd_s = self._macd_score(feats)
        rsi_s = self._rsi_score(feats)
        trend_s = self._trend_slope_score(feats)
        model_s = self._model_score(feats, predicted_price)

        if predicted_price is not None:
            weights = {"trend": 0.25, "ma": 0.20, "macd": 0.15,
                       "model": 0.30, "rsi": 0.10}
        else:
            weights = {"trend": 0.40, "ma": 0.25, "macd": 0.20,
                       "model": 0.00, "rsi": 0.15}

        score = (weights["ma"] * ma_s + weights["macd"] * macd_s +
                 weights["rsi"] * rsi_s + weights["trend"] * trend_s +
                 weights["model"] * model_s)

        components = {
            "MA趋势": round(ma_s, 3),
            "MACD": round(macd_s, 3),
            "RSI": round(rsi_s, 3),
            "20日斜率": round(trend_s, 3),
            "模型预测": round(model_s, 3),
        }
        comp_signed = [ma_s, macd_s, rsi_s, trend_s, model_s]

        action, tier = self._classify_tier(score)
        action_sign = 1 if score > 0 else (-1 if score < 0 else 0)
        agree_n, active_n, ratio = self._consensus(comp_signed, action_sign)

        last = feats.iloc[-1]
        cur = float(last["close"])
        atr_val = float(last.get("atr_14", cur * 0.005))
        if self.risk_appetite == "conservative":
            sl_mult, tp_mult = 1.5, 1.5
        elif self.risk_appetite == "aggressive":
            sl_mult, tp_mult = 2.0, 3.5
        else:
            sl_mult, tp_mult = 1.5, 2.5

        if action == "BUY":
            target = predicted_price or (cur + atr_val * tp_mult)
            stop_loss = cur - atr_val * sl_mult
            take_profit = cur + atr_val * tp_mult
        elif action == "SELL":
            target = predicted_price or (cur - atr_val * tp_mult)
            stop_loss = cur + atr_val * sl_mult
            take_profit = cur - atr_val * tp_mult
        else:
            target, stop_loss, take_profit = None, None, None

        confidence = self._confidence(score, ratio, active_n, tier)

        amp = float(last.get("amplitude", 0.0))
        vol_20 = float(last.get("vol_20", 0.0))
        vol_q90 = float(feats["vol_20"].quantile(0.9)) if "vol_20" in feats else 0.0
        if amp > 0.02 or (vol_q90 > 0 and vol_20 >= vol_q90):
            risk_level = "HIGH"
        elif amp > 0.01:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        rationale = (
            f"评分 {score:+.3f} | 等级 {tier} | "
            f"共识 {agree_n}/{active_n} (一致性 {ratio*100:.0f}%) | "
            f"MA {ma_s:+.2f}, MACD {macd_s:+.2f}, "
            f"RSI {rsi_s:+.2f}, 斜率 {trend_s:+.2f}, "
            f"模型 {model_s:+.2f}"
        )

        return Signal(
            timestamp=str(last.name),
            action=action,
            tier=tier,
            confidence=confidence,
            score=float(score),
            components=components,
            consensus=(agree_n, active_n),
            rationale=rationale,
            target_price=target,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_level=risk_level,
        )


# ---------- 简易回测 (保持原签名兼容) ----------
def simple_backtest(df: pd.DataFrame, fee_bps: float = 2.0) -> dict:
    feats = build_features(df).dropna()
    if "ma_5" not in feats.columns or "ma_20" not in feats.columns:
        return {}
    pos = (feats["ma_5"] > feats["ma_20"]).astype(int)
    ret = feats["close"].pct_change().fillna(0)
    strat_ret = pos.shift(1).fillna(0) * ret
    trades = pos.diff().abs().fillna(0)
    fee = trades * fee_bps / 1e4
    net = strat_ret - fee
    equity = (1 + net).cumprod()
    bench = (1 + ret).cumprod()
    sharpe = float(net.mean() / (net.std() + 1e-8) * np.sqrt(252))
    mdd = float((equity / equity.cummax() - 1).min())
    return {
        "equity_curve": equity,
        "benchmark_curve": bench,
        "total_return_%": float((equity.iloc[-1] - 1) * 100),
        "benchmark_return_%": float((bench.iloc[-1] - 1) * 100),
        "sharpe": sharpe,
        "max_drawdown_%": float(mdd * 100),
        "trades": int(trades.sum()),
    }
