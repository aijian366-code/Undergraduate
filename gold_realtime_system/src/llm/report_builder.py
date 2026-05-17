"""LLM 提示词模板 + 上下文构造，给 DeepSeek 用。"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from src.alerts.risk_warning import RiskEngine
from src.analysis.peak_detector import recent_extremes
from src.analysis.volatility import rolling_volatility
from src.data_processing.feature_engineering import build_features
from src.decision.trading_signals import SignalEngine, simple_backtest


SYSTEM_PROMPT = """你是一名资深的黄金市场分析师，正在为机构投资者撰写专业、严谨、可执行的市场分析简报。
要求：
1. 论点必须基于用户给出的【数据快照】，避免编造数字
2. 中文简体，专业术语准确（避免华尔街英文直译）
3. 结构化：使用 Markdown 标题与要点
4. 给出明确的多空判断、关键价位、风险点和操作建议
5. 不输出免责声明套话，但在末尾给出"风险提示" 1 行
"""


def build_context(df_view: pd.DataFrame,
                  forecast_summary: Optional[dict] = None,
                  user_risk_profile: str = "balanced") -> dict:
    """从近期 OHLCV(+oil) 构造给 LLM 的"数据快照"字典。"""
    if df_view is None or df_view.empty:
        return {"error": "数据为空"}

    feats = build_features(df_view)
    last = feats.iloc[-1]
    cur = float(last["close"])
    prev = float(feats["close"].iloc[-2]) if len(feats) > 1 else cur
    change_pct = (cur / prev - 1) * 100 if prev else 0

    rv = rolling_volatility(feats["close"], window=20)
    cur_vol = float(rv.iloc[-1] * 100)
    vol_q95 = float(rv.quantile(0.95) * 100)

    ext = recent_extremes(feats["close"], lookback=60)

    # 风险告警
    alerts = RiskEngine().evaluate(df_view.tail(120))

    # 信号
    signal = SignalEngine(risk_appetite=user_risk_profile).generate(df_view.tail(120))

    # 简易回测
    bt = simple_backtest(df_view)

    return {
        "as_of": str(df_view.index[-1].date()),
        "price": {
            "current": round(cur, 2),
            "prev_close": round(prev, 2),
            "change_pct": round(change_pct, 2),
            "60d_high": ext.get("high_value"),
            "60d_high_date": ext.get("high_date"),
            "60d_low": ext.get("low_value"),
            "60d_low_date": ext.get("low_date"),
            "from_60d_high_pct": ext.get("from_high_pct"),
        },
        "indicators": {
            "ma5": round(float(last.get("ma_5", 0)), 2),
            "ma20": round(float(last.get("ma_20", 0)), 2),
            "ma60": round(float(last.get("ma_60", 0)), 2),
            "rsi14": round(float(last.get("rsi_14", 50)), 1),
            "macd": round(float(last.get("macd", 0)), 3),
            "macd_hist": round(float(last.get("macd_hist", 0)), 3),
            "bb_width": round(float(last.get("bb_width", 0)), 3),
            "atr14": round(float(last.get("atr_14", 0)), 2),
            "amplitude_pct": round(float(last.get("amplitude", 0)) * 100, 3),
        },
        "volatility": {
            "rolling_20d_vol_pct": round(cur_vol, 2),
            "history_95pct": round(vol_q95, 2),
            "regime": "高位" if cur_vol >= vol_q95 else "正常",
        },
        "external_factor": {
            "oil_price": round(float(last.get("oil", 0)), 2) if "oil" in last else None,
            "oil_log_ret": round(float(last.get("oil_log_ret", 0)), 4) if "oil_log_ret" in last else None,
            "corr_gold_oil_30d": round(float(last.get("corr_gold_oil_30", 0)), 3) if "corr_gold_oil_30" in last else None,
        },
        "alerts": [
            {"rule": a.rule, "severity": a.severity, "message": a.message}
            for a in alerts[-8:]
        ],
        "signal": {
            "action": signal.action,
            "confidence": round(signal.confidence, 2),
            "rationale": signal.rationale,
            "target": signal.target_price,
            "stop_loss": signal.stop_loss,
            "take_profit": signal.take_profit,
            "risk_level": signal.risk_level,
        },
        "backtest_ma_strategy": {
            "total_return_pct": round(bt.get("total_return_%", 0), 2),
            "buy_hold_pct": round(bt.get("benchmark_return_%", 0), 2),
            "sharpe": round(bt.get("sharpe", 0), 2),
            "max_drawdown_pct": round(bt.get("max_drawdown_%", 0), 2),
        },
        "model_forecast": forecast_summary or {},
        "user_risk_profile": user_risk_profile,
    }


REPORT_PROMPT_TEMPLATE = """请基于下方 JSON 格式的【数据快照】撰写一份当日黄金市场专业分析简报。

【数据快照】
```json
{snapshot_json}
```

报告结构（务必严格遵循，使用 Markdown 标题）：

## 一、市场概况
- 当前价格、日内变化、相对 60 日高低点的位置
- 总体趋势判断（多/空/震荡）

## 二、技术面解读
- 均线系统排列与多空趋势
- RSI / MACD / 布林带 / ATR 等关键指标的状态与启示
- 波动率所处的历史分位

## 三、相关性与外部因子
- 与原油价格的最近 30 日相关性意味着什么
- 油价异动对金价的可能传导

## 四、风险预警分析
- 列出告警规则触发情况，并给出短期需要警惕的"黑天鹅"风险点
- 当前波动率所处的"高位/正常"区间含义

## 五、模型预测视角
- 综合点估计 + 置信区间，给出未来 1 天 / 1 周价格区间
- 指出最可信和最不可信的模型，依据是模型评估指标

## 六、面向投资者的操作建议（{user_risk_profile} 风险偏好）
- 明确 BUY / HOLD / SELL，以及关键价位（入场 / 止损 / 止盈）
- 仓位建议（轻仓/半仓/重仓）
- 持有周期建议

## 七、关键观察清单
- 未来 1-3 天需要重点跟踪的 3-5 个变量

末尾给一行：
> 风险提示: ...
"""


def build_report_prompt(context: dict) -> list[dict]:
    """组装 messages 列表给 chat / chat_stream。"""
    import json
    snapshot_json = json.dumps(context, ensure_ascii=False, indent=2,
                               default=str)
    user_msg = REPORT_PROMPT_TEMPLATE.format(
        snapshot_json=snapshot_json,
        user_risk_profile=context.get("user_risk_profile", "balanced"),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


# ---------- 自由提问 ----------
QA_SYSTEM = """你是一位黄金市场分析助手。回答时必须以用户提供的【数据快照】为唯一事实依据，
若快照中没有相关数据，明确说明"数据快照中未提供"。回答要简洁、专业、有数据支撑。"""


def build_qa_prompt(context: dict, question: str) -> list[dict]:
    import json
    return [
        {"role": "system", "content": QA_SYSTEM},
        {"role": "user", "content":
            f"【数据快照】\n```json\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2, default=str)}\n```"
            f"\n\n【问题】\n{question}"},
    ]
