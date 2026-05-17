"""交易决策辅助页：7 档行动等级（STRONG_BUY/BUY/LEAN_BUY/HOLD/LEAN_SELL/SELL/STRONG_SELL）+ 共识置信度 + 简单回测。"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR
from src.data_collection.csv_loader import load_xau_csv
from src.data_processing.cleaner import clean_ohlcv
from src.decision.trading_signals import SignalEngine, simple_backtest
from src.models.arima_model import ARIMAModel


st.set_page_config(page_title="交易决策", page_icon=":chart_with_upwards_trend:", layout="wide")
st.title(":chart_with_upwards_trend: 交易决策辅助")
st.caption("综合技术指标 + 模型预测，给出 7 档行动等级（含强度区分）、共识票数、止损/止盈、风险等级")


@st.cache_data(ttl=300, show_spinner=False)
def _full():
    return clean_ohlcv(load_xau_csv(), align_bdays=False)


def _df_view():
    df = st.session_state.get("df_view")
    if df is None or df.empty:
        return _full().tail(200)
    return df


with st.sidebar:
    appetite = st.selectbox("风险偏好", ["conservative", "balanced", "aggressive"], index=1)
    use_model_pred = st.checkbox("融合 ARIMA 模型预测", value=True)
    fee_bps = st.slider("回测单边手续费 (bp)", 0, 30, 2)


df = _df_view()
engine = SignalEngine(risk_appetite=appetite)

# ---------- 模型预测下一步 (用于融合) ----------
predicted = None
if use_model_pred:
    arima_path = MODELS_DIR / "arima.pkl"
    try:
        if arima_path.exists():
            m = ARIMAModel.load(arima_path)
        else:
            m = ARIMAModel().fit(df["close"])
        predicted = float(m.predict(1)[0])
    except Exception as e:
        st.warning(f"模型预测失败: {e}")
        predicted = None

signal = engine.generate(df, predicted_price=predicted)

# ---------- 大信号卡 ----------
st.markdown("### 当前信号")
tier_color = {
    "STRONG_BUY": "#0d7a3d", "BUY": "#1f9d55", "LEAN_BUY": "#84c5a0",
    "HOLD": "#f6993f",
    "LEAN_SELL": "#e6a09a", "SELL": "#e3342f", "STRONG_SELL": "#a01818",
}
tier_label = {
    "STRONG_BUY": "强烈买入", "BUY": "买入", "LEAN_BUY": "偏多观望",
    "HOLD": "中性观望",
    "LEAN_SELL": "偏空观望", "SELL": "卖出", "STRONG_SELL": "强烈卖出",
}
tier_icon = {
    "STRONG_BUY": ":fire:", "BUY": ":arrow_up:", "LEAN_BUY": ":arrow_upper_right:",
    "HOLD": ":pause_button:",
    "LEAN_SELL": ":arrow_lower_right:", "SELL": ":arrow_down:", "STRONG_SELL": ":fire:",
}
risk_color = {"LOW": "#1f9d55", "MEDIUM": "#f6993f", "HIGH": "#e3342f"}

agree_n, active_n = signal.consensus
direction_arrow = (
    " :arrow_up:" if signal.score > 0.04 else
    " :arrow_down:" if signal.score < -0.04 else " :left_right_arrow:"
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""<div style='text-align:center;padding:1rem;border:2px solid {tier_color[signal.tier]};
        border-radius:12px;background:rgba(0,0,0,0.02);'>
        <div style='font-size:1.0rem;color:#666;'>建议操作</div>
        <div style='font-size:2.0rem;font-weight:700;color:{tier_color[signal.tier]};'>
            {tier_icon[signal.tier]} {tier_label[signal.tier]}
        </div>
        <div style='font-size:0.95rem;color:#666;'>置信度 {signal.confidence*100:.0f}%</div>
        <div style='font-size:0.85rem;color:#888;'>共识 {agree_n}/{active_n} 项指标同向{direction_arrow}</div>
        </div>""", unsafe_allow_html=True)
with c2:
    st.metric("当前价", f"{df['close'].iloc[-1]:.2f}")
    if signal.target_price:
        st.metric("目标价", f"{signal.target_price:.2f}")
with c3:
    if signal.stop_loss:
        st.metric("止损位", f"{signal.stop_loss:.2f}")
    if signal.take_profit:
        st.metric("止盈位", f"{signal.take_profit:.2f}")
with c4:
    st.markdown(
        f"""<div style='text-align:center;padding:1rem;'>
        <div style='font-size:1.0rem;color:#666;'>风险等级</div>
        <div style='font-size:2.0rem;font-weight:700;color:{risk_color[signal.risk_level]};'>
            {signal.risk_level}
        </div></div>""", unsafe_allow_html=True)

st.info(f":bulb: **决策依据**：{signal.rationale}")


# ---------- 分量贡献条形图 ----------
st.markdown("#### 分量贡献分解")
comp_items = list(signal.components.items())
comp_names = [k for k, _ in comp_items]
comp_vals = [v for _, v in comp_items]
comp_colors = [
    "#1f9d55" if v > 0.05 else ("#e3342f" if v < -0.05 else "#aaa")
    for v in comp_vals
]
fig_comp = go.Figure(go.Bar(
    x=comp_vals, y=comp_names, orientation="h",
    marker_color=comp_colors,
    text=[f"{v:+.2f}" for v in comp_vals],
    textposition="outside",
))
fig_comp.update_layout(
    height=240, template="plotly_white",
    margin=dict(t=10, l=10, r=30, b=30),
    xaxis=dict(range=[-1.1, 1.1], zeroline=True,
               zerolinecolor="#888", title="分量得分 (绿=做多 / 红=做空)"),
    showlegend=False,
)
st.plotly_chart(fig_comp, use_container_width=True)


# ---------- 信号叠加图 ----------
st.markdown("### 信号位置叠加 (近 90 日)")
recent = df.iloc[-90:]
fig = go.Figure()
fig.add_trace(go.Scatter(x=recent.index, y=recent["close"], mode="lines",
                         name="收盘价", line=dict(color="#000", width=1.5)))
if signal.target_price:
    fig.add_hline(y=signal.target_price, line_color="#3490dc", line_dash="dot",
                  annotation_text=f"目标 {signal.target_price:.2f}")
if signal.stop_loss:
    fig.add_hline(y=signal.stop_loss, line_color="#e3342f", line_dash="dash",
                  annotation_text=f"止损 {signal.stop_loss:.2f}")
if signal.take_profit:
    fig.add_hline(y=signal.take_profit, line_color="#1f9d55", line_dash="dash",
                  annotation_text=f"止盈 {signal.take_profit:.2f}")
fig.update_layout(height=420, template="plotly_white",
                  margin=dict(t=20, l=10, r=10, b=10))
st.plotly_chart(fig, use_container_width=True)


# ---------- 简易策略回测 ----------
st.markdown("### MA 双均线策略回测 (基于完整历史)")
bt = simple_backtest(_full(), fee_bps=fee_bps)
if bt:
    bc1, bc2, bc3, bc4 = st.columns(4)
    bc1.metric("策略累计收益", f"{bt['total_return_%']:.2f}%")
    bc2.metric("基准 (买入持有)", f"{bt['benchmark_return_%']:.2f}%")
    bc3.metric("Sharpe", f"{bt['sharpe']:.2f}")
    bc4.metric("最大回撤", f"{bt['max_drawdown_%']:.2f}%")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=bt["equity_curve"].index,
                              y=bt["equity_curve"].values,
                              name="策略净值", line=dict(color="#1f9d55")))
    fig2.add_trace(go.Scatter(x=bt["benchmark_curve"].index,
                              y=bt["benchmark_curve"].values,
                              name="买入持有", line=dict(color="#3490dc", dash="dot")))
    fig2.update_layout(height=400, template="plotly_white",
                       margin=dict(t=20, l=10, r=10, b=10),
                       yaxis_title="净值")
    st.plotly_chart(fig2, use_container_width=True)


with st.expander(":books: 策略说明"):
    st.markdown("""
    **综合评分**：`score = Σ(权重·分量)`，每个分量 ∈ [-1, 1]
    - 含模型预测：趋势 0.25, MA 0.20, MACD 0.15, **模型 0.30**, RSI 0.10
    - 不含模型：趋势 0.40, MA 0.25, MACD 0.20, RSI 0.15

    **置信度**（上限 95%）
    - 行动信号：`sigmoid(|score|·12 − 0.8) + (一致性 − 0.5)·0.30`
      - 4–5 项同向 → +9 ~ +15% 加成；分歧严重则扣分
      - 有效因子（|c|>0.05）少于 3 时再扣 5%
    - 中性 HOLD：`0.20 + 0.65·exp(−|score|·35)` ——只有评分真正贴近 0 才显示高把握

    **行动等级 (balanced 风险偏好)**

    | 评分区间 | 等级 | 操作含义 |
    |---|---|---|
    | ≥ +0.30 | STRONG_BUY | 强烈买入 |
    | +0.10 ~ +0.30 | BUY | 买入 |
    | +0.04 ~ +0.10 | LEAN_BUY | 偏多观望 |
    | −0.04 ~ +0.04 | HOLD | 中性观望 |
    | −0.10 ~ −0.04 | LEAN_SELL | 偏空观望 |
    | −0.30 ~ −0.10 | SELL | 卖出 |
    | ≤ −0.30 | STRONG_SELL | 强烈卖出 |

    `conservative` 阈值 ×1.5（更保守，需更强信号才出手）；
    `aggressive` 阈值 ×0.7（更激进，更早进场）。

    > 风险提示：本系统输出仅作教学/研究用途，不构成投资建议。
    """)
