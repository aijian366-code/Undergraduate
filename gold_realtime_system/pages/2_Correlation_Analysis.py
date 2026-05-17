"""关联因子分析页：金价 vs 原油 (使用本地 CSV 中的 oil 列)。"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.config import RISK_CFG
from src.analysis.correlation import correlation_matrix, rolling_correlation
from src.data_collection.csv_loader import load_xau_csv
from src.data_processing.cleaner import clean_ohlcv


st.set_page_config(page_title="关联分析", page_icon=":link:", layout="wide")
st.title(":link: 黄金 vs 原油 关联分析")
st.caption("基于本地 CSV (含 oil 列) 计算金价与 WTI 原油价格的滚动相关、收益率回归与事件冲击")


@st.cache_data(show_spinner=False)
def _full_data():
    return clean_ohlcv(load_xau_csv(), align_bdays=False)


df = _full_data()
if "oil" not in df.columns:
    st.error("当前 CSV 缺少 oil 列。请先运行 `python scripts/scrape_data.py` 生成包含 oil 的 CSV。")
    st.stop()


with st.sidebar:
    st.markdown("### 参数")
    win = st.slider("滚动相关窗口 (天)", 10, 120, RISK_CFG.rolling_corr_window)
    period_label = st.selectbox("分析窗口", ["近 6 个月", "近 1 年", "近 2 年", "近 5 年", "全部"], index=2)


period_map = {"近 6 个月": 180, "近 1 年": 252, "近 2 年": 504, "近 5 年": 1260, "全部": None}
days = period_map[period_label]
sub = df if days is None else df.iloc[-days:]

gold = sub["close"]
oil = sub["oil"]


# ---------- KPI ----------
c1, c2, c3, c4 = st.columns(4)
gold_ret = float(np.log(gold.iloc[-1] / gold.iloc[0]) * 100)
oil_ret = float(np.log(oil.iloc[-1] / oil.iloc[0]) * 100)
c1.metric("金价当前", f"{gold.iloc[-1]:.2f}", f"{gold_ret:+.2f}% 累计")
c2.metric("原油当前", f"{oil.iloc[-1]:.2f}", f"{oil_ret:+.2f}% 累计")
log_g = np.log(gold / gold.shift(1)).dropna()
log_o = np.log(oil / oil.shift(1)).dropna()
both = pd.concat([log_g, log_o], axis=1).dropna()
both.columns = ["g", "o"]
total_corr = float(both["g"].corr(both["o"])) if len(both) > 5 else 0.0
c3.metric("总体相关系数", f"{total_corr:+.3f}")
beta = float(np.cov(both["g"], both["o"])[0, 1] / np.var(both["o"])) if len(both) > 5 else 0.0
c4.metric("Beta (金 ~ 油)", f"{beta:+.3f}")


# ---------- 双轴价格走势 ----------
st.markdown("### 双轴价格走势")
fig = go.Figure()
fig.add_trace(go.Scatter(x=sub.index, y=gold.values, name="黄金 (USD/oz)",
                         line=dict(color="#daa520", width=1.5), yaxis="y1"))
fig.add_trace(go.Scatter(x=sub.index, y=oil.values, name="WTI 原油 (USD/bbl)",
                         line=dict(color="#1f9d55", width=1.5, dash="dot"), yaxis="y2"))
fig.update_layout(
    height=420, template="plotly_white",
    yaxis=dict(title="黄金"),
    yaxis2=dict(title="原油", overlaying="y", side="right"),
    margin=dict(t=20, l=10, r=10, b=10),
)
st.plotly_chart(fig, use_container_width=True)


# ---------- 滚动相关 ----------
st.markdown(f"### 滚动相关系数 (窗口 = {win} 天)")
rc = rolling_correlation(gold, oil, window=win)
if rc.empty:
    st.info("数据不足以计算滚动相关")
else:
    fig_rc = go.Figure()
    fig_rc.add_trace(go.Scatter(x=rc.index, y=rc.values,
                                 mode="lines", line=dict(color="#3490dc", width=1.6),
                                 name="GOLD vs OIL"))
    fig_rc.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_rc.add_hline(y=float(rc.mean()), line_dash="dot", line_color="red",
                     annotation_text=f"均值 {rc.mean():.2f}")
    fig_rc.update_layout(height=380, template="plotly_white",
                         yaxis=dict(range=[-1, 1], title="相关系数"),
                         margin=dict(t=20, l=10, r=10, b=10))
    st.plotly_chart(fig_rc, use_container_width=True)
    rc_recent = float(rc.iloc[-1]) if len(rc) > 0 else 0.0
    st.info(f":bulb: 当前 {win} 日滚动相关 = **{rc_recent:+.3f}**；"
            f"窗口期均值 = **{rc.mean():+.3f}**；"
            f"波动 (std) = **{rc.std():.3f}**")


# ---------- 收益率散点 + 回归 ----------
st.markdown("### 日收益率散点 (黄金 vs 原油)")
ret_df = pd.concat([log_g.rename("oil_ret"),
                    log_o.rename("gold_ret")], axis=1).dropna() * 100
# 哎修复一下 column 命名混淆
ret_df = (pd.concat([log_g.rename("gold_ret"), log_o.rename("oil_ret")],
                    axis=1).dropna() * 100)
if len(ret_df) > 10:
    fig_sc = px.scatter(ret_df, x="oil_ret", y="gold_ret",
                        trendline="ols", opacity=0.5,
                        labels={"oil_ret": "WTI 原油日收益率(%)",
                                "gold_ret": "黄金日收益率(%)"})
    fig_sc.update_layout(height=420, template="plotly_white",
                         margin=dict(t=20, l=10, r=10, b=10))
    st.plotly_chart(fig_sc, use_container_width=True)


# ---------- 解读 ----------
with st.expander(":bulb: 解读：原油与金价的关系"):
    st.markdown("""
    - **正相关 (>0)**：通常出现在通胀预期上行的环境。两者同为大宗商品，受制于全球资金流动性、地缘风险、美元强弱。
    - **负相关 (<0)**：往往出现在原油因供给过剩或需求骤减时单独下跌，但黄金因避险需求上升而走强。
    - **滚动相关变化** 反映市场结构变迁。例如疫情、地缘事件、央行政策切换，都会重置两者关系。
    - **Beta 解读**：Beta ≈ 0.05 表示原油每涨 1%，黄金平均涨 0.05%；Beta < 0 则相反。
    """)
