"""
Streamlit 主入口：黄金价格实时分析系统
启动: streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# 让 pages/ 子页面也能 import src.*
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import RAW_CSV, REALTIME_REFRESH_SEC
from src.data_collection.csv_loader import load_xau_csv
from src.data_collection.replay_simulator import ReplaySimulator
from src.data_collection.yfinance_collector import YFinanceCollector
from src.data_processing.cleaner import clean_ohlcv
from src.analysis.peak_detector import recent_extremes
from src.analysis.volatility import realtime_volatility, rolling_volatility


# ---------- 页面设置 ----------
st.set_page_config(
    page_title="黄金价格实时分析系统",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .big-metric { font-size: 2.5rem; font-weight: 700; }
    .sub-metric { font-size: 1.1rem; color: #888; }
    .signal-buy { color: #1f9d55; font-weight: 700; }
    .signal-sell { color: #e3342f; font-weight: 700; }
    .signal-hold { color: #f6993f; font-weight: 700; }
    .alert-card {
        border-left: 4px solid #e3342f;
        padding: 0.5rem 1rem; margin: 0.3rem 0;
        background: #fff5f5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- 数据加载（带 CSV 文件指纹的缓存） ----------
def _csv_fingerprint() -> tuple[float, int]:
    """用 CSV 的修改时间 + 大小作指纹，CSV 一变则缓存失效。"""
    try:
        st_ = os.stat(RAW_CSV)
        return (st_.st_mtime, st_.st_size)
    except FileNotFoundError:
        return (0.0, 0)


@st.cache_data(show_spinner=False)
def _load_data_cached(fingerprint: tuple[float, int]) -> pd.DataFrame:
    """实际加载 + 清洗。fingerprint 仅用于缓存键。"""
    _ = fingerprint  # 让 streamlit 把它纳入哈希
    return clean_ohlcv(load_xau_csv(), align_bdays=False)


def get_full_data() -> pd.DataFrame:
    return _load_data_cached(_csv_fingerprint())


def get_simulator(start_offset: int = -1) -> ReplaySimulator:
    """获取/重建模拟器；CSV 指纹一变就重建。
    start_offset=-1 表示游标置于 CSV 最后一行 (展示到迄今为止)。"""
    df = get_full_data()
    fp = _csv_fingerprint()
    sim = st.session_state.get("simulator")
    if sim is None or st.session_state.get("simulator_fp") != fp \
       or len(sim.df) != len(df):
        start = max(0, len(df) + start_offset)
        sim = ReplaySimulator(df=df, start_index=start)
        st.session_state.simulator = sim
        st.session_state.simulator_fp = fp
    return sim


def get_collector() -> YFinanceCollector:
    if "yf_collector" not in st.session_state:
        st.session_state.yf_collector = YFinanceCollector()
    return st.session_state.yf_collector


# ---------- 侧边栏 ----------
with st.sidebar:
    st.title(":bar_chart: 黄金分析系统")
    st.caption("Gold Realtime Analysis System")

    st.markdown("### 数据模式")
    data_mode = st.radio(
        "选择模式",
        ["历史回放 (离线)", "yfinance 实时"],
        index=0,
        key="data_mode",
        help="历史回放: 使用本地 CSV 模拟实时；yfinance: 拉取真实金价",
    )

    if data_mode == "历史回放 (离线)":
        sim = get_simulator()
        speed = st.slider("回放速度 (步/刷新)", 1, 30, 5, key="replay_speed")
        sim.speed_x = speed
        st.progress(min(1.0, sim.progress), text=f"进度 {sim.progress*100:.1f}%")
        col_a, col_b = st.columns(2)
        if col_a.button(":fast_forward: 跳到最新", use_container_width=True):
            sim.cursor = max(0, len(sim.df) - 1)
            st.rerun()
        if col_b.button(":arrows_counterclockwise: 重置", use_container_width=True):
            sim.reset(max(0, len(get_full_data()) - 1))
            st.rerun()
    else:
        st.info("将通过 yfinance 拉取 GC=F 实时数据，需联网。")

    st.markdown("### 自动刷新")
    auto_refresh = st.checkbox("启用自动刷新", value=False)
    refresh_sec = st.number_input("刷新间隔 (秒)", 2, 60, REALTIME_REFRESH_SEC)

    st.markdown("---")
    st.markdown("### 缓存控制")
    if st.button(":wastebasket: 清空缓存并刷新", use_container_width=True,
                 help="爬取了新数据后用此按钮"):
        st.cache_data.clear()
        st.cache_resource.clear()
        for k in ("simulator", "simulator_fp", "yf_collector"):
            st.session_state.pop(k, None)
        st.rerun()
    st.caption("使用左上角导航查看各功能页面。")


# ---------- 自动刷新 ----------
if auto_refresh:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=refresh_sec * 1000, key="home_autorefresh")
    except Exception:
        st.warning("streamlit-autorefresh 未安装，自动刷新不可用")


# ---------- 当前数据视图 ----------
if data_mode == "历史回放 (离线)":
    sim = get_simulator()
    if auto_refresh:
        sim.step()
    df_view = sim.current_window(lookback=180)
    df_full_so_far = sim.all_so_far()
    data_source_label = f"历史回放 @ {df_view.index[-1].date()}"
else:
    coll = get_collector()
    df_view = coll.fetch_history("GOLD", period="6mo", interval="1d")
    if df_view.empty:
        st.error("yfinance 拉取失败，回退本地数据")
        df_view = get_full_data().tail(180)
    df_full_so_far = df_view
    data_source_label = "yfinance 实时 (GC=F)"

st.session_state["df_view"] = df_view
st.session_state["df_full"] = df_full_so_far


# ---------- 顶部 KPI ----------
st.title(":moneybag: 黄金价格实时分析系统")
full_data = get_full_data()
st.caption(
    f"数据来源: {data_source_label} | 当前显示窗口截至: "
    f"**{df_view.index[-1].date() if not df_view.empty else 'N/A'}** | "
    f"CSV 总样本: {len(full_data)} 行 ({full_data.index.min().date()} ~ "
    f"{full_data.index.max().date()})"
)

if df_view.empty or len(df_view) < 2:
    st.warning("当前数据不足以展示分析。请等待回放推进或联网。")
    st.stop()

cur = float(df_view["close"].iloc[-1])
prev = float(df_view["close"].iloc[-2])
change = cur - prev
change_pct = change / prev * 100 if prev else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("当前金价 (USD)", f"{cur:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
with col2:
    rv = realtime_volatility(df_view["close"], lookback=5)
    st.metric("短期年化波动率", f"{rv*100:.2f}%")
with col3:
    rv20 = rolling_volatility(df_view["close"], window=20).iloc[-1]
    st.metric("20日年化波动率", f"{rv20*100:.2f}%")
with col4:
    ext = recent_extremes(df_view["close"], lookback=60)
    st.metric("距 60 日高点", f"{ext.get('from_high_pct', 0):+.2f}%",
              f"高: {ext.get('high_value', 0):.2f}")

# ---------- 价格走势图 ----------
st.markdown("### 价格走势 (近期)")
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=df_view.index,
    open=df_view["open"], high=df_view["high"],
    low=df_view["low"], close=df_view["close"],
    name="K 线",
    increasing_line_color="#1f9d55",
    decreasing_line_color="#e3342f",
))
fig.update_layout(
    height=480,
    xaxis_rangeslider_visible=False,
    template="plotly_white",
    margin=dict(t=30, l=10, r=10, b=10),
)
st.plotly_chart(fig, use_container_width=True)

# ---------- 系统说明 ----------
with st.expander(":books: 系统功能导航", expanded=False):
    st.markdown("""
    1. **实时监控**：技术指标、K 线、波动率 + **多模型预测线 + 95% 置信区间 + 综合置信度评分 + 评估指标对比**
    2. **关联分析**：黄金 vs WTI 原油 (本地 oil 列) 的滚动相关 / 散点回归
    3. **风险预警**：实时告警 + Toast 弹窗 + 声音报警 + 历史时间线
    4. **决策辅助**：买卖信号 + 简单回测 + 风险提示 (置信度已优化)
    5. **AI 分析报告**：DeepSeek 大模型生成专业市场分析报告 + 自由问答
    """)
