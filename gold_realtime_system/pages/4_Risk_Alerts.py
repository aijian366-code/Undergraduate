"""风险预警页：实时告警卡片 + 历史告警时间线。"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import REALTIME_REFRESH_SEC
from src.alerts.risk_warning import RiskEngine
from src.data_collection.csv_loader import load_xau_csv
from src.data_processing.cleaner import clean_ohlcv


st.set_page_config(page_title="风险预警", page_icon=":rotating_light:", layout="wide")
st.title(":rotating_light: 实时风险预警")
st.caption("基于价格突破、波动率分位、RSI、MACD 反转等多规则的低延迟告警")


@st.cache_data(ttl=300, show_spinner=False)
def _full():
    return clean_ohlcv(load_xau_csv(), align_bdays=False)


def _df_view():
    df = st.session_state.get("df_view")
    if df is None or df.empty:
        return _full().tail(180)
    return df


# ---------- 引擎 ----------
if "risk_engine" not in st.session_state:
    st.session_state.risk_engine = RiskEngine()
engine: RiskEngine = st.session_state.risk_engine


with st.sidebar:
    auto = st.checkbox("自动刷新", value=False)
    if auto:
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=REALTIME_REFRESH_SEC * 1000, key="alert_refresh")
        except Exception:
            st.warning("streamlit-autorefresh 未安装")
    if st.button(":wastebasket: 清空告警历史", use_container_width=True):
        engine.reset()
        st.rerun()


df = _df_view()
new_alerts = engine.evaluate(df)

# ---------- 弹窗 + 声音报警 ----------
def _play_alert_sound():
    """嵌入一段短促 beep 的 base64 WAV 自动播放。"""
    # 0.4 秒 880Hz 正弦波，base64 预先编码 (~ 14 KB)
    import base64
    import io
    import math
    import struct
    sample_rate = 22050
    duration = 0.35
    freq = 880.0
    n = int(sample_rate * duration)
    buf = io.BytesIO()
    # WAV 头
    buf.write(b'RIFF')
    buf.write(struct.pack('<I', 36 + n * 2))
    buf.write(b'WAVEfmt ')
    buf.write(struct.pack('<IHHIIHH', 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b'data')
    buf.write(struct.pack('<I', n * 2))
    fade = int(sample_rate * 0.02)
    for i in range(n):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i > n - fade:
            env = (n - i) / fade
        v = int(env * 0.5 * math.sin(2 * math.pi * freq * i / sample_rate) * 32767)
        buf.write(struct.pack('<h', v))
    audio_bytes = buf.getvalue()
    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = (
        f'<audio autoplay="true">'
        f'<source src="data:audio/wav;base64,{b64}" type="audio/wav"></audio>'
    )
    st.markdown(audio_html, unsafe_allow_html=True)


# 触发新告警时弹窗 + 声音
sound_enable = st.sidebar.checkbox("开启声音报警", value=True)
toast_enable = st.sidebar.checkbox("开启弹窗 Toast", value=True)

if new_alerts:
    high_or_critical = [a for a in new_alerts if a.severity in ("HIGH", "CRITICAL")]
    if toast_enable:
        for a in new_alerts[:3]:
            icon = {"INFO": ":information_source:", "WARN": ":warning:",
                    "HIGH": ":rotating_light:", "CRITICAL": ":sos:"}.get(a.severity, "")
            try:
                st.toast(f"{icon} [{a.severity}] {a.rule}: {a.message}",
                         icon="⚠️" if a.severity in ("HIGH", "CRITICAL") else "ℹ️")
            except Exception:
                pass
    if sound_enable and high_or_critical:
        _play_alert_sound()


# ---------- 顶部状态卡 ----------
st.markdown("### 当前告警状态")
if new_alerts:
    sev_color = {"INFO": "#3490dc", "WARN": "#f6993f", "HIGH": "#e3342f", "CRITICAL": "#9561e2"}
    cols = st.columns(min(4, len(new_alerts)))
    for i, a in enumerate(new_alerts):
        with cols[i % len(cols)]:
            st.markdown(
                f"""
                <div class="alert-card" style="border-left-color:{sev_color.get(a.severity, '#888')}">
                    <strong style="color:{sev_color.get(a.severity, '#888')}">[{a.severity}] {a.rule}</strong><br/>
                    <span>{a.message}</span><br/>
                    <small>时间: {a.timestamp}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.success(":white_check_mark: 当前无新告警，市场处于正常区间")


# ---------- 历史告警时间线 ----------
st.markdown("### 告警历史 (最近 50 条)")
hist = engine.history(top_n=50)
if hist.empty:
    st.info("尚无历史告警，请尝试启用自动刷新让回放推进，或调低风险阈值")
else:
    st.dataframe(hist[["timestamp", "rule", "severity", "message",
                       "metric_value", "threshold"]].sort_values("timestamp", ascending=False),
                 use_container_width=True, height=400)

    # 时间线图
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])
    fig = px.scatter(
        hist, x="timestamp", y="severity", color="rule",
        size_max=15, hover_data=["message", "metric_value"],
        category_orders={"severity": ["INFO", "WARN", "HIGH", "CRITICAL"]},
        title="告警时间线",
    )
    fig.update_layout(height=320, template="plotly_white",
                      margin=dict(t=40, l=10, r=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # 规则分布
    st.markdown("### 规则触发分布")
    cnt = hist["rule"].value_counts().reset_index()
    cnt.columns = ["rule", "count"]
    fig2 = px.bar(cnt, x="rule", y="count", color="rule", text="count")
    fig2.update_layout(height=300, template="plotly_white", showlegend=False,
                       margin=dict(t=20, l=10, r=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)


with st.expander(":books: 当前规则参数"):
    from src.config import RISK_CFG
    st.json({
        "RSI 超买/超卖": [RISK_CFG.rsi_overbought, RISK_CFG.rsi_oversold],
        "日内振幅阈值": f"{RISK_CFG.intraday_amplitude_threshold * 100:.2f}%",
        "波动率高位分位": RISK_CFG.vol_quantile_alarm,
        "布林带突破容忍度": RISK_CFG.bb_break_pct,
    })
