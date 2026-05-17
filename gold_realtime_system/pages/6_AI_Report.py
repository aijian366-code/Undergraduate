"""AI 分析报告页：调用 DeepSeek 大模型生成专业的黄金市场分析报告。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.data_collection.csv_loader import load_xau_csv
from src.data_processing.cleaner import clean_ohlcv
from src.llm.deepseek_client import DeepSeekClient
from src.llm.report_builder import (build_context, build_qa_prompt,
                                       build_report_prompt)


st.set_page_config(page_title="AI 分析报告", page_icon=":robot_face:", layout="wide")
st.title(":robot_face: AI 黄金市场分析报告")
st.caption("基于 DeepSeek 大模型 + 系统实时数据，生成专业、结构化的市场分析与决策建议")


@st.cache_data(show_spinner=False)
def _full_data():
    return clean_ohlcv(load_xau_csv(), align_bdays=False)


# ---------- 输入区 ----------
with st.sidebar:
    st.markdown("### 报告参数")
    risk_profile = st.selectbox("风险偏好", ["conservative", "balanced", "aggressive"],
                                index=1)
    model_choice = st.selectbox("LLM 模型", ["deepseek-v4-flash", "deepseek-v4-pro"],
                                index=0,
                                help="flash 速度快; pro 推理更深，更慢更贵")
    api_key_input = st.text_input("API Key (可选; 默认用代码配置)", type="password",
                                   value="")
    st.markdown("---")
    st.caption("先在「预测」页跑一次预测以获得最新预测摘要 → 报告会自动包含。")

# ---------- 数据上下文 ----------
df_view = st.session_state.get("df_view")
df_full = st.session_state.get("df_full")
if df_view is None or df_view.empty:
    df_view = _full_data().tail(180)
    df_full = _full_data()

# 把日级 / 极短期预测都放进上下文
forecast_summary = {}
if "latest_day_forecast" in st.session_state:
    forecast_summary["day_level"] = st.session_state["latest_day_forecast"]
if "latest_intraday_forecast" in st.session_state:
    forecast_summary["intraday"] = st.session_state["latest_intraday_forecast"]

context = build_context(df_view, forecast_summary=forecast_summary,
                         user_risk_profile=risk_profile)


# ---------- 数据快照预览 ----------
with st.expander(":mag: 数据快照预览 (将传给 LLM)", expanded=False):
    st.json(context)

# ---------- 一键生成报告 ----------
st.markdown("### 一键生成专业分析报告")
gen_col1, gen_col2 = st.columns([1, 4])
gen_btn = gen_col1.button(":sparkles: 生成报告", type="primary", use_container_width=True)
clr_btn = gen_col1.button(":wastebasket: 清空", use_container_width=True)
if clr_btn:
    st.session_state.pop("ai_report_text", None)
    st.rerun()

if gen_btn:
    client = DeepSeekClient(api_key=api_key_input or None, model=model_choice)
    messages = build_report_prompt(context)
    placeholder = st.empty()
    accum = ""
    try:
        with st.spinner("DeepSeek 正在分析..."):
            for chunk in client.chat_stream(messages, temperature=0.4, max_tokens=2500):
                accum += chunk
                placeholder.markdown(accum)
        st.session_state["ai_report_text"] = accum
        st.success("报告已生成，可下载或复制")
    except Exception as e:
        st.error(f"调用 LLM 失败: {e}")

# 显示已生成的报告
report_text = st.session_state.get("ai_report_text")
if report_text and not gen_btn:
    st.markdown(report_text)

if report_text:
    st.download_button(
        ":arrow_down: 下载报告 (Markdown)",
        report_text,
        file_name=f"gold_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.md",
        mime="text/markdown",
        use_container_width=False,
    )


# ---------- 自由提问 ----------
st.markdown("---")
st.markdown("### :speech_balloon: 自由提问")
st.caption('基于上方"数据快照"，向分析师助手提问。回答仅基于快照中的数据。')

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

for msg in st.session_state.qa_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

q = st.chat_input("例如：当前 RSI 接近超买，结合波动率你认为短期会回调吗？")
if q:
    st.session_state.qa_history.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    client = DeepSeekClient(api_key=api_key_input or None, model=model_choice)
    messages = build_qa_prompt(context, q)
    with st.chat_message("assistant"):
        ph = st.empty()
        accum = ""
        try:
            for chunk in client.chat_stream(messages, temperature=0.4,
                                             max_tokens=1200):
                accum += chunk
                ph.markdown(accum)
        except Exception as e:
            accum = f":x: 调用失败: {e}"
            ph.markdown(accum)
    st.session_state.qa_history.append({"role": "assistant", "content": accum})
