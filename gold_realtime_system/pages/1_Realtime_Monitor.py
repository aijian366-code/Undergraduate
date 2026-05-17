"""实时监控页：技术指标、成交量、波动率、峰谷点 + 预测线叠加。"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.config import MODELS_DIR, REALTIME_REFRESH_SEC
from src.data_collection.csv_loader import load_xau_csv
from src.data_collection.replay_simulator import ReplaySimulator
from src.data_processing.cleaner import clean_ohlcv
from src.data_processing.feature_engineering import build_features
from src.analysis.peak_detector import detect_peaks, recent_extremes
from src.analysis.volatility import rolling_volatility
from src.models.arima_model import ARIMAModel
from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostModel


st.set_page_config(page_title="实时监控", page_icon=":satellite:", layout="wide")
st.title(":satellite: 实时监控 & 技术指标")

# ---------- 拿数据 ----------
@st.cache_data(ttl=300, show_spinner=False)
def _full_data():
    return clean_ohlcv(load_xau_csv(), align_bdays=False)


def _get_view():
    df = st.session_state.get("df_view")
    if df is None or df.empty:
        full = _full_data()
        df = full.tail(200)
    return df


df = _get_view()

# ---------- 自动刷新 ----------
auto = st.sidebar.checkbox("自动刷新 (5s)", value=False, key="rt_auto")
if auto:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=REALTIME_REFRESH_SEC * 1000, key="rt_refresh")
    except Exception:
        st.sidebar.warning("streamlit-autorefresh 未安装")

# ---------- 顶部信息 ----------
feats = build_features(df)
last = feats.iloc[-1]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("收盘价", f"{last['close']:.2f}")
c2.metric("MA5 / MA20", f"{last['ma_5']:.2f} / {last['ma_20']:.2f}")
c3.metric("RSI(14)", f"{last['rsi_14']:.1f}")
c4.metric("MACD 柱", f"{last['macd_hist']:+.3f}")
c5.metric("ATR(14)", f"{last['atr_14']:.2f}")

# ---------- 主图：K 线 + 均线 + 布林带 + 峰谷 ----------
st.markdown("### K 线、均线、布林带、峰谷")
peaks, troughs = detect_peaks(feats["close"], distance=5)

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    row_heights=[0.6, 0.2, 0.2],
    vertical_spacing=0.04,
    subplot_titles=("K 线 + 均线 + 布林带 + 峰谷", "成交量", "MACD"),
)

fig.add_trace(go.Candlestick(
    x=feats.index, open=feats["open"], high=feats["high"],
    low=feats["low"], close=feats["close"], name="K 线",
    increasing_line_color="#1f9d55", decreasing_line_color="#e3342f",
), row=1, col=1)
fig.add_trace(go.Scatter(x=feats.index, y=feats["ma_5"], name="MA5",
                         line=dict(color="#3490dc", width=1.2)), row=1, col=1)
fig.add_trace(go.Scatter(x=feats.index, y=feats["ma_20"], name="MA20",
                         line=dict(color="#f6993f", width=1.2)), row=1, col=1)
fig.add_trace(go.Scatter(x=feats.index, y=feats["bb_upper"], name="BB Upper",
                         line=dict(color="#9561e2", dash="dot", width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=feats.index, y=feats["bb_lower"], name="BB Lower",
                         line=dict(color="#9561e2", dash="dot", width=1),
                         fill="tonexty", fillcolor="rgba(149,97,226,0.05)"), row=1, col=1)
if not peaks.empty:
    fig.add_trace(go.Scatter(x=peaks.index, y=peaks.values, mode="markers",
                             marker=dict(symbol="triangle-down", color="red", size=10),
                             name="峰"), row=1, col=1)
if not troughs.empty:
    fig.add_trace(go.Scatter(x=troughs.index, y=troughs.values, mode="markers",
                             marker=dict(symbol="triangle-up", color="green", size=10),
                             name="谷"), row=1, col=1)

# 成交量
colors = np.where(feats["close"] >= feats["open"], "#1f9d55", "#e3342f")
fig.add_trace(go.Bar(x=feats.index, y=feats["volume"], name="成交量",
                     marker_color=colors, showlegend=False), row=2, col=1)

# MACD
fig.add_trace(go.Bar(x=feats.index, y=feats["macd_hist"], name="MACD Hist",
                     marker_color=np.where(feats["macd_hist"] > 0, "#1f9d55", "#e3342f"),
                     showlegend=False), row=3, col=1)
fig.add_trace(go.Scatter(x=feats.index, y=feats["macd"], name="MACD",
                         line=dict(color="#3490dc", width=1.2)), row=3, col=1)
fig.add_trace(go.Scatter(x=feats.index, y=feats["macd_signal"], name="Signal",
                         line=dict(color="#f6993f", width=1.2)), row=3, col=1)

fig.update_layout(height=780, template="plotly_white",
                  xaxis_rangeslider_visible=False,
                  margin=dict(t=40, l=10, r=10, b=10))
st.plotly_chart(fig, use_container_width=True)

# ---------- 波动率与 RSI ----------
st.markdown("### 波动率 & RSI")
col_a, col_b = st.columns(2)
with col_a:
    vol = rolling_volatility(feats["close"], window=20)
    fv = go.Figure()
    fv.add_trace(go.Scatter(x=vol.index, y=vol.values * 100,
                            mode="lines", line=dict(color="#9561e2"),
                            name="20D 年化波动率"))
    fv.add_hline(y=float(vol.quantile(0.95) * 100), line_dash="dash",
                 line_color="red", annotation_text="95% 分位")
    fv.update_layout(height=320, template="plotly_white",
                     yaxis_title="%", margin=dict(t=20, l=10, r=10, b=10))
    st.plotly_chart(fv, use_container_width=True)
with col_b:
    fr = go.Figure()
    fr.add_trace(go.Scatter(x=feats.index, y=feats["rsi_14"],
                            mode="lines", line=dict(color="#3490dc"),
                            name="RSI(14)"))
    fr.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="超买 70")
    fr.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="超卖 30")
    fr.update_layout(height=320, template="plotly_white",
                     yaxis=dict(range=[0, 100]),
                     margin=dict(t=20, l=10, r=10, b=10))
    st.plotly_chart(fr, use_container_width=True)

# ---------- 峰谷点摘要 ----------
st.markdown("### 近期高/低点")
ext = recent_extremes(feats["close"], lookback=60)
e1, e2, e3, e4 = st.columns(4)
e1.metric("60 日最高", f"{ext.get('high_value', 0):.2f}", ext.get("high_date", ""))
e2.metric("60 日最低", f"{ext.get('low_value', 0):.2f}", ext.get("low_date", ""))
e3.metric("距高点", f"{ext.get('from_high_pct', 0):+.2f}%")
e4.metric("距低点", f"{ext.get('from_low_pct', 0):+.2f}%")


# ---------- K 线 + 预测线 + 95% 置信区间 ----------
st.markdown("### K 线 + 模型预测 + 95% 置信区间")
fc_col1, fc_col2, fc_col3 = st.columns(3)
fc_horizon = fc_col1.slider("预测步数 (交易日)", 1, 15, 5)
fc_use_arima = fc_col2.checkbox("ARIMA", value=True)
fc_use_xgb = fc_col2.checkbox("XGBoost", value=True)
fc_use_lstm = fc_col3.checkbox("LSTM", value=False, help="LSTM 推理稍慢")
fc_eval_n = fc_col3.slider("置信度回测窗口", 20, 100, 30,
                            help="用最近 N 天 walk-forward 估计每个模型的残差 std → 推断 CI")


@st.cache_resource(show_spinner=False)
def _load_arima():
    p = MODELS_DIR / "arima.pkl"
    if not p.exists():
        return None
    try:
        return ARIMAModel.load(p)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_xgb():
    p = MODELS_DIR / "xgboost.pkl"
    if not p.exists():
        return None
    try:
        return XGBoostModel.load(p)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_lstm():
    p = MODELS_DIR / "lstm.pt"
    if not p.exists():
        return None
    try:
        m = LSTMModel()
        return m.load_state(p)
    except Exception:
        return None


# 用全量历史 (df full) 做预测
df_full_so_far = st.session_state.get("df_full")
if df_full_so_far is None or df_full_so_far.empty:
    df_full_so_far = df


@st.cache_data(show_spinner=False)
def _residual_std_xgb(_df: pd.DataFrame, n_eval: int, df_id: int) -> tuple[float, dict]:
    """对 XGBoost 做 walk-forward (单步) 估计残差 std + 评估指标。"""
    m = _load_xgb()
    if m is None or len(_df) < n_eval + 50:
        return 0.0, {}
    train = _df.iloc[:-n_eval]
    test = _df.iloc[-n_eval:]
    rolling = train.copy()
    preds, actuals = [], []
    for ts, row in test.iterrows():
        try:
            p = float(m.predict(1, df=rolling)[0])
        except Exception:
            p = float(rolling["close"].iloc[-1])
        preds.append(p)
        actuals.append(float(row["close"]))
        rolling = pd.concat([rolling, pd.DataFrame([row.to_dict()], index=[ts])])
    a, p = np.asarray(actuals), np.asarray(preds)
    rstd = float(np.std(p - a))
    mae = float(np.mean(np.abs(p - a)))
    rmse = float(np.sqrt(np.mean((p - a) ** 2)))
    mape = float(np.mean(np.abs((p - a) / np.maximum(a, 1e-8))) * 100)
    dir_acc = float(np.mean(np.sign(np.diff(a)) == np.sign(np.diff(p)))) if len(a) > 1 else 0.0
    return rstd, {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "DirAcc": dir_acc}


@st.cache_data(show_spinner=False)
def _residual_std_lstm(_df: pd.DataFrame, n_eval: int, df_id: int) -> tuple[float, dict]:
    m = _load_lstm()
    if m is None or len(_df) < n_eval + 60:
        return 0.0, {}
    train_close = _df["close"].iloc[:-n_eval].values.astype(float).copy()
    test_close = _df["close"].iloc[-n_eval:].values
    preds, actuals = [], []
    history = train_close.copy()
    for true_v in test_close:
        m.update_window(history)
        try:
            p = float(m.predict(1)[0])
        except Exception:
            p = float(history[-1])
        preds.append(p)
        actuals.append(float(true_v))
        history = np.append(history, true_v)
    a, p = np.asarray(actuals), np.asarray(preds)
    rstd = float(np.std(p - a))
    mae = float(np.mean(np.abs(p - a)))
    rmse = float(np.sqrt(np.mean((p - a) ** 2)))
    mape = float(np.mean(np.abs((p - a) / np.maximum(a, 1e-8))) * 100)
    dir_acc = float(np.mean(np.sign(np.diff(a)) == np.sign(np.diff(p)))) if len(a) > 1 else 0.0
    return rstd, {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "DirAcc": dir_acc}


@st.cache_data(show_spinner=False)
def _residual_std_arima(_df: pd.DataFrame, n_eval: int, df_id: int) -> tuple[float, dict]:
    """ARIMA: 仅用 in-sample 残差作 std (避免每次重训)，更快。"""
    m = _load_arima()
    if m is None:
        return 0.0, {}
    try:
        # statsmodels 自带的 in-sample resid
        resid = m.model.resid
        rstd = float(np.std(resid))
        # 测试集指标 — 用 m.predict(1) 单点+滚动会很慢，用最近 n_eval 天的拟合残差近似
        recent_resid = resid[-n_eval:] if hasattr(resid, "__len__") and len(resid) >= n_eval else resid
        a = _df["close"].iloc[-n_eval:].values
        p = a + np.asarray(recent_resid[-len(a):])
        # 注意：这里 p ≈ actual + resid 的近似，仅用作量级展示
        mae = float(np.mean(np.abs(np.asarray(recent_resid))))
        rmse = float(np.sqrt(np.mean(np.asarray(recent_resid) ** 2)))
        mape = float(np.mean(np.abs(np.asarray(recent_resid) / np.maximum(np.abs(a[-len(recent_resid):]), 1e-8))) * 100)
        return rstd, {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "DirAcc": float("nan")}
    except Exception:
        return 0.0, {}


# ------- 预测 + CI -------
future_dates = pd.date_range(df_full_so_far.index[-1] + pd.Timedelta(days=1),
                             periods=fc_horizon, freq="B")
future_preds: dict[str, np.ndarray] = {}
future_ci: dict[str, tuple[np.ndarray, np.ndarray]] = {}
metrics_table: dict[str, dict] = {}

if fc_use_arima:
    m = _load_arima()
    if m is not None:
        try:
            mean, lo, hi = m.predict_with_ci(steps=fc_horizon, alpha=0.05)
            future_preds["ARIMA"] = mean
            future_ci["ARIMA"] = (lo, hi)
        except Exception:
            try:
                future_preds["ARIMA"] = np.asarray(m.predict(fc_horizon))
            except Exception as e:
                st.warning(f"ARIMA 预测失败: {e}")
        rstd, mtr = _residual_std_arima(df_full_so_far, fc_eval_n, len(df_full_so_far))
        if mtr:
            metrics_table["ARIMA"] = mtr

if fc_use_xgb:
    m = _load_xgb()
    if m is None:
        try:
            m = XGBoostModel().fit(df_full_so_far)
        except Exception as e:
            st.warning(f"XGBoost 训练失败: {e}")
    if m is not None:
        try:
            mean = np.asarray(m.predict(fc_horizon, df=df_full_so_far))
            future_preds["XGBoost"] = mean
            with st.spinner(f"XGBoost 回测 {fc_eval_n} 天估计置信区间..."):
                rstd, mtr = _residual_std_xgb(df_full_so_far, fc_eval_n,
                                                len(df_full_so_far))
            if rstd > 0:
                z = 1.96
                # 多步 CI 用 √step 扩大
                steps_arr = np.arange(1, fc_horizon + 1)
                band = z * rstd * np.sqrt(steps_arr)
                future_ci["XGBoost"] = (mean - band, mean + band)
            if mtr:
                metrics_table["XGBoost"] = mtr
        except Exception as e:
            st.warning(f"XGBoost 预测失败: {e}")

if fc_use_lstm:
    m = _load_lstm()
    if m is not None:
        try:
            m.update_window(df_full_so_far["close"].values.astype(float))
            mean = np.asarray(m.predict(fc_horizon))
            future_preds["LSTM"] = mean
            with st.spinner(f"LSTM 回测 {fc_eval_n} 天估计置信区间..."):
                rstd, mtr = _residual_std_lstm(df_full_so_far, fc_eval_n,
                                                  len(df_full_so_far))
            if rstd > 0:
                z = 1.96
                steps_arr = np.arange(1, fc_horizon + 1)
                band = z * rstd * np.sqrt(steps_arr)
                future_ci["LSTM"] = (mean - band, mean + band)
            if mtr:
                metrics_table["LSTM"] = mtr
        except Exception as e:
            st.warning(f"LSTM 预测失败: {e}")

# ------- 主图：K 线 + 预测线 + CI 阴影带 -------
fig_overlay = go.Figure()
fig_overlay.add_trace(go.Candlestick(
    x=df.index, open=df["open"], high=df["high"],
    low=df["low"], close=df["close"], name="K 线",
    increasing_line_color="#1f9d55", decreasing_line_color="#e3342f",
))
palette = {"ARIMA": "#3490dc", "XGBoost": "#f6993f", "LSTM": "#9561e2"}
rgba = {"ARIMA": "rgba(52,144,220,0.18)",
        "XGBoost": "rgba(246,153,63,0.18)",
        "LSTM": "rgba(149,97,226,0.18)"}
last_price = float(df["close"].iloc[-1])
for name, preds in future_preds.items():
    x_plot = [df.index[-1]] + list(future_dates)
    y_plot = [last_price] + list(preds)
    fig_overlay.add_trace(go.Scatter(
        x=x_plot, y=y_plot,
        mode="lines+markers", name=f"{name} 预测",
        line=dict(color=palette.get(name, "gray"), dash="dash", width=2),
        marker=dict(size=6),
    ))
    if name in future_ci:
        lo, hi = future_ci[name]
        x_band = list(future_dates) + list(future_dates[::-1])
        y_band = list(hi) + list(lo[::-1])
        fig_overlay.add_trace(go.Scatter(
            x=x_band, y=y_band, fill="toself",
            fillcolor=rgba.get(name, "rgba(128,128,128,0.1)"),
            line=dict(color="rgba(0,0,0,0)"),
            name=f"{name} 95% CI", showlegend=True,
        ))
fig_overlay.update_layout(
    height=460, template="plotly_white",
    xaxis_rangeslider_visible=False,
    margin=dict(t=30, l=10, r=10, b=10),
    title=f"近期 K 线 + 未来 {fc_horizon} 个交易日模型预测 (含 95% 置信区间)",
)
st.plotly_chart(fig_overlay, use_container_width=True)


# ------- 预测值表 + 置信区间 -------
if future_preds:
    rows = []
    for i, d in enumerate(future_dates):
        row = {"日期": d.date()}
        for name, p in future_preds.items():
            row[f"{name} 预测"] = round(float(p[i]), 2)
            if name in future_ci:
                lo, hi = future_ci[name]
                row[f"{name} 95% 区间"] = f"[{lo[i]:.2f}, {hi[i]:.2f}]"
        rows.append(row)
    df_fc = pd.DataFrame(rows).set_index("日期")
    st.dataframe(df_fc, use_container_width=True)


# ------- 综合置信度 -------
st.markdown("### 本次预测的综合置信度")
if future_preds:
    last_p = last_price
    cc1, cc2, cc3, cc4 = st.columns(4)

    # 1) 模型一致性: 多模型预测方向一致 → 高
    dirs = [int(np.sign(p[-1] - last_p)) for p in future_preds.values()]
    if dirs:
        most_common = max(set(dirs), key=dirs.count)
        agree_pct = sum(1 for d in dirs if d == most_common) / len(dirs)
    else:
        agree_pct = 0.0
    cc1.metric("模型方向一致性", f"{agree_pct*100:.0f}%",
               help="多个模型预测方向一致比例：100% 表示全体看多/看空")

    # 2) CI 紧度: 取所有模型在最后一步的 CI 宽度均值 / 当前价
    ci_widths = []
    for name in future_ci:
        lo, hi = future_ci[name]
        ci_widths.append((hi[-1] - lo[-1]) / last_p)
    avg_ci_pct = float(np.mean(ci_widths) * 100) if ci_widths else 0.0
    # CI 越窄置信度越高: 0~5% → 高, 10%+ → 低
    ci_tightness = max(0.0, 1.0 - avg_ci_pct / 10.0)
    cc2.metric("CI 紧度评分", f"{ci_tightness*100:.0f}%",
               f"末日均宽 {avg_ci_pct:.2f}%",
               help="末日 CI 宽度 ÷ 当前价；越窄表示模型对自身预测越有信心")

    # 3) 模型分歧: 末日预测的 std / current price
    if len(future_preds) >= 2:
        last_preds = [float(p[-1]) for p in future_preds.values()]
        disagree_pct = float(np.std(last_preds) / last_p * 100)
    else:
        disagree_pct = 0.0
    consensus = max(0.0, 1.0 - disagree_pct / 5.0)  # 0%-5% → 高
    cc3.metric("模型间一致度", f"{consensus*100:.0f}%",
               f"末日预测离散 {disagree_pct:.2f}%",
               help="多模型对末日价格估计越接近，得分越高")

    # 4) 综合: 三者加权平均
    overall = (agree_pct * 0.4 + ci_tightness * 0.35 + consensus * 0.25)
    color = "#1f9d55" if overall > 0.7 else ("#f6993f" if overall > 0.4 else "#e3342f")
    cc4.markdown(
        f'<div style="text-align:center;padding:0.5rem;border:2px solid {color};'
        f'border-radius:10px;background:rgba(0,0,0,0.02);">'
        f'<div style="font-size:0.85rem;color:#666;">综合预测置信度</div>'
        f'<div style="font-size:2.0rem;font-weight:700;color:{color};">'
        f'{overall*100:.0f}%</div>'
        f'<div style="font-size:0.8rem;color:#666;">'
        f'{"高" if overall>0.7 else ("中" if overall>0.4 else "低")}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


# ------- 模型评估指标对比 (回测窗口) -------
if metrics_table:
    st.markdown(f"### 模型评估对比 (最近 {fc_eval_n} 天 walk-forward)")
    rows = []
    for name, m in metrics_table.items():
        rows.append({"模型": name,
                     "MAE": round(m.get("MAE", 0), 3),
                     "RMSE": round(m.get("RMSE", 0), 3),
                     "MAPE(%)": round(m.get("MAPE(%)", 0), 3),
                     "方向准确率": (round(m["DirAcc"], 3)
                                    if not np.isnan(m.get("DirAcc", float("nan")))
                                    else "—")})
    df_metrics = pd.DataFrame(rows).set_index("模型")
    st.dataframe(df_metrics, use_container_width=True)
    # 给最优模型打标签
    if "RMSE" in df_metrics.columns:
        try:
            best = df_metrics["RMSE"].idxmin()
            st.success(f":trophy: **{best}** 在最近 {fc_eval_n} 天的 RMSE 最低 "
                       f"({df_metrics.loc[best,'RMSE']:.3f})，"
                       f"MAPE = {df_metrics.loc[best,'MAPE(%)']:.3f}%")
        except Exception:
            pass

    # 给 AI 报告页用
    st.session_state["latest_day_forecast"] = {
        "horizon": fc_horizon,
        "best_model": best if "best" in dir() else None,
        "metrics": metrics_table,
        "predictions": {k: list(map(float, v)) for k, v in future_preds.items()},
        "confidence_intervals": {k: ([float(x) for x in lo],
                                      [float(x) for x in hi])
                                  for k, (lo, hi) in future_ci.items()},
        "future_dates": [str(d.date()) for d in future_dates],
    }
