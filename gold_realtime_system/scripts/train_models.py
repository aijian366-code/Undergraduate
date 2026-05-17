"""
离线训练入口：训练 ARIMA / XGBoost / LSTM 三个模型并保存权重，
同时输出在最近 60 天测试集上的对比指标。
用法: python scripts/train_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CSV, MODELS_DIR, PROCESSED_CSV
from src.data_collection.csv_loader import load_xau_csv
from src.data_processing.cleaner import clean_ohlcv
from src.models.arima_model import ARIMAModel
from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostModel
from src.utils.logger import get_logger
from src.utils.metrics import all_metrics

logger = get_logger(__name__, log_file="train_models.log")


def load_data():
    if PROCESSED_CSV.exists():
        df = pd.read_csv(PROCESSED_CSV, index_col=0, parse_dates=True)
        logger.info("加载预处理数据: %s (%d 行)", PROCESSED_CSV, len(df))
    else:
        df = clean_ohlcv(load_xau_csv(), align_bdays=False)
        logger.info("使用原始数据并清洗: %d 行", len(df))
    return df


def evaluate_arima(train_close: pd.Series, test_close: pd.Series) -> dict:
    logger.info("--- 训练 ARIMA ---")
    m = ARIMAModel().fit(train_close)
    preds = []
    history = train_close.copy()
    for true_v in test_close:
        try:
            p = float(m.predict(1)[0])
        except Exception:
            p = float(history.iloc[-1])
        preds.append(p)
        history = pd.concat([history, pd.Series([true_v], index=[test_close.index[len(preds) - 1]])])
        # 每 10 步重训一次（控制成本）
        if len(preds) % 10 == 0:
            try:
                m = ARIMAModel().fit(history)
            except Exception as e:
                logger.warning("ARIMA 增量重训失败: %s", e)

    metrics = all_metrics(test_close.values, np.asarray(preds))
    logger.info("ARIMA 指标: %s", metrics)
    save_path = MODELS_DIR / "arima.pkl"
    m.save(save_path)
    logger.info("ARIMA 保存: %s", save_path)
    return {"metrics": metrics, "y_pred": preds, "y_true": test_close.values, "test_index": test_close.index}


def evaluate_xgb(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    logger.info("--- 训练 XGBoost ---")
    m = XGBoostModel().fit(train_df)

    preds = []
    rolling = train_df.copy()
    for ts, row in test_df.iterrows():
        try:
            p = float(m.predict(1, df=rolling)[0])
        except Exception:
            p = float(rolling["close"].iloc[-1])
        preds.append(p)
        rolling = pd.concat([rolling, pd.DataFrame([row.to_dict()], index=[ts])])

    metrics = all_metrics(test_df["close"].values, np.asarray(preds))
    logger.info("XGBoost 指标: %s", metrics)
    save_path = MODELS_DIR / "xgboost.pkl"
    m.save(save_path)
    logger.info("XGBoost 保存: %s", save_path)
    return {"metrics": metrics, "y_pred": preds, "y_true": test_df["close"].values, "test_index": test_df.index}


def evaluate_lstm(train_close: pd.Series, test_close: pd.Series) -> dict:
    logger.info("--- 训练 LSTM ---")
    m = LSTMModel().fit(train_close)

    preds = []
    history = train_close.values.astype(float).copy()
    for true_v in test_close:
        m.update_window(history)
        try:
            p = float(m.predict(1)[0])
        except Exception:
            p = float(history[-1])
        preds.append(p)
        history = np.append(history, true_v)

    metrics = all_metrics(test_close.values, np.asarray(preds))
    logger.info("LSTM 指标: %s", metrics)
    save_path = MODELS_DIR / "lstm.pt"
    m.save(save_path)
    logger.info("LSTM 保存: %s", save_path)
    return {"metrics": metrics, "y_pred": preds, "y_true": test_close.values, "test_index": test_close.index}


def main(test_n: int = 60):
    logger.info("=== 模型训练开始 ===")
    df = load_data()
    if len(df) < test_n + 200:
        raise RuntimeError(f"数据量过少 ({len(df)})")

    train_df = df.iloc[:-test_n]
    test_df = df.iloc[-test_n:]

    results = {}
    try:
        results["ARIMA"] = evaluate_arima(train_df["close"], test_df["close"])
    except Exception as e:
        logger.error("ARIMA 失败: %s", e)
    try:
        results["XGBoost"] = evaluate_xgb(train_df, test_df)
    except Exception as e:
        logger.error("XGBoost 失败: %s", e)
    try:
        results["LSTM"] = evaluate_lstm(train_df["close"], test_df["close"])
    except Exception as e:
        logger.error("LSTM 失败: %s", e)

    # 保存对比表
    rows = [{"model": k, **v["metrics"]} for k, v in results.items()]
    if rows:
        cmp = pd.DataFrame(rows).set_index("model").round(4)
        cmp_path = MODELS_DIR / "metrics_compare.csv"
        cmp.to_csv(cmp_path)
        logger.info("评估对比保存: %s\n%s", cmp_path, cmp)

    # 保存预测结果（绘图用）
    if results:
        out = {}
        for k, v in results.items():
            s_pred = pd.Series(v["y_pred"], index=v["test_index"], name=f"{k}_pred")
            s_true = pd.Series(v["y_true"], index=v["test_index"], name="actual")
            out[k] = pd.concat([s_true, s_pred], axis=1)
        merged = None
        for k, d in out.items():
            merged = d if merged is None else merged.join(d.iloc[:, [1]], how="outer")
        merged.to_csv(MODELS_DIR / "predictions_test.csv")
        logger.info("测试集预测保存: %s", MODELS_DIR / "predictions_test.csv")

    logger.info("=== 模型训练完成 ===")


if __name__ == "__main__":
    main()
