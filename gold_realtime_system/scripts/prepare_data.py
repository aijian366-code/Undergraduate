"""
一次性数据准备：原始 CSV -> 清洗 -> 特征工程 -> 落盘到 data/processed/。
用法: python scripts/prepare_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CSV, PROCESSED_CSV
from src.data_collection.csv_loader import load_xau_csv
from src.data_processing.cleaner import clean_ohlcv, quality_report
from src.data_processing.feature_engineering import build_features
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="prepare_data.log")


def main():
    logger.info("=== 数据准备开始 ===")

    raw = load_xau_csv()
    logger.info("原始数据: %d 行", len(raw))

    cleaned = clean_ohlcv(raw, align_bdays=False)
    rep = quality_report(cleaned)
    logger.info("清洗后质量报告: %s", rep)
    cleaned.to_csv(PROCESSED_CSV)
    logger.info("清洗数据保存: %s", PROCESSED_CSV)

    feats = build_features(cleaned)
    feats.to_csv(FEATURES_CSV)
    logger.info("特征数据保存: %s (%d 列)", FEATURES_CSV, feats.shape[1])

    logger.info("=== 数据准备完成 ===")


if __name__ == "__main__":
    main()
