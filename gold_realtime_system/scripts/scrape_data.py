"""
增量爬取入口：拉取黄金 + WTI 原油，从原 CSV 末尾续到今天 (默认)，
合并为带 Oil 列的 CSV: date;open;high;low;close;volume;oil

用法:
    python scripts/scrape_data.py
    python scripts/scrape_data.py --end 2026-05-09
    python scripts/scrape_data.py --backfill-history       # 重新抓全历史，补 oil 列
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import RAW_CSV
from src.data_collection.csv_loader import load_xau_csv
from src.data_collection.web_scraper import (fetch_all, fetch_oil,
                                              merge_to_enriched, to_mt_csv)
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="scrape_data.log")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--end", default=None,
                   help="抓取截止日期 (YYYY-MM-DD)，默认 = 今日")
    p.add_argument("--start", default=None,
                   help="抓取起始日期 (默认: 原 CSV 末尾的下一日)")
    p.add_argument("--backfill-history", action="store_true",
                   help="为历史段也补 Oil 列 (慢，~20 年数据)")
    p.add_argument("--out", default=str(RAW_CSV),
                   help="输出 CSV 路径，默认覆盖 data/raw/XAU_1d_data.csv")
    return p.parse_args()


def main():
    args = parse_args()
    end_date = args.end or date.today().isoformat()

    logger.info("=== 数据爬取开始 ===")
    logger.info("截止日期: %s", end_date)

    # 1) 读现有 CSV
    try:
        original = load_xau_csv(RAW_CSV)
        logger.info("现有 CSV: %d 行, %s ~ %s",
                    len(original), original.index.min().date(),
                    original.index.max().date())
    except Exception as e:
        logger.error("读现有 CSV 失败: %s; 将从 2004-01-01 起全量抓取", e)
        original = pd.DataFrame()

    # 2) 起始日期
    if args.start:
        start_date = args.start
    elif original.empty or args.backfill_history:
        start_date = "2004-01-01"
    else:
        start_date = (original.index.max() + timedelta(days=1)).date().isoformat()

    needs_backfill_oil = (
        not original.empty and not args.backfill_history
        and "oil" not in original.columns
    )

    if start_date > end_date and not needs_backfill_oil:
        logger.info("起始日 %s > 截止日 %s，已是最新；无需更新", start_date, end_date)
        return

    # 3) 抓新段 (黄金 + 油)
    if start_date <= end_date:
        logger.info("抓取新段: %s ~ %s", start_date, end_date)
        data = fetch_all(start_date, end_date)
        gold = data.get("GOLD", pd.DataFrame())
        oil = data.get("OIL", pd.DataFrame())
        if gold.empty:
            logger.warning("新段黄金抓取失败 (可能区间无新交易日)，跳过新段")
            new_part = pd.DataFrame()
        else:
            new_part = merge_to_enriched(
                gold,
                oil["close"] if not oil.empty else pd.Series(dtype=float),
            )
            logger.info("新抓取段合并后 %d 行", len(new_part))
    else:
        new_part = pd.DataFrame()

    # 4) 历史段 oil 回填 (如果原 CSV 缺 oil 列)
    if needs_backfill_oil:
        logger.warning("原 CSV 缺 oil 列，回填 2004-01-01 ~ %s 的 oil",
                       original.index.max().date())
        oil_hist = fetch_oil("2004-01-01",
                             original.index.max().date().isoformat())
        original = original.copy()
        if not oil_hist.empty:
            original["oil"] = oil_hist["close"].reindex(
                original.index, method="ffill")
            original["oil"] = original["oil"].ffill().bfill()
        else:
            logger.error("历史 oil 回填失败")
            original["oil"] = pd.NA

    # 5) 合并
    if args.backfill_history:
        merged = new_part
    elif not original.empty and not new_part.empty:
        merged = pd.concat([original, new_part])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    elif not new_part.empty:
        merged = new_part
    else:
        merged = original

    if merged.empty:
        logger.error("合并后为空，未写出 CSV")
        return

    logger.info("最终合并 CSV: %d 行, %s ~ %s",
                len(merged), merged.index.min().date(), merged.index.max().date())

    # 6) 备份原 CSV，再写出新 CSV
    out_path = Path(args.out)
    if out_path.exists():
        bak = out_path.with_suffix(".csv.bak")
        if not bak.exists():
            shutil.copy2(out_path, bak)
            logger.info("已备份原 CSV: %s", bak)
    to_mt_csv(merged, str(out_path))

    logger.info("=== 数据爬取完成 ===")
    logger.info("数据列: %s", merged.columns.tolist())
    logger.info("最后 3 行:\n%s", merged.tail(3).to_string())


if __name__ == "__main__":
    main()
