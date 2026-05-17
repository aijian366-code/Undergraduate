"""
yfinance 实时/历史数据采集器。
- 内置 TTL 缓存避免限频
- 联网失败自动回退到本地 CSV (黄金品种)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd

from src.config import (CACHE_DIR, EXTERNAL_FACTORS, SYMBOLS,
                        YFINANCE_CACHE_TTL)
from src.data_collection.csv_loader import load_xau_csv
from src.utils.logger import get_logger

logger = get_logger(__name__)

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except Exception as e:                                    # pragma: no cover
    yf = None
    _YF_AVAILABLE = False
    logger.warning("yfinance 未安装或导入失败: %s; 将仅使用本地数据", e)


class YFinanceCollector:
    """yfinance 数据采集封装。"""

    def __init__(self, cache_ttl: int = YFINANCE_CACHE_TTL):
        self.cache_ttl = cache_ttl
        self._cache: Dict[str, tuple[float, pd.DataFrame]] = {}
        self.symbols = SYMBOLS

    # ----------- 缓存装饰 -----------
    def _cached(self, key: str, fetch_fn):
        now = time.time()
        if key in self._cache:
            ts, df = self._cache[key]
            if now - ts < self.cache_ttl:
                return df
        df = fetch_fn()
        self._cache[key] = (now, df)
        return df

    # ----------- 历史数据 -----------
    def fetch_history(self, symbol: str, period: str = "1y",
                      interval: str = "1d") -> pd.DataFrame:
        """获取历史 OHLCV，列名转小写。"""
        key = f"hist::{symbol}::{period}::{interval}"
        return self._cached(key, lambda: self._fetch_history_raw(symbol, period, interval))

    def _fetch_history_raw(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
        if not _YF_AVAILABLE:
            return self._fallback_local(symbol)
        try:
            sym = self.symbols.get(symbol, symbol)
            df = yf.download(sym, period=period, interval=interval,
                             progress=False, auto_adjust=False)
            if df is None or df.empty:
                logger.warning("yfinance 返回空: %s", sym)
                return self._fallback_local(symbol)
            # 处理多级列 (yfinance 0.2.40+)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df.columns = [c.lower() for c in df.columns]
            df.index.name = "date"
            keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            return df[keep]
        except Exception as e:
            logger.warning("yfinance 拉取失败: %s -> %s; 回退本地", symbol, e)
            return self._fallback_local(symbol)

    def _fallback_local(self, symbol: str) -> pd.DataFrame:
        """断网/失败时：黄金品种回退本地 CSV，其余返回空 DataFrame。"""
        if symbol.upper() in ("GOLD", "XAU", "GC=F"):
            try:
                return load_xau_csv()
            except Exception as e:
                logger.error("本地回退也失败: %s", e)
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # ----------- 实时（最近 N 分钟） -----------
    def fetch_realtime(self, symbol: str = "GOLD",
                       period: str = "1d", interval: str = "5m") -> pd.DataFrame:
        """获取近实时分钟级数据 (最近 1 天的 5m K 线)。"""
        return self.fetch_history(symbol, period=period, interval=interval)

    # ----------- 多品种 -----------
    def fetch_factors(self, symbols: Optional[Iterable[str]] = None,
                      period: str = "6mo", interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """批量拉取外部因子（DXY/原油/美债等）。"""
        result = {}
        for s in (symbols or EXTERNAL_FACTORS):
            df = self.fetch_history(s, period=period, interval=interval)
            if not df.empty:
                result[s] = df
        return result

    # ----------- 最新价 -----------
    def latest_price(self, symbol: str = "GOLD") -> Optional[float]:
        df = self.fetch_realtime(symbol)
        if df.empty:
            return None
        return float(df["close"].iloc[-1])
