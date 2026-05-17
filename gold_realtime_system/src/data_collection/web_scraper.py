"""
合法数据爬虫：从新浪财经获取黄金、原油历史日线。

数据源（合法、公开、免费）
--------------------------
1) **新浪财经 国际期货 K 线**  https://stock2.finance.sina.com.cn/futures/
   - 黄金现货:   symbol=XAU
   - 黄金 COMEX: symbol=GC
   - WTI 原油:   symbol=CL
2) **东方财富**                https://push2his.eastmoney.com/api/qt/stock/kline/get
   - WTI 原油: secid=102.CL00Y  (备源)
3) **akshare 沪金主连 (SHFE AU0)** — 国际现货/期货 volume 在 Sina 接口里为 0，
   用上海期货所黄金主连 (CNY/克) 真实交易量作为成交量代理。仅取 volume 列对齐到金价时间轴。

每个品种：先主源、不行换备源；每次请求带退避重试，避免限流。
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from typing import Dict, Optional

import pandas as pd
import requests

from src.utils.logger import get_logger

logger = get_logger(__name__)

_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en-US;q=0.8,en;q=0.7",
}


# ============== 通用工具 ==============
def _http_get(url: str, headers=None, timeout: int = 20,
              max_retries: int = 4, base_wait: float = 4.0) -> Optional[str]:
    """GET 请求带指数退避，返回正文文本；失败返回 None。"""
    headers = headers or _HEADERS
    last_err = None
    for i in range(max_retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code == 200 and len(r.text) > 0:
                return r.text
            last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = repr(e)[:80]
        wait = base_wait * (1.5 ** i)
        logger.info("[retry %d/%d] %s 失败: %s; %.1fs 后重试",
                    i + 1, max_retries, url[:80], last_err, wait)
        time.sleep(wait)
    logger.warning("HTTP 最终失败: %s -> %s", url[:80], last_err)
    return None


# ============== 数据源 1: Sina ==============
_SINA_URL = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/"
             "cb/GlobalFuturesService.getGlobalFuturesDailyKLine?symbol={sym}")


def _from_sina(symbol: str) -> pd.DataFrame:
    """新浪国际期货 K 线，返回字段 [open, high, low, close, volume]。"""
    text = _http_get(_SINA_URL.format(sym=symbol),
                     headers={**_HEADERS, "Referer": "https://finance.sina.com.cn/"})
    if not text:
        return pd.DataFrame()
    m = re.search(r"cb\((.*)\)\s*;?\s*$", text, flags=re.DOTALL)
    if not m:
        logger.warning("Sina %s JSONP 解析失败", symbol)
        return pd.DataFrame()
    try:
        arr = json.loads(m.group(1))
    except Exception as e:
        logger.warning("Sina %s JSON 解析失败: %s", symbol, e)
        return pd.DataFrame()
    if not arr:
        return pd.DataFrame()
    df = pd.DataFrame(arr)
    if "date" not in df.columns:
        return pd.DataFrame()
    for c in ("open", "high", "low", "close", "volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep]
    df = df[~((df.get("open", 0) == 0) & (df.get("close", 0) == 0))]
    return df


# ============== 数据源 2: Eastmoney (备用) ==============
def _from_eastmoney(secid: str, start: str, end: str) -> pd.DataFrame:
    """东方财富 K 线接口；start/end 格式 YYYY-MM-DD。"""
    d1 = start.replace("-", "")
    d2 = end.replace("-", "")
    url = (f"https://push2his.eastmoney.com/api/qt/stock/kline/get?"
           f"secid={secid}&klt=101&fqt=1&beg={d1}&end={d2}"
           f"&fields1=f1,f2,f3,f4,f5"
           f"&fields2=f51,f52,f53,f54,f55,f56,f57")
    text = _http_get(url, headers={**_HEADERS,
                                   "Referer": "https://quote.eastmoney.com/"})
    if not text:
        return pd.DataFrame()
    try:
        j = json.loads(text)
    except Exception:
        return pd.DataFrame()
    data = j.get("data") or {}
    klines = data.get("klines") or []
    if not klines:
        return pd.DataFrame()
    rows = []
    for k in klines:
        parts = k.split(",")
        if len(parts) < 6:
            continue
        rows.append({
            "date": parts[0],
            "open": float(parts[1]),
            "close": float(parts[2]),
            "high": float(parts[3]),
            "low":  float(parts[4]),
            "volume": float(parts[5]) if parts[5] else 0,
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


# ============== 数据源 3: akshare 沪金 (上海期货所 AU0) ==============
def _from_akshare_shfe_au() -> pd.DataFrame:
    """
    上海期货所黄金主力连续 (AU0) 日 K，仅用其 volume 列作为黄金真实成交量代理。

    Sina/Eastmoney 的 GlobalFutures (XAU/GC) 接口对 volume 字段统一返回 0，
    无法用作真实成交量。SHFE AU0 是国内交易所撮合，volume 字段恒真实。
    返回 DataFrame index=date, 含 [open, high, low, close, volume]。
    """
    try:
        import akshare as ak
    except ImportError:
        logger.warning("akshare 未安装，无法获取 SHFE AU0 成交量")
        return pd.DataFrame()
    try:
        df = ak.futures_zh_daily_sina(symbol="AU0")
    except Exception as e:
        logger.warning("akshare SHFE AU0 抓取失败: %s", e)
        return pd.DataFrame()
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep]
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ============== 顶层调度 ==============
def fetch_gold(start: str, end: str) -> pd.DataFrame:
    """
    黄金日线：Sina XAU (现货) 取 OHLC + akshare SHFE AU0 (沪金主连) 取真实成交量。

    Sina GlobalFutures 接口的 XAU/GC volume 字段恒为 0；唯一可靠的真实成交量
    数据源是国内交易所的沪金主连 (上海期货所 AU0，CNY/克)。其计价单位虽与
    现货不同，但日成交量本身就是市场活跃度指标，作为图表 volume 完全适用。

    XAU 抓取失败时整体回退到 Sina GC (价格)，再叠加 SHFE 成交量。
    """
    xau = _from_sina("XAU")
    if not xau.empty:
        xau = xau.loc[(xau.index >= start) & (xau.index <= end)]
    time.sleep(2)
    gc = _from_sina("GC")
    if not gc.empty:
        gc = gc.loc[(gc.index >= start) & (gc.index <= end)]

    base = xau if not xau.empty else gc
    if base.empty:
        logger.error("黄金 OHLC 所有源均失败")
        return pd.DataFrame()
    result = base.copy()

    # 用 SHFE AU0 真实成交量替换 Sina 接口的全零 volume
    shfe = _from_akshare_shfe_au()
    if not shfe.empty and "volume" in shfe.columns:
        shfe_vol = shfe["volume"].reindex(result.index).ffill().bfill()
        base_vol = result.get("volume", pd.Series(0, index=result.index)).fillna(0)
        need_fill = base_vol <= 0
        if "volume" not in result.columns:
            result["volume"] = shfe_vol
        else:
            result.loc[need_fill, "volume"] = shfe_vol[need_fill].values
        logger.info("用 SHFE AU0 补黄金成交量: %d/%d 行替换",
                    int(need_fill.sum()), len(result))
    else:
        logger.warning("SHFE AU0 不可用，volume 可能保持为 0")

    if "volume" not in result.columns or (result["volume"].fillna(0) <= 0).all():
        logger.warning("黄金合并后成交量仍全 0")
    logger.info("黄金抓取完成 %d 行 (%s ~ %s)",
                len(result), result.index.min().date(), result.index.max().date())
    return result


def fetch_oil(start: str, end: str) -> pd.DataFrame:
    """主源 Sina CL；备源 Eastmoney 102.CL00Y。"""
    df = _from_sina("CL")
    if not df.empty:
        df = df.loc[(df.index >= start) & (df.index <= end)]
        if not df.empty:
            logger.info("Sina CL 原油抓取 %d 行 (%s ~ %s)",
                        len(df), df.index.min().date(), df.index.max().date())
            return df
    time.sleep(2)
    df = _from_eastmoney("102.CL00Y", start, end)
    if not df.empty:
        logger.info("Eastmoney 原油抓取 %d 行", len(df))
    else:
        logger.error("原油所有源均失败")
    return df


def fetch_all(start: str, end: str) -> Dict[str, pd.DataFrame]:
    """依次抓取黄金 + 原油，每次之间间隔 3 秒。"""
    out = {}
    out["GOLD"] = fetch_gold(start, end)
    time.sleep(3)
    out["OIL"] = fetch_oil(start, end)
    return out


# ============== 合并 + 输出 ==============
def merge_to_enriched(gold_ohlcv: pd.DataFrame,
                      oil_close: pd.Series) -> pd.DataFrame:
    """合并黄金 OHLCV + 原油 close 列 (金市营业日是基础时间轴)。"""
    if gold_ohlcv.empty:
        return pd.DataFrame()
    base = gold_ohlcv.copy()
    if oil_close is not None and not oil_close.empty:
        base["oil"] = oil_close.reindex(base.index, method="ffill")
        base["oil"] = base["oil"].ffill().bfill()
    else:
        base["oil"] = pd.NA
    return base


def to_mt_csv(df: pd.DataFrame, path: str):
    """保存为 CSV: date;open;high;low;close;volume;oil (小写表头)。"""
    out = df.copy().reset_index()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y.%m.%d 00:00")
    cols = ["date", "open", "high", "low", "close", "volume", "oil"]
    out = out[[c for c in cols if c in out.columns]]
    out.to_csv(path, sep=";", index=False)
    logger.info("写出 CSV: %s (%d 行) 列=%s",
                path, len(out), list(out.columns))


if __name__ == "__main__":
    end_d = date.today().isoformat()
    data = fetch_all("2025-06-07", end_d)
    for k, v in data.items():
        print(f"{k}: {len(v)} 行", v.tail(2) if not v.empty else "(empty)")
