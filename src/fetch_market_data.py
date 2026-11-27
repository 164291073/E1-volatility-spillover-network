"""从 Yahoo Finance 公开 chart API 抓取历史收盘价（无需 API key、无需第三方库）。

为什么用这个渠道：
  本机 pip 安装 yfinance 反复超时；Stooq 的 CSV 端点已加 JavaScript 工作量证明
  反爬挑战（绕过网站的反爬保护不合适）。Yahoo 的 v8 chart 接口是公开数据端点，
  用 Python 标准库 urllib 即可访问，零额外依赖。
  端点：https://query1.finance.yahoo.com/v8/finance/chart/<symbol>?period1=..&period2=..&interval=1d

取哪些标的：
  直接读 config.SAMPLES[ACTIVE_SAMPLE] 的 tickers / labels，
  与 run_all.py 使用同一份配置，避免两处维护。
  若某代码失效，尝试 FALLBACK 里的备选代码。

跨市场日历对齐（重要）：
  各市场节假日不同，按日期并集合并会产生大量 NaN（美国休市日、中国春节等），
  进而触发 config.MAX_MISSING_RATIO 的整列剔除。因此默认取【共同交易日交集】，
  这是跨市场溢出研究的标准做法；交集过少时自动退回"并集 + 前向填充"。

输出：
  data/<ACTIVE_SAMPLE>.csv  日期 + 各资产收盘价宽表（run_all.py 会优先读它）
  data/vix.csv              VIX 单独存放（危机状态标注用，不进入溢出网络）
"""

from __future__ import annotations

import json
import logging
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# 路径引导：本脚本在 src/ 下，需要能 import 项目根的 config
_SRC = Path(__file__).resolve().parent
_ROOT = _SRC.parent
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
logger = logging.getLogger("fetch_market_data")

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?{qs}"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# 主代码失效时的备选（不同数据源对同一指数的记法不一致）
FALLBACK = {
    "^STOXX50E": ["^STOXX50E", "SX5E.VI"],
    "^BSESN": ["^BSESN", "^BSESN.NS"],
    "^MXX": ["^MXX", "MXX.MX"],
    "^TA125.TA": ["^TA125.TA", "TA125.TA"],
    "^IXIC": ["^IXIC", "^NDX"],
}

# 下载区间：抓 config 指定区间的全量数据
PERIOD1 = int(datetime.strptime(config.START_DATE, "%Y-%m-%d")
              .replace(tzinfo=timezone.utc).timestamp())
PERIOD2 = int(time.time())


def _parse_chart_payload(payload: dict, symbol: str) -> pd.Series | None:
    """把 Yahoo chart JSON 解析为收盘价 Series。"""
    chart = payload.get("chart") or {}
    err = chart.get("error")
    if err:
        logger.warning("%s 接口报错：%s", symbol, err)
        return None
    result = chart.get("result") or []
    if not result:
        logger.warning("%s 无 result 数据", symbol)
        return None

    r0 = result[0]
    ts = r0.get("timestamp") or []
    indicators = r0.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])
    close = quotes[0].get("close") if quotes else None

    # 优先用复权收盘价（adjclose），没有则退回原始 close
    adj = indicators.get("adjclose") or []
    values = (adj[0].get("adjclose") if adj and isinstance(adj[0], dict) else None)
    if values is None:
        values = close
    if not ts or not values:
        logger.warning("%s 缺 timestamp 或 close 序列", symbol)
        return None

    # 时间戳是交易所当地开盘时刻的 UTC 秒数 -> 取日期部分作为交易日
    idx = (pd.to_datetime(pd.Series(ts, dtype="int64"), unit="s", utc=True)
           .dt.tz_localize(None).dt.normalize())
    s = pd.Series(values, index=idx, dtype="float64")
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()

    # 剔除明显非法值（停牌日填 0 之类）
    s = s[s > 0]
    if len(s) < 250:
        logger.warning("%s 仅 %d 个有效交易日，样本过短，弃用", symbol, len(s))
        return None
    return s


def fetch_one(symbol: str, retries: int = 4, timeout: int = 30) -> pd.Series | None:
    """抓取单个标的收盘价。失败退避重试，最终失败返回 None（不中断整体）。"""
    qs = urllib.parse.urlencode({
        "period1": PERIOD1, "period2": PERIOD2,
        "interval": "1d", "includePrePost": "false",
        "events": "history",
    })
    url = CHART_URL.format(sym=urllib.parse.quote(symbol, safe=""), qs=qs)

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            s = _parse_chart_payload(payload, symbol)
            if s is not None:
                logger.info("%s -> %d 个交易日（%s ~ %s）",
                            symbol, len(s), s.index.min().date(), s.index.max().date())
                return s
            return None                     # 解析失败通常意味着代码无效，重试无益
        except Exception as exc:
            logger.warning("%s 第 %d/%d 次请求失败：%s", symbol, attempt, retries, exc)
            if attempt < retries:
                time.sleep(2.0 * attempt)   # 线性退避，应对限流
    return None


def fetch_with_fallback(symbol: str) -> pd.Series | None:
    """主代码失败时依次尝试备选代码。"""
    s = fetch_one(symbol)
    if s is not None:
        return s
    for alt in FALLBACK.get(symbol, []):
        if alt == symbol:
            continue
        logger.info("%s 失败，尝试备选代码 %s", symbol, alt)
        s = fetch_one(alt)
        if s is not None:
            return s
    return None


def main() -> int:
    sample = config.ACTIVE_SAMPLE
    spec = config.SAMPLES[sample]
    tickers = spec["tickers"]
    labels = spec.get("labels") or list(tickers)
    if len(labels) != len(tickers):
        logger.error("config.SAMPLES[%s] 的 tickers(%d) 与 labels(%d) 数量不一致",
                     sample, len(tickers), len(labels))
        return 1

    logger.info("抓取样本池 '%s'：%d 个标的，区间 %s ~ %s",
                sample, len(tickers), config.START_DATE,
                datetime.fromtimestamp(PERIOD2, tz=timezone.utc).date())

    series: dict[str, pd.Series] = {}
    failed: list[str] = []
    for ticker, label in zip(tickers, labels):
        s = fetch_with_fallback(ticker)
        if s is not None:
            series[label] = s
        else:
            failed.append(f"{ticker}->{label}")
        time.sleep(0.6)                     # 轻微限速，降低被限流风险

    if failed:
        logger.warning("以下标的未能获取：%s", ", ".join(failed))
    if len(series) < 5:
        logger.error("成功抓取 %d 个，不足 5 个，无法构建有意义的溢出网络。", len(series))
        return 1

    panel = pd.DataFrame(series).sort_index()
    n_union = len(panel)

    # 日历对齐分两步，顺序很重要：
    #   第一步：剔除缺失率过高的列。某些指数（如 STOXX50E）数据起点晚，
    #           若不先剔除，它会把共同交易日交集的起点拖到自己上市那天，
    #           导致【2007-2009 全球金融危机样本整段丢失】——而那恰恰是
    #           波动溢出研究最关键的样本区间。
    #   第二步：对剩余标的取共同交易日交集（dropna）。跨市场溢出研究的标准做法，
    #           避免各市场节假日不同造成的 NaN 与前向填充伪零收益。
    miss = panel.isna().mean()
    sparse = miss[miss > config.MAX_MISSING_RATIO]
    if len(sparse):
        logger.warning("以下标的缺失率 > %.0f%%，先剔除以保留更长样本区间：%s",
                       config.MAX_MISSING_RATIO * 100,
                       {k: f"{v:.1%}" for k, v in sparse.items()})
        panel = panel.drop(columns=sparse.index.tolist())

    clean = panel.dropna()
    if len(clean) >= 1500:
        logger.info("日历对齐：并集 %d 天 -> 共同交易日交集 %d 天（%s ~ %s）",
                    n_union, len(clean), clean.index.min().date(), clean.index.max().date())
        panel_out = clean
    else:
        logger.warning("共同交易日交集仅 %d 行，退回并集 + 前向填充", len(clean))
        panel_out = panel.ffill().dropna(how="all")

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = config.DATA_DIR / f"{sample}.csv"
    panel_out.to_csv(out, encoding="utf-8-sig")
    logger.info("已保存价格面板：%s（%d 资产 × %d 交易日）",
                out, panel_out.shape[1], len(panel_out))

    print(f"\n成功抓取 {len(series)}/{len(tickers)} 个标的")
    print(f"标签：{list(panel_out.columns)}")
    print(f"区间：{panel_out.index.min().date()} ~ {panel_out.index.max().date()}")
    print(f"规模：{panel_out.shape[1]} 资产 × {len(panel_out)} 交易日")
    print(f"文件：{out}")

    # VIX 单独抓取：用于危机状态标注，不进入溢出网络
    vix = fetch_one("^VIX")
    if vix is not None:
        vpath = config.DATA_DIR / "vix.csv"
        pd.DataFrame({"VIX": vix}).to_csv(vpath, encoding="utf-8-sig")
        logger.info("已保存 VIX：%s（%d 交易日）", vpath, len(vix))
    else:
        logger.warning("VIX 未能获取（不影响主流程，危机标注将退回用溢出指数分位数）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
