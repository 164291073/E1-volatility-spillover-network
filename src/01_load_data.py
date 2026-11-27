"""数据获取层。

设计原则：算法代码与数据来源解耦。所有 loader 返回同一格式——
    DataFrame，index 为 DatetimeIndex（升序），columns 为资产标签，值为收盘价。

优先级：本地 CSV 缓存 > 在线抓取（成功后写入缓存）> 合成数据（仅自检用）。
本地 CSV 约定：文件名与 config.SAMPLES 的键名一致（如 data/global_equity.csv），
    格式可以是收盘价宽表、Yahoo 批量导出、或 date/symbol/close 长表，
    由 _parse_price_frame 自动识别。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


# ==========================================================================
# 合成数据：自检流水线，并作为无网络环境下的开发替代
# ==========================================================================
def make_synthetic() -> pd.DataFrame:
    """生成「溢出结构已知真值」的多资产收益面板。

    为什么需要它：DY 溢出指数的算法正确性无法靠肉眼验证。这里人为构造一个
    核心资产 -> 外围资产的单向传导结构；若 03 脚本的算法正确，它应当还原出
    「核心资产 net spillover 显著为正、外围资产显著为负」。这是整条流水线的
    自证环节，也是把代码交给合作者前最快的一次回归测试。

    同时注入 GARCH(1,1) 波动集聚与 t(5) 厚尾，使样本贴近真实金融收益的典型事实
    （stylized facts），避免用一个过于干净的正态面板把算法「惯坏」。
    """
    s = config.SYNTH
    rng = np.random.default_rng(s["seed"])
    n, T = s["n_assets"], s["n_obs"]
    core = list(s["core_assets"])
    periph = [i for i in range(n) if i not in core]

    # 1) 传导矩阵 A：核心影响外围（强），外围影响核心（弱）
    A = np.zeros((n, n))
    for p in periph:
        for c in core:
            A[p, c] = s["core_to_periphery"]
        for p2 in periph:
            if p2 != p:
                A[p, p2] = s["periphery_to_periphery"]
    for c in core:
        for p in periph:
            A[c, p] = s["periphery_to_core"]
    np.fill_diagonal(A, 0.25)   # 自回归项，保证平稳

    # 谱半径检查：>1 则过程爆炸，合成数据将失去意义
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1.0:
        raise ValueError("合成传导矩阵谱半径 >=1，过程非平稳，请调小 config.SYNTH 中的传导系数")

    # 2) 逐步生成：GARCH 方差 -> t 分布厚尾创新 -> VAR 传导
    alpha, beta = s["garch_alpha"], s["garch_beta"]
    w = (1 - alpha - beta) * 1e-4          # 无条件方差，长记忆水平
    sigma2 = np.full((T, n), 1e-4)
    eps = np.zeros((T, n))
    r = np.zeros((T, n))
    scale = np.sqrt(5 / 3.0)               # t(5) 方差为 5/3，缩放使单位方差
    drift = 0.0003                         # 日度正向漂移，使价格呈上升趋势
    for t in range(1, T):
        sigma2[t] = w + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        z = rng.standard_t(df=5, size=n) / scale
        eps[t] = np.sqrt(sigma2[t]) * z
        r[t] = A @ r[t - 1] + eps[t]

    # 3) 关键：返回【价格】而非收益率。
    #    下游 to_returns() 会做 log 差分，因此这里必须先累积成价格水平，
    #    否则「收益率被当作价格再取 log」会产生负值取对数的 NaN。
    log_px = np.cumsum(r + drift, axis=0)
    prices = 100.0 * np.exp(log_px)        # 起始价 100，恒为正，log 变换安全

    idx = pd.bdate_range("2005-01-03", periods=T, freq="B")
    labels = [("CORE_%d" % i) if i in core else ("PERIPH_%d" % i) for i in range(n)]
    out = pd.DataFrame(prices, index=idx, columns=labels)
    logger.info("生成合成价格面板：%d 资产 × %d 期（已知真值：核心 -> 外围 单向传导）",
                n, T)
    return out


# ==========================================================================
# 本地 CSV
# ==========================================================================
_DATE_COL_NAMES = {"date", "日期", "datetime", "timestamp", "trade_date", "交易日"}


def load_local_csv(name: str) -> pd.DataFrame | None:
    """从 data/<name>.csv 读取价格宽表。文件不存在返回 None（不视为错误）。"""
    path = config.DATA_DIR / f"{name}.csv"
    if not path.exists():
        logger.info("未找到本地缓存：%s", path)
        return None
    df = pd.read_csv(path)
    return _parse_price_frame(df, path)


def _parse_price_frame(df: pd.DataFrame, path) -> pd.DataFrame:
    """把任意常见导出格式规整为「日期索引 × 资产列」的价格宽表。

    兼容三类：
      1) 首列为日期（Date/date/日期 或未命名），其余为价格
      2) Yahoo 多标的批量导出（列名形如 'AAPL.Close' / 'AAPL.Adj Close'）
      3) 长表 date,symbol,close —— 自动透视为宽表
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {str(c).strip().lower(): c for c in df.columns}

    # ---- 情形 3：长表 ----
    sym_key = "symbol" if "symbol" in lower else ("ticker" if "ticker" in lower else None)
    if sym_key and "close" in lower:
        date_col = _find_date_col(df) or df.columns[0]
        wide = df.pivot_table(index=date_col, columns=lower[sym_key],
                              values=lower["close"], aggfunc="last").sort_index()
        wide.index = pd.to_datetime(wide.index, errors="coerce")
        return wide[wide.index.notna()]

    # ---- 情形 1/2：宽表 ----
    date_col = _find_date_col(df)
    if date_col is None:
        raise ValueError(f"{path}: 找不到日期列（请确认首列为日期或含 'Date' 列名）")
    df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]

    # 只保留收盘类列；Yahoo 批量导出会把 Open/High/Low/Volume 一起塞进来
    close_like = [c for c in df.columns
                  if str(c).lower().endswith((".close", " close", ".adj close", "_close"))]
    if close_like:
        df = df[close_like]
        # 'AAPL.Close' -> 'AAPL'；'AAPL.Adj Close' 同样取 ticker 部分
        df.columns = [str(c).split(".")[0].strip() for c in df.columns]
    else:
        df = df.select_dtypes(include=[np.number])

    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    return df.dropna(how="all")


def _find_date_col(df: pd.DataFrame) -> str | None:
    """定位日期列：先按列名匹配，再退化为「首列可被解析为日期」。"""
    for c in df.columns:
        if str(c).strip().lower() in _DATE_COL_NAMES:
            return c
    first = df.columns[0]
    try:
        if pd.to_datetime(df[first], errors="coerce").notna().mean() > 0.8:
            return first
    except (TypeError, ValueError, OverflowError):
        pass
    return None


# ==========================================================================
# 在线抓取
# ==========================================================================
def fetch_yfinance(tickers: list[str], labels: list[str] | None,
                   start: str, end: str, freq: str) -> pd.DataFrame | None:
    """抓取 Yahoo Finance 收盘价。未安装 yfinance 或抓取失败时返回 None，不中断流程。"""
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("未安装 yfinance，跳过在线抓取。安装：pip install yfinance")
        return None

    try:
        raw = yf.download(tickers, start=start, end=end, interval=freq,
                          auto_adjust=config.AUTO_ADJUST,
                          group_by="column", threads=True, progress=False)
    except Exception as exc:            # 限流/网络/ticker 无效，统一降级为「拿不到」
        logger.warning("yfinance 抓取失败：%s", exc)
        return None

    if raw is None or raw.empty:
        logger.warning("yfinance 返回空数据（可能是限流或 ticker 无效）")
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        lvl1 = raw.columns.get_level_values(1)
        price_field = "Close" if "Close" in lvl1 else "Adj Close"
        close = raw.xs(price_field, axis=1, level=1)
    else:
        price_field = "Close" if "Close" in raw.columns else raw.columns[0]
        close = raw[[price_field]]
        close.columns = [tickers[0]]

    close = close.sort_index()
    if labels is not None and len(labels) == close.shape[1]:
        close.columns = labels
    return close.dropna(how="all")


def fetch_akshare(names: list[str], start: str, end: str) -> pd.DataFrame | None:
    """抓取中国申万一级行业指数。未安装 akshare 或全部失败时返回 None。"""
    try:
        import akshare as ak
    except ImportError:
        logger.warning("未安装 akshare，跳过 A 股/行业数据抓取。安装：pip install akshare")
        return None

    s, e = start.replace("-", ""), end.replace("-", "")
    series = {}
    for nm in names:
        try:
            df = ak.index_hist_sw(symbol=nm, period="day")
            df = df.rename(columns={"日期": "date", "收盘": "close"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).set_index("date").sort_index()
            # akshare 的日期为 8 位整数，转成字符串再比较
            mask = (df.index.strftime("%Y%m%d") >= s) & (df.index.strftime("%Y%m%d") <= e)
            series[nm] = df.loc[mask, "close"]
        except Exception as exc:
            logger.warning("akshare 取 %s 失败：%s", nm, exc)
    if not series:
        return None
    return pd.DataFrame(series).sort_index()


# ==========================================================================
# 统一入口
# ==========================================================================
def load_prices(sample_name: str | None = None,
                allow_synthetic: bool = True) -> tuple[pd.DataFrame, str]:
    """加载价格面板，返回 (DataFrame, 数据来源标记)。

    顺序：本地 CSV -> 在线抓取（成功则写回缓存）-> 合成数据（仅当 allow_synthetic）。
    返回的来源标记务必写进论文的数据说明，避免把合成数据的结果误当成真实结果。
    """
    sample_name = sample_name or config.ACTIVE_SAMPLE
    spec = config.SAMPLES[sample_name]

    # 1) 本地缓存优先：保证可复现，也避免重复请求外部接口
    local = load_local_csv(sample_name)
    if local is not None and local.shape[1] >= 2:
        local = _drop_sparse(_clip_range(local))
        logger.info("使用本地缓存：%s（%d 资产 × %d 期）",
                    sample_name, local.shape[1], len(local))
        return local, f"local_csv:{sample_name}"

    # 2) 在线抓取
    if spec["source"] == "yfinance":
        px = fetch_yfinance(spec["tickers"], spec.get("labels"),
                            config.START_DATE, config.END_DATE, config.FREQ)
    elif spec["source"] == "akshare":
        px = fetch_akshare(spec["tickers"], config.START_DATE, config.END_DATE)
    else:
        raise ValueError(f"未知数据源：{spec['source']}")

    if px is not None and px.shape[1] >= 2:
        px = _drop_sparse(_clip_range(px))
        cache = config.DATA_DIR / f"{sample_name}.csv"
        px.to_csv(cache, encoding="utf-8-sig")   # 带 BOM，Excel 打开中文列名不乱码
        logger.info("在线抓取成功，已缓存到 %s（%d 资产 × %d 期）",
                    cache, px.shape[1], len(px))
        return px, f"online:{spec['source']}"

    # 3) 合成数据兜底
    if not allow_synthetic:
        raise RuntimeError(
            f"无法获取 {sample_name} 的真实数据，且已禁用合成数据兜底。\n"
            f"请把收盘价宽表放到：{config.DATA_DIR / (sample_name + '.csv')}"
        )
    logger.warning("未获取到真实数据，回退到合成面板——仅用于自检流水线，"
                   "**不可用于论文结果**")
    return make_synthetic(), "synthetic"


def _clip_range(px: pd.DataFrame) -> pd.DataFrame:
    """按 config 的时间区间裁剪。合成数据日期为虚构，裁剪异常时原样返回。"""
    if px.empty:
        return px
    try:
        px = px.loc[config.START_DATE:config.END_DATE]
    except (KeyError, TypeError):
        pass
    return px.dropna(how="all")


def _drop_sparse(px: pd.DataFrame) -> pd.DataFrame:
    """剔除缺失率过高的资产列，避免单个长期停牌市场拖垮整个面板。"""
    if px.empty:
        return px
    miss = px.isna().mean()
    bad = miss[miss > config.MAX_MISSING_RATIO].index.tolist()
    if bad:
        logger.warning("以下资产缺失率 > %.0f%%，已剔除：%s",
                       config.MAX_MISSING_RATIO * 100, bad)
        px = px.drop(columns=bad)
    return px


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    prices, source = load_prices()
    print(f"\n数据来源：{source}")
    print(f"形状：{prices.shape}")
    print(f"区间：{prices.index.min().date()} ~ {prices.index.max().date()}")
    print(prices.tail())
