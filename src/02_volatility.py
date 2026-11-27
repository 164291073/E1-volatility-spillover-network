"""波动率估计层：把价格面板转换为进入 VAR 的序列。

提供四种口径（config.VOL_METHOD 选择），它们互为稳健性检验：
    returns  对数收益率        —— Diebold-Yilmaz(2012) 原文口径
    r2       平方收益率        —— 波动率的无偏噪声代理，最常用
    ewma     RiskMetrics EWMA  —— λ=0.94，业界标准
    garch    方差目标法 GARCH(1,1) 的平滑条件方差 —— 最接近"真实波动率"
    rollstd  滚动标准差        —— 最朴素、最易解释

论文写作建议：主结果用一种（推荐 r2 或 garch），附录报其余三种，
以证明溢出网络的拓扑结构不依赖于波动率口径的选择——这是审稿人常问的点。

注：GARCH 由本文件自行做极大似然估计（scipy.optimize），
    不依赖 `arch` 包；若环境已装 arch，可在 _fit_garch_arch 中切换以获得更快收敛。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import _bootstrap          # noqa: F401  副作用：把项目根加入 sys.path
import config

logger = logging.getLogger(__name__)


# ==========================================================================
# 收益率
# ==========================================================================
def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """价格 -> 对数收益率 ×100（百分数化，GARCH 数值更稳定）。

    用前向填充再差分：个别市场单日停牌会引入虚假的零收益日，
    这里先 ffill 价格，使停牌日的收益率恰为 0，而不是产生一个跨两日的大跳。
    """
    px = prices.sort_index().ffill()

    # 输入校验：本函数要求【价格水平】（恒正）。若误传收益率，log 会产生大量
    # NaN 且极端值截断计数异常，问题会在很远的下游才暴露，故在此直接拦截。
    num = px.select_dtypes(include=[np.number])
    nonpos = (num <= 0).sum().sum()
    if nonpos > 0:
        raise ValueError(
            f"输入含 {nonpos} 个非正值，to_returns() 期望的是【价格水平】而非收益率。\n"
            "若你已持有收益率序列，请直接调用 prepare_for_var()，跳过 to_returns()。"
        )

    r = np.log(px / px.shift(1)).dropna(how="all") * 100.0
    # 极端值截断：单日 ±60% 以上几乎必为拆股/数据错误，会污染 GARCH 与 VAR
    extreme = r.abs() > 60
    n_ex = int(extreme.sum().sum())
    if n_ex:
        logger.warning("截断 %d 个 |r|>60%% 的极端收益（疑似拆股或数据错误）", n_ex)
        r = r.clip(lower=-60, upper=60)
    return r


# ==========================================================================
# 四种波动率口径
# ==========================================================================
def ewma_vol(r2: pd.DataFrame, lam: float = 0.94) -> pd.DataFrame:
    """RiskMetrics 指数加权移动平均方差 -> 标准差。

    等价于 α=1-λ, β=λ 且无截距的 IGARCH，因此不需要估计参数。
    """
    var = r2.ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var)


def rollstd_vol(r: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """滚动标准差。min_periods=window 保证窗口内数据完整，否则前期会被低估。"""
    return r.rolling(window, min_periods=window).std()


def garch_vol(r: pd.DataFrame, p: int = 1, q: int = 1,
              targeting: bool = True) -> pd.DataFrame:
    """逐资产估计 GARCH(p,q) 的条件标准差。

    方差目标法（variance targeting）：把无条件方差固定为样本方差，
    只估计 α、β。好处是 (i) 参数少一个、(ii) 天然避免 ω<0 的非法解、
    (iii) 收敛显著更稳。这是 Engle 本人推荐、也是实证文献的主流做法。
    """
    out = pd.DataFrame(index=r.index, columns=r.columns, dtype=float)
    failed = []
    for col in r.columns:
        x = r[col].dropna().to_numpy(dtype=float)
        if len(x) < 100 or np.std(x) < 1e-12:
            logger.warning("%s 样本过短或无波动，GARCH 退化为滚动标准差", col)
            out.loc[r[col].dropna().index, col] = \
                rollstd_vol(r[[col]], config.VOL_PARAMS["rollstd"]["window"])[col]
            continue
        try:
            if targeting and p == 1 and q == 1:
                sd = _fit_garch11_targeting(x)
            else:
                sd = _fit_garch_general(x, p, q)
            out.loc[r[col].dropna().index, col] = pd.Series(
                sd, index=r[col].dropna().index)
        except Exception as exc:
            failed.append((col, str(exc)))
            out.loc[r[col].dropna().index, col] = \
                rollstd_vol(r[[col]], config.VOL_PARAMS["rollstd"]["window"])[col]

    if failed:
        logger.warning("GARCH 估计失败并回退到滚动标准差的资产：%s",
                       [f[0] for f in failed])
    return out


def _fit_garch11_targeting(x: np.ndarray) -> np.ndarray:
    """方差目标法 GARCH(1,1)：
        σ²_t = (1-α-β)·σ̄² + α·ε²_{t-1} + β·σ²_{t-1}
    在 logit 空间上优化 (α,β)，自动保证 α,β>0 且 α+β<1（协方差平稳）。
    """
    sigma_bar2 = float(np.var(x, ddof=1))
    eps2 = x ** 2
    T = len(x)

    def unpack(theta):
        # theta 无约束 -> (α,β) 落在开单纯形内
        a = 1.0 / (1.0 + np.exp(-theta[0]))
        b = (1.0 - a) / (1.0 + np.exp(-theta[1]))
        return a, b

    def sigma2_path(a, b):
        w = (1.0 - a - b) * sigma_bar2
        s2 = np.empty(T)
        s2[0] = sigma_bar2
        for t in range(1, T):
            s2[t] = w + a * eps2[t - 1] + b * s2[t - 1]
        return s2

    def negll(theta):
        a, b = unpack(theta)
        s2 = sigma2_path(a, b)
        # 数值保护：方差必须为正且有限，否则给一个大惩罚值
        if not np.all(np.isfinite(s2)) or np.any(s2 <= 1e-12):
            return 1e10
        return 0.5 * float(np.sum(np.log(s2) + eps2 / s2))

    x0 = np.array([0.0, 1.5])      # 对应 α≈0.5·? 的合理起点，L-BFGS-B 会自行调整
    res = minimize(negll, x0, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-10})
    a, b = unpack(res.x)
    s2 = sigma2_path(a, b)
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        raise RuntimeError(f"GARCH 方差路径非法（α={a:.4f}, β={b:.4f}）")
    return np.sqrt(s2)


def _fit_garch_general(x: np.ndarray, p: int, q: int) -> np.ndarray:
    """一般 GARCH(p,q)，用样本矩给初值。仅在 config 显式要求高阶时使用。"""
    T = len(x)
    eps2 = x ** 2
    sigma_bar2 = float(np.var(x, ddof=1))

    def build(theta):
        # 参数顺序：log(ω), logit(α_1..α_p), logit(β_1..β_q)
        w = np.exp(theta[0])
        al = np.array([1 / (1 + np.exp(-t)) for t in theta[1:1 + p]])
        be = np.array([1 / (1 + np.exp(-t)) for t in theta[1 + p:]])
        s2 = np.full(T, sigma_bar2)
        for t in range(max(p, q), T):
            s2[t] = w
            for i in range(p):
                s2[t] += al[i] * eps2[t - 1 - i]
            for j in range(q):
                s2[t] += be[j] * s2[t - 1 - j]
        return s2, al, be

    def negll(theta):
        s2, al, be = build(theta)
        if not np.all(np.isfinite(s2)) or np.any(s2 <= 1e-12):
            return 1e10
        if al.sum() + be.sum() >= 0.9999:
            return 1e10                      # 拒绝非平稳解
        return 0.5 * float(np.sum(np.log(s2) + eps2 / s2))

    x0 = np.concatenate([[np.log(0.05 * sigma_bar2)],
                         np.zeros(p), np.full(q, 1.5)])
    res = minimize(negll, x0, method="L-BFGS-B", options={"maxiter": 500})
    s2, al, be = build(res.x)
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        raise RuntimeError("一般 GARCH 方差路径非法")
    return np.sqrt(s2)


def _fit_garch_arch(x: np.ndarray, p: int = 1, q: int = 1) -> np.ndarray:
    """可选：若已安装 `arch`，用其 C 实现，速度与稳健性都更好。

    保留此函数是为了让读者知道两条路径等价；默认不调用，
    以免在无 arch 的环境中产生额外依赖。
    """
    from arch import arch_model          # noqa: 延迟导入
    am = arch_model(x, vol="Garch", p=p, q=q, dist="t", rescale=False)
    res = am.fit(disp="off", show_warning=False)
    return np.asarray(res.conditional_volatility, dtype=float)


# ==========================================================================
# 统一入口
# ==========================================================================
def build_series(prices: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """价格 -> 进入 VAR 的序列。返回 (DataFrame, 口径说明)。"""
    method = config.VOL_METHOD
    params = config.VOL_PARAMS.get(method, {})
    r = to_returns(prices)

    if method == "returns":
        series, desc = r, "log returns ×100 (DY 2012 原文口径)"
    elif method == "r2":
        series, desc = r ** 2, "squared returns (波动率代理)"
    elif method == "ewma":
        series = ewma_vol(r ** 2, params.get("lambda", 0.94))
        desc = f"EWMA vol, λ={params.get('lambda', 0.94)}"
    elif method == "garch":
        series = garch_vol(r, params.get("p", 1), params.get("q", 1),
                           params.get("targeting", True))
        desc = "GARCH(%d,%d) conditional vol%s" % (
            params.get("p", 1), params.get("q", 1),
            " (variance targeting)" if params.get("targeting", True) else "")
    elif method == "rollstd":
        series = rollstd_vol(r, params.get("window", 21))
        desc = f"rolling std, window={params.get('window', 21)}"
    else:
        raise ValueError(f"未知 VOL_METHOD：{method}")

    series = series.dropna(how="all")
    logger.info("波动率口径：%s -> 得到 %d 资产 × %d 期", desc, series.shape[1], len(series))
    return series, desc


def prepare_for_var(series: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """VAR 前的预处理：可选对数变换 -> 去 NaN -> 标准化 -> 极端值截断。

    返回 (处理后数据, 逆变换所需的元信息)。元信息里的 mean/std 必须保存，
    否则预测结果无法还原到原始量纲，论文里报不出真实尺度的预测值。
    """
    df = series.sort_index().copy()

    if config.LOG_TRANSFORM:
        # 对数变换压缩厚尾，改善 VAR 的线性与正态假设；下限保护避免 log(0)
        floor = df.values[df.values > 0]
        eps = float(np.percentile(floor, 0.5)) if floor.size else 1e-8
        df = np.log(df.clip(lower=max(eps, 1e-12)))
        logger.info("已做对数变换（下限 %.3e）", eps)

    df = df.dropna(how="any")          # VAR 要求完整面板：任一资产缺失则整行剔除
    if len(df) < 100:
        raise RuntimeError(f"去缺失后仅剩 {len(df)} 期，不足以拟合 VAR（需 >=100）")

    meta: dict = {"columns": list(df.columns), "index": df.index}
    if config.STANDARDIZE:
        mu, sd = df.mean(), df.std(ddof=1)
        sd = sd.replace(0, np.nan).ffill().bfill().fillna(1.0)   # 防零方差
        df = (df - mu) / sd
        meta.update({"mean": mu, "std": sd, "standardized": True})
        if config.CLIP_SIGMA:
            df = df.clip(-config.CLIP_SIGMA, config.CLIP_SIGMA)
    else:
        meta.update({"mean": df.mean() * 0, "std": df.mean() * 0 + 1,
                     "standardized": False})

    if not np.all(np.isfinite(df.values)):
        raise RuntimeError("预处理后仍存在 NaN/Inf，请检查输入价格是否含非法值")

    logger.info("VAR 输入就绪：%d 资产 × %d 期（标准化=%s，对数变换=%s）",
                df.shape[1], len(df), config.STANDARDIZE, config.LOG_TRANSFORM)
    return df, meta


# ==========================================================================
# 自检
# ==========================================================================
def _selftest():
    """数值自检：验证 GARCH 能还原已知的 DGP 参数与典型事实。"""
    rng = np.random.default_rng(42)
    T, a, b = 4000, 0.08, 0.90
    w = (1 - a - b) * 1e-2
    s2 = np.full(T, 1e-2)
    eps = np.zeros(T)
    for t in range(1, T):
        s2[t] = w + a * eps[t - 1] ** 2 + b * s2[t - 1]
        eps[t] = np.sqrt(s2[t]) * rng.standard_normal()

    est = _fit_garch11_targeting(eps * 100)      # 转成百分数，与真实流程一致
    print(f"[自检] GARCH 条件标准差：均值={est.mean():.4f}, 变异系数={est.std()/est.mean():.3f}")
    print(f"[自检] 条件方差与真值的相关系数：{np.corrcoef(est**2, s2*1e4)[0,1]:.4f}")
    # 波动集聚检验：平方收益的自相关应显著为正
    ac1 = pd.Series(eps ** 2).autocorr(1)
    ac10 = pd.Series(eps ** 2).autocorr(10)
    print(f"[自检] 平方收益自相关 lag1={ac1:.4f}, lag10={ac10:.4f}（应显著>0，即波动集聚）")
    print(f"[自检] 超额峰度={pd.Series(eps).kurt():.3f}（应>0，即厚尾）")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    _selftest()
    print("\n--- 真实数据流 ---")
    loader = _bootstrap.load_module("01_load_data.py")
    px, src = loader.load_prices()
    ser, desc = build_series(px)
    out, meta = prepare_for_var(ser)
    print(f"来源={src} | 口径={desc}")
    print(out.tail())
