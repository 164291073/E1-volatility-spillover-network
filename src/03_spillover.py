"""Diebold-Yilmaz 广义方差分解溢出指数（DY 2012 / 2014）与网络构建。

这是整篇论文的方法学核心。实现严格对齐：
  Pesaran & Shin (1998)  广义脉冲响应（不依赖 Cholesky 排序，这是它相对
                         传统方差分解的关键优势——结果与变量排序无关）
  Diebold & Yilmaz (2012) 溢出指数框架（IJF 43(1):57-66）
  Diebold & Yilmaz (2014) 时变滚动窗口与净溢出（IJF 32(1):119-134）

记号：
  N        资产数
  H        预测步长（config.HORIZON）
  Ψ_h      VAR 的 MA 表示系数
  Σ        VAR 残差协方差矩阵，σ_jj = Σ[j,j]
  θ_ij(H)  广义 H 步预测误差方差贡献（随后按行归一化）
  φ_ij(H)  归一化后的广义方差分解：i 的 H 步预测误差方差中归因于 j 的份额

由 φ 导出的溢出指标：
  FROM_i   = Σ_{j≠i} φ_ij   i 从其他所有资产接收的溢出
  TO_i     = Σ_{j≠i} φ_ji   i 向其他所有资产输出的溢出
  TOTAL    = 100 · Σ_{i≠j} φ_ij / N    系统整体关联度（0~100）
  NET_i    = TO_i − FROM_i             净溢出：>0 为风险净输出者，<0 为净接收者
  NET_ij   = (φ_ji − φ_ij)/N · 100     成对净溢出

正确性保障：本文件末尾的 _selftest() 用 config.SYNTH 生成的「核心->外围」
已知结构做还原检验。若算法正确，核心资产的 NET 必须显著为正、外围显著为负。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

import _bootstrap          # noqa: F401  副作用：把项目根加入 sys.path
import config

logger = logging.getLogger(__name__)


# ==========================================================================
# 数据结构
# ==========================================================================
@dataclass
class SpilloverResult:
    """一次 DY 估计的全部产物。集中封装，避免在脚本间传递十几个零散变量。"""
    fevd: np.ndarray                    # (N,N) φ 矩阵，行=接收方 i，列=来源方 j
    labels: list[str]
    horizon: int
    n_lags: int
    n_obs: int
    from_others: np.ndarray = field(default=None)   # (N,) FROM_i，%
    to_others: np.ndarray = field(default=None)     # (N,) TO_i，%
    net: np.ndarray = field(default=None)           # (N,) NET_i，百分点
    total: float = 0.0                              # 系统总溢出，%
    pairwise_net: np.ndarray = field(default=None)  # (N,N) NET_ij
    ic: str = ""
    resid_cov: np.ndarray = field(default=None)

    def as_frame(self) -> pd.DataFrame:
        """整理成 DY 论文里那张标志性的溢出表（含最后一行/列的合计与总指数）。"""
        n = len(self.labels)
        rows = []
        for i in range(n):
            row = [self.fevd[i, j] * 100 for j in range(n)]
            row.append(float(self.from_others[i]))
            rows.append(row)
        rows.append(list(self.to_others) + [self.total])
        rows.append(list(self.net) + [np.nan])

        idx = list(self.labels) + ["TO OTHERS (贡献给他人)", "NET (净溢出)"]
        col = list(self.labels) + ["FROM OTHERS (来自他人)"]
        df = pd.DataFrame(rows, index=idx, columns=col, dtype=float)
        df.attrs["meta"] = {
            "horizon": self.horizon, "n_lags": self.n_lags,
            "n_obs": self.n_obs, "ic": self.ic, "total": self.total,
        }
        return df


# ==========================================================================
# VAR 估计与广义方差分解
# ==========================================================================
def select_lags(data: pd.DataFrame, maxlags: int | None = None,
                ic: str = "aic", log_selection: bool = True) -> int:
    """用信息准则自动选阶，并施加「样本量/参数」约束防止过拟合。

    VAR(K 变量, p 阶) 每个方程有 K·p+1 个参数，共 K 个方程。
    参数爆炸会直接毁掉方差分解的可靠性，因此必须限制。
    """
    maxlags = maxlags or config.VAR_MAXLAGS
    T, K = data.shape
    if T < 50 or K < 2:
        raise ValueError(f"数据不足以拟合 VAR：T={T}, K={K}")

    # 一次性计算可接受的最大阶数，避免原实现从 10、9、...、1 连续刷屏。
    # T / (K*p+1) >= min_obs_per_param  =>  p <= (T/min_obs-1)/K
    max_feasible = max(1, int((T / config.VAR_MIN_OBS_PER_PARAM - 1) // K))
    if maxlags > max_feasible:
        log = logger.warning if log_selection else logger.debug
        log("样本量约束将 maxlags 从 %d 降至 %d（T=%d, K=%d）",
            maxlags, max_feasible, T, K)
        maxlags = max_feasible

    # 这里不需要日期索引。statsmodels 在不规则交易日索引上会反复发出
    # "date index has no frequency" 警告，且该索引不会参与任何 FEVD 计算。
    # 用 RangeIndex 拟合可消除噪声，同时保留 data 的原始索引用于输出日期。
    model = VAR(_numeric_var_frame(data))
    try:
        sel = model.select_order(maxlags)
        lag = int(getattr(sel, ic) or 1)
        if lag < 1:
            lag = 1
    except Exception as exc:
        log = logger.warning if log_selection else logger.debug
        log("信息准则选阶失败（%s），回退到 lag=1", exc)
        lag = 1
    if log_selection:
        logger.info("VAR 选阶：%s -> lag=%d（maxlags=%d）", ic.upper(), lag, maxlags)
    return lag


def _numeric_var_frame(data: pd.DataFrame) -> pd.DataFrame:
    """返回仅用于 VAR 拟合的数值索引副本。

    真实市场数据的交易日索引通常不带固定频率（节假日、跨市场不同交易日），
    statsmodels 会为此打印大量 ValueWarning。VAR 的系数和 FEVD 与日期标签无关，
    因此在内部使用 RangeIndex，外部仍使用原始日期索引保存滚动结果。
    """
    out = data.copy()
    out.index = pd.RangeIndex(len(out))
    return out


def _var_coefficients(res, K: int, p: int) -> np.ndarray:
    """从 statsmodels 拟合结果提取 VAR 系数矩阵组 A_1..A_p。

    res.params 形状为 (K·p+1, K)，行序为 [const, lag1 的各变量, lag2 的各变量, ...]，
    列对应方程。因此滞后 j 的系数块需转置才是 y_t = Σ A_j y_{t-j} 中的 A_j。

    自行提取而非依赖 res.phi 属性：后者只存在于 VARProcess 而非 VARResults，
    且不同 statsmodels 版本行为不一致。
    """
    params = np.asarray(res.params, dtype=float)
    if params.shape != (K * p + 1, K):
        raise RuntimeError(f"VAR 参数形状异常：{params.shape}，期望 {(K*p+1, K)}")
    A = np.empty((p, K, K))
    for j in range(p):
        block = params[1 + j * K: 1 + (j + 1) * K, :]   # (K, K)，行=变量，列=方程
        A[j] = block.T                                   # -> A_j[i,k]：k 的 lag j 对 i 的影响
    return A


def _ma_representation(A: np.ndarray, horizon: int) -> np.ndarray:
    """递推计算 MA(∞) 表示的前 horizon 个系数：Ψ_0..Ψ_{H-1}。

        Ψ_0 = I
        Ψ_h = Σ_{j=1}^{min(h,p)} A_j Ψ_{h-j}

    自行实现而非调用 res.ma_rep(maxn=...)，原因有二：
      (i) 参数名在不同版本间不一致（periods / maxn），自实现彻底版本无关；
      (ii) 递推公式极简，可被 _selftest 中的交叉校验独立验证。
    """
    p, K, _ = A.shape
    psi = np.zeros((horizon, K, K))
    psi[0] = np.eye(K)
    for h in range(1, horizon):
        acc = np.zeros((K, K))
        for j in range(1, min(h, p) + 1):
            acc += A[j - 1] @ psi[h - j]
        psi[h] = acc
    return psi


def generalized_fevd(data: pd.DataFrame, horizon: int,
                     n_lags: int | None = None,
                     log_result: bool = True) -> SpilloverResult:
    """估计 VAR 并计算广义方差分解溢出矩阵。

    步骤：
      1) VAR 拟合 -> 残差协方差 Σ、系数组 A_j -> MA 系数 Ψ_h
      2) 按 Pesaran-Shin 广义 FEVD 计算 H 步预测误差方差贡献
      3) 按行归一化，使每行和为 1（DY 溢出指数口径）
    """
    labels = list(data.columns)
    N = len(labels)
    if N < 2:
        raise ValueError("溢出网络至少需要 2 个资产")
    T = len(data)

    n_lags = n_lags or select_lags(data, log_selection=log_result)
    res = VAR(_numeric_var_frame(data)).fit(n_lags)
    sigma = np.asarray(res.sigma_u, dtype=float)          # (N,N) 残差协方差
    if not np.all(np.isfinite(sigma)):
        raise RuntimeError("VAR 残差协方差含 NaN/Inf，请检查输入是否平稳")

    A = _var_coefficients(res, N, n_lags)
    psi = _ma_representation(A, horizon)                   # (H, N, N)

    # Pesaran-Shin (1998) 广义 FEVD：
    #   θ_ij = [1/σ_jj * Σ_h (e_i' Ψ_h Σ e_j)^2]
    #           / [Σ_h e_i' Ψ_h Σ Ψ_h' e_i]
    # 先算每个 h 的 Ψ_hΣ，避免逐元素 Python 循环；再按行归一化。
    sigma = (sigma + sigma.T) / 2.0       # 消除浮点误差造成的轻微非对称
    sigma_diag = np.maximum(np.diag(sigma), np.finfo(float).eps)
    psi_sigma = np.einsum("hij,jk->hik", psi, sigma)
    numerator = np.sum(psi_sigma ** 2, axis=0) / sigma_diag[np.newaxis, :]
    denom = np.sum(
        np.einsum("hik,hki->hi", psi_sigma, np.swapaxes(psi, 1, 2)),
        axis=0,
    )
    # 上式的 einsum 等价于 diag(Ψ_h Σ Ψ_h')；对极端病态 VAR 做保护。
    denom = np.maximum(denom, np.finfo(float).eps)
    theta = numerator / denom[:, np.newaxis]
    rowsum = theta.sum(axis=1, keepdims=True)
    rowsum = np.where(rowsum < np.finfo(float).eps, np.nan, rowsum)
    phi = theta / rowsum

    if np.any(~np.isfinite(phi)):
        bad = np.argwhere(~np.isfinite(phi))
        raise RuntimeError(f"FEVD 出现非法值，位置：{bad[:5].tolist()}")

    # 归一化校验：φ 每行和必须为 1（这是 DY 方法的基本性质）
    row_err = np.abs(phi.sum(axis=1) - 1.0).max()
    if row_err > 1e-8:
        raise RuntimeError(f"FEVD 行和不为 1，最大偏差 {row_err:.2e}，算法有误")

    offdiag = phi.sum() - np.trace(phi)                    # 非对角元素之和
    from_others = (phi.sum(axis=1) - np.diag(phi)) * 100   # FROM_i，%
    to_others = (phi.sum(axis=0) - np.diag(phi)) * 100     # TO_i，%
    total = 100.0 * offdiag / N
    net = to_others - from_others
    pairwise = (phi.T - phi) / N * 100                     # NET_ij

    out = SpilloverResult(
        fevd=phi, labels=labels, horizon=horizon, n_lags=n_lags, n_obs=T,
        from_others=from_others, to_others=to_others, net=net,
        total=float(total), pairwise_net=pairwise,
        ic=config.VAR_IC, resid_cov=sigma,
    )
    if log_result:
        logger.info("DY 溢出：N=%d, H=%d, lag=%d, T=%d -> TOTAL=%.2f%%",
                    N, horizon, n_lags, T, total)
    return out


def cross_validate_ma(data: pd.DataFrame, horizon: int,
                      n_lags: int) -> float:
    """把自实现的 MA 递推与 statsmodels 官方 ma_rep 对比，返回最大绝对偏差。

    单独成一个函数，是为了让「自实现是否可信」这件事有独立证据，
    而不是靠 _selftest 的间接结果推断。偏差应在 1e-10 量级。
    """
    N = data.shape[1]
    res = VAR(_numeric_var_frame(data)).fit(n_lags)
    A = _var_coefficients(res, N, n_lags)
    mine = _ma_representation(A, horizon)
    try:
        official = np.asarray(res.ma_rep(maxn=horizon), dtype=float)
    except TypeError:                       # 极旧版本参数名不同
        official = np.asarray(res.ma_rep(periods=horizon), dtype=float)
    m = min(len(mine), len(official))
    return float(np.abs(mine[:m] - official[:m]).max())


# ==========================================================================
# 滚动窗口时变溢出（DY 2014）
# ==========================================================================
def rolling_spillover(data: pd.DataFrame, horizon: int,
                      window: int | None = None,
                      step: int | None = None) -> pd.DataFrame:
    """滚动窗口估计，产出时变的总溢出指数与各资产净溢出。

    这是特刊最看重的「预测」维度的原料：时变指数在危机窗口是否先行抬升，
    决定了模型有没有预警价值。计算量较大，config.DO_ROLLING=False 可跳过。
    """
    window = window or config.ROLL_WINDOW
    step = step or config.ROLL_STEP
    T = len(data)
    if T < window + 50:
        raise ValueError(f"样本 {T} 期不足以做 window={window} 的滚动估计")

    # 滚动窗口内资产数固定，滞后阶数沿用全样本选择结果（避免逐窗重新选阶的开销）
    fixed_lag = select_lags(data.iloc[:window])

    rows = []
    starts = range(0, T - window + 1, step)
    logger.info("滚动溢出：%d 个窗口，window=%d, step=%d", len(list(starts)), window, step)
    for s in starts:
        sub = data.iloc[s:s + window]
        try:
            r = generalized_fevd(sub, horizon=horizon, n_lags=fixed_lag,
                                 log_result=False)
        except Exception as exc:
            logger.warning("窗口 %s 拟合失败，跳过：%s", sub.index[0].date(), exc)
            continue
        rec = {"date": sub.index[-1], "total": r.total}
        for lbl, v in zip(r.labels, r.net):
            rec[f"net_{lbl}"] = v
        rows.append(rec)

    if not rows:
        raise RuntimeError("所有滚动窗口均拟合失败，请检查数据与参数")
    df = pd.DataFrame(rows).set_index("date").sort_index()
    logger.info("滚动溢出完成：%d 个有效窗口", len(df))
    return df


# ==========================================================================
# 网络构建
# ==========================================================================
def build_network(result: SpilloverResult,
                  threshold: float | None = None):
    """把 φ 矩阵转成有向加权图：边 j->i 的权重 = φ_ij（j 对 i 的影响份额）。

    注意方向约定：φ_ij 表示 i 的预测误差中来自 j 的部分，
    因此风险/波动的传导方向是 j -> i（列指向行）。
    论文与图中必须明确写出这一约定，否则读者会读反。
    """
    import networkx as nx

    threshold = config.EDGE_THRESHOLD if threshold is None else threshold
    G = nx.DiGraph()
    G.add_nodes_from(result.labels)
    phi = result.fevd
    for i, li in enumerate(result.labels):
        for j, lj in enumerate(result.labels):
            if i == j:
                continue
            w = phi[i, j] * 100          # 转为百分比，便于阈值解读
            if w >= threshold:
                G.add_edge(lj, li, weight=float(w))   # j -> i

    # 把净溢出写成节点属性，画图时可直接用于节点大小与配色
    for lbl, net, to, fr in zip(result.labels, result.net,
                                result.to_others, result.from_others):
        G.nodes[lbl].update({"net": float(net), "to": float(to), "from": float(fr)})

    logger.info("网络：阈值 %.2f%% -> %d 节点 %d 边（原 %d 条可能边）",
                threshold, G.number_of_nodes(), G.number_of_edges(),
                len(result.labels) ** 2 - len(result.labels))
    return G


def network_metrics(G) -> dict:
    """图论指标——特刊点名「网络分析和图论」，这些是论文表 2 的内容。"""
    import networkx as nx

    n = G.number_of_nodes()
    out: dict = {
        "n_nodes": n,
        "n_edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_degree": float(np.mean([d for _, d in G.degree()])),
    }
    # 强连通分量与直径：溢出网络常常不连通，直径需在最大强连通分量上算
    scc = list(nx.strongly_connected_components(G))
    out["n_strongly_connected_components"] = len(scc)
    if scc:
        largest = max(scc, key=len)
        out["largest_scc_size"] = len(largest)
        if len(largest) > 1:
            sub = G.subgraph(largest)
            try:
                out["diameter_largest_scc"] = nx.diameter(sub)
            except nx.NetworkXError:
                out["diameter_largest_scc"] = None
    try:
        out["avg_clustering"] = nx.average_clustering(G, weight="weight")
    except Exception:
        out["avg_clustering"] = None

    # 度中心性：谁在网络中最"重要"
    deg_c = nx.degree_centrality(G)
    out["top5_degree_centrality"] = sorted(deg_c.items(), key=lambda x: -x[1])[:5]
    return out


# ==========================================================================
# 结果表
# ==========================================================================
def net_table(result: SpilloverResult,
              significant: float | None = None) -> pd.DataFrame:
    """各资产的 FROM / TO / NET 汇总表，并按角色分类。

    角色划分是论文的实证发现所在：
      净输出者（NET > 阈值）  系统性风险的源头，监管应重点关注
      净接收者（NET < -阈值） 风险承受方，往往是脆弱环节
    """
    significant = config.NET_SIGNIFICANT if significant is None else significant
    df = pd.DataFrame({
        "FROM_others": result.from_others,
        "TO_others": result.to_others,
        "NET": result.net,
    }, index=result.labels)
    df["NET"] = df["TO_others"] - df["FROM_others"]

    def role(v):
        if v > significant:
            return "净输出者 (net transmitter)"
        if v < -significant:
            return "净接收者 (net receiver)"
        return "中介/中性 (intermediary)"

    df["role"] = df["NET"].apply(role)
    df = df.sort_values("NET", ascending=False)
    df.attrs["total_spillover"] = result.total
    df.attrs["horizon"] = result.horizon
    return df


def pair_table(result: SpilloverResult, top_k: int = 15) -> pd.DataFrame:
    """成对净溢出最强的 top_k 对传导渠道，用于识别主导路径。"""
    rows = []
    N = len(result.labels)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            v = result.pairwise_net[i, j]
            if abs(v) < 1e-9:
                continue
            rows.append({
                "from": result.labels[j], "to": result.labels[i],
                "net_spillover_pp": float(v),
                "gross_phi_pct": float(result.fevd[i, j] * 100),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.reindex(df["net_spillover_pp"].abs().sort_values(ascending=False).index)\
             .head(top_k).reset_index(drop=True)


# ==========================================================================
# 自检：能否还原已知的传导结构
# ==========================================================================
def _selftest() -> None:
    """用 config.SYNTH 的「核心 -> 外围」已知真值检验算法正确性。

    这是把代码交给合作者前最有价值的一步：如果连人为构造的单向传导结构
    都还原不出来，那真实数据上的结果就毫无可信度。
    """
    loader = _bootstrap.load_module("01_load_data.py")
    vol = _bootstrap.load_module("02_volatility.py")

    prices = loader.make_synthetic()
    r = vol.to_returns(prices)

    print("=" * 68)
    print("自检：合成数据的已知真值 = CORE 影响 PERIPH（0.18），反向仅 0.02")
    print("=" * 68)

    # 第一道检验：自实现的 MA 递推 vs statsmodels 官方 ma_rep
    lag = select_lags(r)
    dev = cross_validate_ma(r, config.HORIZON, lag)
    print(f"\n[交叉验证] 自实现 MA 递推 vs statsmodels.ma_rep：最大偏差 = {dev:.3e}")
    assert dev < 1e-8, f"MA 递推与官方实现不一致（偏差 {dev:.2e}）"
    print("✅ MA 递推实现与官方一致")

    res = generalized_fevd(r, horizon=config.HORIZON)
    tbl = net_table(res)
    print(f"\n总溢出指数 TOTAL = {res.total:.2f}%  (H={res.horizon}, lag={res.n_lags})")
    print("\n各资产净溢出（按 NET 降序）：")
    print(tbl.round(2).to_string())

    core = [l for l in res.labels if l.startswith("CORE")]
    periph = [l for l in res.labels if l.startswith("PERIPH")]
    core_net = tbl.loc[core, "NET"].mean()
    periph_net = tbl.loc[periph, "NET"].mean()

    print(f"\n核心资产平均 NET = {core_net:+.2f}  （期望显著为正 = 风险净输出者）")
    print(f"外围资产平均 NET = {periph_net:+.2f}  （期望显著为负 = 风险净接收者）")

    ok = core_net > 0 and periph_net < 0 and core_net - periph_net > 1.0
    print(f"\n还原检验：{'✅ 通过' if ok else '❌ 失败'}")
    if not ok:
        raise AssertionError(
            "DY 溢出算法未能还原已知的传导结构，请检查 generalized_fevd 的实现")

    # 恒等式校验：Σ TO = Σ FROM = TOTAL·N/100
    lhs, rhs = res.to_others.sum(), res.from_others.sum()
    print(f"\n恒等式校验：ΣTO={lhs:.4f}  ΣFROM={rhs:.4f}  差={abs(lhs-rhs):.2e}"
          f"  （必须相等，因为都是非对角元素之和）")
    assert abs(lhs - rhs) < 1e-8, "ΣTO ≠ ΣFROM，FEVD 计算有误"
    assert abs(res.total * len(res.labels) / 100 * 100 - lhs) < 1e-6, \
        "TOTAL 与 ΣTO 不自洽"
    print("✅ 恒等式全部通过")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    _selftest()
