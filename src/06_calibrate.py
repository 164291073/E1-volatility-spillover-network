"""L5 智能标定层：用进化算法把 ABM 参数拟合到真实数据。

这是研究框架的第二阶段核心工作，直接回应两个已确诊的硬伤：
  (i)  H=21 bias = −20.29（中长期系统性低估）
  (ii) 80% 区间覆盖率仅 0.31~0.48（名义 0.80）——仿真方差尺度偏窄一倍多
两者根因相同：config.py 里的 ABM 参数全是手工设定，从未对真实数据拟合过。

============================================================================
双目标设计
============================================================================
  F1 典型事实失配度：厚尾、波动集聚(lag1/lag10)、原始收益无自相关
     —— 保证"仿真像真实市场"
  F2 溢出指数失配度：总溢出指数的水平与波动幅度
     —— 保证"预测口径与 DY 真值对齐"

两目标可能冲突（过度拟合溢出水平会牺牲典型事实），因此用多目标进化算法
求 Pareto 前沿，而非单目标加权。这正是创新点3的技术载体：
前沿上的每一组参数都能复现典型事实，若预测结论在前沿上稳健，
就能挡掉 ABM 最致命的批评——"结论是某组调出来的参数造成的"。

============================================================================
三个必须正视的实现要点
============================================================================
1) 平稳性不用罚函数，而是重新参数化：
     persist ∈ [0.50, 0.995]，gamma = persist·w_gamma，
     alpha = (persist−gamma)·w_alpha，beta = persist−gamma−alpha
   于是 alpha+beta+gamma ≡ persist < 1 恒成立，搜索预算不浪费在不可行域。

2) 共同随机数（CRN）：所有候选参数用同一组固定种子评估。
   ABM 带蒙特卡洛噪声，若每个候选用不同随机流，EA 会把"运气好的参数"
   误认为"好参数"。本项目在冲击测试里已吃过这个亏（对照组与压力组复用
   同一实例导致 RNG 状态推进），故在此强制 CRN。

3) 杠杆效应【故意排除】在 F1 之外：
   本 ABM 是对称 GARCH 型方差递推，结构上不产生杠杆效应（负收益放大波动），
   而真实数据有。把它放进目标函数只会逼优化器去拟合一个模型做不到的东西，
   从而扭曲其余参数。正确做法是排除它，并作为已知模型局限如实报告。

============================================================================
依赖
============================================================================
仅用 numpy + scipy（differential_evolution）+ joblib（并行）。
NSGA-II 自行实现（非支配排序 + 拥挤距离），因为本机未装 pymoo，
且自实现可与项目其余部分保持零额外依赖。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap                 # noqa: F401  副作用：把项目根加入 sys.path
import config

logger = logging.getLogger(__name__)

spillover = _bootstrap.load_module("03_spillover.py")
abm_mod = _bootstrap.load_module("05_abm_forecast.py")
loader = _bootstrap.load_module("01_load_data.py")
vol_mod = _bootstrap.load_module("02_volatility.py")

ABMParams = abm_mod.ABMParams
VolatilityNetworkABM = abm_mod.VolatilityNetworkABM


# ==========================================================================
# 搜索空间
# ==========================================================================
# (名称, 下界, 上界)。顺序即 theta 向量的分量顺序。
BOUNDS: list[tuple[str, float, float]] = [
    ("beta_switch",   0.20, 8.00),    # Brock-Homes 切换强度
    ("kappa_fund",    0.00, 0.50),    # 基本面回复强度
    ("momentum_gain", 0.00, 2.00),    # 动量信号斜率（tanh 前）
    ("noise_weight",  0.00, 2.00),    # 噪声交易者权重
    ("network_gain",  0.00, 1.50),    # 收益通道网络传导强度
    ("persist",       0.50, 0.995),   # alpha+beta+gamma（平稳性上界）
    ("w_gamma",       0.00, 0.60),    # gamma 在 persist 中的份额（波动传染通道）
    ("w_alpha",       0.00, 1.00),    # alpha 在 (persist−gamma) 中的份额
    # 创新项 t 分布自由度：决定厚尾上限。必须 >2（否则方差无穷）。
    # 上界 30 时 t(30) 已接近正态（超额峰度 6/28≈0.21），足以覆盖"接近正态"的一端；
    # 下界 2.2 时超额峰度 6/(df-4) 在 df→4 处发散，故取 2.2 使峰度可达约 33，
    # 足以覆盖真实数据的 kurtosis=10.59。
    ("innov_df",      2.20, 30.00),
]
PARAM_NAMES = [b[0] for b in BOUNDS]
LOWER = np.array([b[1] for b in BOUNDS])
UPPER = np.array([b[2] for b in BOUNDS])

# 固定不搜索的字段：momentum_lookback 决定初始化窗口 k，变动会破坏 CRN 的
# 随机流对齐，故固定；n_agents_per_asset 是离散结构性参数，单独做敏感性分析。
FIXED_KW = {"momentum_lookback": 5, "n_agents_per_asset": 40,
            "shock_prob": 0.0, "shock_size": 4.0, "calib_steps": 60,
            "divergence_guard": 50.0}

# F1 使用的典型事实指标（杠杆效应被有意排除，见模块 docstring 第 3 点）
FACT_KEYS = ["kurtosis", "abs_acf_lag1", "abs_acf_lag10", "raw_acf_lag1"]
# 每个指标的分母下限，防止真实值接近 0 时相对误差爆炸
FACT_FLOOR = {"kurtosis": 1.0, "abs_acf_lag1": 0.05,
              "abs_acf_lag10": 0.03, "raw_acf_lag1": 0.05}
# raw_acf_lag1 的目标是 0（收益应无自相关），不是真实值本身；
# 但真实数据也有微小非零值，故仍以真实值为参照，只是给它较低权重。
FACT_WEIGHTS = {"kurtosis": 1.0, "abs_acf_lag1": 1.0,
                "abs_acf_lag10": 0.6, "raw_acf_lag1": 0.4}


def theta_to_params(theta: np.ndarray) -> ABMParams:
    """把连续向量 theta 映射为 ABMParams，并保证平稳性恒成立。

    重新参数化的好处：alpha+beta+gamma ≡ persist < 1 是构造性成立的，
    不需要罚函数，也不会因数值误差越界。
    """
    theta = np.clip(np.asarray(theta, dtype=float), LOWER, UPPER)
    d = dict(zip(PARAM_NAMES, theta))

    persist = d["persist"]
    gamma = persist * d["w_gamma"]
    alpha = (persist - gamma) * d["w_alpha"]
    beta = persist - gamma - alpha

    # 构造性保证，但仍显式断言一次——若哪天改了映射，这里会立刻抓到
    assert alpha >= 0 and beta >= 0 and gamma >= 0, f"负参数：{alpha},{beta},{gamma}"
    assert alpha + beta + gamma < 1.0, f"平稳性被破坏：{alpha+beta+gamma}"

    return ABMParams(
        beta_switch=d["beta_switch"],
        kappa_fund=d["kappa_fund"],
        momentum_gain=d["momentum_gain"],
        noise_weight=d["noise_weight"],
        network_gain=d["network_gain"],
        var_alpha=alpha, var_beta=beta, var_gamma=gamma,
        # 创新项自由度：决定厚尾上限，是标定的关键参数之一
        innov_df=d["innov_df"],
        **FIXED_KW,
    )


# ==========================================================================
# 数据准备：真实数据的参照统计量
# ==========================================================================
@dataclass
class CalibrationContext:
    """标定所需的全部上下文。一次性构建后只读，供并行 worker 共享。"""
    network: np.ndarray            # DY 溢出矩阵（作为 ABM 交互结构）
    labels: list[str]
    init_returns: np.ndarray       # 仿真初始化用的真实收益窗口
    real_facts: dict[str, float]   # 真实典型事实（跨资产均值）
    real_fact_scale: dict[str, float]  # 归一化尺度（跨资产 std，带下限）
    real_total: float              # 真实总溢出指数（200 天滚动窗口中位数）
    real_total_scale: float        # 溢出指数的归一化尺度
    real_var: float                # 真实收益的平均方差（参照窗口，用于方差尺度比）
    sim_steps: int
    seeds: tuple[int, ...]         # CRN 固定种子
    fevd_lag: int

    def summary(self) -> str:
        return (f"network={self.network.shape}, sim_steps={self.sim_steps}, "
                f"seeds={self.seeds}, real_total={self.real_total:.2f}%, "
                f"real_facts={ {k: round(v, 4) for k, v in self.real_facts.items()} }")


def build_context(sim_steps: int = 2000, seeds: tuple[int, ...] = (11, 23, 37),
                  data: pd.DataFrame | None = None,
                  rolling_csv: Path | None = None) -> CalibrationContext:
    """构建标定上下文：加载真实数据、估溢出网络、算参照统计量。

    sim_steps 取 2000 的理由：kurtosis 是四阶矩，样本太短估计噪声大；
    实测 2000 步仿真约 1.4 秒，是可接受的折中。

    【F2 的口径必须与预测任务一致 —— 此前的设计缺陷已修正】
      预测层（abm_forecast_spillover）比较的是【200 天滚动窗口】上的溢出指数。
      最初版本的 real_total 却是在 sim_steps（如 2000 天）长窗口上算的单个 FEVD，
      两侧口径不同。实测差异巨大：同一段数据，200 天窗 TOTAL=42.31%，
      400 天窗 TOTAL=19.01%——窗口长度本身就会显著改变溢出指数水平。
      若照原样标定，等于在优化一个与预测目标无关的量，标定再成功也改善不了预测。
      因此这里改为：real_total = 参照期内【日频 200 天滚动溢出指数的中位数】，
      仿真侧（见 _simulate_stats）同样只取【尾部 200 天窗口】做 FEVD，逐字对齐。
    """
    if data is None:
        px, src = loader.load_prices()
        logger.info("标定数据来源：%s", src)
        series, _ = vol_mod.build_series(px)
        data, _meta = vol_mod.prepare_for_var(series)

    W = config.ROLL_WINDOW
    if len(data) < W + sim_steps:
        raise ValueError(f"数据长度 {len(data)} 不足以支撑 window={W} + sim_steps={sim_steps}")

    # 参照窗口：取样本末段（最近的市场状态）
    ref = data.iloc[-sim_steps:]
    res_emp = spillover.generalized_fevd(data.iloc[-W:], horizon=config.HORIZON)

    # 真实典型事实：跨资产取均值作为参照，跨资产 std 作为归一化尺度
    sf = abm_mod.stylized_facts_check(ref.to_numpy(dtype=float))
    per_asset = sf.drop(index="MEAN")
    real_facts = {k: float(per_asset[k].mean()) for k in FACT_KEYS}
    real_fact_scale = {
        k: max(float(per_asset[k].std(ddof=1)), FACT_FLOOR[k]) for k in FACT_KEYS
    }

    # ---- 真实溢出指数参照：必须与预测任务同为 200 天滚动窗口口径 ----
    real_total, real_total_src = _real_rolling_total(data, ref.index, W, rolling_csv)

    init_returns = data.iloc[-(W + 10):-W].to_numpy(dtype=float)  # 参照窗口之前的 10 期
    if init_returns.shape[0] < 10:
        init_returns = data.iloc[-10:].to_numpy(dtype=float)

    ctx = CalibrationContext(
        network=res_emp.fevd, labels=res_emp.labels,
        init_returns=init_returns,
        real_facts=real_facts, real_fact_scale=real_fact_scale,
        real_total=real_total,
        real_total_scale=max(abs(real_total) * 0.15, 2.0),
        # 真实方差参照必须用长参照窗口，绝不能用 init_returns（仅 10 期，估方差极不稳）
        real_var=float(np.mean(np.var(ref.to_numpy(dtype=float), axis=0))),
        sim_steps=sim_steps, seeds=tuple(seeds),
        fevd_lag=int(res_emp.n_lags),
    )
    logger.info("真实溢出指数参照 = %.3f%%（来源：%s）", real_total, real_total_src)
    logger.info("标定上下文：%s", ctx.summary())
    return ctx


def _real_rolling_total(data: pd.DataFrame, ref_index, window: int,
                        rolling_csv: Path | None = None) -> tuple[float, str]:
    """参照期内【日频 200 天滚动溢出指数】的中位数，与预测任务同口径。

    优先复用 run_all.py 已算好的 rolling_spillover.csv（3622 个窗口），避免重算；
    文件不存在或与参照区间不匹配时退回自行计算（step=5 以控制耗时）。
    用中位数而非均值：滚动指数在危机期有厚尾尖峰，中位数对"水平参照"更稳健。
    """
    csv_path = rolling_csv or (config.OUTPUT_DIR / "rolling_spillover.csv")
    if csv_path.exists():
        try:
            roll = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if "total" in roll.columns:
                sub = roll.loc[ref_index.min():ref_index.max(), "total"].dropna()
                if len(sub) >= 20:
                    return float(sub.median()), f"缓存 {csv_path.name}（{len(sub)} 窗口）"
                logger.warning("缓存 rolling_spillover 在参照期内仅 %d 个窗口，改用自行计算",
                               len(sub))
        except Exception as exc:
            logger.warning("读取 %s 失败（%s），改用自行计算", csv_path.name, exc)

    # 退回自行计算：只在参照期内滚动，step=5 控制耗时
    pos0 = int(data.index.searchsorted(ref_index.min()))
    pos1 = int(data.index.searchsorted(ref_index.max()))
    sub = data.iloc[max(0, pos0):pos1 + 1]
    if len(sub) < window + 20:
        sub = data.iloc[-(window + max(len(ref_index), 20)):]
    roll = spillover.rolling_spillover(sub, horizon=config.HORIZON,
                                       window=window, step=5)
    vals = roll["total"].dropna()
    if vals.empty:
        raise RuntimeError("无法计算真实滚动溢出指数参照")
    return float(vals.median()), f"自行计算（{len(vals)} 窗口，step=5）"


# ==========================================================================
# 目标函数
# ==========================================================================
def _simulate_stats(theta: np.ndarray, ctx: CalibrationContext) -> dict | None:
    """跑 CRN 多种子仿真，返回典型事实与溢出指数。失败返回 None。

    CRN：无论 theta 为何，都用 ctx.seeds 这同一组种子，
    使不同候选之间的差异只来自参数本身，而非随机流。

    口径对齐（与 build_context 的修正配套）：
      F1 典型事实用【全长仿真】估计——四阶矩需要长样本才稳；
      F2 溢出指数只用【尾部 ROLL_WINDOW=200 天】做 FEVD，
      与真实侧的 200 天滚动窗口逐字对齐。两者用不同长度是刻意的：
      典型事实要求样本长，溢出指数要求口径同。
    """
    params = theta_to_params(theta)
    W = config.ROLL_WINDOW
    facts_acc: list[pd.DataFrame] = []
    totals: list[float] = []

    for sd in ctx.seeds:
        try:
            model = VolatilityNetworkABM(ctx.network, ctx.labels,
                                         params=params, seed=sd)
            sim = model.simulate(ctx.sim_steps, ctx.init_returns)
        except RuntimeError as exc:            # 发散护栏触发
            logger.debug("theta 发散（seed=%d）：%s", sd, exc)
            return None
        except Exception as exc:
            logger.debug("theta 仿真失败（seed=%d）：%s", sd, exc)
            return None

        ret = sim["returns"]
        if not np.all(np.isfinite(ret)):
            return None
        facts_acc.append(abm_mod.stylized_facts_check(ret))

        # 溢出指数：只取尾部 W 天，与真实侧 200 天滚动窗口同口径。
        # 若仿真长度不足 W（不应发生，但防御性处理），退回全长。
        tail = ret[-W:] if len(ret) >= W else ret
        sr = pd.DataFrame(tail, columns=ctx.labels, index=pd.RangeIndex(len(tail)))
        try:
            r_sim = spillover.generalized_fevd(sr, horizon=config.HORIZON,
                                               n_lags=ctx.fevd_lag,
                                               log_result=False)
            totals.append(float(r_sim.total))
        except Exception as exc:
            logger.debug("theta 的 FEVD 失败（seed=%d）：%s", sd, exc)
            return None

    if not totals:
        return None

    # 跨种子聚合：典型事实取 MEAN 行的均值，溢出指数取中位数（抗单条路径异常）
    mean_rows = pd.DataFrame([f.loc["MEAN"] for f in facts_acc])
    facts = {k: float(mean_rows[k].mean()) for k in FACT_KEYS}
    return {"facts": facts, "total": float(np.median(totals)),
            "total_sd": float(np.std(totals, ddof=1)) if len(totals) > 1 else 0.0}


def f1_stylized_facts(out: dict, ctx: CalibrationContext) -> float:
    """F1：典型事实失配度（各指标按真实跨资产 std 归一化后加权求和）。

    归一化的必要性：kurtosis 量级约 1e0~1e1，ACF 约 1e-1，
    直接相加会让 kurtosis 完全主导。除以各自的跨资产 std 后，
    每个指标变成"偏离真实多少个标准差"，量纲统一且可解释。
    """
    loss = 0.0
    for k in FACT_KEYS:
        sim_v = out["facts"].get(k, np.nan)
        real_v = ctx.real_facts[k]
        scale = ctx.real_fact_scale[k]
        if not np.isfinite(sim_v):
            return 1e6                      # 统计量算不出（如方差为 0）视为完全失配
        loss += FACT_WEIGHTS[k] * abs(sim_v - real_v) / scale
    return float(loss / sum(FACT_WEIGHTS.values()))


def f2_spillover(out: dict, ctx: CalibrationContext) -> float:
    """F2：溢出指数失配度（水平偏差，按真实指数量级归一化）。"""
    dev = abs(out["total"] - ctx.real_total) / ctx.real_total_scale
    return float(dev)


PENALTY = 1e6


def combined_objective(theta: np.ndarray, ctx: CalibrationContext,
                       w1: float = 1.0, w2: float = 1.0) -> float:
    """单目标加权损失，供 differential_evolution（L5-a）使用。"""
    out = _simulate_stats(theta, ctx)
    if out is None:
        return PENALTY
    return w1 * f1_stylized_facts(out, ctx) + w2 * f2_spillover(out, ctx)


def multi_objective(theta: np.ndarray, ctx: CalibrationContext) -> tuple[float, float]:
    """双目标 (F1, F2)，供 NSGA-II（L5-c）使用。"""
    out = _simulate_stats(theta, ctx)
    if out is None:
        return (PENALTY, PENALTY)
    return (f1_stylized_facts(out, ctx), f2_spillover(out, ctx))


# ==========================================================================
# 自实现 NSGA-II（非支配排序 + 拥挤距离）
# ==========================================================================
def fast_non_dominated_sort(F: np.ndarray) -> list[list[int]]:
    """标准 NSGA-II 非支配排序。F: (n, m) 目标矩阵（均为最小化）。

    自行实现而非依赖 pymoo：本机未装，且该算法只有几十行，
    自实现可保证与项目其余部分一致的零额外依赖。
    """
    n = len(F)
    S: list[list[int]] = [[] for _ in range(n)]     # p 支配的个体集合
    ndom = np.zeros(n, dtype=int)                    # 支配 p 的个体数
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(F[p], F[q]):
                S[p].append(q)
            elif _dominates(F[q], F[p]):
                ndom[p] += 1
        if ndom[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                ndom[q] -= 1
                if ndom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return [f for f in fronts if f]


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """a 是否支配 b（所有目标不差、至少一个更优）。"""
    return bool(np.all(a <= b) and np.any(a < b))


def crowding_distance(F: np.ndarray, idx: list[int]) -> np.ndarray:
    """拥挤距离：保持 Pareto 前沿的多样性，避免解聚成一团。"""
    m = len(idx)
    dist = np.zeros(m)
    if m <= 2:
        dist[:] = np.inf
        return dist
    for j in range(F.shape[1]):
        order = np.argsort(F[idx, j], kind="mergesort")
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        fmin, fmax = F[idx[order[0]], j], F[idx[order[-1]], j]
        span = fmax - fmin
        if span <= 1e-12:
            continue
        for k in range(1, m - 1):
            dist[order[k]] += (F[idx[order[k + 1]], j] - F[idx[order[k - 1]], j]) / span
    return dist


def nsga2(ctx: CalibrationContext, pop_size: int = 24, n_gen: int = 20,
          seed: int = 20261004, n_jobs: int = -1,
          verbose: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NSGA-II 求 (F1, F2) 的 Pareto 前沿。

    返回 (theta_pareto, F_pareto, rank_pareto)：
      theta_pareto (k, 8) 前沿上的参数向量
      F_pareto     (k, 2) 对应的 (F1, F2)
      rank_pareto  (k,)   所属前沿层级（0 = 真正的 Pareto 最优）
    """
    from joblib import Parallel, delayed

    rng = np.random.default_rng(seed)
    # 初始种群：拉丁超立方式分层采样，比纯随机覆盖更均匀
    pop = LOWER + (UPPER - LOWER) * _lhs(pop_size, len(BOUNDS), rng)

    def eval_batch(batch: np.ndarray) -> list[tuple[float, float]]:
        return [multi_objective(t, ctx) for t in batch]

    F = np.array(_parallel_eval(eval_batch, pop, n_jobs, Parallel, delayed))
    all_theta, all_F = pop.copy(), F.copy()

    for gen in range(n_gen):
        # 子代生成：锦标赛选择 + SBX 交叉 + 多项式变异
        children = np.empty_like(pop)
        for i in range(0, pop_size, 2):
            p1 = _tournament(all_F, rng)
            p2 = _tournament(all_F, rng)
            c1, c2 = _sbx(p1, p2, rng, eta=15.0)
            children[i] = _polynomial_mutation(c1, rng, eta=20.0)
            if i + 1 < pop_size:
                children[i + 1] = _polynomial_mutation(c2, rng, eta=20.0)

        Fc = np.array(_parallel_eval(eval_batch, children, n_jobs, Parallel, delayed))

        # 环境选择：合并父代+子代，按 (前沿层级, 拥挤距离) 截断
        combined_t = np.vstack([all_theta, children])
        combined_F = np.vstack([all_F, Fc])
        all_theta, all_F = _environmental_selection(combined_t, combined_F, pop_size)
        pop = all_theta

        if verbose and (gen + 1) % 5 == 0:
            fronts = fast_non_dominated_sort(all_F)
            pf = all_F[fronts[0]]
            logger.info("NSGA-II gen %d/%d：前沿 %d 个解，F1∈[%.3f, %.3f]，F2∈[%.3f, %.3f]",
                        gen + 1, n_gen, len(fronts[0]),
                        pf[:, 0].min(), pf[:, 0].max(),
                        pf[:, 1].min(), pf[:, 1].max())

    fronts = fast_non_dominated_sort(all_F)
    keep_t, keep_F, keep_r = [], [], []
    for rank, fr in enumerate(fronts):
        for i in fr:
            keep_t.append(all_theta[i])
            keep_F.append(all_F[i])
            keep_r.append(rank)
        if len(keep_t) >= pop_size:      # 只保留到填满一个种群规模为止
            break
    return (np.array(keep_t), np.array(keep_F), np.array(keep_r, dtype=int))


def _lhs(n: int, d: int, rng) -> np.ndarray:
    """拉丁超立方采样：每维分成 n 层，保证边际覆盖均匀。"""
    out = np.empty((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + rng.random(n)) / n
    return out


def _tournament(F: np.ndarray, rng, k: int = 2) -> np.ndarray:
    """二元锦标赛：随机取 k 个，返回非支配排序更优者（用支配计数近似层级）。"""
    idx = rng.integers(0, len(F), size=k)
    best = idx[0]
    for c in idx[1:]:
        if _dominates(F[c], F[best]):
            best = c
    return best.astype(int) if hasattr(best, "astype") else int(best)


def _sbx(p1: np.ndarray, p2: np.ndarray, rng, eta: float = 15.0):
    """模拟二进制交叉（SBX）。逐维以 0.5 概率进行，子代裁剪回边界内。"""
    c1, c2 = p1.copy(), p2.copy()
    for j in range(len(p1)):
        if rng.random() > 0.5:
            continue
        if abs(p1[j] - p2[j]) < 1e-12:
            continue
        u = rng.random()
        if u <= 0.5:
            beta = (2 * u) ** (1.0 / (eta + 1))
        else:
            beta = (1.0 / (2 * (1 - u))) ** (1.0 / (eta + 1))
        c1[j] = 0.5 * ((1 + beta) * p1[j] + (1 - beta) * p2[j])
        c2[j] = 0.5 * ((1 - beta) * p1[j] + (1 + beta) * p2[j])
    return np.clip(c1, LOWER, UPPER), np.clip(c2, LOWER, UPPER)


def _polynomial_mutation(x: np.ndarray, rng, eta: float = 20.0,
                         prob: float | None = None) -> np.ndarray:
    """多项式变异。默认变异概率 1/n，是 NSGA-II 的标准设定。"""
    prob = prob if prob is not None else 1.0 / len(x)
    y = x.copy()
    for j in range(len(x)):
        if rng.random() > prob:
            continue
        u = rng.random()
        span = UPPER[j] - LOWER[j]
        if u < 0.5:
            delta = (2 * u) ** (1.0 / (eta + 1)) - 1.0
        else:
            delta = 1.0 - (2 * (1 - u)) ** (1.0 / (eta + 1))
        y[j] = x[j] + delta * span
    return np.clip(y, LOWER, UPPER)


def _environmental_selection(theta: np.ndarray, F: np.ndarray,
                             n_keep: int) -> tuple[np.ndarray, np.ndarray]:
    """按 (前沿层级升序, 拥挤距离降序) 截断到 n_keep 个。"""
    fronts = fast_non_dominated_sort(F)
    sel: list[int] = []
    for fr in fronts:
        if len(sel) + len(fr) <= n_keep:
            sel.extend(fr)
            continue
        # 该层放不下：按拥挤距离取最优的一部分，保持多样性
        cd = crowding_distance(F, fr)
        order = np.argsort(-cd, kind="mergesort")
        sel.extend([fr[i] for i in order[: n_keep - len(sel)]])
        break
    sel = np.array(sel, dtype=int)
    return theta[sel], F[sel]


def _parallel_eval(fn, batch: np.ndarray, n_jobs: int, Parallel, delayed) -> list:
    """按核数切分批量评估。串行更快时（小批量）自动退化为单进程。"""
    if n_jobs == 1 or len(batch) <= 2:
        return fn(batch)
    chunks = np.array_split(batch, min(len(batch), 8))
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(fn)(c) for c in chunks if len(c))
    flat: list = []
    for r in results:
        flat.extend(r)
    return flat


# ==========================================================================
# 实验：验证创新点 3 与 5
# ==========================================================================
def experiment_robustness(front_theta: np.ndarray, front_F: np.ndarray,
                          ctx: CalibrationContext, n_sample: int = 12,
                          seed: int = 7) -> pd.DataFrame:
    """创新点3 的核心验证：Pareto 前沿上的参数是否给出一致的典型事实结论。

    从前沿抽样 n_sample 组参数，各自仿真并记录典型事实与溢出指数。
    若这些"统计上不可区分"的参数组给出高度一致的结果，
    就能主张"结论不依赖于某一组特定参数"——这是多数 ABM 论文给不出的证据。
    """
    rng = np.random.default_rng(seed)
    n = len(front_theta)
    pick = rng.choice(n, size=min(n_sample, n), replace=False)

    rows = []
    for k, i in enumerate(pick):
        out = _simulate_stats(front_theta[i], ctx)
        if out is None:
            logger.warning("前沿解 %d 仿真失败，跳过", i)
            continue
        rec = {"front_idx": int(i), "F1": float(front_F[i, 0]),
               "F2": float(front_F[i, 1])}
        rec.update({f"fact_{kk}": out["facts"][kk] for kk in FACT_KEYS})
        rec["total"] = out["total"]
        rec.update({f"theta_{nm}": float(front_theta[i][j])
                    for j, nm in enumerate(PARAM_NAMES)})
        rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("前沿抽样全部失败，无法做稳健性检验")

    # 变异系数（CV）：跨"不可区分参数组"的相对离散度，越小越稳健
    cv = {}
    for kk in FACT_KEYS:
        col = df[f"fact_{kk}"]
        m = col.mean()
        cv[f"CV_{kk}"] = float(col.std(ddof=1) / abs(m)) if abs(m) > 1e-9 else np.nan
    cv["CV_total"] = float(df["total"].std(ddof=1) / abs(df["total"].mean()))
    logger.info("前沿稳健性（变异系数）：%s", {k: round(v, 4) for k, v in cv.items()})
    df.attrs["cv"] = cv
    return df


def experiment_before_after(ctx: CalibrationContext, theta_best: np.ndarray,
                            n_seeds: int = 8) -> pd.DataFrame:
    """创新点5 的验收实验：手工参数 vs 标定参数的可测量改善。

    指标全部选"修复前已知失准"的项：
      典型事实偏差、溢出指数偏差、以及仿真收益的方差尺度
      （方差尺度偏窄正是 80% 区间覆盖率仅 0.31~0.48 的直接成因）。
    """
    # 手工参数 = 修改前的实际配置。各分量依次为：
    #   beta_switch, kappa_fund, momentum_gain, noise_weight, network_gain,
    #   persist, w_gamma, w_alpha, innov_df
    # 其中 w_gamma=gamma/persist=0.10/0.98，w_alpha=alpha/(persist-gamma)=0.08/0.88。
    # innov_df 取上界 30（近似正态），因为修改前创新项就是 standard_normal，
    # 这样 before/after 对比才忠实代表"参数未标定 + 正态创新"的原始状态。
    theta_manual = np.array([2.0, 0.10, 0.6, 0.6, 0.55, 0.98,
                             0.10 / 0.98, 0.08 / 0.88, 30.0])
    theta_manual = np.clip(theta_manual, LOWER, UPPER)

    W = config.ROLL_WINDOW
    rows = []
    for label, th in [("manual（手工参数）", theta_manual),
                      ("calibrated（标定参数）", theta_best)]:
        p = theta_to_params(th)
        tots, kurt, acf1, var_ratio = [], [], [], []
        for sd in range(n_seeds):
            m = VolatilityNetworkABM(ctx.network, ctx.labels, params=p, seed=1000 + sd)
            try:
                sim = m.simulate(ctx.sim_steps, ctx.init_returns)
            except RuntimeError:
                logger.warning("%s 第 %d 个种子发散，跳过", label, sd)
                continue
            ret = sim["returns"]
            sf = abm_mod.stylized_facts_check(ret).loc["MEAN"]
            kurt.append(float(sf["kurtosis"]))
            acf1.append(float(sf["abs_acf_lag1"]))
            # 方差尺度比：仿真方差 / 真实方差（真实方差取自长参照窗口 ctx.real_var）。
            # 偏离 1 说明仿真波动的绝对尺度错了，直接导致预测区间宽度失准
            # ——这正是 80% 区间覆盖率只有 0.31~0.48 的根因。
            var_ratio.append(float(np.mean(np.var(ret, axis=0)) / ctx.real_var))
            # 溢出指数：只取尾部 W 天，与标定目标 F2 及预测任务同口径
            tail = ret[-W:] if len(ret) >= W else ret
            sr = pd.DataFrame(tail, columns=ctx.labels, index=pd.RangeIndex(len(tail)))
            tots.append(float(spillover.generalized_fevd(
                sr, horizon=config.HORIZON, n_lags=ctx.fevd_lag,
                log_result=False).total))

        if not tots:
            raise RuntimeError(f"{label} 全部种子发散，无法比较")

        rows.append({
            "config": label,
            "n_seeds_ok": len(tots),
            "total_sim": float(np.median(tots)),
            "total_real": ctx.real_total,
            "total_abs_err": float(abs(np.median(tots) - ctx.real_total)),
            "kurt_sim": float(np.mean(kurt)),
            "kurt_real": ctx.real_facts["kurtosis"],
            "kurt_abs_err": float(abs(np.mean(kurt) - ctx.real_facts["kurtosis"])),
            "absacf1_sim": float(np.mean(acf1)),
            "absacf1_real": ctx.real_facts["abs_acf_lag1"],
            "absacf1_abs_err": float(abs(np.mean(acf1) - ctx.real_facts["abs_acf_lag1"])),
            # 方差尺度比：仿真方差 / 真实方差。偏离 1 说明区间宽度会失准
            "var_scale_ratio": float(np.mean(var_ratio)),
            "alpha": p.var_alpha, "beta": p.var_beta, "gamma": p.var_gamma,
            "network_gain": p.network_gain, "beta_switch": p.beta_switch,
        })

    df = pd.DataFrame(rows).set_index("config")
    # 改善百分比：负值表示误差变小（改善）
    m, c = df.loc["manual（手工参数）"], df.loc["calibrated（标定参数）"]
    imp = {}
    for k in ["total_abs_err", "kurt_abs_err", "absacf1_abs_err"]:
        imp[k.replace("_abs_err", "_improve_pct")] = (
            float((c[k] - m[k]) / m[k] * 100) if m[k] > 1e-12 else np.nan)
    imp["var_scale_closer_to_1"] = bool(abs(c["var_scale_ratio"] - 1)
                                        < abs(m["var_scale_ratio"] - 1))
    df.attrs["improvement"] = imp
    return df


# ==========================================================================
# 主流程
# ==========================================================================
def run_calibration(mode: str = "quick", n_jobs: int = -1) -> dict:
    """标定主入口。mode: quick（DE 单目标，验证流程）| full（DE + NSGA-II）。

    预算依据实测成本设定（冒烟测试：sim_steps=400/seeds=1 时 0.58s/次，
    成本与 sim_steps×seeds 近似线性）：
      quick: 800 步 × 1 种子 ≈ 1.2s/次，DE 12×13=156 次 → 8 核并行约 0.5 分钟
      full : 2000 步 × 3 种子 ≈ 8.7s/次，DE 16×31=496 次 → 8 核并行约 9 分钟
             NSGA-II 24×21=504 次 → 8 核并行约 9 分钟
    """
    t0 = time.time()
    from scipy.optimize import differential_evolution

    sim_steps = 800 if mode == "quick" else 2000
    seeds = (11,) if mode == "quick" else (11, 23, 37)
    ctx = build_context(sim_steps=sim_steps, seeds=seeds)

    budget = (12, 12) if mode == "quick" else (16, 30)
    workers = 1 if n_jobs == 1 else -1
    logger.info("L5-a 单目标标定：DE popsize=%d, maxiter=%d, workers=%d, "
                "sim_steps=%d, seeds=%d",
                budget[0], budget[1], workers, sim_steps, len(seeds))
    res = differential_evolution(
        combined_objective, bounds=list(zip(LOWER, UPPER)), args=(ctx,),
        popsize=budget[0], maxiter=budget[1], seed=20261004,
        tol=1e-8, mutation=(0.4, 1.2), recombination=0.85,
        polish=False, init="sobol", workers=workers, updating="deferred",
        disp=False)
    theta_best = np.clip(res.x, LOWER, UPPER)
    logger.info("L5-a 完成：loss=%.4f，耗时 %.1f 秒", res.fun, time.time() - t0)

    out: dict = {"ctx": ctx, "theta_de": theta_best, "loss_de": float(res.fun),
                 "mode": mode, "sim_steps": sim_steps, "seeds": seeds}

    if mode == "full":
        t1 = time.time()
        logger.info("L5-c 多目标标定：NSGA-II pop=%d, gen=%d", 24, 20)
        front_t, front_F, front_r = nsga2(ctx, pop_size=24, n_gen=20,
                                          n_jobs=n_jobs, verbose=True)
        logger.info("L5-c 完成：%d 个前沿解，耗时 %.1f 秒",
                    len(front_t), time.time() - t1)
        out.update({"front_theta": front_t, "front_F": front_F, "front_rank": front_r})

    # 验收实验（创新点5）
    out["before_after"] = experiment_before_after(ctx, theta_best)

    if mode == "full":
        out["robustness"] = experiment_robustness(
            front_t[out["front_rank"] == 0], front_F[out["front_rank"] == 0], ctx)

    out["elapsed"] = time.time() - t0
    return out


def _save_results(out: dict) -> None:
    """把标定结果落盘，供 run_all 的预测层复用与论文引用。"""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ba = out["before_after"]
    ba.to_csv(config.OUTPUT_DIR / "table5_calibration_before_after.csv",
              encoding="utf-8-sig")
    logger.info("已保存 table5_calibration_before_after.csv")

    rows = [{"param": nm, "value": float(v)}
            for nm, v in zip(PARAM_NAMES, out["theta_de"])]
    p = theta_to_params(out["theta_de"])
    rows += [{"param": "→ var_alpha", "value": p.var_alpha},
             {"param": "→ var_beta", "value": p.var_beta},
             {"param": "→ var_gamma", "value": p.var_gamma}]
    pd.DataFrame(rows).to_csv(config.OUTPUT_DIR / "table5b_calibrated_params.csv",
                              index=False, encoding="utf-8-sig")

    if "front_theta" in out:
        fr = pd.DataFrame(out["front_theta"], columns=PARAM_NAMES)
        fr.insert(0, "F1_stylized", out["front_F"][:, 0])
        fr.insert(1, "F2_spillover", out["front_F"][:, 1])
        fr.insert(2, "pareto_rank", out["front_rank"])
        fr.to_csv(config.OUTPUT_DIR / "table6_pareto_front.csv",
                  index=False, encoding="utf-8-sig")
        logger.info("已保存 table6_pareto_front.csv（%d 个解）", len(fr))

    if "robustness" in out:
        rb = out["robustness"]
        rb.to_csv(config.OUTPUT_DIR / "table7_front_robustness.csv",
                  index=False, encoding="utf-8-sig")
        cv = rb.attrs.get("cv", {})
        pd.DataFrame([{"metric": k, "coef_of_variation": v} for k, v in cv.items()]) \
            .to_csv(config.OUTPUT_DIR / "table7b_robustness_cv.csv",
                    index=False, encoding="utf-8-sig")
        logger.info("已保存 table7_front_robustness.csv 与 table7b_robustness_cv.csv")


def main(mode: str = "quick", n_jobs: int = -1) -> dict:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")
    out = run_calibration(mode=mode, n_jobs=n_jobs)
    _save_results(out)

    print("\n" + "=" * 78)
    print("标定结果：手工参数 vs 标定参数")
    print("=" * 78)
    ba = out["before_after"]
    cols = ["total_sim", "total_real", "total_abs_err", "kurt_sim", "kurt_real",
            "kurt_abs_err", "absacf1_sim", "absacf1_real", "absacf1_abs_err",
            "var_scale_ratio"]
    print(ba[cols].round(4).to_string())
    print("\n改善幅度（负值=误差变小）：")
    for k, v in ba.attrs["improvement"].items():
        print(f"  {k}: {v:.2f}%" if isinstance(v, float) else f"  {k}: {v}")

    if "robustness" in out:
        print("\n" + "=" * 78)
        print("创新点3 验证：Pareto 前沿上的结论稳健性")
        print("=" * 78)
        cv = out["robustness"].attrs.get("cv", {})
        for k, v in cv.items():
            print(f"  {k} = {v:.4f}   （越小越稳健；<0.15 可主张结论不依赖特定参数）")

    print(f"\n总耗时：{out['elapsed']:.1f} 秒")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="ABM 智能标定（L5）")
    ap.add_argument("--mode", choices=["quick", "full"], default="quick",
                    help="quick=仅 DE 单目标（约几分钟）；full=DE + NSGA-II 多目标")
    ap.add_argument("--jobs", type=int, default=-1, help="并行核数，-1=全部")
    a = ap.parse_args()
    main(mode=a.mode, n_jobs=a.jobs)
