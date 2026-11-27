"""智能体仿真（ABM）+ 样本外预测验证 —— 论文的创新层与预测层。

这一层是把"波动率预测"升级为"波动率在网络中如何传导"的关键，
也是本文相对纯 VAR/DY 文献的增量所在。

【模型设定】
异质智能体人工金融市场，交互网络结构对齐第 03 步观测到的溢出网络拓扑：
  资产 i 有 M 个智能体，类型占比随时间自适应切换（Brock-Hommes 机制）：
    fundamentalist  认为价格回归基本面 -> 产生均值回复压力
    momentum        追随近期收益     -> 产生正反馈与波动放大
    noise           随机交易         -> 提供流动性噪声
  资产 i 的收益 = 本地智能体情绪聚合 + 网络传导项（权重来自实证溢出矩阵）+ 冲击

  网络传导项是关键：它让"谁把波动传给谁"由**真实数据估计的拓扑**驱动，
  而不是研究者主观设定。这正是该 ABM 区别于经典人工市场模型的地方。

【预测协议（样本外，严格避免前视偏差）】
  对每个起点 t：只用 <=t 的数据估计溢出矩阵 -> 校准 ABM -> 向前仿真 H 步
  -> 蒙特卡洛聚合得到未来总溢出指数的预测分布 -> 与 t+H 的真实值比较

【基准模型】
  persistence  朴素持续性（t 期的值直接当作 t+H 的预测）——必须打败的底线
  ar1          AR(1) 对溢出指数自身建模外推（预测 DY 指数的标准线性基准）
  har          HAR（1/5/22 日多尺度记忆）基准
  abm_raw      本文方法未去偏的原始点预测（用于展示校准的必要性）
  abm          本文方法（ABM 蒙特卡洛 + 样本外去偏校正）
  abm_blend    经历史校准、向 persistence/AR(1) 收缩的混合预测

  注：不再用"对 VAR 预测均值路径重算 FEVD"作基准——平稳 VAR 的均值路径
      迅速衰减到无条件均值，其方差分解会退化（实测 MAE≈53、bias≈-53），
      不是有意义的基准。溢出指数的可预测性应直接在指数序列上建模。

【评估指标】
  MAE / RMSE           点预测精度
  Hit rate             方向命中率（指数上升还是下降）
  AUC                  能否提前识别"高关联/危机状态"——特刊点名的预警系统维度
  Quantile coverage    ABM 给出的预测区间是否校准良好（这是 ABM 独有的优势）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

import _bootstrap                 # noqa: F401
import config

logger = logging.getLogger(__name__)

spillover = _bootstrap.load_module("03_spillover.py")


def _auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """AUC = Mann-Whitney U 统计量 / (n_pos·n_neg)。

    自行实现而非依赖 sklearn：这个公式只有几行，去掉一个重量级依赖，
    让脚本在任何装了 numpy 的环境都能跑。并列值按 0.5 权重处理。
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # 用秩计算：正样本得分高于负样本的比例，并列记 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # 并列值取平均秩
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]

    rank_pos = ranks[y == 1].sum()
    u = rank_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


# ==========================================================================
# ABM 模型
# ==========================================================================
@dataclass
class ABMParams:
    """ABM 参数。集中定义，便于敏感性分析与论文参数表。

    量纲约定（关键）：所有情绪/信号量都在【标准化无量纲空间】里演化——
    先除以当期条件标准差再运算，最后乘回标准差得到收益。

    为什么必须这样：to_returns() 输出百分数（日收益 ±1~2）。若直接在该量纲上
    做 Brock-Hommes 切换，适配度会是"百分数的平方"（量级 1e0~1e1），
    乘以 beta_switch 后 exp 迅速饱和 -> 某类智能体占比坍缩到 0 或 1 ->
    基本面均值回复锚消失 -> 纯正反馈 -> 收益发散（实测可达 1e59）。
    标准化后三项适配度量级均为 O(1)，softmax 不会饱和。
    """
    n_agents_per_asset: int = 40      # 每个资产的智能体数
    beta_switch: float = 2.0          # Brock-Hommes 切换强度（作用于无量纲适配度）
    momentum_lookback: int = 5        # 动量智能体观察的回看期
    kappa_fund: float = 0.10          # 基本面回归强度
    momentum_gain: float = 0.6        # 动量信号斜率（经 tanh 有界化）
    noise_weight: float = 0.6         # 噪声交易者的相对权重
    network_gain: float = 0.55        # 网络传导项的放大系数
    shock_prob: float = 0.01          # 外生冲击发生概率（压力测试的注入通道）
    shock_size: float = 4.0           # 冲击强度（标准差倍数）
    # --- 波动率状态递推与平稳性标定 ---
    # 递推形式（含显式波动传染通道 gamma）：
    #   var_t = omega + alpha·r_{t-1}² + beta·var_{t-1} + gamma·(W @ var_{t-1})
    # 前三项是标准 GARCH；第四项是本文的关键：让资产 i 的波动率直接接收
    #   其网络邻居 j 的波动（权重 W[i,j]=DY 溢出份额 φ_ij）。
    #   没有这一项时，波动只能经"收益->r²->var"间接传导，一个资产的冲击
    #   分散到全网后所剩无几，"波动溢出网络"就名不副实。
    #
    # 不能用纯 EWMA（等价于 alpha+beta=1 的单位根 IGARCH）：
    #   一旦驱动项方差 c>1，就会乘性放大直至发散（实测第 231 步爆炸到 1e59）。
    # 也不宜用"时变自适应归一化驱动项"：那会引入与 GARCH 对抗的负反馈，
    #   把波动集聚与厚尾一起除掉（实测 kurtosis 降到 -0.02，集聚降到 0.04）。
    #
    # 平稳性的干净解析条件：把递推写成向量形式，系统矩阵为 (alpha+beta)·I + gamma·W。
    #   因 W 行随机（W@1=1），全 1 向量是其右特征向量，故
    #       ((alpha+beta)I + gamma·W)·1 = (alpha+beta+gamma)·1
    #   即 alpha+beta+gamma 是系统矩阵的一个特征值；又 ||W||_inf=1，
    #   由 Gelfand 公式 rho <= alpha+beta+gamma。故【alpha+beta+gamma<1 即充分平稳】。
    #
    # 标定 omega 使无条件方差 = sd0²：稳态下 E[r²]≈var（常规驱动已归一化到方差1），
    #   v = omega + alpha·v + beta·v + gamma·(W@v)，令 v=sd0² 解得
    #   omega = sd0²·(1-alpha-beta) - gamma·(W @ sd0²)
    var_alpha: float = 0.08
    var_beta: float = 0.80            # alpha+beta+gamma = 0.98 < 1
    var_gamma: float = 0.10           # 波动传染通道强度（网络邻居方差的直接输入）
    # --- 创新项分布 ---
    # 用标准化 Student-t 而非正态，这是【结构必需】而非可选改良：
    #   base_driver 会被除以经验标准差归一化，而标准化正态的超额峰度恒为 0，
    #   且除以标量不改变峰度（峰度是尺度不变量）。因此只要创新项是正态的，
    #   仿真收益的峰度就存在结构上限（约 0~1），无论怎么调参都匹配不了
    #   真实数据的 kurtosis=10.59（实测手工参数 F1=1.198，几乎全部来自该项失配）。
    #   改为 t(df) 后，"厚尾程度"成为可标定的参数而非硬编码假设。
    # 标准化：t(df) 的方差为 df/(df-2)，除以 sqrt(df/(df-2)) 使其方差为 1，
    #   这样 driver_scale 的归一化逻辑与既有标定推导都无需改动。要求 df>2。
    innov_df: float = 5.0             # 创新项 t 分布自由度（>2 才有有限方差）
    calib_steps: int = 60             # 无反馈标定阶段的步数
    divergence_guard: float = 50.0    # |收益| 超过初始 sd 的该倍数即判定发散


class VolatilityNetworkABM:
    """异质智能体 + 实证溢出网络的波动传染模型。

    为什么用"实证网络驱动传导"而非经典人工市场：
      经典模型（如 Brock-Hommes、Lux-Marchesi）的交互是全局或均场的，
      无法回答"某国的波动会先传到谁"。把交互矩阵替换为 DY 估计出的
      真实溢出拓扑后，模型才具备对**具体传染路径**做前瞻预测的能力。

    有界性的结构性保证（不靠调参碰运气）：
      情绪 E_t 由三个有界分量加权而成——基本面项 ∝ 标准化收益 z，
      动量项经 tanh 落在 (-1,1)，噪声项 ∝ N(0,1)；网络传导项作用于有界的
      E_{t-1} 而非原始收益，故 E_t + spill = O(1)。最终收益
      r_t = sd_t · O(1)，而 sd_t 由 EWMA 递推、被 r_t² 有界地驱动，
      因此系统不存在指数放大通道。simulate() 中另有发散护栏做兜底。
    """

    def __init__(self, network: np.ndarray, labels: list[str],
                 params: ABMParams | None = None, seed: int = 0):
        """network: (N,N) 归一化的溢出权重矩阵，network[i,j] = j 对 i 的影响份额。"""
        self.N = len(labels)
        self.labels = list(labels)
        self.p = params or ABMParams()
        self.rng = np.random.default_rng(seed)

        # 传导矩阵：行归一化，去掉自身项（自身影响已由本地动态刻画）
        W = np.asarray(network, dtype=float).copy()
        np.fill_diagonal(W, 0.0)
        rs = W.sum(axis=1, keepdims=True)
        W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 1e-12)
        self.W = W

        # 谱半径必须 <1，否则传导会自我放大至发散——这是模型能否用于仿真的前提
        self.spectral_radius = float(np.max(np.abs(np.linalg.eigvals(
            W * self.p.network_gain))))
        if self.spectral_radius >= 1.0:
            logger.warning("传导矩阵谱半径 %.3f >= 1，网络项可能发散，已自动降增益",
                           self.spectral_radius)
            self.W = self.W / (self.spectral_radius * 1.2)
            self.spectral_radius = float(np.max(np.abs(np.linalg.eigvals(
                self.W * self.p.network_gain))))

    # ------------------------------------------------------------------
    # 单步动力学：标定与仿真共用此方法，杜绝两处实现漂移
    # ------------------------------------------------------------------
    def _step(self, window: np.ndarray, sd: np.ndarray, types: np.ndarray,
              E_prev: np.ndarray, t: int, inject_shock_at: dict,
              allow_random_shock: bool = True, driver_scale: np.ndarray | None = None):
        """推进一步，返回 (r_t, z_t, new_types, shares_t)。

        window       : (k,N) 最近 k 期已实现收益，用于动量计算
        sd           : (N,)  当前波动率状态（标定时冻结为 sd0，仿真时为 sqrt(var_state)）
        driver_scale : (N,)  对【常规驱动项】的固定归一化尺度（=1/sqrt(c)，标定一次算好）。
                       用它把常规驱动方差压到 1，从而 alpha 可取标准值、平稳性自动满足；
                       冲击项不参与归一化，故冲击效应完整保留。
                       None 时不做归一化（标定阶段本身用）。
        z_t          : 标准化收益 = base_driver/scale + shock，即 r_t/sd，含冲击，供网络传导
        """
        p = self.p
        N, M = self.N, p.n_agents_per_asset

        # 1) 标准化：进入无量纲空间（有界性的关键）
        # 极端收益不能直接进入动量和类型切换；否则即使最终收益有护栏，
        # 中间的适配度也可能把 softmax 推到机器精度边界。
        z_hist = np.clip(window / np.maximum(sd, 1e-8), -20.0, 20.0)
        z_prev = z_hist[-1]
        mom_z = z_hist[-p.momentum_lookback:].mean(axis=0)

        # 2) 三类智能体的本地信号（全部有界）
        fund_signal = -p.kappa_fund * z_prev                    # 基本面回复
        mom_signal = np.tanh(p.momentum_gain * mom_z)           # 动量 ∈(-1,1)
        noise_signal = self.rng.standard_normal(N) * p.noise_weight

        # 情绪聚合：按各资产的智能体类型占比加权（向量化）
        w_fund = (types == 0).mean(axis=1)
        w_mom = (types == 1).mean(axis=1)
        w_noise = (types == 2).mean(axis=1)
        E_t = w_fund * fund_signal + w_mom * mom_signal + w_noise * noise_signal

        # 3) 网络传导：作用于上期的标准化收益 E_prev（含冲击，传染链才不断）
        spill = self.W @ E_prev * p.network_gain

        # 4) 外生冲击注入（压力测试通道），单位为标准差倍数
        shock_z = np.zeros(N)
        if t in inject_shock_at:
            shock_z[int(inject_shock_at[t])] = p.shock_size
        elif allow_random_shock and p.shock_prob > 0 \
                and self.rng.random() < p.shock_prob:
            shock_z[int(self.rng.integers(0, N))] = p.shock_size

        # 5) 合成标准化收益并回到原始量纲。
        #    常规驱动项（情绪+传导+创新）方差为 c>1（实测约 1.36），
        #    若直接令 r=sd·driver，则 E[r²]>sd²，GARCH 递推持续放大 -> 发散。
        #    这里用【标定一次算好的固定尺度】1/sqrt(c) 归一化常规驱动，
        #    使其方差恰为 1，于是 alpha 可取标准值、平稳性 alpha+beta<1 自动成立。
        #    注意：归一化用的是标定期测得的常数 c，不随时间变化，
        #    因此不会像"时变自适应归一化"那样引入负反馈、抹掉波动集聚与厚尾。
        #    关键：driver_scale 只除标量，而峰度是尺度不变量，
        #    故归一化【不会】削弱厚尾——厚尾能力完全由创新项分布决定。
        #    冲击项【不参与归一化】，在归一化之后单独叠加，故冲击效应完整保留。
        dfree = float(p.innov_df)
        if dfree <= 2.0:
            # t 分布在 df<=2 时方差无穷，归一化因子不存在，直接拒绝而非静默降级
            raise ValueError(f"innov_df 必须 > 2 才有有限方差，当前为 {dfree}")
        # 标准化 t：除以 sqrt(df/(df-2)) 使方差为 1，与既有归一化推导兼容
        innov = self.rng.standard_t(dfree, size=N) / np.sqrt(dfree / (dfree - 2.0))
        base_driver = E_t + spill + innov
        if driver_scale is not None:
            base_driver = base_driver / driver_scale
        z_t = base_driver + shock_z
        r_t = sd * z_t

        # 6) Brock-Hommes 类型切换：适配度 = 策略信号 × 已实现的标准化收益
        fit = np.stack([fund_signal * z_prev,
                        mom_signal * z_prev,
                        noise_signal * z_prev], axis=1)          # (N,3)
        fit = fit - fit.max(axis=1, keepdims=True)               # 数值稳定
        logits = np.clip(p.beta_switch * fit, -60.0, 0.0)
        prob = np.exp(logits)
        prob = prob / prob.sum(axis=1, keepdims=True)
        cum = prob.cumsum(axis=1)
        u = self.rng.random((N, M))
        new_types = np.clip((u[:, :, None] > cum[:, None, :]).sum(axis=2), 0, 2)
        shares_t = np.array([[(new_types[i] == s).mean() for i in range(N)]
                             for s in range(3)], dtype=float)

        return r_t, z_t, new_types, shares_t

    def _var_update(self, r_t: np.ndarray, var_state: np.ndarray,
                    omega: np.ndarray, alpha_arr: np.ndarray) -> np.ndarray:
        """方差递推一步（抽成独立方法，便于对传染通道做确定性单元测试）。

            var_t = omega + alpha·r_{t-1}² + beta·var_{t-1} + gamma·(W @ var_{t-1})

        前三项是标准 GARCH；第四项 gamma·(W @ var) 是本文的核心机制——
        资产 i 的波动率直接接收网络邻居 j 的波动，权重 W[i,j]=DY 溢出份额 φ_ij。
        没有第四项时，波动只能经"收益->r²->var"间接传导，单资产冲击分散到
        全网后所剩无几，"波动溢出网络"就名不副实。
        """
        p = self.p
        if not np.all(np.isfinite(r_t)) or not np.all(np.isfinite(var_state)):
            raise RuntimeError("方差递推输入含 NaN/Inf")
        next_var = (omega + alpha_arr * np.square(r_t)
                    + p.var_beta * var_state
                    + p.var_gamma * (self.W @ var_state))
        if not np.all(np.isfinite(next_var)):
            raise RuntimeError("方差递推产生 NaN/Inf")
        return np.maximum(next_var, 1e-12)

    def _calibrate(self, init_returns: np.ndarray, sd0: np.ndarray,
                   types: np.ndarray):
        """无反馈标定：测出常规驱动项方差 c，返回归一化尺度与 GARCH 参数。

        推导：设常规驱动项（不含冲击）的无条件方差为 c。仿真时对其除以
        sqrt(c) 归一化，则 r_t = sd_t · z_t 中 z_t 的常规部分方差为 1，
        E[r_t²|sd] ≈ sd²。GARCH 无条件方程（v 为 var_state 无条件均值）：
            v = omega + alpha·v + beta·v
            => v = omega / (1 - alpha - beta)
        令 v = sd0²（贴近真实尺度），解得
            omega = sd0² · (1 - alpha - beta)
        平稳性要求 alpha + beta < 1。由于归一化已把 c 消去，
        alpha 可取标准的 0.08，alpha+beta=0.98<1 自动成立，无需压低 alpha。

        为什么"无反馈"：标定阶段把 sd 冻结在 sd0，切断 r→var→sd→r 的正反馈环，
        因此标定过程在数学上不可能发散，可安全地测出 c。
        """
        p = self.p
        N, k = self.N, init_returns.shape[0]
        T = p.calib_steps
        alpha, beta, gamma = p.var_alpha, p.var_beta, p.var_gamma

        # ---------------- 第一遍：测未归一化的常规驱动方差 c ----------------
        # 冻结 sd=sd0 切断 r→var→sd→r 的正反馈环，故本遍在数学上不可能发散。
        # 关闭随机冲击：冲击方差另行解析计入（见下方 m2 的处理），
        # 否则在短样本里冲击是极稀疏事件（T=400、shock_prob=0.01 时期望仅 4 次），
        # 会让 c 的估计被单次冲击剧烈扰动。
        buf = np.zeros((T + k, N))
        buf[:k] = init_returns
        E_prev = np.zeros(N)
        acc = np.zeros(N)
        for t in range(T):
            r_t, z_t, types, _ = self._step(
                buf[t:t + k], sd0, types, E_prev, t=-1,
                inject_shock_at={}, allow_random_shock=False, driver_scale=None)
            buf[t + k] = r_t
            acc += z_t ** 2
            E_prev = z_t
        c = np.maximum(acc / T, 1e-6)
        driver_scale = np.sqrt(c)

        # ---------------- 第二遍：实测归一化后的真实方差 m2 ----------------
        # 为什么必须有这一遍（此前的发散根因）：
        #   稳态方差 v = omega / (1 - alpha·m2 - beta - gamma)，其中 m2 = E[z_t²]
        #   是【归一化之后】的驱动方差。理论上 m2 应为 1，但实际会偏离，原因有三：
        #     (i)  c 的经验估计有抽样误差（实测 calib_steps=60 时低估约 11%），
        #          driver_scale 偏小 -> m2 > 1；
        #     (ii) 随机冲击叠加在归一化【之后】，使 m2 增加约 shock_prob·shock_size²/N；
        #     (iii) 厚尾创新项（t(df)）在短样本内的经验二阶矩本身波动大。
        #   若直接假设 m2=1 去反解 omega，一旦 m2 实际为 1.13，
        #   有效持续性 alpha·m2+beta+gamma 就会从 0.98 升到 0.99+，
        #   稳态方差被放大数倍乃至发散（实测 tail=1073）。
        #   这一遍用与仿真完全相同的口径实测 m2，把上述三种偏差全部吸收掉。
        buf2 = np.zeros((T + k, N))
        buf2[:k] = init_returns
        E_prev2 = np.zeros(N)
        acc2 = np.zeros(N)
        for t in range(T):
            # t=-1 使注入冲击不触发；allow_random_shock=True 与仿真口径一致
            r_t, z_t, types2, _ = self._step(
                buf2[t:t + k], sd0, types.copy(), E_prev2, t=-1,
                inject_shock_at={}, allow_random_shock=True,
                driver_scale=driver_scale)
            buf2[t + k] = r_t
            acc2 += z_t ** 2
            E_prev2 = z_t
        m2 = np.maximum(acc2 / T, 1e-6)          # 各资产归一化后的真实驱动方差

        # ---------------- 平稳性与 omega ----------------
        # 系统矩阵为 (alpha·m2 + beta)·I + gamma·W；因 W 行随机，
        # 全 1 向量是其右特征向量，故 alpha·m2+beta+gamma 是一个特征值，
        # 且由 ||W||_inf=1 与 Gelfand 公式，谱半径上界即该值。
        # 逐资产施加平稳性上限，而不是用 mean(m2) 调一个共同 alpha。
        # 原实现的问题是：某一资产的 m2 明显高于均值时，调整后的
        # alpha*m2+beta+gamma 仍可能 >=1，随后方差状态会指数增长。
        base_stat = alpha * m2 + beta + gamma
        # beta+gamma 可能接近 1（例如优化器搜索到高 persistence 区域），
        # 所以目标值要留有余量，但必须高于 beta+gamma 才能保留正 alpha。
        target_stat = min(0.995, max(0.95, beta + gamma + 0.01))
        if beta + gamma >= 1.0 - 1e-6:
            raise ValueError(
                f"GARCH+传染通道无可用平稳余量：beta+gamma={beta+gamma:.6f}")
        alpha_cap = (target_stat - beta - gamma) / np.maximum(m2, 1e-12)
        alpha_arr = np.minimum(np.full(N, max(float(alpha), 0.0)), alpha_cap)
        alpha_arr = np.maximum(alpha_arr, 0.0)
        stat = alpha_arr * m2 + beta + gamma
        if np.any(stat >= 1.0):
            raise ValueError(
                f"GARCH+传染通道无法稳定：最大 stationarity={np.max(stat):.6f}")
        if np.any(base_stat > target_stat + 1e-12):
            # 仅记录 debug，避免每条蒙特卡洛路径刷屏；具体标定结果保存在 calib 中。
            logger.debug("GARCH 标定自动收缩 alpha：原最大 stat=%.4f，目标<=%.4f，"
                         "alpha 均值 %.4f -> %.4f",
                         np.max(base_stat), target_stat, alpha,
                         float(np.mean(alpha_arr)))
        # omega 使无条件方差 = sd0²。稳态方程：
        #   sd0² = omega + alpha·m2·sd0² + beta·sd0² + gamma·(W @ sd0²)
        # 注意 W@sd0² 一般不等于 sd0²（各资产初始方差不同），故 gamma 项须逐项算。
        omega = (sd0 ** 2 * (1.0 - alpha_arr * m2 - beta)
                 - gamma * (self.W @ sd0 ** 2))
        # 网络邻居的初始方差可能高于本资产，使精确反解得到负 omega。
        # GARCH 截距必须为正；使用与初始方差成比例的下限，避免原实现
        # 退化到 1e-12 后造成极端的方差水平。
        omega_floor = np.maximum(sd0 ** 2 * 1e-4, 1e-12)
        omega = np.maximum(omega, omega_floor)
        if not np.all(np.isfinite(omega)):
            raise ValueError("GARCH 标定得到 NaN/Inf 的 omega")

        self.calib_info = {
            "driver_var_c": c, "driver_scale": driver_scale, "driver_var_m2": m2,
            "alpha": alpha_arr, "omega": omega, "gamma": gamma,
            "stationarity": stat,
        }
        return omega, alpha_arr, driver_scale

    def simulate(self, n_steps: int, init_returns: np.ndarray,
                 inject_shock_at: dict[int, int] | None = None) -> dict:
        """向前仿真 n_steps 期，返回收益、波动率、智能体占比路径。

        init_returns    : (k, N) 最近 k 期真实收益，用于初始化与动量计算
        inject_shock_at : {step: asset_index} 在第 step 步对指定资产注入外生冲击，
                          这是"生成式压力测试"的注入通道
        """
        p = self.p
        N, M = self.N, p.n_agents_per_asset
        k = init_returns.shape[0]
        if k < 2:
            raise ValueError(f"初始化至少需要 2 期历史收益，当前只有 {k} 期")

        # 初始波动率状态：用历史窗口的样本方差（有界且贴近真实尺度）
        sd0 = np.sqrt(np.maximum(np.var(init_returns, axis=0, ddof=1), 1e-8))
        sd_guard = p.divergence_guard * sd0          # 发散护栏阈值

        # 智能体类型：0=基本面, 1=动量, 2=噪声；初始为随机分配
        types = self.rng.integers(0, 3, size=(N, M))

        # 无反馈标定：冻结方差测出驱动项方差 c，得到归一化尺度与 GARCH 参数。
        # 归一化把常规驱动方差压到 1，alpha 保持标准值、平稳性自动成立；
        # 冲击不参与归一化，故压力测试的冲击效应完整保留。
        omega, alpha_arr, driver_scale = self._calibrate(init_returns, sd0, types.copy())

        hist = np.concatenate([init_returns, np.zeros((n_steps, N))], axis=0)
        vol = np.zeros((n_steps, N))
        shares = np.zeros((n_steps, 3, N))
        E_prev = np.zeros(N)                          # 上期标准化收益（供网络传导）
        var_state = sd0 ** 2                          # GARCH 方差状态，初值=样本方差
        inject_shock_at = inject_shock_at or {}

        for t in range(n_steps):
            sd = np.sqrt(np.maximum(var_state, 1e-8))
            r_t, z_t, types, shares[t] = self._step(
                hist[t: t + k], sd, types, E_prev, t, inject_shock_at,
                driver_scale=driver_scale)

            # 发散护栏：标定失效或参数被改坏时必须立刻报错，而非静默产出天文数字
            if not np.all(np.isfinite(r_t)) or np.any(np.abs(r_t) > sd_guard):
                raise RuntimeError(
                    f"ABM 在第 {t} 步发散（|r| 超过初始 sd 的 "
                    f"{p.divergence_guard:.0f} 倍）。"
                    f"请调低 momentum_gain / network_gain / beta_switch。"
                )

            hist[t + k] = r_t
            # 方差递推（标准 GARCH + gamma 波动传染通道），逻辑见 _var_update
            var_state = self._var_update(r_t, var_state, omega, alpha_arr)
            if (not np.all(np.isfinite(var_state))
                    or np.any(var_state > sd_guard ** 2)):
                raise RuntimeError(
                    f"ABM 在第 {t} 步方差状态发散（超过初始方差护栏）。"
                    "请降低 persistence / network_gain 或增加标定步数。"
                )
            vol[t] = np.sqrt(np.maximum(var_state, 1e-12))
            E_prev = z_t                              # 含冲击，传染链才不断

        return {"returns": hist[k:], "vol": vol, "agent_shares": shares,
                "spectral_radius": self.spectral_radius, "sd0": sd0,
                "calib": self.calib_info}


def stylized_facts_check(sim_returns: np.ndarray) -> pd.DataFrame:
    """典型事实检验：仿真数据是否复现真实金融收益的统计特征。

    这是 ABM 论文的必答题——审稿人一定会问"你的模型像真实市场吗"。
    四项标准检验：厚尾、波动集聚、收益无自相关、杠杆效应。
    """
    rows = []
    for i in range(sim_returns.shape[1]):
        x = pd.Series(sim_returns[:, i])
        sq = x ** 2
        rows.append({
            "asset": i,
            "kurtosis": float(x.kurt()),                       # >0 即厚尾
            "abs_acf_lag1": float(x.abs().autocorr(1)),         # >0 即波动集聚
            "abs_acf_lag10": float(x.abs().autocorr(10)),
            "raw_acf_lag1": float(x.autocorr(1)),               # 应接近 0
            "leverage_corr": float(np.corrcoef(x.shift(1).dropna(),
                                               sq.iloc[1:])[0, 1]),  # 应为负
        })
    df = pd.DataFrame(rows).set_index("asset")
    df.loc["MEAN"] = df.mean()
    return df


# ==========================================================================
# 用 ABM 预测未来的溢出指数
# ==========================================================================
def _robust_median(values: list[float]) -> float:
    """返回剔除明显离群值后的中位数，供小样本校准使用。"""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 1e-12:
        return med
    keep = np.abs(arr - med) <= 3.0 * 1.4826 * mad
    return float(np.median(arr[keep])) if keep.sum() >= 3 else med


def _select_base_and_weight(records: list[dict],
                            fallback_model: str = "persistence",
                            fallback_weight: float = 0.0) -> tuple[str, float]:
    """用已知历史预测误差选择基准模型和 ABM 混合权重。

    records 只应包含在当前预测起点之前已经揭晓的目标值，因此该选择过程
    可以随样本外评估推进而更新，不会把当前目标值泄漏到当前预测中。
    """
    if not records:
        return fallback_model, fallback_weight
    hist = pd.DataFrame(records)
    if "actual" not in hist or "abm_corrected" not in hist:
        return fallback_model, fallback_weight

    candidates = {}
    for name in ("persistence", "ar1", "har"):
        if name not in hist:
            continue
        v = hist[[name, "actual"]].dropna()
        if len(v) >= 3:
            candidates[name] = float(np.mean((v[name] - v.actual) ** 2))
    if not candidates:
        return fallback_model, fallback_weight
    base_model = min(candidates, key=candidates.get)

    v = hist[["actual", "abm_corrected", base_model]].dropna()
    if len(v) < 3:
        return base_model, fallback_weight
    y = v["actual"].to_numpy(dtype=float)
    base = v[base_model].to_numpy(dtype=float)
    abm = v["abm_corrected"].to_numpy(dtype=float)
    grid = np.linspace(0.0, 1.0, max(3, config.OOS_BLEND_GRID))
    scale = max(float(np.var(y)), 1.0)
    losses = []
    for w in grid:
        pred = base + w * (abm - base)
        # 轻微收缩，防止小样本把一次偶然优胜放大成高 ABM 权重。
        losses.append(float(np.mean((pred - y) ** 2)
                            + 0.10 * scale * w ** 2))
    weight = float(grid[int(np.argmin(losses))])
    return base_model, min(weight, float(config.OOS_BLEND_WEIGHT_MAX))


def _fit_shrunk_abm_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """拟合向 slope=1 收缩的 ABM 线性校准：y ~= intercept + slope*x。"""
    if len(x) < 3 or float(np.var(x)) <= 1e-12:
        return 1.0, -_robust_median((x - y).tolist())
    slope_ols = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
    shrink = min(0.50, 3.0 / len(x))
    slope = float(np.clip((1.0 - shrink) * slope_ols + shrink,
                          0.25, 1.50))
    intercept = _robust_median((y - slope * x).tolist())
    return slope, intercept


def estimate_abm_calibration(data: pd.DataFrame, actual_total: pd.Series,
                             i_cutoff: int, n_paths: int,
                             n_cal: int | None = None, seed: int = 0,
                             params: ABMParams | None = None) -> dict:
    """只用样本外起点之前的历史，校准 ABM、混合权重和预测区间。

    本函数是严格的 pre-sample calibration：所有校准起点都早于第一个
    样本外起点，因此不会把真正的样本外观测泄漏到模型选择中。

    对每个 horizon 返回：
      bias          旧版兼容用的 ABM 水平偏差中位数；
      abm_intercept/abm_slope  收缩后的线性水平校准参数；
      base_model    persistence、AR(1) 与 HAR 中历史误差更小者；
      blend_weight  ABM 与 base_model 的保守混合权重；
      resid_q10/q90 混合预测的历史误差分位数，用于区间校准。

    原实现只做常数去偏，而且 q10/q90 直接使用蒙特卡洛分位数，导致长期
    漂移和预测区间严重过窄。这里保留原始 ABM 指标，同时增加线性校准、HAR
    基准、动态混合权重和历史误差区间校准。
    """
    n_cal = n_cal or config.OOS_BIAS_CAL
    at_idx = actual_total.index
    data_idx = data.index
    calibration: dict[int, dict] = {}

    for H in config.CV_HORIZONS:
        samples: list[dict[str, float]] = []
        j = i_cutoff - H
        tries = 0
        while j >= 60 and len(samples) < n_cal and tries < n_cal * 10:
            tries += 1
            target_j = j + H
            if target_j < len(at_idx):
                t0 = at_idx[j]
                actual = float(actual_total.iloc[target_j])
                dpos = int(data_idx.searchsorted(t0))
                if dpos < len(data_idx):
                    try:
                        f = abm_forecast_spillover(
                            data, dpos, H,
                            n_paths=max(n_paths // 2, 8),
                            params=params,
                            seed=seed + 1000 * H + tries)
                        persistence = baseline_persistence(actual_total, j, H)
                        ar1 = baseline_ar(actual_total, j, target_j)
                        har = baseline_har(actual_total, j, target_j)
                        if np.isfinite(actual) and np.isfinite(f["point"]):
                            samples.append({
                                "actual": actual,
                                "abm_raw": float(f["point"]),
                                "persistence": persistence,
                                "ar1": ar1,
                                "har": har,
                            })
                    except Exception as exc:
                        logger.debug("校准样本 H=%d @%s 失败：%s", H, t0.date(), exc)
            # 不同 horizon 使用不同的历史间隔，避免样本高度重复。
            j -= max(1, H)

        if len(samples) < 3:
            calibration[H] = {
                "bias": 0.0, "base_model": "persistence", "blend_weight": 0.0,
                "abm_intercept": 0.0, "abm_slope": 1.0,
                "resid_q10": -1.0, "resid_q90": 1.0,
                "residuals": [], "history": [], "n_cal": len(samples),
            }
            logger.warning("ABM校准 H=%d 样本不足（%d），退回 persistence", H, len(samples))
            continue

        hist = pd.DataFrame(samples)
        bias = _robust_median((hist["abm_raw"] - hist["actual"]).tolist())
        # 线性校准同时修正水平和幅度。斜率向 1 收缩，避免 12 个左右的
        # 校准样本把随机相关性误判成强烈缩放。
        xy = hist[["abm_raw", "actual"]].dropna()
        if len(xy) >= 3 and float(xy["abm_raw"].var()) > 1e-12:
            x = xy["abm_raw"].to_numpy(dtype=float)
            y = xy["actual"].to_numpy(dtype=float)
            abm_slope, abm_intercept = _fit_shrunk_abm_line(x, y)
        else:
            abm_slope, abm_intercept = 1.0, -bias
        hist["abm_corrected"] = (
            abm_intercept + abm_slope * hist["abm_raw"])
        # 安全门一：样本内误差不能变差。
        slope_valid = hist[["abm_corrected", "actual"]].dropna()
        bias_valid = hist[["abm_raw", "actual"]].dropna()
        slope_mse = float(np.mean((slope_valid["abm_corrected"]
                                   - slope_valid["actual"]) ** 2)) \
            if len(slope_valid) else np.inf
        bias_only = bias_valid["abm_raw"] - bias
        bias_mse = float(np.mean((bias_only - bias_valid["actual"]) ** 2)) \
            if len(bias_valid) else np.inf
        # 安全门二：留一法检验，避免 12 个校准点中偶然相关性产生过拟合斜率。
        slope_cv, bias_cv = [], []
        if len(xy) >= 6:
            x_cv = xy["abm_raw"].to_numpy(dtype=float)
            y_cv = xy["actual"].to_numpy(dtype=float)
            for hold in range(len(x_cv)):
                keep = np.ones(len(x_cv), dtype=bool)
                keep[hold] = False
                s_cv, i_cv = _fit_shrunk_abm_line(x_cv[keep], y_cv[keep])
                b_cv = _robust_median((x_cv[keep] - y_cv[keep]).tolist())
                slope_cv.append((i_cv + s_cv * x_cv[hold] - y_cv[hold]) ** 2)
                bias_cv.append((x_cv[hold] - b_cv - y_cv[hold]) ** 2)
        cv_reject = (slope_cv and np.mean(slope_cv) >= np.mean(bias_cv))
        slope_outside_safe_band = (
            abm_slope < float(config.ABM_SLOPE_MIN)
            or abm_slope > float(config.ABM_SLOPE_MAX))
        if slope_mse > bias_mse or cv_reject or slope_outside_safe_band:
            abm_slope, abm_intercept = 1.0, -bias
            hist["abm_corrected"] = hist["abm_raw"] - bias

        # 先从 persistence、AR(1) 和 HAR 中选历史误差较小者，再让 ABM
        # 以保守权重加入。
        base_model, blend_weight = _select_base_and_weight(
            hist.to_dict("records"), "persistence", 0.0)
        base = hist[base_model].to_numpy(dtype=float)
        y = hist["actual"].to_numpy(dtype=float)
        abm = hist["abm_corrected"].to_numpy(dtype=float)
        valid = np.isfinite(base) & np.isfinite(y) & np.isfinite(abm)

        if valid.sum() >= 3:
            blend_hist = base[valid] + blend_weight * (abm[valid] - base[valid])
            resid = y[valid] - blend_hist
        else:
            blend_weight = 0.0
            resid = y - base

        coverage = float(config.OOS_INTERVAL_COVERAGE)
        alpha = (1.0 - coverage) / 2.0
        q10 = float(np.quantile(resid, alpha)) if len(resid) else -1.0
        q90 = float(np.quantile(resid, 1.0 - alpha)) if len(resid) else 1.0
        calibration[H] = {
            "bias": bias,
            "base_model": base_model,
            "blend_weight": blend_weight,
            "abm_intercept": float(abm_intercept),
            "abm_slope": float(abm_slope),
            "resid_q10": q10,
            "resid_q90": q90,
            "residuals": resid.tolist(),
            "history": hist.to_dict("records"),
            "n_cal": len(samples),
        }
        logger.info(
            "ABM校准 H=%d：slope=%.3f，base=%s，blend=%.2f，误差区间=[%.3f, %.3f]（n=%d）",
            H, abm_slope, base_model, blend_weight, q10, q90, len(samples))
    return calibration


def estimate_abm_bias(data: pd.DataFrame, actual_total: pd.Series,
                      i_cutoff: int, n_paths: int,
                      n_cal: int | None = None, seed: int = 0) -> dict:
    """兼容旧调用：只返回每个 horizon 的稳健水平偏差。"""
    cal = estimate_abm_calibration(data, actual_total, i_cutoff, n_paths,
                                   n_cal=n_cal, seed=seed)
    return {H: (v["bias"], 0.0) for H, v in cal.items()}


def abm_forecast_spillover(data: pd.DataFrame, origin: int, horizon: int,
                           n_paths: int = 40, window: int | None = None,
                           params: ABMParams | None = None,
                           seed: int = 0) -> dict:
    """在起点 origin 处，用 ABM 向前仿真并预测未来 H 步的总溢出指数。

    严格避免前视偏差：溢出矩阵与拼接窗口都只用 data[:origin+1]。
    返回预测的分位数分布（ABM 的独特优势：给出的是分布而非单点）。

    【口径对齐——此前的严重缺陷已修正】
      actual_total 是"过去 window 天窗口"上估出的滚动溢出指数。
      若像最初那样只对【仿真出的 H+5 步】重估 FEVD，会有两个致命问题：
        (i) H=1 时只有 6 个观测，16 资产的 VAR 根本无法估计 -> 返回退化值 0；
        (ii) 与 actual 的 200 天窗口尺度完全不可比 -> bias 高达 ±50。
      正确做法是拼接：取历史窗口的后 (window-H) 步 + 仿真出的 H 步，
      凑成长度恰为 window 的序列再估 FEVD。这样：
        - 与 actual_total 完全同口径、可直接比较；
        - 只用到 origin 及之前的真实数据 + 仿真数据，无前视；
        - 语义正确：这就是"站在 origin 时点，对未来 window 天窗口的溢出指数"的估计。
      注意其推论（须在论文中如实说明）：仿真部分仅占窗口的 H/window，
      故 H 很小时任何模型的预测都必然趋近 persistence——这是结构性事实，
      不是 ABM 的缺陷；ABM 的差异化价值体现在长 horizon 与反事实压力测试。
    """
    window = window or config.ROLL_WINDOW
    if window < 60:
        raise ValueError(f"拼接窗口过短（{window}），FEVD 估计不可靠")

    start = max(0, origin - window + 1)
    train = data.iloc[start: origin + 1]
    if len(train) < 60:
        raise ValueError(f"起点 {origin} 处训练样本仅 {len(train)} 期，不足 60")
    if horizon >= len(train):
        raise ValueError(f"horizon={horizon} 不小于可用窗口 {len(train)}")

    # 【关键口径——此前的根本性 bug 已修正】
    # actual_total（真值）始终用固定的 config.HORIZON 步做广义方差分解，
    # 与向前预测的天数 H 无关。若这里改用 horizon=H 来算 FEVD：
    #   H=1 时单步方差分解几乎全部归因于自身冲击 -> 总溢出必然≈0，
    #   实测 abm_raw 在所有起点恒为 0.0，与真值完全不可比。
    # 因此 FEVD 步长必须恒为 FEVD_H；H 只决定 ABM 向前仿真多少天来构造目标窗口。
    FEVD_H = config.HORIZON

    # 用训练窗估计实证溢出拓扑，作为 ABM 的传导矩阵（同样用固定 FEVD 步长）
    res_emp = spillover.generalized_fevd(train, horizon=FEVD_H,
                                         log_result=False)

    # 初始化：最近 k 期真实收益（供动量与方差标定）
    k = max(params.momentum_lookback if params else 5, 10)
    init_r = data.iloc[max(0, origin - k + 1): origin + 1].to_numpy(dtype=float)
    if len(init_r) < k:
        pad = np.tile(init_r[0], (k - len(init_r), 1))
        init_r = np.vstack([pad, init_r])

    # 拼接用的历史尾部：窗口的后 (window-H) 步
    hist_tail = train.to_numpy(dtype=float)[-(window - horizon):]
    cols = list(data.columns)

    totals = np.empty(n_paths)
    n_fail = 0
    n_spectral_fail = 0
    for s in range(n_paths):
        # 每条路径用不同随机种子重新实例化，保证路径之间相互独立
        path_abm = VolatilityNetworkABM(res_emp.fevd, res_emp.labels,
                                        params=params, seed=seed + s)
        
        # 检查谱半径：如果原始谱半径过高（降增益后 <1 但结构已被破坏），跳过该路径
        # 谱半径 > 1.5 说明 VAR 估计严重不稳定，降增益会破坏传导结构
        if path_abm.spectral_radius > 1.5:
            logger.debug("第 %d 条路径谱半径 %.3f 过高，跳过", s, path_abm.spectral_radius)
            totals[s] = np.nan
            n_spectral_fail += 1
            continue
        
        sim = path_abm.simulate(horizon, init_r)
        # 拼接：历史尾部 + 仿真未来，总长恰为 window，与 actual_total 同口径
        stitched = np.vstack([hist_tail, sim["returns"][:horizon]])
        if stitched.shape[0] != window:
            logger.debug("拼接长度 %d != window %d，跳过该路径",
                         stitched.shape[0], window)
            totals[s] = np.nan
            continue
        sr = pd.DataFrame(stitched, columns=cols, index=pd.RangeIndex(window))
        try:
            # FEVD 步长必须与真值 actual_total 一致（恒为 FEVD_H=config.HORIZON），
            # 不能用 horizon(=H)，否则单步分解下溢出≈0，与真值不可比。
            r_sim = spillover.generalized_fevd(sr, horizon=FEVD_H,
                                               n_lags=res_emp.n_lags,
                                               log_result=False)
            totals[s] = r_sim.total
        except Exception as exc:
            logger.debug("第 %d 条路径溢出估计失败：%s", s, exc)
            totals[s] = np.nan
            n_fail += 1

    totals = totals[np.isfinite(totals)]
    if totals.size == 0:
        raise RuntimeError(f"所有蒙特卡洛路径均失败（{n_paths} 条），无法给出 ABM 预测")
    if n_fail:
        logger.warning("ABM 预测中 %d/%d 条路径 FEVD 估计失败，已剔除", n_fail, n_paths)

    return {
        "origin": data.index[origin],
        "point": float(np.median(totals)),
        "mean": float(totals.mean()),
        "sd": float(totals.std(ddof=1)) if totals.size > 1 else 0.0,
        "q10": float(np.quantile(totals, 0.10)),
        "q90": float(np.quantile(totals, 0.90)),
        "n_paths": int(totals.size),
        "emp_total_insample": float(res_emp.total),
        "spectral_radius": path_abm.spectral_radius,
        "sim_share": horizon / window,      # 仿真部分占窗口比例，解释短 H 趋近 persistence
    }


# ==========================================================================
# 基准模型
# ==========================================================================
def baseline_persistence(history: pd.Series, origin: int, horizon: int) -> float:
    """朴素持续性：把当前值当作未来值。这是任何预测模型必须打败的底线。"""
    return float(history.iloc[origin])


def baseline_ar(actual_total: pd.Series, i0: int, i1: int,
                min_hist: int = 30) -> float:
    """AR(1) 基准：对溢出指数序列自身拟合 AR(1)，外推 (i1-i0) 步。

    这是预测 DY 溢出指数的标准线性基准（文献常用 AR/HAR 对指数自身建模），
    与 persistence、ABM 量纲一致、可直接比较。只用起点 i0 及之前的历史拟合，
    严格样本外、无前视。

    为什么弃用"对 VAR 预测均值路径重算 FEVD"：
      平稳 VAR 的 h 步预测均值迅速衰减到无条件均值，对其做方差分解会退化
      （实测 MAE≈53、bias≈-53，几乎恒预测 0），不是一个有意义的基准。
      溢出指数的可预测性应直接在【指数序列】上建模，而非在原始收益的均值路径上。
    """
    n_steps = i1 - i0
    if n_steps <= 0:
        return float(actual_total.iloc[i0])
    hist = actual_total.iloc[:i0 + 1].dropna().to_numpy(dtype=float)
    if len(hist) < min_hist:
        return float("nan")
    try:
        from statsmodels.tsa.ar_model import AutoReg
        # trend='c' 含常数项，使 AR(1) 能捕捉指数向非零均值的回复
        fit = AutoReg(hist, lags=1, trend="c").fit()
        fc = np.asarray(fit.forecast(steps=n_steps), dtype=float)
        val = float(fc[-1])
        return val if np.isfinite(val) else float("nan")
    except Exception as exc:
        logger.debug("AR(1) 基准失败：%s", exc)
        return float("nan")


def baseline_har(actual_total: pd.Series, i0: int, i1: int,
                 min_hist: int | None = None) -> float:
    """HAR 基准：用 1、5、22 日记忆预测溢出指数。

    HAR 比 AR(1) 更适合带有短、中、长记忆的波动/溢出指数。模型只在
    actual_total.iloc[:i0+1] 上拟合，并递归外推到 i1，严格避免前视偏差。
    使用轻微岭稳定项，避免多重均值项在小样本中共线导致预测爆炸。
    """
    n_steps = i1 - i0
    if n_steps <= 0:
        return float(actual_total.iloc[i0])
    min_hist = min_hist or config.HAR_MIN_OBS
    hist = actual_total.iloc[:i0 + 1].dropna().to_numpy(dtype=float)
    if len(hist) < max(min_hist, 23):
        return float("nan")
    try:
        X, y = [], []
        for t in range(22, len(hist)):
            X.append([1.0, hist[t - 1], hist[t - 5:t].mean(), hist[t - 22:t].mean()])
            y.append(hist[t])
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        # 只对斜率项加很小的岭惩罚，截距不惩罚。
        penalty = np.diag([0.0, 1.0, 1.0, 1.0]) * float(config.HAR_RIDGE)
        beta = np.linalg.solve(X.T @ X + penalty, X.T @ y)

        path = list(hist)
        for _ in range(n_steps):
            features = np.array([
                1.0,
                path[-1],
                np.mean(path[-5:]),
                np.mean(path[-22:]),
            ])
            pred = float(features @ beta)
            if not np.isfinite(pred):
                return float("nan")
            # 总溢出指数的经济含义是 0--100%，防止递归外推离开定义域。
            path.append(float(np.clip(pred, 0.0, 100.0)))
        return float(path[-1])
    except Exception as exc:
        logger.debug("HAR 基准失败：%s", exc)
        return float("nan")


# ==========================================================================
# 样本外评估主循环
# ==========================================================================
def run_out_of_sample(data: pd.DataFrame, actual_total: pd.Series,
                      n_paths: int = 30, step: int | None = None,
                      cv_start: str | None = None,
                      params: ABMParams | None = None) -> pd.DataFrame:
    """扩展窗样本外评估：对每个起点、每个 horizon，比较基准、ABM和混合模型。

    actual_total : 滚动窗口估计出的真实总溢出指数（来自 03 脚本 rolling_spillover），
                   索引是【窗口末日期】，是逐日面板 data 的一个稀疏子集。
                   以其未来值作为"真值"。

    params : ABM 参数（可选）。若提供，使用标定后的参数；否则使用默认手工参数。

    时间轴对齐（此前的严重 bug 已修正）：
      data（逐日面板）与 actual_total（稀疏滚动序列）长度不同、日期不同，
      绝不能用同一个整数下标同时索引两者。正确做法是：
        1) 起点网格取自 actual_total 自己的日期轴；
        2) 对每个起点日期 t0，用 searchsorted 找到它在 data 中的位置 dpos，
           供 VAR / ABM 取训练窗；
        3) 未来真值 = 在 data 日历上前进 H 个交易日得到 target_date，
           再取 actual_total 中【日期 >= target_date 的第一个】值。
      persistence 基准 = 起点当期水平 actual_total.loc[t0]。
    """
    step = step or config.OOS_STEP          # 语义：交易日间隔（约一季度 = 63）
    starts = pd.Timestamp(cv_start or config.CV_START)

    at_idx = actual_total.index
    data_idx = data.index

    # 起点网格：actual_total 日期轴上、>= cv_start 的点，按 step 抽稀
    cand = at_idx[at_idx >= starts]
    if len(cand) < 5:
        raise ValueError(f"起点 {starts.date()} 之后 actual_total 仅 {len(cand)} 期，"
                         f"无法做样本外评估")

    # 【单位换算 bug 已修正】
    # step 的语义是【交易日】，但 actual_total 是按 ROLL_STEP 稀疏化后的序列，
    # 其相邻元素相隔约 ROLL_STEP 个交易日。若直接 cand[::step]，
    # 实际间隔会变成 step × ROLL_STEP 个交易日（实测 63×5=315 日 ≈ 1.5 年），
    # 导致样本外起点仅剩 6 个，统计效力严重不足。
    # 正确做法：把交易日间隔换算为元素步长。用实际日期差换算而非写死除以
    # ROLL_STEP，这样即使 ROLL_STEP 或序列不规则也能得到正确间隔。
    if len(cand) >= 2:
        median_gap = np.median(np.diff(cand.values).astype("timedelta64[D]").astype(float))
        median_gap = median_gap if median_gap > 0 else float(config.ROLL_STEP)
        elem_step = max(1, int(round(step / median_gap)))
    else:
        elem_step = max(1, int(step))
    origin_dates = cand[::elem_step]
    logger.info("样本外起点网格：%d 个（元素步长 %d，目标间隔 %d 交易日，"
                "序列中位间隔 %.1f 交易日）",
                len(origin_dates), elem_step, step, median_gap if len(cand) >= 2 else 0.0)
    if len(origin_dates) < 10:
        logger.warning("样本外起点仅 %d 个，统计效力偏低；建议减小 OOS_STEP 或提前 CV_START",
                       len(origin_dates))

    # 一次性校准：用【第一个样本外起点之前】的历史估计水平偏差、混合权重
    # 和预测区间。严格前视安全——cutoff 只取样本外起点之前的数据。
    first_i = int(at_idx.get_loc(origin_dates[0]))
    logger.info("估计 ABM 校准参数（用样本外起点前的历史，cutoff=%s）...",
                at_idx[first_i].date())
    calibration = estimate_abm_calibration(
        data, actual_total, first_i, n_paths, params=params)
    # 预测过程中只吸收“目标日期已经过去”的历史误差，形成滚动式区间校准。
    # 这样后半段样本外评估可以适应危机/平稳状态变化，同时不泄漏当前目标值。
    residual_history = {
        H: list(cal.get("residuals", [])) for H, cal in calibration.items()
    }
    blend_history = {
        H: list(cal.get("history", [])) for H, cal in calibration.items()
    }
    pending_predictions: list[dict] = []

    rows = []
    logger.info("样本外评估：%d 个起点 × %d 个 horizon",
                len(origin_dates), len(config.CV_HORIZONS))
    if params is not None:
        logger.info("使用标定参数：beta_switch=%.3f, network_gain=%.3f, innov_df=%.2f",
                    params.beta_switch, params.network_gain, params.innov_df)
    else:
        logger.info("使用默认手工参数")
    
    for oi, t0 in enumerate(origin_dates):
        # 起点向前推进后，只有 target_date <= 当前起点的预测误差才可使用。
        # 当前起点之后的目标值仍然保留在 pending 中，不参与当前区间校准。
        for prev in pending_predictions:
            if prev.get("used", False):
                continue
            if pd.Timestamp(prev["target_date"]) <= pd.Timestamp(t0):
                err = float(prev["actual"] - prev["abm_blend"])
                if np.isfinite(err):
                    residual_history.setdefault(prev["horizon"], []).append(err)
                blend_history.setdefault(prev["horizon"], []).append(prev)
                prev["used"] = True

        # t0 在 data 中的位置（供 VAR/ABM 取训练窗）
        dpos = int(data_idx.searchsorted(t0))
        if dpos >= len(data_idx):
            dpos = len(data_idx) - 1
        base_level = float(actual_total.loc[t0])       # persistence 基准
        i0 = int(at_idx.get_loc(t0))                   # t0 在 actual_total 中的位置

        for H in config.CV_HORIZONS:
            tp = dpos + H                               # data 日历上前进 H 个交易日
            if tp >= len(data_idx):
                continue
            target_date = data_idx[tp]
            # 真值：actual_total 中日期 >= target_date 的第一个（前向对齐）
            fut = at_idx[at_idx >= target_date]
            if len(fut) == 0:
                continue
            actual = float(actual_total.loc[fut[0]])
            if not np.isfinite(actual):
                continue
            i1 = int(at_idx.get_loc(fut[0]))            # 真值在 actual_total 中的位置

            rec = {"origin": t0, "target_date": fut[0], "horizon": H,
                   "actual": actual, "persistence": base_level}

            # 基准 1：AR(1) 对溢出指数自身建模（替换掉退化的 VAR 均值路径基准）
            try:
                rec["ar1"] = baseline_ar(actual_total, i0, i1)
            except Exception as exc:
                logger.debug("AR(1) 基准失败：%s", exc)
                rec["ar1"] = np.nan
            try:
                rec["har"] = baseline_har(actual_total, i0, i1)
            except Exception as exc:
                logger.debug("HAR 基准失败：%s", exc)
                rec["har"] = np.nan

            # 本文方法：ABM 蒙特卡洛 + 样本外去偏校正
            try:
                f = abm_forecast_spillover(data, dpos, H, n_paths=n_paths, params=params)
                raw = f["point"]
                cal = calibration.get(H, {
                    "bias": 0.0, "base_model": "persistence", "blend_weight": 0.0,
                    "abm_intercept": 0.0, "abm_slope": 1.0,
                    "resid_q10": -1.0, "resid_q90": 1.0,
                })
                bias = float(cal["bias"])
                rec["abm_raw"] = raw
                # 线性水平校准：比只减一个 bias 更能修正长期预测幅度。
                abm_intercept = float(cal.get("abm_intercept", -bias))
                abm_slope = float(cal.get("abm_slope", 1.0))
                rec["abm"] = abm_intercept + abm_slope * raw
                rec["abm_intercept"] = abm_intercept
                rec["abm_slope"] = abm_slope
                # 分位数同样平移，保持区间宽度不变（去偏只校正水平，不改不确定性）
                rec["abm_q10"] = abm_intercept + abm_slope * f["q10"]
                rec["abm_q90"] = abm_intercept + abm_slope * f["q90"]

                # 改进模型：每个 horizon 根据已揭晓的历史误差动态选择
                # persistence、AR(1) 或 HAR，并更新 ABM 混合权重。
                base_name, w = _select_base_and_weight(
                    blend_history.setdefault(H, []),
                    cal.get("base_model", "persistence"),
                    float(cal.get("blend_weight", 0.0)))
                base = rec.get(base_name, rec["persistence"])
                if not np.isfinite(base):
                    base = rec["persistence"]
                blended = base + w * (rec["abm"] - base)
                rec["abm_blend"] = blended
                rec["abm_base_model"] = base_name
                rec["abm_blend_weight"] = w
                # 这是按历史预测误差校准的中央区间，而非未经校准的 MC 区间。
                # 校准历史随样本外起点滚动更新，初始值来自 pre-sample calibration。
                hist_resid = np.asarray(residual_history.get(H, []), dtype=float)
                hist_resid = hist_resid[np.isfinite(hist_resid)]
                if hist_resid.size >= 3:
                    alpha = (1.0 - float(config.OOS_INTERVAL_COVERAGE)) / 2.0
                    q_lo = float(np.quantile(hist_resid, alpha))
                    q_hi = float(np.quantile(hist_resid, 1.0 - alpha))
                else:
                    q_lo = float(cal.get("resid_q10", -1.0))
                    q_hi = float(cal.get("resid_q90", 1.0))
                rec["abm_blend_q10"] = blended + q_lo
                rec["abm_blend_q90"] = blended + q_hi
                pending_predictions.append({
                    "horizon": H, "target_date": fut[0], "actual": actual,
                    "abm_corrected": rec["abm"],
                    "persistence": rec["persistence"],
                    "ar1": rec["ar1"], "har": rec["har"],
                    "abm_blend": blended, "used": False,
                })
            except Exception as exc:
                logger.warning("ABM 预测失败 @%s H=%d: %s", t0.date(), H, exc)
                rec.update({"abm": np.nan, "abm_raw": np.nan,
                            "abm_q10": np.nan, "abm_q90": np.nan,
                            "abm_intercept": np.nan, "abm_slope": np.nan,
                            "abm_base_model": "", "abm_blend_weight": np.nan,
                            "har": rec.get("har", np.nan),
                            "abm_blend": np.nan,
                            "abm_blend_q10": np.nan, "abm_blend_q90": np.nan})
            rows.append(rec)

        if (oi + 1) % 10 == 0:
            logger.info("  进度 %d/%d 起点", oi + 1, len(origin_dates))

    if not rows:
        raise RuntimeError("样本外评估未产生任何有效结果")
    if not any(pd.notna(row.get("abm")) for row in rows):
        raise RuntimeError(
            "样本外评估中所有 ABM 路径均失败，未生成有效 ABM 预测；"
            "请检查依赖、数据窗口和 ABM 平稳性参数。"
        )
    return pd.DataFrame(rows)


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    """汇总各模型在各 horizon 上的预测表现（论文的表 3）。

    模型：persistence、ar1、har、abm_raw、abm，以及向基准收缩后的 abm_blend。
    abm_blend 的区间使用历史预测误差重新校准。
    """
    rows = []
    models = [c for c in ["persistence", "ar1", "har", "abm_raw", "abm", "abm_blend"]
              if c in df.columns]
    # 「高关联状态」事件的阈值固定用全样本 75 分位定义，保证跨 horizon 可比；
    # 但 AUC 的预测值/实际值必须取自各自的 horizon 分组——否则所有 horizon 会共用
    # 同一组 (y, score)，得到逐位相同的 AUC（这正是此前评估表里 AUC 跨 horizon 不变的 bug）。
    thr = float(df["actual"].quantile(0.75))
    for H, sub in df.groupby("horizon"):
        sub = sub.dropna(subset=["actual"])
        n = len(sub)
        if n < 5:
            continue
        for m in models:
            s = sub.dropna(subset=[m])
            if len(s) < 5:
                continue
            err = s[m] - s["actual"]
            # 方向命中率：预测的升降方向是否与实际一致
            d_actual = s["actual"].diff()
            d_pred = s[m].diff()
            valid = d_actual.notna() & d_pred.notna()
            hit = float((np.sign(d_actual[valid]) == np.sign(d_pred[valid])).mean()) \
                if valid.sum() > 3 else np.nan

            # 区间覆盖率：abm 保留原始 MC 区间，abm_blend 使用历史误差校准区间。
            cov = np.nan
            interval_cols = {
                "abm": ("abm_q10", "abm_q90"),
                "abm_blend": ("abm_blend_q10", "abm_blend_q90"),
            }.get(m)
            if interval_cols and set(interval_cols) <= set(sub.columns):
                ss = sub.dropna(subset=list(interval_cols))
                if len(ss) > 3:
                    lo, hi = interval_cols
                    cov = float(((ss["actual"] >= ss[lo])
                                 & (ss["actual"] <= ss[hi])).mean())

            # AUC：在本 horizon 分组内，预测值能否区分未来的高/低关联状态
            yy = (s["actual"] > thr).astype(int)
            auc = _auc(yy.to_numpy(), s[m].to_numpy()) \
                if yy.nunique() > 1 and len(s) > 10 else np.nan

            rows.append({
                "horizon": H, "model": m, "n": len(s),
                "mae": float(err.abs().mean()),
                "rmse": float(np.sqrt((err ** 2).mean())),
                "bias": float(err.mean()),
                "hit_rate": hit,
                "q80_coverage": cov,
                "auc": auc,
            })
    return pd.DataFrame(rows)


# ==========================================================================
# 自检
# ==========================================================================
def _selftest() -> None:
    """验证 ABM 的稳定性与典型事实复现能力。"""
    loader = _bootstrap.load_module("01_load_data.py")
    vol = _bootstrap.load_module("02_volatility.py")

    prices = loader.make_synthetic()
    r = vol.to_returns(prices)
    sub = r.iloc[:600]
    res = spillover.generalized_fevd(sub, horizon=config.HORIZON)

    print("=" * 68)
    print("ABM 自检：稳定性、典型事实、冲击传导")
    print("=" * 68)

    abm = VolatilityNetworkABM(res.fevd, res.labels, seed=7)
    print(f"\n传导矩阵谱半径 = {abm.spectral_radius:.4f}（必须 <1 才不发散）")
    assert abm.spectral_radius < 1.0

    init_r = sub.iloc[-10:].to_numpy()
    sim = abm.simulate(400, init_r)
    sf = stylized_facts_check(sim["returns"])
    print("\n仿真数据的典型事实：")
    print(sf.loc["MEAN"].round(4).to_string())

    mean_row = sf.loc["MEAN"]
    # 注意：对称 GARCH（alpha·r²，无符号依赖项）本就不产生杠杆效应，
    # 故这里只检验"杠杆相关系数很小"（|corr|<0.15），而非强求其为负。
    # 若论文需要复现真实市场的杠杆效应，应改用 EGJR-GARCH / TGARCH（见 config 说明）。
    checks = {
        "厚尾 (kurtosis > 0)": mean_row["kurtosis"] > 0,
        "波动集聚 (|r| 的 lag1 自相关 > 0.05)": mean_row["abs_acf_lag1"] > 0.05,
        "原始收益近无自相关 (|acf| < 0.15)": abs(mean_row["raw_acf_lag1"]) < 0.15,
        "对称 GARCH 无杠杆效应 (|corr| < 0.15)": abs(mean_row["leverage_corr"]) < 0.15,
    }
    print()
    for name, ok in checks.items():
        print(f"  {'✅' if ok else '❌'} {name}")
    assert all(checks.values()), "典型事实检验未通过"

    core_idx = [i for i, l in enumerate(res.labels) if l.startswith("CORE")]
    periph_idx = [i for i, l in enumerate(res.labels) if l.startswith("PERIPH")]

    # ------------------------------------------------------------------
    # 检验 A：波动传染通道的【确定性单元测试】（零噪声，直击机制本身）
    #   直接调用 _var_update：给核心资产一个人工抬高的方差，
    #   其余资产方差为零，看一步之后外围方差是否因 gamma·(W @ var) 而上升。
    #   这不依赖任何随机流，能把"传染通道实现是否正确"与"蒙特卡洛噪声"彻底分离。
    # ------------------------------------------------------------------
    print("\n[检验 A] 波动传染通道（确定性单元测试）")
    p_test = ABMParams(shock_prob=0.0)
    m_test = VolatilityNetworkABM(res.fevd, res.labels, params=p_test, seed=1)
    N = m_test.N
    var_state = np.zeros(N)
    var_state[core_idx[0]] = 1.0                    # 只让核心资产有高方差
    omega_z = np.zeros(N)                           # omega=0：隔离出传染项的贡献
    alpha_z = np.zeros(N)                           # alpha=0：排除自身 r² 通道
    r_zero = np.zeros(N)
    var_next = m_test._var_update(r_zero, var_state, omega_z, alpha_z)
    # 此时 var_next = gamma · (W @ var_state)，外围资产应显著 > 0
    periph_next = var_next[periph_idx]
    core_next = var_next[core_idx[0]]
    print(f"  核心 {res.labels[core_idx[0]]} 方差=1，其余=0，递推一步（仅保留 gamma 通道）：")
    print(f"  外围方差 均值={periph_next.mean():.5f}, 最大={periph_next.max():.5f}（应 >0）")
    print(f"  核心自身方差={core_next:.5f}（对角已置零，应为 0）")
    assert periph_next.max() > 1e-4, "gamma 通道未把核心波动传给外围，传导项实现有误"
    # 外围中"从核心接收溢出最多"的那个，方差应最大 —— 验证传导遵循 DY 权重
    w_from_core = m_test.W[periph_idx, core_idx[0]]
    best = periph_idx[int(np.argmax(w_from_core))]
    assert var_next[best] > periph_next.min() + 1e-6, \
        "波动传导未遵循 DY 溢出权重（最大接收方方差未最大）"
    print(f"  ✅ 传染通道有效，且传导强度遵循 DY 溢出权重"
          f"（最大接收方 = {res.labels[best]}）")

    # ------------------------------------------------------------------
    # 检验 B：端到端冲击传导（多种子蒙特卡洛，测期望放大倍数）
    #   单对路径比较会被"冲击后动量/类型切换的混沌分叉"淹没，
    #   故用多个独立种子分别跑基准与压力，比较【期望】波动。
    # ------------------------------------------------------------------
    print("\n[检验 B] 端到端冲击传导（多种子蒙特卡洛）")
    # 用较强冲击（8σ）使端到端信号清晰可辨。
    # 单点冲击的物理衰减规律（务必在论文中如实说明，勿夸大）：
    #   冲击先被核心资产的 alpha·r² 通道吸收一部分 -> 核心波动显著抬升；
    #   再经 gamma·(W @ var) 分散到 9 个外围 -> 每个外围只分到一小部分，
    #   且以外围自身的基础波动为分母，故外围放大倍数天然弱于核心。
    #   检验 A（确定性）已证明传染通道机制本身正确，检验 B 只需确认端到端确为正向传导。
    quiet = ABMParams(shock_prob=0.0, shock_size=8.0)
    n_seeds, H_SIM = 60, 30
    W_EARLY = slice(1, 10)          # 冲击后第 1~9 步：传导效应最集中的窗口
    base_acc = np.zeros((N,))
    stress_acc = np.zeros((N,))
    for sd_seed in range(n_seeds):
        b = VolatilityNetworkABM(res.fevd, res.labels, params=quiet,
                                 seed=1000 + sd_seed).simulate(H_SIM, init_r)
        s = VolatilityNetworkABM(res.fevd, res.labels, params=quiet,
                                 seed=1000 + sd_seed).simulate(
                                     H_SIM, init_r,
                                     inject_shock_at={0: core_idx[0]})
        base_acc += b["vol"][W_EARLY].mean(axis=0)
        stress_acc += s["vol"][W_EARLY].mean(axis=0)
    base_exp = base_acc / n_seeds
    stress_exp = stress_acc / n_seeds
    ratio_p = stress_exp[periph_idx].mean() / base_exp[periph_idx].mean()
    ratio_c = stress_exp[core_idx].mean() / base_exp[core_idx].mean()
    print(f"  对 {res.labels[core_idx[0]]} 注入 {quiet.shock_size:.0f}σ 冲击，"
          f"{n_seeds} 种子蒙特卡洛，测量第 1~9 步期望波动")
    print(f"  外围资产期望波动放大倍数 = {ratio_p:.3f}（应 >1，即传染发生）")
    print(f"  核心资产期望波动放大倍数 = {ratio_c:.3f}（应 >1，冲击直接命中）")
    print(f"  {'✅ 端到端传染有效' if ratio_p > 1.01 and ratio_c > ratio_p else '❌ 端到端传导异常'}")

    # 标定信息：平稳性条件必须满足，否则模型不可用于仿真
    cal = b["calib"]
    print(f"\n无反馈标定：常规驱动方差 c={cal['driver_var_c'].mean():.3f}（>1，"
          f"这正是纯 EWMA 会发散的原因，已用固定尺度 1/√c 归一化）, "
          f"alpha+beta+gamma={cal['stationarity'].max():.4f}（必须 <1，gamma 为波动传染通道）")
    assert np.all(cal["stationarity"] < 1.0), "平稳性条件 alpha+beta+gamma<1 被违反"

    # 长期不发散：方差应稳定在初始尺度附近，而非持续增长
    long_run = VolatilityNetworkABM(res.fevd, res.labels, params=quiet,
                                    seed=1000).simulate(500, init_r)["vol"]
    ratio_late = long_run[-100:].mean() / long_run[:100].mean()
    print(f"长程稳定性：后 100 步 / 前 100 步 波动比 = {ratio_late:.3f}"
          f"（应接近 1，不发散）")
    assert 0.7 < ratio_late < 1.5, f"波动水平长期漂移（比值 {ratio_late:.3f}），过程可能非平稳"

    # 端到端断言：核心效应必须强于外围（冲击先命中核心，再经网络分散衰减）
    assert ratio_c > 1.05, "冲击未显著放大被冲击资产自身的波动，冲击注入通道有误"
    assert ratio_p > 1.01, "冲击未通过网络传导到外围资产，端到端传染通道有误"
    assert ratio_c > ratio_p, "核心放大应强于外围（冲击经网络分散衰减），否则传导方向可疑"

    # AUC 实现的交叉验证：环境恰好有 sklearn 时对照一次，确认自实现无误
    try:
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        for trial in range(200):
            y = rng.integers(0, 2, 40)
            sc = rng.standard_normal(40) + y * 0.5
            if y.sum() in (0, len(y)):
                continue
            # 故意注入并列值，检验平均秩处理是否正确
            if trial % 3 == 0:
                sc[:8] = sc[0]
            mine, ref = _auc(y, sc), roc_auc_score(y, sc)
            if abs(mine - ref) > 1e-9:
                raise AssertionError(f"AUC 实现与 sklearn 不一致：{mine} vs {ref}")
        print("✅ AUC 自实现与 sklearn 在 200 组随机样本（含并列值）上一致")
    except ImportError:
        print("ℹ️ 未安装 sklearn，跳过 AUC 交叉验证（自实现公式为 Mann-Whitney U，无需依赖）")

    # HAR 基准自检：递归预测应为有限值，且保持在总溢出指数的 0--100 定义域。
    har_demo = pd.Series(70.0 + 3.0 * np.sin(np.arange(120) / 9.0))
    har_fc = baseline_har(har_demo, 99, 110)
    assert np.isfinite(har_fc) and 0.0 <= har_fc <= 100.0
    print(f"✅ HAR 基准自检通过（示例预测={har_fc:.3f}）")

    print("\n✅ ABM 自检全部通过")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    _selftest()
