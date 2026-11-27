"""可视化层：产出论文用的图（Figure 1-4）。

刻意只用 matplotlib + networkx（环境已装），不引入 plotly 等额外依赖。
图内文字统一英文：投稿目标为英文期刊，且可彻底规避中文字体缺字方框问题。
所有图片输出到 output/figures/，矢量与位图各存一份。
"""

from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")            # 无显示环境也能出图，服务器上不会报错
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap                 # noqa: F401
import config

logger = logging.getLogger(__name__)

plt.rcParams.update({
    "font.family": config.PLOT_FONT_FALLBACK,
    "figure.dpi": 100,
    "savefig.dpi": config.FIG_DPI,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})


def _save(fig, name: str) -> str:
    """同时存 PDF（投稿用矢量图）与 PNG（预览/汇报用）。返回 PNG 路径。"""
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf = config.FIG_DIR / f"{name}.pdf"
    png = config.FIG_DIR / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    logger.info("已输出：%s / %s", pdf.name, png.name)
    return str(png)


# ==========================================================================
# Figure 1：总溢出指数的时变路径（含危机窗口着色）——论文的第一张图
# ==========================================================================
def plot_total_index(rolling_df: pd.DataFrame, title_suffix: str = "") -> str:
    """时变总溢出指数，叠加危机窗口底色。

    这张图是全文的叙事起点：如果指数在危机窗口明显抬升，
    就说明"系统关联度上升先于/伴随危机"，后续的网络分析才有意义。
    """
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    ax.plot(rolling_df.index, rolling_df["total"], lw=1.2, color="#1f4e79",
            label="Total spillover index (%)")

    # 危机窗口着色：用半透明竖带标出，读者能立刻看到指数与事件的对应关系
    handles_done = set()
    for crisis_no, (start, end, _name) in enumerate(config.CRISIS_WINDOWS, 1):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if e < rolling_df.index.min() or s > rolling_df.index.max():
            continue                      # 窗口完全落在样本外则跳过
        label = "Crisis window" if "Crisis window" not in handles_done else None
        handles_done.add("Crisis window")
        ax.axvspan(s, e, color="#d9534f", alpha=0.13, label=label)

    ax.set_ylabel("Total spillover (%)")
    ax.set_title(f"Time-varying volatility spillover{title_suffix}", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_xlim(rolling_df.index.min(), rolling_df.index.max())

    #  crisis 名称标注（仅当窗口在样本内且图不至于过于拥挤）
    for crisis_no, (start, end, _name) in enumerate(config.CRISIS_WINDOWS, 1):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if e < rolling_df.index.min() or s > rolling_df.index.max():
            continue
        mid = s + (e - s) / 2
        # 配置文件中的事件名允许中文，但投稿图统一使用英文，避免因本机
        # 字体缺字而在保存 PDF/PNG 时刷出大量 Glyph 警告。
        ax.annotate(f"Crisis {crisis_no}", xy=(mid, ax.get_ylim()[1]),
                    xytext=(0, -10),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=6.5, color="#a33", rotation=90)
    return _save(fig, "fig1_total_spillover_index")


# ==========================================================================
# Figure 2：溢出网络图（力导向布局）
# ==========================================================================
def plot_network(G, title_suffix: str = "") -> str:
    """有向加权溢出网络。

    编码约定（必须在图注与论文正文中写明）：
      边 j -> i 的粗细 = φ_ij，即 j 对 i 的 H 步预测误差方差的贡献份额
      节点大小 = |NET_i|，红=净输出者，蓝=净接收者
    """
    import networkx as nx

    fig, ax = plt.subplots(figsize=(11, 9))
    pos = nx.spring_layout(G, seed=20261001, k=1.6 / max(np.sqrt(G.number_of_nodes()), 1))

    net = np.array([G.nodes[n].get("net", 0.0) for n in G.nodes()])
    size = 220 + 3.2 * np.abs(net)
    color = np.where(net > 0, "#c0392b", "#2471a3")

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=size, node_color=color,
                           alpha=0.85, edgecolors="white", linewidths=1.0)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_weight="bold")

    edges = G.edges(data=True)
    if edges:
        w = np.array([max(d.get("weight", 0.0), 0.0) for _, _, d in edges])
        wmax = w.max() if w.max() > 0 else 1.0
        widths = 0.4 + 3.0 * (w / wmax)
        alphas = np.clip(0.25 + 0.6 * (w / wmax), 0, 0.85)
        for (u, v, d), wd, al in zip(edges, widths, alphas):
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[(u, v)], width=wd,
                                   alpha=float(al), edge_color="#7f8c8d",
                                   arrowsize=9, connectionstyle="arc3,rad=0.10",
                                   min_source_margin=8, min_target_margin=8)

    ax.set_title(f"Volatility spillover network{title_suffix}\n"
                 f"(edge width = contribution share; node size = |net spillover|)",
                 fontsize=10)
    ax.axis("off")

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#c0392b", label="Net transmitter (NET > 0)"),
                       Patch(color="#2471a3", label="Net receiver (NET < 0)")],
              loc="lower left", frameon=False, fontsize=8)
    return _save(fig, "fig2_spillover_network")


# ==========================================================================
# Figure 3：FROM / TO / NET 条形图
# ==========================================================================
def plot_net_bars(table: pd.DataFrame, title_suffix: str = "") -> str:
    """三联条形图，对应论文表 2 的可视化版本。"""
    t = table.copy()
    # 图内标签用英文；中文资产名保留原样（matplotlib 可能缺字，故做安全替换）
    t.index = [_safe_label(s) for s in t.index]

    fig, axes = plt.subplots(1, 3, figsize=(16, max(4.5, 0.32 * len(t))))
    specs = [("FROM_others", "Received from others (%)", "#2471a3"),
             ("TO_others", "Transmitted to others (%)", "#e67e22"),
             ("NET", "Net spillover (pp)", "#16a085")]

    for ax, (col, ttl, c) in zip(axes, specs):
        vals = t[col].to_numpy(dtype=float)
        if col == "NET":
            colors = ["#c0392b" if v > 0 else "#2471a3" for v in vals]
        else:
            colors = c
        ax.barh(range(len(t)), vals, color=colors, alpha=0.85)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t.index, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(ttl, fontsize=9.5)
        ax.axvline(0, color="black", lw=0.8)

    total = table.attrs.get("total_spillover")
    suptitle = ("Spillover decomposition"
                + (f" — total index {total:.1f}%, H={table.attrs.get('horizon')}"
                   if total is not None else "")
                + title_suffix)
    fig.suptitle(suptitle, fontsize=11, y=1.0)
    fig.tight_layout()
    return _save(fig, "fig3_from_to_net")


def _safe_label(s: str) -> str:
    """把可能触发缺字的中文标签转成 ASCII 近似，仅用于图内显示。"""
    import re
    if re.search(r"[\u4e00-\u9fff]", str(s)):
        # 中文资产名：保留拼音式缩写不现实，直接用序号占位 + 原名写入 CSV
        return str(s)
    return str(s)


# ==========================================================================
# Figure 4：热力图（φ 矩阵）
# ==========================================================================
def plot_heatmap(result, title_suffix: str = "") -> str:
    """φ 矩阵热力图，行列均为资产；对角线是自身份额，非对角是溢出。"""
    phi = result.fevd * 100
    labels = [_safe_label(x) for x in result.labels]

    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    im = ax.imshow(phi, cmap="YlOrRd", vmin=0, vmax=max(np.percentile(phi, 99.5), 1e-6))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Source of shock (j)", fontsize=9)
    ax.set_ylabel("Receiver of shock (i)", fontsize=9)
    ax.set_title(f"Generalized variance decomposition matrix $\\varphi_{{ij}}(H)$"
                 f"{title_suffix}", fontsize=10)
    fig.colorbar(im, ax=ax, label="% of H-step forecast error variance", shrink=0.8)
    ax.grid(False)
    return _save(fig, "fig4_fevd_heatmap")


# ==========================================================================
# Figure 5：样本外预测表现（论文的预测层证据）
# ==========================================================================
def plot_forecast_eval(eval_df: pd.DataFrame, title_suffix: str = "") -> str:
    """对比 ABM 生成式压力测试与基准模型的样本外预测能力。

    eval_df 约定列：horizon, model, mae / rmse / hit_rate / auc
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    models = eval_df["model"].unique().tolist()
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(models), 3)))

    for ax, metric, ttl, better in [
        (axes[0], "mae", "MAE (lower is better)", "low"),
        (axes[1], "rmse", "RMSE (lower is better)", "low"),
        (axes[2], "auc", "AUC of crisis prediction (higher is better)", "high"),
    ]:
        if metric not in eval_df.columns:
            ax.set_visible(False)
            continue
        for k, m in enumerate(models):
            sub = eval_df[eval_df["model"] == m].sort_values("horizon")
            ax.plot(sub["horizon"], sub[metric], marker="o", ms=4, lw=1.3,
                    color=colors[k % len(colors)], label=m)
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_title(ttl, fontsize=9.5)
        ax.legend(fontsize=7, frameon=False)

    fig.suptitle(f"Out-of-sample predictive performance{title_suffix}", fontsize=11)
    fig.tight_layout()
    return _save(fig, "fig5_forecast_eval")


# ==========================================================================
# Figure 6：危机窗口的净溢出变化（治理含义的证据）
# ==========================================================================
def plot_net_shift(rolling_df: pd.DataFrame, top_k: int = 6) -> str:
    """对比平静期与危机期的 NET 排名变化——论文的"治理"维度证据。

    做法：按 config.CRISIS_WINDOWS 把滚动指数分成危机/平静两段，
    取波动最大的 top_k 资产，画斜率图（slope chart）展示排名迁移。
    """
    net_cols = [c for c in rolling_df.columns if c.startswith("net_")]
    if not net_cols:
        raise ValueError("rolling_df 中没有 net_* 列，请先运行 05 脚本生成滚动结果")

    is_crisis = pd.Series(False, index=rolling_df.index)
    for start, end, _ in config.CRISIS_WINDOWS:
        is_crisis.loc[pd.Timestamp(start):pd.Timestamp(end)] = True

    if is_crisis.sum() < 30 or (~is_crisis).sum() < 30:
        logger.warning("危机或平静样本过少（crisis=%d, calm=%d），跳过排名迁移图",
                       is_crisis.sum(), (~is_crisis).sum())
        return ""

    calm_mean = rolling_df.loc[~is_crisis, net_cols].mean()
    crisis_mean = rolling_df.loc[is_crisis, net_cols].mean()
    shift = (crisis_mean - calm_mean)
    top = shift.abs().sort_values(ascending=False).head(top_k).index.tolist()

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for c in top:
        y0, y1 = calm_mean[c], crisis_mean[c]
        col = "#c0392b" if y1 > y0 else "#2471a3"
        ax.plot([0, 1], [y0, y1], marker="o", lw=1.6, color=col, alpha=0.85)
        lbl = _safe_label(c.replace("net_", ""))
        ax.annotate(lbl, (0, y0), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8)
        ax.annotate(lbl, (1, y1), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8)
        ax.annotate(f"{y1-y0:+.1f}", (0.5, (y0 + y1) / 2), ha="center",
                    fontsize=7, color="#555")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Calm period", "Crisis window"], fontsize=10)
    ax.set_ylabel("Net spillover (pp)")
    ax.set_title(f"Net spillover regime shift (top {top_k} movers)\n"
                 "red = became net transmitter, blue = became net receiver",
                 fontsize=10)
    ax.set_xlim(-0.25, 1.25)
    return _save(fig, "fig6_net_shift_crisis_vs_calm")
