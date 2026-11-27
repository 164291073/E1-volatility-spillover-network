"""主运行脚本：一条命令跑完整条流水线。

流程（对应论文的章节结构）：
  Step 1  加载价格面板            -> 01_load_data
  Step 2  估计波动率              -> 02_volatility      （论文 §3.1）
  Step 3  DY 溢出指数 + 网络指标   -> 03_spillover       （论文 §3.2, 表1-2, 图4）
  Step 4  滚动窗口时变溢出         -> 03_spillover       （论文 §4.1, 图1）
  Step 5  网络可视化               -> 04_network_viz     （论文 图2-3）
  Step 6  ABM 样本外预测评估       -> 05_abm_forecast    （论文 §5, 表3, 图5）★创新与预测层

用法：
  python run_all.py              # 用 config.ACTIVE_SAMPLE 指定的样本
  python run_all.py crypto       # 临时切换样本
  python run_all.py --selftest   # 只跑各模块自检，不出图不做样本外评估（最快）

所有结果写入 output/：CSV 表格 + figures/ 图片。
无真实数据时自动回退到合成面板（会在日志中显著告警），此时结果仅验证流水线可用，
不可写入论文。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import numpy as np
import pandas as pd

import _bootstrap
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_all")

loader = _bootstrap.load_module("01_load_data.py")
vol = _bootstrap.load_module("02_volatility.py")
spillover = _bootstrap.load_module("03_spillover.py")
viz = _bootstrap.load_module("04_network_viz.py")
abm = _bootstrap.load_module("05_abm_forecast.py")
calibrate = _bootstrap.load_module("06_calibrate.py")


def _save_csv(df: pd.DataFrame, name: str) -> None:
    path = config.OUTPUT_DIR / name
    df.to_csv(path, encoding="utf-8-sig")   # 带 BOM，Excel 打开中文不乱码
    logger.info("已保存 %s（%d 行 × %d 列）", path.name, len(df), df.shape[1])


def run_selftest() -> None:
    """依次触发三个模块的数值自检。这是提交/复用代码前的第一道关。"""
    print("\n" + "=" * 70)
    print("STEP 0 | 数值自检（GARCH / DY 溢出 / ABM）")
    print("=" * 70)
    vol._selftest()
    print()
    spillover._selftest()
    print()
    abm._selftest()
    print("\n✅ 所有自检通过。流水线算法可信。")


def run_pipeline(sample_name: str | None, skip_abm: bool) -> dict:
    """跑完整条流水线，返回关键结果对象（供交互式检查）。"""
    t_start = time.time()

    # ---------- Step 1：加载数据 ----------
    print("\n" + "=" * 70)
    print("STEP 1 | 加载价格面板")
    print("=" * 70)
    prices, source = loader.load_prices(sample_name)
    logger.info("数据来源：%s", source)
    if source == "synthetic":
        logger.warning("⚠️ 当前为合成数据，以下所有数值仅用于验证流水线，"
                       "严禁写入论文。请放入真实价格 CSV 或安装 yfinance 后重跑。")

    # ---------- Step 2：波动率 ----------
    print("\n" + "=" * 70)
    print("STEP 2 | 波动率估计")
    print("=" * 70)
    series, vol_desc = vol.build_series(prices)
    var_input, meta = vol.prepare_for_var(series)
    logger.info("波动率口径：%s", vol_desc)

    # ---------- Step 3：全样本 DY 溢出 ----------
    print("\n" + "=" * 70)
    print("STEP 3 | DY 溢出指数（全样本）")
    print("=" * 70)
    res = spillover.generalized_fevd(var_input, horizon=config.HORIZON)
    sp_table = res.as_frame()
    net_tbl = spillover.net_table(res)
    pair_tbl = spillover.pair_table(res)
    print(f"\n总溢出指数 TOTAL = {res.total:.2f}%")
    print("\n净溢出排名（top 5 净输出者 / bottom 5 净接收者）：")
    print(pd.concat([net_tbl.head(5), net_tbl.tail(5)]).round(2).to_string())

    _save_csv(sp_table, "table1_spillover_matrix.csv")
    _save_csv(net_tbl, "table2_net_spillover.csv")
    _save_csv(pair_tbl, "table_pairwise_top.csv")

    # 网络指标
    G = spillover.build_network(res)
    metrics = spillover.network_metrics(G)
    met_df = pd.DataFrame([
        {"metric": k,
         "value": (v if not isinstance(v, list) else str(v))}
        for k, v in metrics.items()
    ])
    _save_csv(met_df, "table_network_metrics.csv")
    print("\n网络指标：")
    print(met_df.to_string(index=False))

    # 不同边阈值下的网络稳健性：主图仍使用 EDGE_THRESHOLD，附加表用于检查
    # 网络是否因某一个人为阈值而变得过稠密或改变角色排序。
    robustness_rows = []
    for threshold in config.NETWORK_THRESHOLDS:
        g_thr = spillover.build_network(res, threshold=threshold)
        m_thr = spillover.network_metrics(g_thr)
        robustness_rows.append({
            "threshold_pct": threshold,
            **{k: (v if not isinstance(v, list) else str(v))
               for k, v in m_thr.items()},
        })
    _save_csv(pd.DataFrame(robustness_rows), "table_network_robustness.csv")
    print("\n网络阈值稳健性：")
    print(pd.DataFrame(robustness_rows).drop(columns=["top5_degree_centrality"])
          .round(4).to_string(index=False))

    # ---------- Step 4：滚动窗口时变溢出 ----------
    rolling_df = None
    if config.DO_ROLLING:
        print("\n" + "=" * 70)
        print("STEP 4 | 滚动窗口时变溢出")
        print("=" * 70)
        try:
            rolling_df = spillover.rolling_spillover(
                var_input, horizon=config.HORIZON)
            _save_csv(rolling_df, "rolling_spillover.csv")
        except ValueError as exc:
            logger.warning("样本不足以做滚动估计，跳过：%s", exc)

    # ---------- Step 5：可视化 ----------
    print("\n" + "=" * 70)
    print("STEP 5 | 生成图表")
    print("=" * 70)
    viz.plot_net_bars(net_tbl)
    viz.plot_heatmap(res)
    viz.plot_network(G)
    if rolling_df is not None and "total" in rolling_df.columns:
        viz.plot_total_index(rolling_df, title_suffix=f" [{source}]")
        try:
            viz.plot_net_shift(rolling_df)
        except ValueError as exc:
            logger.warning("危机/平静样本不足，跳过排名迁移图：%s", exc)

    # ---------- Step 6：ABM 样本外预测 ----------
    if not skip_abm:
        print("\n" + "=" * 70)
        print("STEP 6 | ABM 样本外预测评估（创新与预测层）")
        print("=" * 70)
        if rolling_df is None or "total" not in rolling_df.columns:
            logger.warning("缺少滚动溢出指数，无法做样本外评估，跳过 Step 6")
        else:
            try:
                actual_total = rolling_df["total"]
                # 合成数据日期是虚构的（约 2005–2014），早于 config.CV_START，
                # 故改用滚动序列 60% 处的日期作为样本外起点，保证冒烟测试可跑通。
                cv_start = None
                if source == "synthetic":
                    cv_start = str(actual_total.index[int(len(actual_total) * 0.6)].date())
                    logger.info("合成数据：样本外起点改用序列 60%% 处 = %s", cv_start)
                oos = abm.run_out_of_sample(
                    var_input, actual_total,
                    n_paths=config.OOS_N_PATHS,
                    step=config.OOS_STEP,
                    cv_start=cv_start)
                _save_csv(oos, "oos_forecasts.csv")
                eval_df = abm.evaluate(oos)
                _save_csv(eval_df, "table3_forecast_eval.csv")
                print("\n样本外预测表现：")
                print(eval_df.round(4).to_string(index=False))
                viz.plot_forecast_eval(eval_df)
            except Exception as exc:
                # ABM 是主流程的预测层；若失败不能继续生成一份只有基准模型的
                # 半成品结果并显示“流水线完成”，否则很容易误用空结果写论文。
                logger.exception("样本外评估失败：%s", exc)
                raise

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"流水线完成，耗时 {elapsed:.1f} 秒")
    print(f"结果目录：{config.OUTPUT_DIR}")
    print("=" * 70)

    return {"prices": prices, "source": source, "spillover": res,
            "network": G, "rolling": rolling_df, "net_table": net_tbl}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="波动溢出网络 × ABM 全流程")
    parser.add_argument("sample", nargs="?", default=None,
                        help=f"样本名，可选：{list(config.SAMPLES)}；缺省用 config.ACTIVE_SAMPLE")
    parser.add_argument("--selftest", action="store_true",
                        help="只跑数值自检，不出图、不做样本外评估")
    parser.add_argument("--skip-abm", action="store_true",
                        help="跳过最耗时的 Step 6（样本外预测）")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        sys.exit(0)

    run_pipeline(args.sample, skip_abm=args.skip_abm)
