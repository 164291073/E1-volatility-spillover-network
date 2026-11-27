"""全局配置。所有可调参数集中在此，改这里即可，无需动 src/ 下的算法代码。"""

from pathlib import Path

# ---------- 路径 ----------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"
for _d in (DATA_DIR, OUTPUT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- 研究样本（股票池 / 市场池）----------
# 键名会作为 data/<键名>.csv 的缓存文件名，也是 output 里各项结果的标签。
# ticker 采用 Yahoo Finance 记法；若走 AkShare（A股/行业）请在 01 脚本里切换 loader。
SAMPLES = {
    # 全球主要股指：Diebold-Yilmaz(2012) 风格的跨市场波动溢出网络
    "global_equity": {
        "source": "yfinance",
        # The replication panel contains the 16 columns in data/global_equity.csv.
        "tickers": [
            "^GSPC", "^IXIC", "^DJI",          # 美国
            "^GDAXI", "^FTSE", "^FCHI", "^AEX",  # 欧洲
            "^N225", "^KS11", "^HSI", "000001.SS", "^TWII", "^AXJO",  # 亚太
            "^BVSP", "^MXX", "^BSESN",          # 拉美/南亚
        ],
        "labels": [
            "US_SPX", "US_NDX", "US_DJI",
            "DE_DAX", "UK_FTSE", "FR_CAC", "NL_AEX",
            "JP_N225", "KR_KOSPI", "HK_HSI", "CN_SSE", "TW_TAIEX", "AU_ASX",
            "BR_BOV", "MX_MXX", "IN_BSE",
        ],
    },
    # 中国申万一级行业：国内行业间波动溢出（需用 AkShare 取数）
    "china_industry": {
        "source": "akshare",
        "tickers": ["银行", "非银金融", "房地产", "电子", "计算机", "医药生物",
                    "食品饮料", "汽车", "电力设备", "钢铁", "煤炭", "有色金属"],
        "labels": None,   # None = 直接用中文名
    },
    # 加密资产：与 D1（稳定币脱锚）可共用同一批数据
    "crypto": {
        "source": "yfinance",
        "tickers": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
                    "ADA-USD", "DOGE-USD", "AVAX-USD"],
        "labels": None,
    },
    # 大型上市银行：对标 Demirer-Diebold-Liu-Yilmaz(2018, JAE) 的银行网络
    "global_banks": {
        "source": "yfinance",
        "tickers": ["JPM", "BAC", "WFC", "C", "GS", "MS", "HSBC", "DB",
                    "UBS", "BNP.PA", "SAN.MC", "8306.T", "005930.KS",
                    "601398.SS", "600036.SS", "601288.SS"],
        "labels": None,
    },
}

# 本次运行使用哪个样本。改成 SAMPLES 里的任意键即可。
ACTIVE_SAMPLE = "global_equity"


# ---------- 取数 ----------
START_DATE = "2003-01-01"
END_DATE = "2025-12-31"
FREQ = "1d"                 # yfinance interval：1d / 1wk / 1mo
AUTO_ADJUST = True
# 若某市场停牌造成的缺失日过多，超过该比例则整列剔除
MAX_MISSING_RATIO = 0.15


# ---------- 波动率估计（方向 E 的核心原料）----------
# 说明：DY(2012) 原文直接对收益率序列做方差分解。
# 若研究对象明确是"波动率溢出"，把 VOL_METHOD 换成 'r2' / 'ewma' / 'garch'。
# 这四种口径互为稳健性检验，论文里建议主结果一种、附录报其余三种。
VOL_METHOD = "returns"      # returns | r2 | ewma | garch | rollstd

VOL_PARAMS = {
    "returns": {},                                   # 对数收益率，原样进入 VAR
    "r2": {},                                        # 平方收益率代理（DY 原文口径之一）
    "ewma": {"lambda": 0.94},                        # RiskMetrics EWMA
    "garch": {"p": 1, "q": 1, "targeting": True},    # 方差目标法 GARCH(1,1)
    "rollstd": {"window": 21},                       # 21 日滚动标准差（约一个月）
}

# 进入 VAR 前是否做变换
STANDARDIZE = True          # z-score 标准化：量纲差异大时强烈建议开
LOG_TRANSFORM = False       # 对 r2/ewma/garch 取对数，可压缩厚尾、改善 VAR 线性假设
CLIP_SIGMA = 6.0            # 标准化后截断到 ±6σ，防单点极端值主导 FEVD


# ---------- VAR 与 DY 溢出指数 ----------
VAR_MAXLAGS = 10            # 用 IC 自动选阶的上限
VAR_IC = "aic"              # aic | bic | hqic
VAR_MIN_OBS_PER_PARAM = 15  # 样本量/参数 的下限；不足则自动降低 maxlags

HORIZON = 10                # 广义方差分解的预测步长 H（日度数据常用 10，约两周）

# 滚动窗口（DY 2014 的时变溢出指数）
ROLL_WINDOW = 300           # 窗口长度（增大以改善 VAR 估计稳定性：16 资产 VAR(1) 需 272 参数，200 天窗口样本/参数比=0.74，300 天=1.10）
ROLL_STEP = 1               # 步长（=1 即日频稠密：样本外评估的真值必须在各 horizon 精确对齐，
                            #   否则 H=1 与 H=5 会落到同一窗口、评估退化。实测 3600+ 窗约 40 秒，可接受）
DO_ROLLING = True           # 关掉可大幅提速；先看全样本结果时建议设 False

# 网络可视化阈值：低于该权重（%）的边不画，避免图糊成一团
EDGE_THRESHOLD = 1.0
# 网络稳健性分析：主图仍使用 EDGE_THRESHOLD，另外输出不同阈值下的图指标。
# 这样可以检查净输出者/接收者结论是否依赖某一个人为阈值。
NETWORK_THRESHOLDS = [0.5, 1.0, 2.0, 5.0]
# 净溢出表里，|net| 大于该值才算"显著传导者/接收者"
NET_SIGNIFICANT = 5.0


# ---------- 危机窗口（用于图上着色 + 样本外验证的事件标注）----------
CRISIS_WINDOWS = [
    ("2007-08-09", "2009-03-09", "GFC 全球金融危机"),
    ("2010-04-23", "2012-09-05", "欧债危机"),
    ("2015-06-12", "2016-02-11", "中国股灾 / 人民币贬值"),
    ("2020-02-19", "2020-03-23", "新冠流动性危机"),
    ("2022-01-03", "2022-10-12", "加息周期 / 能源危机"),
    ("2023-03-08", "2023-03-24", "SVB-瑞信银行危机"),
    ("2024-08-05", "2024-08-09", "日元套息交易平仓"),
]

# 样本外验证：扩展窗切分（论文预测层的实验设计）
CV_START = "2015-01-01"     # 首次预测的起点，之前全部用作训练
CV_HORIZONS = [1, 5, 10, 21]  # 向前预测的天数
CV_REFIT_EVERY = 63         # 每隔多少个交易日重新拟合一次（约一个季度）
OOS_N_PATHS = 40            # ABM 每个起点的蒙特卡洛路径数（越大越稳但越慢）
OOS_STEP = 42               # 样本外评估起点间隔（交易日），比季度网格提供更多验证样本
OOS_BIAS_CAL = 12           # ABM 去偏、混合权重和区间校准使用的历史起点数
OOS_INTERVAL_COVERAGE = 0.80  # 目标中央预测区间覆盖率（q10--q90）
OOS_BLEND_GRID = 21          # ABM/基准模型混合权重的候选点数
OOS_BLEND_WEIGHT_MAX = 0.75  # 小样本下 ABM 权重上限，防止过拟合
HAR_MIN_OBS = 60             # HAR 基准至少需要的历史观测数
HAR_RIDGE = 1e-3             # HAR 回归的轻微岭稳定项
ABM_SLOPE_MIN = 0.90         # 线性校准斜率过低时退回稳健 bias 校准
ABM_SLOPE_MAX = 1.10         # 线性校准斜率过高时退回稳健 bias 校准
# 合成数据的日期是虚构的（约 2005–2014），早于 CV_START，
# 故 run_all 检测到合成数据时会改用序列 60% 处作为样本外起点，以保证冒烟测试可跑通。


# ---------- 合成数据（自检与无网络环境下开发用）----------
SYNTH = {
    "n_assets": 12,
    "n_obs": 2500,
    "seed": 20261001,
    # 构造一个"已知真值"的溢出结构：核心资产 -> 外围资产，用于检验算法能否还原
    "core_assets": [0, 1, 2],
    "core_to_periphery": 0.18,
    "periphery_to_core": 0.02,
    "periphery_to_periphery": 0.05,
    "garch_alpha": 0.08,
    "garch_beta": 0.90,
}


# ---------- 绘图 ----------
FIG_DPI = 200
FIG_SIZE = (12, 7)
# 图内文字统一用英文：投稿目标是英文期刊，且可彻底规避中文字体缺字方框问题
PLOT_FONT_FALLBACK = ["DejaVu Sans"]
