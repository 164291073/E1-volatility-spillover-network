"""路径与导入引导。

本项目的脚本以数字开头命名（01_/02_/03_）以便按执行顺序排列，
但数字开头不是合法的 Python 模块名，无法直接 `import 01_load_data`。
同时 config.py 位于项目根，而脚本在 src/ 下。

因此约定：每个脚本的第一行 import 就是 `import _bootstrap`。
运行脚本时其所在目录会被自动加入 sys.path，所以这行在任何工作目录下都成立；
_bootstrap 再把项目根加入 sys.path，使 `import config` 可用。

跨脚本复用函数时，统一通过 load_module() 按文件路径加载，见 run_all.py。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

# 让 `import config` 可用
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# 让 `import _bootstrap` / `import 03_spillover`（按路径）可用
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_module(filename: str) -> ModuleType:
    """按文件名加载 src/ 下的脚本为模块，绕过「数字开头不是合法模块名」的限制。

    用法：loader = load_module("01_load_data.py")
    """
    path = SRC_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到脚本：{path}")
    name = path.stem                       # "01_load_data"，仅作缓存键用
    spec = importlib.util.spec_from_file_location(f"_dyn_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法为 {path} 创建模块 spec")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod           # 注册，避免重复执行
    spec.loader.exec_module(mod)
    return mod
