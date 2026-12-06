#!/usr/bin/env python3
"""项目入口：注入包路径后交给 inference_pool.runner。

用 `python3 -I run.py` 可在隔离模式下运行（忽略环境变量与用户站点包）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference_pool.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
