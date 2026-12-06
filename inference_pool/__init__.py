"""推理运行池仿真包。

核心能力：
- 每执行进程本地的可复用执行计划缓存与内联冷启动；
- 按真实请求 EWMA 分布、执行进程余量推进的可抢占热身；
- 新模型灰度上线、旧版本继续接单与降级路由；
- 可回放 JSONL 流量，支持热身取消、分布突变、降级路径的对照实验。
"""

from .clock import SimClock
from .estimator import DistributionEstimator
from .metrics import Metrics, RequestRecord, percentile
from .plans import PlanCache, PlanKey, PlanState
from .pool import Deployment, InferencePool, Worker
from .scheduler import (
    FrequencyFirstPolicy,
    HybridPolicy,
    LargestFirstPolicy,
    WarmupConfig,
    WarmupScheduler,
)
from .shapes import CostModel, Shape
from .simulation import SimConfig, Simulation, run_trace
from .traffic import Request, Trace, TraceEvent, TrafficProfile, concat_traces, poisson_trace

__all__ = [
    "SimClock", "Shape", "CostModel",
    "PlanCache", "PlanKey", "PlanState",
    "Deployment", "InferencePool", "Worker",
    "WarmupScheduler", "WarmupConfig",
    "FrequencyFirstPolicy", "LargestFirstPolicy", "HybridPolicy",
    "DistributionEstimator",
    "Metrics", "RequestRecord", "percentile",
    "Request", "Trace", "TraceEvent", "TrafficProfile",
    "poisson_trace", "concat_traces",
    "SimConfig", "Simulation", "run_trace",
]
