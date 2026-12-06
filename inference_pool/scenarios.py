"""可回放验证场景：热身取消、尺寸分布突变、降级路径等。

每个场景返回 (Trace, 初始部署, 场景说明)，可直接喂给 Simulation，
也可把 Trace 落盘成 JSONL 后离线重放。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .pool import Deployment
from .shapes import Shape, CostModel
from .traffic import Request, Trace, TrafficProfile, poisson_trace, concat_traces


@dataclass
class Scenario:
    name: str
    description: str
    trace: Trace
    deployments: tuple[Deployment, ...]
    cost: CostModel
    seed_distribution: dict | None = None


# 形状语料：常见中小形状 + 一个编译成本很高的巨型形状
HOT_SHAPES = [
    (Shape(128, 1), 0.45),
    (Shape(256, 2), 0.30),
    (Shape(512, 1), 0.15),
]
COLD_SHAPES = [
    (Shape(1024, 4), 0.08),
    (Shape(4096, 8), 0.02),   # 巨型冷门输入
]
# 部署时已知的流量画像（不含极冷门巨型形状，模拟真实先验的不完整）
SEED_DISTRIBUTION = {
    "ranker": {
        Shape(128, 1): 0.45,
        Shape(256, 2): 0.30,
        Shape(512, 1): 0.15,
        Shape(1024, 4): 0.10,
    },
}


def _mixed_profile() -> TrafficProfile:
    return TrafficProfile.skewed(HOT_SHAPES, COLD_SHAPES)


def scenario_cold_mix(seed: int = 1001) -> Scenario:
    """场景 1：偏斜形状混合流量，冷启动与复用并存。"""
    trace = poisson_trace(
        family="ranker", duration=400, rate=1.2,
        profile=_mixed_profile(), seed=seed,
        fallback_versions=("ranker/v1",),
    )
    return Scenario(
        name="cold_mix",
        description="高频小形状为主、夹带冷门巨型形状的混合流量",
        trace=trace,
        deployments=(Deployment("ranker", "ranker/v1"),),
        cost=CostModel(),
        seed_distribution=SEED_DISTRIBUTION,
    )


def scenario_rollover(seed: int = 2002) -> Scenario:
    """场景 2：新模型灰度上线，旧模型继续对部分输入接单。"""
    trace = poisson_trace(
        family="ranker", duration=600, rate=1.0,
        profile=_mixed_profile(), seed=seed,
        fallback_versions=("ranker/v1",),
        id_prefix="roll",
    )
    # t=200 部署 v2，50% 灰度；t=450 全量（全量事件由 trace 回放）
    trace.add_deploy(200.0, "ranker", "ranker/v2", rollout_fraction=0.5)
    trace.add_deploy(450.0, "ranker", "ranker/v2", rollout_fraction=1.0)
    return Scenario(
        name="rollover",
        description="v2 灰度 50% 后全量，v1 持续对未命中流量接单",
        trace=trace,
        deployments=(
            Deployment("ranker", "ranker/v1",
                       fallback_versions=("ranker/v1",)),
        ),
        cost=CostModel(),
        seed_distribution=SEED_DISTRIBUTION,
    )


def scenario_distribution_shift(seed: int = 3003) -> Scenario:
    """场景 3：尺寸分布突变——前半段小形状，后半段巨型形状成为主流。"""
    small = TrafficProfile({
        Shape(128, 1): 0.7,
        Shape(256, 2): 0.3,
    })
    large = TrafficProfile({
        Shape(2048, 4): 0.45,
        Shape(4096, 8): 0.25,
        Shape(3072, 2): 0.20,
        Shape(128, 1): 0.10,
    })
    # 突变段降低到达率，给后台热身留出余量以跟随新热点
    part1 = poisson_trace(
        family="ranker", duration=250, rate=1.0, profile=small,
        seed=seed, id_prefix="shift-a",
    )
    part2 = poisson_trace(
        family="ranker", duration=500, rate=0.45, profile=large,
        seed=seed + 1, start=250.0, id_prefix="shift-b",
    )
    trace = concat_traces(part1, part2, seed=seed)
    return Scenario(
        name="distribution_shift",
        description="t=250 形状分布从小形状突变为大形状，检测并跟随热点迁移",
        trace=trace,
        deployments=(Deployment("ranker", "ranker/v1"),),
        cost=CostModel(),
        # 先验覆盖小形状与若干中等形状（制造热身预算竞争）；
        # 突变后的大形状不在先验里，靠在线混合分布跟随
        seed_distribution={"ranker": {
            Shape(128, 1): 0.40,
            Shape(256, 2): 0.25,
            Shape(512, 1): 0.15,
            Shape(768, 2): 0.12,
            Shape(1024, 4): 0.08,
        }},
    )


def scenario_warmup_cancel(seed: int = 4004) -> Scenario:
    """场景 4：余量全被热身占满时，突发主流量必须抢占取消热身。"""
    # 稀疏热身窗口：先验画像驱动后台热身；目标数多于可并行槽位数，
    # 窗口结束时大形状热身仍在途，随后突发主流量必须抢占取消它们
    sparse = poisson_trace(
        family="ranker", duration=45, rate=0.02,
        profile=_mixed_profile(), seed=seed, id_prefix="sparse",
    )
    burst = poisson_trace(
        family="ranker", duration=255, rate=1.2, profile=_mixed_profile(),
        seed=seed + 7, start=45.0, id_prefix="burst",
    )
    trace = concat_traces(sparse, burst, seed=seed)
    return Scenario(
        name="warmup_cancel",
        description="稀疏期后台热身吃满余量，突发流量验证抢占取消而非排队阻塞",
        trace=trace,
        deployments=(Deployment("ranker", "ranker/v1"),),
        cost=CostModel(),
        seed_distribution={"ranker": {
            Shape(128, 1): 0.26,
            Shape(256, 2): 0.22,
            Shape(512, 1): 0.17,
            Shape(1024, 4): 0.13,
            Shape(2048, 4): 0.12,
            Shape(4096, 8): 0.10,
        }},
    )


def scenario_degradation(seed: int = 5005) -> Scenario:
    """场景 5：降级路径——新版本不可用时回落到旧模型，旧版本退役后拒绝服务。"""
    trace = poisson_trace(
        family="ranker", duration=400, rate=1.0,
        profile=_mixed_profile(), seed=seed,
        fallback_versions=("ranker/v1",),
        id_prefix="degrade",
    )
    # t=150 v2 上线（灰度 80%，由 trace 事件部署），t=300 v1 退役
    trace.add_deploy(150.0, "ranker", "ranker/v2", rollout_fraction=0.8)
    trace.add_retire(300.0, "ranker/v1")
    return Scenario(
        name="degradation",
        description="v2 灰度期降级到 v1；v1 退役后无版本可接的请求走拒绝路径",
        trace=trace,
        deployments=(
            Deployment("ranker", "ranker/v1",
                       fallback_versions=("ranker/v1",)),
        ),
        cost=CostModel(),
        seed_distribution=SEED_DISTRIBUTION,
    )


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "cold_mix": lambda: scenario_cold_mix(),
    "rollover": lambda: scenario_rollover(),
    "distribution_shift": lambda: scenario_distribution_shift(),
    "warmup_cancel": lambda: scenario_warmup_cancel(),
    "degradation": lambda: scenario_degradation(),
}


def build_all() -> list[Scenario]:
    return [factory() for factory in SCENARIOS.values()]


def export_trace(scenario: Scenario) -> Trace:
    """把场景的初始部署与先验画像写入 trace，使文件可独立离线重放。"""
    trace = scenario.trace
    trace.initial_deployments = tuple(
        {
            "family": dep.family,
            "model": dep.model,
            "rollout_fraction": dep.rollout_fraction,
            "fallback_versions": list(dep.fallback_versions),
        }
        for dep in scenario.deployments
    )
    trace.seed_distribution = scenario.seed_distribution
    return trace
