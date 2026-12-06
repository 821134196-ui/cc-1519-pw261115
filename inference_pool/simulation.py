"""仿真装配：把时钟、运行池、估计器、热身调度器和可回放流量串起来。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .clock import SimClock
from .estimator import DistributionEstimator
from .metrics import Metrics
from .plans import PlanKey
from .pool import Deployment, InferencePool
from .scheduler import (
    FrequencyFirstPolicy,
    HybridPolicy,
    LargestFirstPolicy,
    WarmupConfig,
    WarmupPolicy,
    WarmupScheduler,
)
from .shapes import CostModel
from .traffic import Trace

POLICIES: dict[str, type[WarmupPolicy]] = {
    "frequency_first": FrequencyFirstPolicy,
    "largest_first": LargestFirstPolicy,
    "hybrid": HybridPolicy,
}


@dataclass
class SimConfig:
    policy: str = "frequency_first"
    workers: int = 6
    slots: int = 2
    cache_capacity: int = 128
    estimator_alpha: float = 0.3
    shift_window: int = 64
    shift_threshold: float = 0.4
    tick_interval: float = 5.0
    reserve_slots: int = 1
    max_warmup_fraction: float = 0.5
    max_targets_per_family: int = 32
    cancel_stale: bool = True
    min_shape_share: float = 0.03
    cooldown: float = 30.0
    cost: CostModel = field(default_factory=CostModel)
    initial_deployments: tuple[Deployment, ...] = ()
    hybrid_coverage: float = 0.9
    # 先验流量画像：模型族 -> {形状: 权重}，用于冷启动阶段的首轮热身
    seed_distribution: dict | None = None


class Simulation:
    """一次完整仿真：加载 trace -> 驱动事件 -> 产出指标快照。"""

    def __init__(self, config: SimConfig | None = None) -> None:
        self.config = config or SimConfig()
        self.clock = SimClock()
        self.metrics = Metrics()
        self.estimator = DistributionEstimator(
            alpha=self.config.estimator_alpha,
            shift_threshold=self.config.shift_threshold,
            shift_window=self.config.shift_window,
        )
        policy_cls = POLICIES[self.config.policy]
        if self.config.policy == "hybrid":
            self.policy: WarmupPolicy = policy_cls(self.config.hybrid_coverage)
        else:
            self.policy = policy_cls()
        self.pool = InferencePool(
            clock=self.clock,
            workers=self.config.workers,
            slots=self.config.slots,
            cost=self.config.cost,
            cache_capacity=self.config.cache_capacity,
            metrics=self.metrics,
            on_change=self._on_pool_change,
        )
        self.scheduler = WarmupScheduler(
            clock=self.clock,
            pool=self.pool,
            estimator=self.estimator,
            policy=self.policy,
            config=WarmupConfig(
                tick_interval=self.config.tick_interval,
                reserve_slots=self.config.reserve_slots,
                max_warmup_fraction=self.config.max_warmup_fraction,
                max_targets_per_family=self.config.max_targets_per_family,
                cancel_stale=self.config.cancel_stale,
                min_shape_share=self.config.min_shape_share,
                cooldown=self.config.cooldown,
            ),
            horizon=None,  # run() 加载 trace 后按最晚事件时间设置
        )
        self.pool.preempt_selector = self.scheduler.preempt_victim
        for dep in self.config.initial_deployments:
            self.pool.deploy(dep)
        if self.config.seed_distribution:
            for family, weights in self.config.seed_distribution.items():
                self.estimator.seed(family, weights)
        self.scheduler.start()

    def _on_pool_change(self) -> None:
        # 槽位释放/部署变化后立即尝试利用新余量，不等待下一个 tick
        self.scheduler.reconcile()

    def _family_fallbacks(self, family: str) -> tuple[str, ...]:
        dep = self.pool.deployments.get(family)
        return dep.fallback_versions if dep else ()

    def load_trace(self, trace: Trace) -> None:
        for event in trace.sorted_events():
            if event.kind == "request":
                req = event.request
                self.clock.schedule(
                    event.time - self.clock.now,
                    lambda r=req: self._handle_request(r),
                )
            elif event.kind == "deploy":
                self.clock.schedule(
                    event.time - self.clock.now,
                    lambda ev=event:
                    self.pool.deploy(Deployment(
                        family=ev.family, model=ev.model,
                        rollout_fraction=ev.rollout_fraction,
                        fallback_versions=self._family_fallbacks(ev.family),
                    )),
                )
            elif event.kind == "retire":
                self.clock.schedule(
                    event.time - self.clock.now,
                    lambda m=event.model: self.pool.retire(m),
                )

    def _handle_request(self, req) -> None:
        self.estimator.observe(req.family, req.shape)
        self.pool.submit(req)

    def run(self, trace: Trace) -> dict:
        self.load_trace(trace)
        if trace.events:
            self.scheduler.horizon = max(e.time for e in trace.events)
        self.clock.run()
        return self.metrics.snapshot(self.clock.now)

    def distribution(self) -> dict:
        return self.estimator.snapshot()

    def shifted_families(self) -> set[str]:
        return self.estimator.shifted_families()

    def ready_plans(self) -> set[PlanKey]:
        return self.pool.ready_plan_keys()


def run_trace(trace: Trace, config: SimConfig | None = None) -> dict:
    return Simulation(config).run(trace)
