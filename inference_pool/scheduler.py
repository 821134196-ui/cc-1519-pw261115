"""热身调度：按真实请求分布与执行进程余量推进的可取消热身。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .clock import SimClock
from .estimator import DistributionEstimator
from .plans import PlanKey, PlanState
from .pool import InferencePool, Task
from .shapes import Shape


class WarmupPolicy(ABC):
    """热身目标排序策略。"""

    name: str = "base"

    @abstractmethod
    def order(self, family: str,
              estimator: DistributionEstimator) -> list[tuple[Shape, float]]:
        """返回 (形状, 分布权重) 的热身优先顺序，越靠前越优先。"""

    def preempt_victim(self, candidates: list[Task]) -> Task:
        """请求压力下需要抢占时，先杀谁。默认杀最晚启动的。"""
        return max(candidates, key=lambda t: t.start_time)


class FrequencyFirstPolicy(WarmupPolicy):
    """优先覆盖高频范围：EWMA 频率高的形状先热身。"""

    name = "frequency_first"

    def order(self, family, estimator):
        return estimator.ranking(family)

    def preempt_victim(self, candidates):
        # 保护高频形状的热身：抢占频率最低（无分布信息则按最晚启动）的
        # 注：抢占时无法访问 estimator 上下文，由调度器改写行为（见 Scheduler.preempt）
        return super().preempt_victim(candidates)


class LargestFirstPolicy(WarmupPolicy):
    """优先热身最大输入：编译成本最高的大形状先热身。"""

    name = "largest_first"

    def order(self, family, estimator):
        ranking = estimator.ranking(family)
        return sorted(ranking, key=lambda kv: (-kv[0].tokens, -kv[1]))


class HybridPolicy(WarmupPolicy):
    """混合：先覆盖高频范围（累计 90% 流量），再按尺寸补齐其余形状。"""

    name = "hybrid"

    def __init__(self, coverage: float = 0.9) -> None:
        self.coverage = coverage

    def order(self, family, estimator):
        ranking = estimator.ranking(family)
        hot: list[tuple[Shape, float]] = []
        cold: list[tuple[Shape, float]] = []
        cum = 0.0
        for shape, weight in ranking:
            if cum < self.coverage:
                hot.append((shape, weight))
            else:
                cold.append((shape, weight))
            cum += weight
        cold.sort(key=lambda kv: -kv[0].tokens)
        return hot + cold


@dataclass
class WarmupConfig:
    tick_interval: float = 5.0
    reserve_slots: int = 1          # 始终为真实请求保留的空闲槽位
    max_warmup_fraction: float = 0.5  # 热身最多占用的槽位比例
    max_targets_per_family: int = 32
    cancel_stale: bool = True       # 跌出分布尾部的热身是否取消
    min_shape_share: float = 0.03   # EWMA 占比低于此值的形状不进入热身目标
    cooldown: float = 30.0          # 被取消形状的重启冷却时间


class WarmupScheduler:
    """周期性 reconcile：根据 EWMA 分布生成目标、取消过期热身、在余量内启动新热身。"""

    def __init__(self, *, clock: SimClock, pool: InferencePool,
                 estimator: DistributionEstimator,
                 policy: WarmupPolicy | None = None,
                 config: WarmupConfig | None = None,
                 horizon: float | None = None) -> None:
        self.clock = clock
        self.pool = pool
        self.estimator = estimator
        self.policy = policy or FrequencyFirstPolicy()
        self.config = config or WarmupConfig()
        # 超过 horizon 后不再安排新的 tick（在途任务仍会自然排空）
        self.horizon = horizon
        self._scheduled = False
        # PlanKey -> 最早允许重启时间，防止取消-重启抖动
        self._cooldown_until: dict[PlanKey, float] = {}

    def start(self) -> None:
        if self._scheduled:
            return
        self._scheduled = True
        self.clock.schedule(0.0, self._tick)

    def _tick(self) -> None:
        self.reconcile()
        if self.horizon is None or self.clock.now < self.horizon:
            self.clock.schedule(self.config.tick_interval, self._tick)

    # ------------------------------------------------------------- 目标计算

    def _eligible_shapes(self, family: str) -> list[tuple[Shape, float]]:
        """按策略排序、过滤掉尾部冷门形状后的合格热身目标。

        取消与启动共用这份集合，保证“被取消的形状不会立刻被重启”。
        """
        ranking = self.policy.order(family, self.estimator)
        if not ranking:
            return []
        total = sum(weight for _, weight in ranking) or 1.0
        eligible = [
            (shape, weight) for shape, weight in ranking
            if weight / total >= self.config.min_shape_share
        ]
        return eligible

    def target_keys(self) -> dict[str, list[PlanKey]]:
        """每个在线模型版本的热身目标（按策略排序）。"""
        targets: dict[str, list[PlanKey]] = {}
        for family, dep in self.pool.deployments.items():
            if dep.model not in self.pool.active_models:
                continue
            shapes = self._eligible_shapes(family)
            if not shapes:
                continue
            limit = self.config.max_targets_per_family
            keys = [PlanKey(dep.model, shape) for shape, _ in shapes[:limit]]
            targets[dep.model] = keys
            # 灰度期仍在线接单的旧版本：用同一分布补热身
            for old in dep.fallback_versions:
                if old in self.pool.active_models and old != dep.model:
                    targets[old] = [PlanKey(old, shape)
                                    for shape, _ in shapes[:limit]]
        return targets

    def _eligible_keys(self) -> set[PlanKey]:
        return {k for keys in self.target_keys().values() for k in keys}

    # ------------------------------------------------------------- reconcile

    def reconcile(self) -> int:
        if self.config.cancel_stale:
            self._cancel_stale()
        targets = self.target_keys()
        eligible = self._eligible_keys()
        warming = self.pool.warming_keys()
        headroom = self.pool.warmup_headroom(self.config.reserve_slots)
        total_slots = sum(w.slots for w in self.pool.workers)
        warm_cap = int(total_slots * self.config.max_warmup_fraction)
        warm_now = len(warming)
        started = 0
        now = self.clock.now
        for keys in targets.values():
            for key in keys:
                if warm_now >= warm_cap or headroom <= 0:
                    return started
                if self._already_covered(key) or key in warming:
                    continue
                if self._cooldown_until.get(key, 0.0) > now:
                    continue
                task = self.pool.start_warmup(
                    key, reserve=self.config.reserve_slots)
                if task is not None:
                    warming.add(key)
                    warm_now += 1
                    headroom -= 1
                    started += 1
        return started

    def _already_covered(self, key: PlanKey) -> bool:
        # 任一 worker 已 READY 即视为已覆盖（容量受限时只保证部分进程覆盖）
        return any(w.cache.state_of(key) == PlanState.READY
                   for w in self.pool.workers)

    def _cancel_stale(self) -> None:
        """分布突变后：跌出合格集合的在途热身主动取消，让出余量给新热点。"""
        eligible = self._eligible_keys()
        now = self.clock.now

        def is_stale(task: Task) -> bool:
            if task.plan_key in eligible:
                return False
            self._cooldown_until[task.plan_key] = now + self.config.cooldown
            return True

        self.pool.cancel_warmups(is_stale, reason="stale")

    # ------------------------------------------------------------- 抢占选择

    def preempt_victim(self) -> Task | None:
        """真实请求需要槽位时：按策略价值最低的热身先被抢占。"""
        candidates = [t for w in self.pool.workers for t in w.tasks
                      if t is not None and t.kind == "warmup"]
        if not candidates:
            return None
        if self.policy.name == "frequency_first":
            return self._lowest_frequency_victim(candidates)
        if self.policy.name == "largest_first":
            # 大输入热身价值最高 → 先杀最小形状
            return min(candidates, key=lambda t: t.plan_key.shape.tokens)
        return self.policy.preempt_victim(candidates)

    def _lowest_frequency_victim(self, candidates: list[Task]) -> Task:
        def value(task: Task) -> tuple[float, float]:
            family = self._family_of(task.plan_key.model)
            freqs = self.estimator.frequencies(family) if family else {}
            return (freqs.get(task.plan_key.shape, 0.0), task.start_time)
        return min(candidates, key=value)

    def _family_of(self, model: str) -> str | None:
        for fam, dep in self.pool.deployments.items():
            if dep.model == model or model in dep.fallback_versions:
                return fam
        return None
