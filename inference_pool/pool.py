"""推理运行池：多 worker 进程、本地 plan 缓存、抢占式热身、路由与降级。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Iterable

from .clock import SimClock, _Event
from .metrics import Metrics
from .plans import PlanCache, PlanKey, PlanState
from .shapes import CostModel, Shape
from .traffic import Request


@dataclass
class Deployment:
    family: str
    model: str                  # 具体版本，如 ranker/v2
    rollout_fraction: float = 1.0
    fallback_versions: tuple[str, ...] = ()  # 该族允许降级到的旧版本（按优先顺序）


@dataclass
class Task:
    task_id: str
    kind: str                   # request | warmup
    worker: int
    slot: int
    plan_key: PlanKey
    start_time: float
    cold: bool
    request: Request | None = None
    record: object | None = None
    event: _Event | None = None
    phase: str = "exec"         # compile | exec
    remaining_exec: float = 0.0


@dataclass
class Worker:
    worker_id: int
    slots: int
    cache: PlanCache
    tasks: list[Task | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.tasks = [None] * self.slots


def _hash_fraction(request_id: str) -> float:
    digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


class InferencePool:
    """N 个执行进程、每进程 M 个槽位的推理池。

    - 每个 worker 持有独立本地 plan 缓存；
    - 冷形状在请求槽位内联编译（cold start），计划建立后可复用；
    - 热身只占用空闲槽位，真实请求到达时可被抢占取消；
    - 支持灰度（按请求 id 哈希分流）与旧版本降级。
    """

    def __init__(self, *, clock: SimClock, workers: int = 4, slots: int = 2,
                 cost: CostModel | None = None, cache_capacity: int = 128,
                 metrics: Metrics | None = None,
                 on_change: Callable[[], None] | None = None,
                 preempt_selector: Callable[[], "Task | None"] | None = None) -> None:
        self.clock = clock
        self.cost = cost or CostModel()
        self.metrics = metrics or Metrics()
        self.on_change = on_change or (lambda: None)
        self.preempt_selector = preempt_selector
        self.workers = [
            Worker(worker_id=i, slots=slots,
                   cache=PlanCache(capacity=cache_capacity))
            for i in range(workers)
        ]
        self.active_models: set[str] = set()
        self.deployments: dict[str, Deployment] = {}
        self._queue: list[Request] = []
        self._records: dict[str, object] = {}
        self._task_seq = 0
        self._pumping = False

    # ------------------------------------------------------------------ 部署

    def deploy(self, deployment: Deployment) -> None:
        self.deployments[deployment.family] = deployment
        self.active_models.add(deployment.model)
        self.on_change()

    def retire(self, model: str) -> None:
        """旧模型下线：驱逐其 plan、取消其在途热身、拒绝后续路由。"""
        self.active_models.discard(model)
        for w in self.workers:
            evicted = w.cache.evict_model(model)
            self.metrics.plan_evictions += evicted
        canceled = self.cancel_warmups(lambda t: t.plan_key.model == model,
                                       reason="stale")
        self.on_change()
        return canceled

    # ------------------------------------------------------------------ 路由

    def route(self, req: Request) -> tuple[str | None, bool, str]:
        """返回 (具体模型版本, 是否降级, 原因)。无法接单返回 (None, False, ...)。"""
        dep = self.deployments.get(req.family)
        if dep is None:
            return None, False, "no_deployment"
        if _hash_fraction(req.request_id) < dep.rollout_fraction:
            if dep.model in self.active_models:
                return dep.model, False, "current"
        # 灰度未命中或当前版本不可用：按降级链找仍在线的旧版本
        candidates = req.fallback_versions or dep.fallback_versions
        for old in candidates:
            if old in self.active_models:
                return old, True, "fallback"
        return None, False, "no_available_version"

    # --------------------------------------------------------------- 请求入口

    def submit(self, req: Request) -> None:
        model, degraded, reason = self.route(req)
        rec = self.metrics.new_request(req, model, degraded, reason)
        if model is None:
            rec.dropped = True
            rec.drop_reason = reason
            return
        self._records[req.request_id] = rec
        self._queue.append(req)
        self._pump()

    def _pump(self) -> None:
        if self._pumping:
            return
        self._pumping = True
        try:
            while self._queue:
                req = self._queue[0]
                rec = self._records[req.request_id]
                placed = self._try_place(req, rec)
                if not placed:
                    break
                self._queue.pop(0)
            self.metrics.max_queue_depth = max(self.metrics.max_queue_depth,
                                               len(self._queue))
        finally:
            self._pumping = False

    def _try_place(self, req: Request, rec: object) -> bool:
        model = rec.routed_model
        key = PlanKey(model, req.shape)
        target = self._find_ready_or_idle(key)
        if target is None:
            victim = (self.preempt_selector() if self.preempt_selector
                      else None) or self._pick_preempt_victim()
            if victim is None:
                return False  # 全部槽位被真实请求占用，排队等待
            self._preempt(victim)
            target = (victim.worker, victim.slot)
        return self._start_request(req, rec, key, target)

    def _find_ready_or_idle(self, key: PlanKey) -> tuple[int, int] | None:
        # 优先：已有 READY plan 的 worker
        for w in self.workers:
            state = w.cache.state_of(key)
            if state == PlanState.READY:
                slot = self._free_slot(w)
                if slot is not None:
                    return w.worker_id, slot
        # 其次：任意空闲槽位
        for w in self.workers:
            slot = self._free_slot(w)
            if slot is not None:
                return w.worker_id, slot
        return None

    @staticmethod
    def _free_slot(w: Worker) -> int | None:
        for i, t in enumerate(w.tasks):
            if t is None:
                return i
        return None

    def _pick_preempt_victim(self) -> Task | None:
        victims = [t for w in self.workers for t in w.tasks
                   if t is not None and t.kind == "warmup"]
        if not victims:
            return None
        # 同优先级下取消最晚开始的，保留已投入最多的热身
        return max(victims, key=lambda t: t.start_time)

    def _preempt(self, task: Task) -> None:
        if task.event is not None:
            self.clock.cancel(task.event)
        w = self.workers[task.worker]
        w.tasks[task.slot] = None
        w.cache.set(task.plan_key, PlanState.ABSENT, self.clock.now)
        self.metrics.warmup_canceled_preempt += 1

    # ----------------------------------------------------------- 请求/热身执行

    def _start_request(self, req: Request, rec: object, key: PlanKey,
                       target: tuple[int, int]) -> bool:
        worker_id, slot = target
        w = self.workers[worker_id]
        state = w.cache.state_of(key)
        cold = state != PlanState.READY
        if state == PlanState.ABSENT:
            w.cache.set(key, PlanState.WARMING, self.clock.now)
        now = self.clock.now
        if rec.start is None:
            rec.start = now
            rec.wait_time = now - req.arrival
            rec.queued = rec.wait_time > 1e-9
        rec.cold_start = cold
        task = Task(
            task_id=f"req-{req.request_id}", kind="request",
            worker=worker_id, slot=slot, plan_key=key, start_time=now,
            cold=cold, request=req, record=rec,
            remaining_exec=self.cost.exec_time(req.shape),
        )
        w.tasks[slot] = task
        if cold:
            compile_t = self.cost.compile_time(req.shape)
            rec.compile_time = compile_t
            task.phase = "compile"
            task.event = self.clock.schedule(compile_t,
                                             lambda: self._compile_done(task))
        else:
            task.phase = "exec"
            w.cache.touch(key, now)
            task.event = self.clock.schedule(task.remaining_exec,
                                             lambda: self._finish(task))
        return True

    def _compile_done(self, task: Task) -> None:
        w = self.workers[task.worker]
        w.cache.set(task.plan_key, PlanState.READY, self.clock.now)
        task.phase = "exec"
        task.event = self.clock.schedule(task.remaining_exec,
                                         lambda: self._finish(task))

    def _finish(self, task: Task) -> None:
        w = self.workers[task.worker]
        w.tasks[task.slot] = None
        now = self.clock.now
        if task.kind == "request":
            rec = task.record
            rec.end = now
            rec.exec_time = task.remaining_exec
            rec.latency = now - task.request.arrival
            w.cache.touch(task.plan_key, now)
        else:
            self.metrics.warmup_completed += 1
        self._pump()
        self.on_change()

    # ------------------------------------------------------------------ 热身

    def free_slots(self) -> int:
        return sum(1 for w in self.workers for t in w.tasks if t is None)

    def warmup_headroom(self, reserve: int) -> int:
        """可用于热身的槽位：逐 worker 计算后求和，避免全局计数的碎片化。

        每个 worker 至少保留 reserve 个空闲槽位给随时到来的真实请求。
        """
        return sum(
            max(0, w.slots - self._load(w) - max(0, reserve))
            for w in self.workers
        )

    def warming_keys(self) -> set[PlanKey]:
        return {t.plan_key for w in self.workers for t in w.tasks
                if t is not None and t.kind == "warmup"}

    def start_warmup(self, key: PlanKey, reserve: int = 0) -> Task | None:
        """在有余量的 worker 空闲槽位启动热身；无可用槽位返回 None。"""
        if key in self.warming_keys():
            return None
        target: tuple[int, int] | None = None
        best: Worker | None = None
        for w in self.workers:
            free = self._free_slot(w)
            if free is None:
                continue
            # 该 worker 必须保留 reserve 个空闲槽位
            if w.slots - self._load(w) <= max(0, reserve):
                continue
            if best is None or self._load(w) < self._load(best):
                best, target = w, (w.worker_id, free)
        if best is None:
            return None
        state = best.cache.state_of(key)
        if state == PlanState.READY:
            return None
        now = self.clock.now
        best.cache.set(key, PlanState.WARMING, now)
        self._task_seq += 1
        task = Task(
            task_id=f"warm-{self._task_seq}", kind="warmup",
            worker=target[0], slot=target[1], plan_key=key, start_time=now,
            cold=True, remaining_exec=0.0,
        )
        task.phase = "compile"
        task.event = self.clock.schedule(
            self.cost.compile_time(key.shape),
            lambda: self._warmup_compile_done(task),
        )
        best.tasks[target[1]] = task
        self.metrics.warmup_started += 1
        return task

    @staticmethod
    def _load(w: Worker) -> int:
        return sum(1 for t in w.tasks if t is not None)

    def _warmup_compile_done(self, task: Task) -> None:
        w = self.workers[task.worker]
        w.cache.set(task.plan_key, PlanState.READY, self.clock.now)
        self._finish(task)

    def cancel_warmups(self, predicate: Callable[[Task], bool],
                       reason: str = "stale") -> int:
        count = 0
        for w in self.workers:
            for i, task in enumerate(w.tasks):
                if task is not None and task.kind == "warmup" and predicate(task):
                    if task.event is not None:
                        self.clock.cancel(task.event)
                    w.tasks[i] = None
                    w.cache.set(task.plan_key, PlanState.ABSENT, self.clock.now)
                    if reason == "preempt":
                        self.metrics.warmup_canceled_preempt += 1
                    else:
                        self.metrics.warmup_canceled_stale += 1
                    count += 1
        return count

    # ------------------------------------------------------------- 状态查询

    def ready_plan_keys(self) -> set[PlanKey]:
        out: set[PlanKey] = set()
        for w in self.workers:
            out |= w.cache.ready_keys()
        return out

    def worker_ready(self, worker_id: int, key: PlanKey) -> bool:
        return self.workers[worker_id].cache.state_of(key) == PlanState.READY

    def utilization(self) -> float:
        total = sum(w.slots for w in self.workers)
        busy = total - self.free_slots()
        return busy / total if total else 0.0
