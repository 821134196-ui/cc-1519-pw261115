"""每执行进程（worker）本地的执行计划缓存。"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import NamedTuple

from .shapes import Shape


class PlanState(enum.Enum):
    ABSENT = "absent"      # 没有可复用计划
    WARMING = "warming"    # 热身/内联编译进行中
    READY = "ready"        # 计划已建立，可复用


class PlanKey(NamedTuple):
    model: str           # 具体模型版本，如 ranker/v2
    shape: Shape


@dataclass
class _Entry:
    state: PlanState
    last_used: float


class PlanCache:
    """单个 worker 的本地 plan 表，带 LRU 容量上限。"""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = capacity
        self._entries: dict[PlanKey, _Entry] = {}

    def state_of(self, key: PlanKey) -> PlanState:
        entry = self._entries.get(key)
        return entry.state if entry else PlanState.ABSENT

    def set(self, key: PlanKey, state: PlanState, now: float) -> None:
        entry = self._entries.get(key)
        if entry is None:
            entry = _Entry(state, now)
            self._entries[key] = entry
        else:
            entry.state = state
            entry.last_used = now
        if state == PlanState.READY:
            self._evict_if_needed(now)

    def touch(self, key: PlanKey, now: float) -> None:
        entry = self._entries.get(key)
        if entry is not None:
            entry.last_used = now

    def _evict_if_needed(self, now: float) -> None:
        while len(self._entries) > self.capacity:
            victim = min(
                (k for k, e in self._entries.items() if e.state == PlanState.READY),
                key=lambda k: self._entries[k].last_used,
                default=None,
            )
            if victim is None:
                return
            self._entries.pop(victim)

    def evict_model(self, model: str) -> int:
        """模型版本退役时清掉它的全部 plan，返回驱逐条数。"""
        doomed = [k for k in self._entries if k.model == model]
        for k in doomed:
            self._entries.pop(k)
        return len(doomed)

    def ready_keys(self) -> set[PlanKey]:
        return {k for k, e in self._entries.items() if e.state == PlanState.READY}

    def __len__(self) -> int:
        return len(self._entries)
