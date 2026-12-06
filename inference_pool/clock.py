"""确定性离散事件时钟。

单线程堆调度，不接触墙钟时间，因此同一份 trace 重放结果完全一致。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable


@dataclass(order=True)
class _Event:
    time: float
    seq: int
    callback: Callable[[], None] = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


class SimClock:
    """虚拟时钟：事件按 (时间, 插入序号) 触发，可取消。"""

    def __init__(self) -> None:
        self._now = 0.0
        self._heap: list[_Event] = []
        self._seq = 0

    @property
    def now(self) -> float:
        return self._now

    def schedule(self, delay: float, callback: Callable[[], None]) -> _Event:
        if delay < 0.0:
            raise ValueError(
                f"不能调度过去时间的事件：delay={delay}，now={self._now}")
        event = _Event(self._now + delay, self._seq, callback)
        self._seq += 1
        heapq.heappush(self._heap, event)
        return event

    def cancel(self, event: _Event) -> None:
        event.cancelled = True

    def pending(self) -> int:
        return sum(1 for e in self._heap if not e.cancelled)

    def run(self, until: float | None = None, max_events: int = 1_000_000) -> None:
        processed = 0
        while self._heap:
            event = heapq.heappop(self._heap)
            if event.cancelled:
                continue
            if until is not None and event.time > until:
                heapq.heappush(self._heap, event)
                break
            self._now = event.time
            event.callback()
            processed += 1
            if processed >= max_events:
                raise RuntimeError(
                    f"事件数超过上限 {max_events}，疑似无限事件循环（now={self._now}）")
