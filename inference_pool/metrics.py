"""仿真指标：逐请求记录与聚合快照。"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from .shapes import Shape


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = pct / 100.0 * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


@dataclass
class RequestRecord:
    request_id: str
    family: str
    shape: str
    tokens: int
    routed_model: str | None
    degraded: bool = False
    route_reason: str = ""
    cold_start: bool = False
    preempted_warmup: bool = False
    queued: bool = False
    dropped: bool = False
    drop_reason: str = ""
    arrival: float = 0.0
    start: float | None = None
    end: float | None = None
    wait_time: float = 0.0
    compile_time: float = 0.0
    exec_time: float = 0.0
    latency: float = 0.0


class Metrics:
    def __init__(self) -> None:
        self.requests: list[RequestRecord] = []
        self.warmup_started = 0
        self.warmup_completed = 0
        self.warmup_canceled_preempt = 0
        self.warmup_canceled_stale = 0
        self.plan_evictions = 0
        self.max_queue_depth = 0

    def new_request(self, req: Any, routed_model: str | None,
                    degraded: bool, reason: str) -> RequestRecord:
        rec = RequestRecord(
            request_id=req.request_id, family=req.family,
            shape=str(req.shape), tokens=req.shape.tokens,
            routed_model=routed_model, degraded=degraded, route_reason=reason,
            arrival=req.arrival,
        )
        self.requests.append(rec)
        return rec

    def snapshot(self, sim_now: float) -> dict[str, Any]:
        recs = self.requests
        served = [r for r in recs if r.end is not None and not r.dropped]
        cold = [r for r in served if r.cold_start]
        degraded = [r for r in served if r.degraded]
        dropped = [r for r in recs if r.dropped]
        lat = sorted(r.latency for r in served)
        waits = sorted(r.wait_time for r in served)

        def agg(values: list[float]) -> dict[str, float]:
            sv = sorted(values)
            return {
                "count": float(len(sv)),
                "mean": sum(sv) / len(sv) if sv else 0.0,
                "p50": percentile(sv, 50),
                "p90": percentile(sv, 90),
                "p99": percentile(sv, 99),
                "max": sv[-1] if sv else 0.0,
            }

        by_shape: dict[str, dict[str, Any]] = {}
        for r in served:
            bucket = by_shape.setdefault(r.shape, {"count": 0, "cold": 0})
            bucket["count"] += 1
            if r.cold_start:
                bucket["cold"] += 1

        return {
            "sim_time": sim_now,
            "requests_total": len(recs),
            "served": len(served),
            "dropped": len(dropped),
            "cold_starts": len(cold),
            "cold_start_rate": len(cold) / len(served) if served else 0.0,
            "degraded": len(degraded),
            "degrade_rate": len(degraded) / len(served) if served else 0.0,
            "warmup": {
                "started": self.warmup_started,
                "completed": self.warmup_completed,
                "canceled_preempt": self.warmup_canceled_preempt,
                "canceled_stale": self.warmup_canceled_stale,
            },
            "plan_evictions": self.plan_evictions,
            "max_queue_depth": self.max_queue_depth,
            "latency": agg(lat),
            "wait_time": agg(waits),
            "compile_time": agg([r.compile_time for r in cold]),
            "by_shape": by_shape,
            "drop_reasons": {reason: sum(1 for r in dropped
                                         if r.drop_reason == reason)
                             for reason in {r.drop_reason for r in dropped}},
        }

    def records_as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.requests]
