"""可回放流量：请求/部署/退役事件、形状分布、JSONL 持久化与确定性生成。"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import NamedTuple

from .shapes import Shape


class Request(NamedTuple):
    request_id: str
    family: str                 # 模型族，如 ranker（不含版本）
    shape: Shape
    arrival: float
    deadline: float | None = None
    fallback_versions: tuple[str, ...] = ()  # 允许降级到的具体版本，按优先顺序


@dataclass(frozen=True)
class TrafficProfile:
    """形状 -> 权重的离散分布。"""

    weights: dict[Shape, float]

    def sample(self, rng: random.Random) -> Shape:
        shapes = list(self.weights)
        return rng.choices(shapes, weights=[self.weights[s] for s in shapes],
                           k=1)[0]

    @classmethod
    def skewed(cls, hot: list[tuple[Shape, float]],
               cold: list[tuple[Shape, float]]) -> "TrafficProfile":
        weights = dict(hot)
        for shape, w in cold:
            weights[shape] = w
        return cls(weights=weights)


@dataclass
class TraceEvent:
    """trace 中的一条事件。kind ∈ request | deploy | retire。"""

    time: float
    kind: str
    request: Request | None = None
    model: str | None = None
    family: str | None = None
    rollout_fraction: float = 1.0

    def to_dict(self) -> dict:
        d: dict = {"time": self.time, "kind": self.kind}
        if self.request is not None:
            r = self.request
            d["request"] = {
                "id": r.request_id,
                "family": r.family,
                "shape": r.shape.as_list(),
                "arrival": r.arrival,
                "deadline": r.deadline,
                "fallback_versions": list(r.fallback_versions),
            }
        if self.model is not None:
            d["model"] = self.model
        if self.family is not None:
            d["family"] = self.family
        if self.kind == "deploy":
            d["rollout_fraction"] = self.rollout_fraction
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TraceEvent":
        req = None
        if "request" in d:
            r = d["request"]
            req = Request(
                request_id=r["id"],
                family=r["family"],
                shape=Shape.of(r["shape"]),
                arrival=r["arrival"],
                deadline=r.get("deadline"),
                fallback_versions=tuple(r.get("fallback_versions", ())),
            )
        return cls(time=d["time"], kind=d["kind"], request=req,
                   model=d.get("model"), family=d.get("family"),
                   rollout_fraction=d.get("rollout_fraction", 1.0))


@dataclass
class Trace:
    events: list[TraceEvent] = field(default_factory=list)
    seed: int | None = None
    # 自描述重放所需的初始状态（不放在事件流里）
    initial_deployments: tuple[dict, ...] = ()
    seed_distribution: dict | None = None

    def add_request(self, req: Request) -> None:
        self.events.append(TraceEvent(time=req.arrival, kind="request",
                                      request=req))

    def add_deploy(self, time: float, family: str, model: str,
                   rollout_fraction: float = 1.0) -> None:
        self.events.append(TraceEvent(time=time, kind="deploy",
                                      family=family, model=model,
                                      rollout_fraction=rollout_fraction))

    def add_retire(self, time: float, model: str) -> None:
        self.events.append(TraceEvent(time=time, kind="retire", model=model))

    def sorted_events(self) -> list[TraceEvent]:
        return sorted(self.events, key=lambda e: (e.time, 0 if e.kind != "request" else 1))

    def save(self, path: str) -> None:
        header = {"seed": self.seed, "version": 1}
        if self.initial_deployments:
            header["initial_deployments"] = list(self.initial_deployments)
        if self.seed_distribution:
            header["seed_distribution"] = {
                family: {str(shape): w for shape, w in weights.items()}
                for family, weights in self.seed_distribution.items()
            }
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
            for event in self.sorted_events():
                f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str) -> "Trace":
        trace = cls()
        with open(path, "r", encoding="utf-8") as f:
            header = json.loads(f.readline())
            trace.seed = header.get("seed")
            trace.initial_deployments = tuple(
                header.get("initial_deployments", ()))
            raw_dist = header.get("seed_distribution")
            if raw_dist:
                trace.seed_distribution = {}
                for family, weights in raw_dist.items():
                    trace.seed_distribution[family] = {
                        Shape.of(tuple(int(x) for x in key.split("x"))): w
                        for key, w in weights.items()
                    }
            for line in f:
                line = line.strip()
                if line:
                    trace.events.append(TraceEvent.from_dict(json.loads(line)))
        return trace


def poisson_trace(
    *,
    family: str,
    duration: float,
    rate: float,
    profile: TrafficProfile,
    seed: int,
    fallback_versions: tuple[str, ...] = (),
    deadline: float | None = None,
    start: float = 0.0,
    id_prefix: str = "r",
) -> Trace:
    """按泊松到达过程生成一段确定性请求 trace。"""
    rng = random.Random(seed)
    trace = Trace(seed=seed)
    t = start
    i = 0
    while True:
        t += rng.expovariate(rate)
        if t >= start + duration:
            break
        shape = profile.sample(rng)
        trace.add_request(Request(
            request_id=f"{id_prefix}-{i:05d}",
            family=family,
            shape=shape,
            arrival=round(t, 6),
            deadline=deadline,
            fallback_versions=fallback_versions,
        ))
        i += 1
    return trace


def concat_traces(*parts: Trace, seed: int | None = None) -> Trace:
    events: list[TraceEvent] = []
    for part in parts:
        events.extend(part.events)
    return Trace(events=events, seed=seed)
