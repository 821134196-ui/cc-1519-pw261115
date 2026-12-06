"""策略对照运行器：同一份可回放流量，比较不同热身策略。"""

from __future__ import annotations

import argparse
import json
import os

from .scenarios import SCENARIOS, Scenario, export_trace
from .simulation import SimConfig, Simulation
from .pool import Deployment
from .traffic import Trace

POLICIES = ("frequency_first", "largest_first", "hybrid")


def run_scenario(scenario: Scenario, policy: str,
                 overrides: dict | None = None) -> dict:
    cfg = SimConfig(
        policy=policy,
        cost=scenario.cost,
        initial_deployments=scenario.deployments,
        seed_distribution=scenario.seed_distribution,
    )
    for key, value in (overrides or {}).items():
        setattr(cfg, key, value)
    sim = Simulation(cfg)
    metrics = sim.run(scenario.trace)
    metrics["scenario"] = scenario.name
    metrics["policy"] = policy
    return metrics


def compare(scenario: Scenario, policies: tuple[str, ...] = POLICIES,
            overrides: dict | None = None) -> dict:
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "results": {p: run_scenario(scenario, p, overrides) for p in policies},
    }


def compare_all(overrides: dict | None = None) -> list[dict]:
    return [compare(factory(), overrides=overrides)
            for factory in SCENARIOS.values()]


def print_table(reports: list[dict]) -> None:
    header = (f"{'场景':<20}{'策略':<18}{'请求':>6}{'冷启动':>8}"
              f"{'冷启动率':>10}{'降级':>6}{'丢弃':>6}"
              f"{'热身抢占':>10}{'p50延迟':>10}{'p99延迟':>10}")
    print(header)
    print("-" * 104)
    for report in reports:
        for policy, m in report["results"].items():
            print(
                f"{report['scenario']:<20}{policy:<18}"
                f"{m['served']:>6}{m['cold_starts']:>8}"
                f"{m['cold_start_rate']:>9.1%} {m['degraded']:>6}"
                f"{m['dropped']:>6}{m['warmup']['canceled_preempt']:>10}"
                f"{m['latency']['p50']:>10.2f}{m['latency']['p99']:>10.2f}"
            )
        print()


def _write_traces(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, factory in SCENARIOS.items():
        scenario = factory()
        export_trace(scenario).save(os.path.join(out_dir, f"{name}.jsonl"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="推理运行池：热身策略对照与可回放流量验证")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS),
                        help="只运行单个场景（默认全部）")
    parser.add_argument("--trace", help="从 JSONL trace 文件离线重放")
    parser.add_argument("--policy", choices=POLICIES,
                        help="离线重放时使用的热身策略")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--reserve-slots", type=int, default=1)
    parser.add_argument("--report", help="把完整 JSON 报告写入该路径")
    parser.add_argument("--emit-traces", metavar="DIR",
                        help="把全部场景 trace 落盘到目录后退出")
    args = parser.parse_args(argv)

    if args.emit_traces:
        _write_traces(args.emit_traces)
        print(f"trace 已写入 {args.emit_traces}/")
        return 0

    overrides = {
        "workers": args.workers,
        "slots": args.slots,
        "reserve_slots": args.reserve_slots,
    }

    if args.trace:
        trace = Trace.load(args.trace)
        deployments = tuple(
            Deployment(
                family=d["family"],
                model=d["model"],
                rollout_fraction=d.get("rollout_fraction", 1.0),
                fallback_versions=tuple(d.get("fallback_versions", ())),
            )
            for d in trace.initial_deployments
        )
        scenario = Scenario(
            name=os.path.basename(args.trace),
            description="离线重放",
            trace=trace,
            deployments=deployments,
            cost=SimConfig().cost,
            seed_distribution=trace.seed_distribution,
        )
        reports = [compare(scenario, (args.policy or "frequency_first",),
                           overrides)]
    elif args.scenario:
        reports = [compare(SCENARIOS[args.scenario](), overrides=overrides)]
    else:
        reports = compare_all(overrides)

    print_table(reports)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2)
        print(f"完整报告已写入 {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
