import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference_pool.runner import run_scenario
from inference_pool.scenarios import (
    SCENARIOS,
    scenario_degradation,
    scenario_distribution_shift,
    scenario_warmup_cancel,
)
from inference_pool.simulation import SimConfig, Simulation

POLICIES = ("frequency_first", "largest_first", "hybrid")


class TestScenariosRun(unittest.TestCase):
    def test_all_scenarios_all_policies_complete(self):
        for factory in SCENARIOS.values():
            scenario = factory()
            for policy in POLICIES:
                with self.subTest(scenario=scenario.name, policy=policy):
                    m = run_scenario(scenario, policy)
                    self.assertGreater(m["served"], 0)
                    # 没有请求因系统原因丢失（降级拒绝在专门场景里单独断言）
                    self.assertLess(m["cold_start_rate"], 0.5)
                    self.assertEqual(
                        m["warmup"]["started"],
                        (m["warmup"]["completed"]
                         + m["warmup"]["canceled_preempt"]
                         + m["warmup"]["canceled_stale"]),
                        "每个启动的热身必须有确定结局（完成/抢占/过期）",
                    )


class TestWarmupCancel(unittest.TestCase):
    def test_burst_preempts_inflight_warmups(self):
        m = run_scenario(scenario_warmup_cancel(), "frequency_first")
        self.assertGreater(m["warmup"]["canceled_preempt"], 0,
                           "突发主流量必须抢占在途热身")
        # 抢占的价值：主流量不被热身堵住
        self.assertLessEqual(m["max_queue_depth"], 10)
        self.assertEqual(m["dropped"], 0)

    def test_preemption_frees_slots_without_blocking(self):
        # 高频策略下抢占数应不低于最大优先策略（最大优先更护着大形状热身）
        freq = run_scenario(scenario_warmup_cancel(), "frequency_first")
        large = run_scenario(scenario_warmup_cancel(), "largest_first")
        self.assertGreaterEqual(
            freq["warmup"]["canceled_preempt"],
            large["warmup"]["canceled_preempt"],
        )


class TestDistributionShift(unittest.TestCase):
    def test_estimator_follows_shift(self):
        sh = scenario_distribution_shift()
        sim = Simulation(SimConfig(
            initial_deployments=sh.deployments,
            seed_distribution=sh.seed_distribution,
        ))
        sim.load_trace(sh.trace)
        sim.scheduler.horizon = max(e.time for e in sh.trace.events)
        # 记录突变标记的每次触发时刻（标记在 EWMA 适应后会自动清除）
        fired_at = []
        original_detect = sim.estimator._detect_from_window

        def spy(family, stats):
            original_detect(family, stats)
            if family in sim.estimator.shifted_families():
                fired_at.append(sim.clock.now)

        sim.estimator._detect_from_window = spy
        sim.clock.run()
        self.assertTrue(fired_at, "分布突变应至少触发一次检测")
        # 首次触发必须落在切换点 t=250 之后
        self.assertGreaterEqual(min(fired_at), 250.0)
        top_shape, _ = sim.estimator.ranking("ranker")[0]
        # 突变后主导形状来自大形状语料（tokens 显著大于先验里的小形状）
        self.assertGreaterEqual(top_shape.tokens, 2048 * 4)

    def test_shift_scenario_keeps_serving(self):
        m = run_scenario(scenario_distribution_shift(), "frequency_first")
        self.assertEqual(m["dropped"], 0)
        self.assertGreater(m["served"], 350)


class TestDegradationPath(unittest.TestCase):
    def test_fallback_then_rejection_after_retire(self):
        m = run_scenario(scenario_degradation(), "frequency_first")
        # 灰度期存在降级到 v1 的请求
        self.assertGreater(m["degraded"], 0)
        # v1 退役后，未命中灰度的请求无版本可接，走拒绝路径而非崩溃
        self.assertGreater(m["dropped"], 0)
        self.assertEqual(m["drop_reasons"].get("no_available_version"),
                         m["dropped"])
        # 被服务的请求全部正常完成
        self.assertEqual(m["served"] + m["dropped"], m["requests_total"])


class TestPolicyComparison(unittest.TestCase):
    def test_frequency_first_beats_largest_on_cold_mix(self):
        cold = SCENARIOS["cold_mix"]()
        freq = run_scenario(cold, "frequency_first")
        large = run_scenario(cold, "largest_first")
        # 高频优先在偏斜真实流量上的冷启动率不应更差
        self.assertLessEqual(freq["cold_start_rate"],
                             large["cold_start_rate"])
        self.assertLessEqual(freq["latency"]["p99"],
                             large["latency"]["p99"] + 1e-9)

    def test_determinism_across_runs(self):
        scenario = SCENARIOS["cold_mix"]()
        first = run_scenario(scenario, "frequency_first")
        second = run_scenario(scenario, "frequency_first")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main(verbosity=2)
