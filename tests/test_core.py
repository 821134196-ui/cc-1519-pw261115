import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference_pool.clock import SimClock
from inference_pool.estimator import DistributionEstimator
from inference_pool.plans import PlanCache, PlanKey, PlanState
from inference_pool.pool import Deployment, InferencePool
from inference_pool.shapes import CostModel, Shape
from inference_pool.traffic import Request, Trace, TrafficProfile, poisson_trace


class TestClock(unittest.TestCase):
    def test_ordering_and_cancel(self):
        clock = SimClock()
        order = []
        clock.schedule(10, lambda: order.append("b"))
        e = clock.schedule(5, lambda: order.append("a"))
        clock.cancel(e)
        clock.schedule(15, lambda: order.append("c"))
        clock.run()
        self.assertEqual(order, ["b", "c"])
        self.assertAlmostEqual(clock.now, 15.0)

    def test_no_past_scheduling(self):
        clock = SimClock()
        clock.schedule(5, lambda: None)
        clock.run()
        with self.assertRaises(ValueError):
            clock.schedule(-1.0, lambda: None)

    def test_event_loop_guard(self):
        clock = SimClock()

        def loop():
            clock.schedule(0.0, loop)

        clock.schedule(0.0, loop)
        with self.assertRaises(RuntimeError):
            clock.run(max_events=100)


class TestPlanCache(unittest.TestCase):
    def test_state_lifecycle_and_lru(self):
        cache = PlanCache(capacity=2)
        k1 = PlanKey("m/v1", Shape(128, 1))
        k2 = PlanKey("m/v1", Shape(256, 2))
        k3 = PlanKey("m/v1", Shape(512, 1))
        self.assertIs(cache.state_of(k1), PlanState.ABSENT)
        cache.set(k1, PlanState.WARMING, 1.0)
        cache.set(k1, PlanState.READY, 2.0)
        cache.set(k2, PlanState.READY, 3.0)
        cache.touch(k1, 4.0)
        cache.set(k3, PlanState.READY, 5.0)  # 触发 LRU，驱逐 k2
        self.assertIs(cache.state_of(k2), PlanState.ABSENT)
        self.assertIs(cache.state_of(k1), PlanState.READY)

    def test_evict_model(self):
        cache = PlanCache()
        cache.set(PlanKey("a/v1", Shape(1, 1)), PlanState.READY, 1.0)
        cache.set(PlanKey("b/v1", Shape(1, 1)), PlanState.READY, 1.0)
        removed = cache.evict_model("a/v1")
        self.assertEqual(removed, 1)
        self.assertEqual(len(cache), 1)


class TestEstimator(unittest.TestCase):
    def test_ewma_ranking_normalized(self):
        est = DistributionEstimator(alpha=1.0, shift_window=4)
        s1, s2 = Shape(128, 1), Shape(256, 2)
        for _ in range(3):
            est.observe("f", s1)
        est.observe("f", s2)
        freqs = est.frequencies("f")
        self.assertAlmostEqual(sum(freqs.values()), 1.0)
        self.assertEqual(est.ranking("f")[0][0], s1)

    def test_shift_detection(self):
        est = DistributionEstimator(alpha=0.5, shift_window=8,
                                    shift_threshold=0.4)
        for _ in range(8):
            est.observe("f", Shape(128, 1))
        self.assertNotIn("f", est.shifted_families())
        for _ in range(8):
            est.observe("f", Shape(4096, 8))  # 全新形状窗口
        self.assertIn("f", est.shifted_families())

    def test_seed_does_not_pollute_window(self):
        est = DistributionEstimator(alpha=0.3)
        est.seed("f", {Shape(128, 1): 1.0})
        self.assertEqual(est.frequencies("f")[Shape(128, 1)], 1.0)
        est.observe("f", Shape(256, 2))  # 未达窗口阈值，不触发更新
        self.assertIn(Shape(128, 1), est.frequencies("f"))


class TestRoutingAndDegradation(unittest.TestCase):
    def _pool(self):
        clock = SimClock()
        pool = InferencePool(clock=clock, workers=2, slots=1,
                             cost=CostModel())
        pool.deploy(Deployment("ranker", "ranker/v1"))
        pool.deploy(Deployment("ranker", "ranker/v2",
                               rollout_fraction=0.0,
                               fallback_versions=("ranker/v1",)))
        return clock, pool

    def test_gray_rollout_and_fallback(self):
        _, pool = self._pool()
        # rollout=0：所有请求都降级到仍在线的 v1
        req = Request("r1", "ranker", Shape(128, 1), arrival=0.0,
                      fallback_versions=("ranker/v1",))
        model, degraded, reason = pool.route(req)
        self.assertEqual(model, "ranker/v1")
        self.assertTrue(degraded)
        self.assertEqual(reason, "fallback")

    def test_retire_blocks_fallback(self):
        _, pool = self._pool()
        pool.retire("ranker/v1")
        req = Request("r2", "ranker", Shape(128, 1), arrival=0.0,
                      fallback_versions=("ranker/v1",))
        model, degraded, reason = pool.route(req)
        self.assertIsNone(model)
        self.assertEqual(reason, "no_available_version")

    def test_no_deployment(self):
        _, pool = self._pool()
        req = Request("r3", "unknown", Shape(128, 1), arrival=0.0)
        model, _, reason = pool.route(req)
        self.assertIsNone(model)
        self.assertEqual(reason, "no_deployment")


class TestColdStartAndReuse(unittest.TestCase):
    def test_inline_compile_then_reuse(self):
        clock = SimClock()
        pool = InferencePool(clock=clock, workers=1, slots=1,
                             cost=CostModel())
        pool.deploy(Deployment("m", "m/v1"))
        key = PlanKey("m/v1", Shape(128, 1))
        r1 = Request("a", "m", Shape(128, 1), arrival=0.0)
        pool.submit(r1)
        # 编译 + 执行两个事件
        self.assertEqual(len(pool.metrics.requests), 1)
        self.assertTrue(pool.metrics.requests[0].cold_start)
        clock.run()
        rec1 = pool.metrics.requests[0]
        self.assertIsNotNone(rec1.end)
        self.assertTrue(rec1.cold_start)
        # plan 已建立：第二次同形状不再冷启动
        r2 = Request("b", "m", Shape(128, 1), arrival=clock.now)
        pool.submit(r2)
        clock.run()
        rec2 = pool.metrics.requests[1]
        self.assertFalse(rec2.cold_start)
        self.assertEqual(rec2.compile_time, 0.0)
        self.assertLess(rec2.latency, rec1.latency)


class TestWarmupPreemption(unittest.TestCase):
    def test_request_preempts_warmup(self):
        clock = SimClock()
        pool = InferencePool(clock=clock, workers=1, slots=1,
                             cost=CostModel())
        pool.deploy(Deployment("m", "m/v1"))
        warm_key = PlanKey("m/v1", Shape(4096, 8))
        task = pool.start_warmup(warm_key)
        self.assertIsNotNone(task)
        self.assertEqual(pool.warming_keys(), {warm_key})
        # 真实请求到达，槽位被热身占满 -> 抢占
        req = Request("req-1", "m", Shape(128, 1), arrival=1.0)
        pool.submit(req)
        clock.run()
        self.assertEqual(pool.metrics.warmup_canceled_preempt, 1)
        rec = pool.metrics.requests[0]
        self.assertIsNotNone(rec.end)
        self.assertFalse(rec.dropped)
        self.assertEqual(pool.free_slots(), 1)


class TestTraceReplay(unittest.TestCase):
    def test_jsonl_round_trip_and_determinism(self):
        trace = poisson_trace(
            family="f", duration=50, rate=1.0,
            profile=TrafficProfile({Shape(128, 1): 0.5, Shape(256, 2): 0.5}),
            seed=42,
        )
        trace.add_deploy(10.0, "f", "f/v2", rollout_fraction=0.5)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.jsonl")
            trace.save(path)
            loaded = Trace.load(path)
        self.assertEqual(
            [e.to_dict() for e in trace.sorted_events()],
            [e.to_dict() for e in loaded.sorted_events()],
        )
        self.assertEqual(loaded.seed, 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
