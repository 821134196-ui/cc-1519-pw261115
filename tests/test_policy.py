"""受控策略判别实验：隔离热身排序本身的效果。

固定一组形状与频率分布，在没有真实请求干扰、热身预算受限的条件下，
直接比较 frequency_first 与 largest_first 提前就绪的形状集合，
证明两种优先级策略的系统性差异，而非依赖端到端场景的偶然分化。
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference_pool.clock import SimClock
from inference_pool.estimator import DistributionEstimator
from inference_pool.pool import Deployment, InferencePool
from inference_pool.plans import PlanKey
from inference_pool.scheduler import (
    FrequencyFirstPolicy,
    LargestFirstPolicy,
    WarmupConfig,
    WarmupScheduler,
)
from inference_pool.shapes import CostModel, Shape

# 宽形状语料：高频小形状 + 低频大形状，频率与尺寸方向相反
SHAPE_WEIGHTS = {
    Shape(128, 1): 0.40,
    Shape(256, 2): 0.30,
    Shape(512, 1): 0.15,
    Shape(1024, 4): 0.09,
    Shape(2048, 4): 0.04,
    Shape(4096, 8): 0.02,
}


def _run_isolated(policy_cls, *, warmup_fraction: float = 0.5,
                  horizon: float = 120.0, snapshot_at: float = 38.0
                  ) -> set[Shape]:
    clock = SimClock()
    estimator = DistributionEstimator(alpha=0.3)
    estimator.seed("ranker", SHAPE_WEIGHTS)
    pool = InferencePool(
        clock=clock, workers=4, slots=2,
        cost=CostModel(compile_base=4.0, compile_per_token=0.004),
    )
    pool.deploy(Deployment("ranker", "ranker/v1"))
    scheduler = WarmupScheduler(
        clock=clock, pool=pool, estimator=estimator,
        policy=policy_cls(),
        config=WarmupConfig(
            tick_interval=2.0, reserve_slots=1,
            max_warmup_fraction=warmup_fraction,
            min_shape_share=0.0,  # 让全部形状都有资格，靠策略排序决定先后
            cancel_stale=False,
        ),
        horizon=horizon,
    )
    pool.preempt_selector = scheduler.preempt_victim
    scheduler.start()
    # 在固定时刻快照已就绪集合（而非等所有在途热身排空后的终态）
    snapshot: list[set[Shape]] = []
    clock.schedule(snapshot_at, lambda: snapshot.append(
        {key.shape for key in pool.ready_plan_keys()
         if key.model == "ranker/v1"}))
    clock.run(until=snapshot_at)
    return snapshot[0]


class TestPolicyDiscrimination(unittest.TestCase):
    def test_policies_produce_distinct_ready_sets(self):
        freq_ready = _run_isolated(FrequencyFirstPolicy)
        large_ready = _run_isolated(LargestFirstPolicy)
        # 两个策略在受限预算下就绪集合确实不同
        self.assertNotEqual(freq_ready, large_ready)

    def test_frequency_first_covers_hot_shapes_first(self):
        ready = _run_isolated(FrequencyFirstPolicy)
        hot = {Shape(128, 1), Shape(256, 2), Shape(512, 1)}
        # 高频前三名应全部提前就绪
        self.assertTrue(hot.issubset(ready),
                        f"高频形状未被优先覆盖: {hot - ready}")

    def test_largest_first_prioritizes_big_shapes(self):
        ready = _run_isolated(LargestFirstPolicy)
        big = Shape(2048, 4)
        # 大输入在最大优先策略下提前就绪；同刻高频策略尚未覆盖它
        self.assertIn(big, ready)
        self.assertNotIn(big, _run_isolated(FrequencyFirstPolicy))

    def test_frequency_first_defers_big_shape_under_budget(self):
        freq = _run_isolated(FrequencyFirstPolicy)
        large = _run_isolated(LargestFirstPolicy)
        big = Shape(2048, 4)
        # 受限时间窗内，高频策略把预算让给高频小形状，大形状被推迟
        self.assertNotIn(big, freq)
        self.assertIn(big, large)

    def test_ordering_difference_is_systematic(self):
        # 多次不同预算下方向保持稳定：高频策略的就绪集合更偏小形状
        for fraction in (0.25, 0.5, 0.75):
            with self.subTest(fraction=fraction):
                freq = _run_isolated(FrequencyFirstPolicy,
                                     warmup_fraction=fraction)
                large = _run_isolated(LargestFirstPolicy,
                                      warmup_fraction=fraction)
                freq_tokens = sum(s.tokens for s in freq) / max(len(freq), 1)
                large_tokens = sum(s.tokens for s in large) / max(len(large), 1)
                self.assertLessEqual(freq_tokens, large_tokens)


if __name__ == "__main__":
    unittest.main(verbosity=2)
