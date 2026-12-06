"""真实请求分布的在线估计：EWMA 直方图 + 尺寸分布突变检测。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .shapes import Shape


@dataclass
class _FamilyStats:
    ewma: dict[Shape, float] = field(default_factory=dict)
    total: float = 0.0
    window: dict[Shape, int] = field(default_factory=dict)
    window_total: int = 0


class DistributionEstimator:
    """按模型族（不带版本）维护形状频率的 EWMA。

    每个族分别统计，新旧版本共享同一份形状分布知识，
    使新模型上线时可以直接按真实分布预热。
    """

    def __init__(self, alpha: float = 0.2, shift_threshold: float = 0.4,
                 shift_window: int = 64) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha 必须落在 (0, 1]")
        self.alpha = alpha
        self.shift_threshold = shift_threshold
        self.shift_window = shift_window
        self._stats: dict[str, _FamilyStats] = {}
        self._shift_families: set[str] = set()

    def observe(self, family: str, shape: Shape) -> None:
        stats = self._stats.setdefault(family, _FamilyStats())
        stats.window[shape] = stats.window.get(shape, 0) + 1
        stats.window_total += 1
        if stats.window_total >= self.shift_window:
            self._detect_from_window(family, stats)
            self._apply_window(stats)

    def seed(self, family: str, weights: dict[Shape, float]) -> None:
        """注入先验分布（如部署时的已知流量画像），作为热身的初始依据。

        不污染在线窗口，只初始化 EWMA，后续真实观测照常更新。
        """
        stats = self._stats.setdefault(family, _FamilyStats())
        total = sum(weights.values()) or 1.0
        stats.ewma = {s: w / total for s, w in weights.items()}
        stats.total = 1.0
        stats.window.clear()
        stats.window_total = 0
        self._shift_families.discard(family)

    def _apply_window(self, stats: _FamilyStats) -> None:
        alpha = self.alpha
        alpha_n = 1.0 - alpha
        n = stats.window_total
        for shape, ewma in list(stats.ewma.items()):
            stats.ewma[shape] = ewma * alpha_n
        stats.total *= alpha_n
        for shape, count in stats.window.items():
            stats.ewma[shape] = stats.ewma.get(shape, 0.0) + alpha * count / n
            stats.total += alpha * count / n
        stats.window.clear()
        stats.window_total = 0

    def _detect_from_window(self, family: str, stats: _FamilyStats) -> None:
        if not stats.ewma or stats.window_total == 0:
            return
        total_ewma = sum(stats.ewma.values()) or 1.0
        shifted = 0
        for shape, count in stats.window.items():
            share = stats.ewma.get(shape, 0.0) / total_ewma
            if share < 0.1:
                shifted += count
        ratio = shifted / stats.window_total
        if ratio >= self.shift_threshold:
            self._shift_families.add(family)
        else:
            self._shift_families.discard(family)

    def frequencies(self, family: str) -> dict[Shape, float]:
        """返回 EWMA 频率（已归一化）；无观测时返回空表。"""
        stats = self._stats.get(family)
        if stats is None or stats.total <= 0:
            return {}
        return {s: w / stats.total for s, w in stats.ewma.items() if w > 1e-12}

    def blended_frequencies(self, family: str) -> dict[Shape, float]:
        """EWMA 与当前未提交窗口的混合分布。

        让突变后的新形状在窗口关闭前就进入热身排序，
        窗口越接近阈值，实时信号权重越高，兼顾稳定与响应速度。
        """
        stats = self._stats.get(family)
        if stats is None:
            return {}
        base = self.frequencies(family)
        if stats.window_total == 0:
            return base
        live = {s: c / stats.window_total
                for s, c in stats.window.items()}
        live_weight = self.alpha * (stats.window_total / self.shift_window)
        live_weight = min(live_weight, self.alpha)
        base_weight = 1.0 - live_weight
        shapes = set(base) | set(live)
        blended = {s: base_weight * base.get(s, 0.0)
                   + live_weight * live.get(s, 0.0) for s in shapes}
        total = sum(blended.values()) or 1.0
        return {s: w / total for s, w in blended.items() if w > 1e-12}

    def ranking(self, family: str) -> list[tuple[Shape, float]]:
        return sorted(self.blended_frequencies(family).items(),
                      key=lambda kv: (-kv[1], -kv[0].tokens))

    def shifted_families(self) -> set[str]:
        return set(self._shift_families)

    def snapshot(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for family, stats in self._stats.items():
            freqs = self.frequencies(family)
            out[family] = {str(s): v for s, v in freqs.items()}
        return out
