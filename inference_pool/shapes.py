"""输入形状与确定性成本模型。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    """推理输入形状（序列长度 × batch），作为 plan 缓存键的一部分。"""

    seq_len: int
    batch: int

    @property
    def tokens(self) -> int:
        return self.seq_len * self.batch

    def as_list(self) -> list[int]:
        return [self.seq_len, self.batch]

    @classmethod
    def of(cls, value: "Shape | tuple[int, int] | list[int]") -> "Shape":
        if isinstance(value, Shape):
            return value
        return Shape(int(value[0]), int(value[1]))

    def __str__(self) -> str:
        return f"{self.seq_len}x{self.batch}"


@dataclass(frozen=True)
class CostModel:
    """编译（建立本地执行计划）与执行的确定性耗时模型。

    编译成本随形状规模显著增长，体现“冷门大形状初次执行代价高”；
    常规形状编译保持在个位数到几十时间单位，巨型形状仍达百倍量级。
    """

    exec_base: float = 2.0
    exec_per_token: float = 0.001
    compile_base: float = 4.0
    compile_per_token: float = 0.004

    def exec_time(self, shape: Shape) -> float:
        return self.exec_base + self.exec_per_token * shape.tokens

    def compile_time(self, shape: Shape) -> float:
        return self.compile_base + self.compile_per_token * shape.tokens
