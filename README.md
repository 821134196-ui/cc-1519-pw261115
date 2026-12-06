# 推理运行池：余量驱动的可复用执行计划与热身调度

一个**确定性离散事件仿真系统**，用于验证推理服务在输入形状差异大、模型版本迭代
场景下的执行计划缓存、热身调度与降级策略。不依赖墙钟时间与外部服务，同一份流量
可逐字节重放，适合做策略对照与回归。

## 要解决的问题

- **形状差异大**：不同 `(seq_len, batch)` 首次执行需要在执行进程内建立本地执行
  计划（编译），冷门大形状的编译成本远高于常规形状，会阻塞主请求。
- **新模型上线**：新版本灰度上线期间，旧版本仍需对一部分输入继续接单；旧版本
  最终退役后，无版本可接的请求要走明确的拒绝/降级路径。
- **热身不能喧宾夺主**：后台热身只应吃执行进程的空闲余量，真实请求到达时必须能
  抢占取消热身，冷门形状不能把主要请求堵住。
- **策略需要对照**：优先热身最大输入（`largest_first`）与优先覆盖高频范围
  （`frequency_first`）孰优孰劣，要用可回放流量量化，而不是凭直觉。

## 核心设计

| 模块 | 职责 |
| --- | --- |
| `clock.py` | 单线程堆事件时钟，支持取消、负延迟防护、事件上限防死循环 |
| `shapes.py` | `Shape` 形状值对象与确定性编译/执行成本模型 |
| `plans.py` | 每执行进程本地的 plan 缓存（ABSENT/WARMING/READY + LRU 容量上限） |
| `pool.py` | N 进程 × M 槽位运行池：内联冷启动、抢占式热身、灰度路由、降级、退役驱逐 |
| `estimator.py` | 按模型族的 EWMA 形状频率、实时窗口混合信号、尺寸分布突变检测 |
| `scheduler.py` | 余量驱动热身 reconcile 与三种排序策略，统一合格目标集合防抖动 |
| `traffic.py` | 请求/部署/退役事件、泊松 trace 生成、自描述 JSONL 落盘与重放 |
| `simulation.py` | 装配层，把时钟、运行池、估计器、调度器串成一次仿真 |
| `scenarios.py` | 五个可回放验证场景 |
| `metrics.py` | 逐请求记录与聚合快照（冷启动率、延迟分位、降级、丢弃、热身结局） |

### 关键机制

1. **本地可复用执行计划**：plan 按 `(具体模型版本, 形状)` 键控，存在每个 worker
   本地。冷形状首次请求在槽位内联编译，完成后状态置 READY，后续同形状请求直接
   复用。模型退役时驱逐其全部 plan。
2. **余量驱动热身**：逐 worker 计算余量（每进程保留 `reserve_slots` 个空闲槽位
   给真实请求），叠加全局热身占比上限。热身永不占用保留余量；真实请求需要槽位
   时按策略价值抢占取消在途热身。
3. **防抖动**：取消与启动共用同一份“合格目标集合”（EWMA 占比 ≥
   `min_shape_share`），被取消形状进入冷却期，杜绝“取消→立即重启”空转。
4. **分布跟随**：`blended_frequencies` 把 EWMA 与当前未提交窗口按进度混合，突变
   后的新形状在窗口关闭前就能进入热身排序；突变比例超阈值时打标记。
5. **可回放**：trace 头部携带初始部署与先验画像，单个 JSONL 文件自描述，离线
   重放的指标与进程内运行完全一致。

## 三种热身策略

- `frequency_first`：按 EWMA 混合频率排序，优先覆盖高频形状（默认）。
- `largest_first`：按形状 token 规模排序，优先编译最贵的最大输入。
- `hybrid`：先覆盖累计 90% 流量的高频范围，再按尺寸补齐其余形状。

## 五个验证场景

| 场景 | 验证点 |
| --- | --- |
| `cold_mix` | 高频小形状夹带冷门巨型形状，冷启动与复用并存 |
| `rollover` | v2 灰度 50% 后全量，v1 持续对未命中流量接单 |
| `distribution_shift` | t=250 形状分布从小形状突变为大形状，检测并跟随热点迁移 |
| `warmup_cancel` | 稀疏期热身吃满余量，突发流量验证抢占取消而非排队阻塞 |
| `degradation` | 灰度期降级到 v1；v1 退役后无版本可接走拒绝路径 |

## 用法

```bash
# 全部场景 × 三种策略对照
python3 -I run.py

# 单个场景 / 调整池容量
python3 -I run.py --scenario warmup_cancel --workers 6 --slots 2

# 导出自描述 trace，再离线重放
python3 -I run.py --emit-traces ./traces
python3 -I run.py --trace ./traces/warmup_cancel.jsonl --policy frequency_first

# 完整 JSON 报告
python3 -I run.py --report report.json
```

## 测试

```bash
python3 -I tests/test_core.py        # 时钟、缓存、估计器、路由、冷启动、抢占、重放（14）
python3 -I tests/test_scenarios.py   # 五个场景的端到端不变量（8）
python3 -I tests/test_policy.py      # 受控策略判别实验（5）
```

全部仿真确定性运行：相同 trace + 相同配置，两次运行的指标快照逐字段相等。

## 策略对照的实证结论

- 在偏斜真实流量上，`frequency_first` 的冷启动率与 p99 延迟稳定不劣于
  `largest_first`（见 `cold_mix`、`rollover`、`degradation` 场景）。
- 受控实验（`test_policy.py`）显示：在受限热身预算下，`largest_first` 会让大形状
  提前约 6 个时间单位就绪，却把高频小形状的就绪显著推迟；`frequency_first`
  把预算集中在主流量形状上，整体冷启动面更小。
- 仅当工作负载确实由大形状主导（如 `distribution_shift` 突变后）时，优先最大输入
  才有价值——这正是 `hybrid` 策略的存在意义。
