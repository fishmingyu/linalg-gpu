# Cholesky 报告索引

本目录已经按“最终事实、技术附录、历史档案”分层。不要再从多个历史文档
拼接当前成绩。

## 1. 首先阅读

[`FINAL_REPORT.md`](FINAL_REPORT.md) 是唯一权威总报告，包含：

- 唯一可提交文件、SHA 和大小；
- 线上实测、本地 sweep、投影和失败候选的证据边界；
- 15 个 benchmark 的算法分发；
- 数学、混合精度和 Blackwell kernel 技术；
- 优化历程、失败路线和最终同步诊断；
- correctness、validation、KernelGuard 和合规性；
- 仓库与研究归档地图。

[`08_final_handoff.md`](08_final_handoff.md) 是更短的 artifact 交接清单，
适合提交前核对哈希和文件身份。

## 2. 技术附录

| 文档 | 内容 | 时间性质 |
|---|---|---|
| [`01_math.md`](01_math.md) | Jacobi、causal panel、局部 inverse | 公式附录 |
| [`02_kernel_optimization.md`](02_kernel_optimization.md) | 逐 shape kernel、PDL、TMA/TMEM | 含较早 profile |
| [`03_fp4_research.md`](03_fp4_research.md) | FP4/NVFP4 数学与硬件边界 | 研究附录 |
| [`06_dispatch_and_validity.md`](06_dispatch_and_validity.md) | 输入族、分发器、适用边界 | 风险附录 |
| [`07_precision_ladder.md`](07_precision_ladder.md) | FP32 到 E2M1 的精度角色 | 精度附录 |

## 3. 历史与研究档案

| 文档 | 内容 | 注意事项 |
|---|---|---|
| [`00_overview.md`](00_overview.md) | 完整项目叙事 | 多个历史时间点 |
| [`04_optimization_history.md`](04_optimization_history.md) | checkpoint 演进 | 184 μs 是本地投影 |
| [`05_research_map.md`](05_research_map.md) | 数千个实验的索引 | 文件计数属于旧快照 |
| `research-history:cholesky/research/README.md` | 保留 artifact 和 gate | 仅在历史分支上 |

历史附录里指向 `../research/` 的链接只在 Git 分支 `research-history` 上可用，它们是历史引用，不是主分支入口。其中的“当前”、具体 SHA 和局部 timing 可能对应较早快照。发生冲突时
按以下优先级：

```text
FINAL_REPORT.md
  > 08_final_handoff.md
  > ../README.md
  > 00_overview.md
  > 其余附录
```

## 4. 当前提交

```text
file    submission.py
SHA-256 59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560
size    999,456 bytes
online  accepted; leaderboard #1（用户确认）
```

最终线上逐 shape 时间和精确 geomean 没有保存在仓库。旧 SHA 的约 201 μs、
本地约 184.11 μs 投影和 raw-K128 的 172.097 μs 都不是最终 SHA 的线上
成绩。
