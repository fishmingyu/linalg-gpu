# Core reports

这个目录只保存可以长期作为决策依据的总结；逐实验脚本和候选记录仍在
`research/`，机器可读 timing、correctness 和 profiler 输出仍在 `results/`。

## 建议阅读顺序

1. [`CORE_TRANSFORMATIONS.md`](CORE_TRANSFORMATIONS.md)：先看算法到底做了哪些数学变换，以及哪些只是 kernel/精度/调度优化。
2. [`REFERENCE_R1_R2_REVIEW_20260716.md`](REFERENCE_R1_R2_REVIEW_20260716.md)：当前实现与两个更快 reference 的科学对比、贡献账本、资格风险和迁移方案。
3. [`GENERALIZED_EIGH_LOWRANK.md`](GENERALIZED_EIGH_LOWRANK.md)：`M=I+CC^T` 的低秩 whitening、n64/n96 solver、阶段 timing 和 FP64 oracle。
4. [`FINAL_CANDIDATE_E3593.md`](FINAL_CANDIDATE_E3593.md)：最后实际提交候选、6960-us 结果及为何局部收益没有转化为在线提升。
5. [`FP8_E3570.md`](FP8_E3570.md)：FP8 唯一稳定正结果、适用范围与收益上限。
6. [`GEOMEAN_E3582.md`](GEOMEAN_E3582.md)：FP16 Cuppen consumer 对 overall geomean 的独立贡献。

## 背景材料

- [`EVOLUTION_REPORT.md`](EVOLUTION_REPORT.md)：从约 20 ms 到 7-ms 级的演进与里程碑。
- [`OPTIMIZATION_PRINCIPLES.md`](OPTIMIZATION_PRINCIPLES.md)：数学工作量、fusion boundary、kernel 选择和研究纪律。
- [`LESSONS_LEARNED_20260711.md`](LESSONS_LEARNED_20260711.md)：E3156 稳定点后的可复用经验和 promotion protocol。

## 资料分层

| 目录 | 内容 | 是否作为最终结论 |
|---|---|---|
| `reports/` | 核心算法、最终复盘、稳定候选结论 | 是 |
| `research/` | 单个假设、实验脚本、候选生成器、失败分支 | 否，除非被核心报告引用 |
| `results/` | JSON、日志、profile、paired samples | 原始证据 |
| `docs/` | 未提升为核心报告的专题设计文档 | 参考材料 |
| `archive/` | 可恢复历史 checkpoint | 历史资产 |

涉及性能数字时，以报告所列的原始 `results/*.json` 和源码 SHA 为最终证据；不要从不同 session 的单次绝对 timing 推导小于噪声的收益。
