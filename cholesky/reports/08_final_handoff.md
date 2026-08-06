# 冠军版本最终交接

状态日期：2026-07-30  
项目状态：优化结束，冠军版本冻结

> 本篇是 artifact 交接清单。完整技术结论见
> [`FINAL_REPORT.md`](FINAL_REPORT.md)。

## 1. 唯一可提交文件

提交根目录 [`submission.py`](../submission.py)：

```text
SHA-256  59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560
size     999,456 bytes
online   accepted; leaderboard #1（用户确认）
source   c45560c fix: harden Triton 3.7 submission and document results
result   6eeb796 docs: record leaderboard-winning submission
```

`submission_e2e.py` 与它 byte-identical，但正式提交只需要
`submission.py`。不要从 `research/` 选择文件替换它。

## 2. 结果和证据边界

最终版本具备以下证据：

- local Triton 3.7 fresh-cache correctness：17/17；
- mini-training validation：8/8；
- 15 个 leaderboard shape reconstruction：15/15；
- KernelGuard default/strict：valid，零命中；
- 单文件小于十进制 1,000,000 bytes；
- 线上 public 和 secret benchmark 完整结束；
- 用户确认最终排行榜 #1。

仓库没有保存冠军 run 的逐 shape 在线时间。因此：

- “最终 #1”是已确认结果；
- 旧 SHA `00ef…` 的线上约 201 μs 是历史实测，不能代表最终文件；
- 当前文件约 202 μs 是 case9 兼容修复后的投影，不是最终线上实测；
- 激进 SHA `8773…` 的本地 172.097 μs 虽通过本地 gate，却在线上达到
  600 秒限制，绝不能提交。

## 3. 核心技术

最终实现是一套 shape、batch 和输入族专用的算法组合，而不是一个通用
kernel：

1. `n=32/64/128` 使用静态寄存器 factor、NVVM/PTX 和递归小 leaf；
2. `n=256/512` 使用 factor/TRSM/update 的静态 PDL DAG；
3. `n=1024/2048/4096` 使用有限 Jacobi wave、active tail、历史复用和
   最终 state elision；
4. `n=8192/16384/32768` 使用 causal panel、FP8/FP4 历史 Gram 和更高
   精度局部 correction；
5. TMA、TMEM、`tcgen05`、mbarrier 和 bounded persistent grid 共同控制
   搬运、累加、同步与 residency；
6. 精度按运算角色和误差年龄分配，而不是整张矩阵统一降精度；
7. fusion 的主要目标是删除中间 state、HBM 往返和重复 pack，而不只是
   减少一次 launch。

## 4. 最重要的优化顺序

这次项目中，收益优先级非常清楚：

1. 删除完整 wave、Gram 或无效 tail；
2. 改变数据表示，让旧 history 使用 FP8/FP4；
3. 消除 producer/consumer 之间的中间物化；
4. 针对 shape 和 batch 更换数学算法；
5. 缩短 PDL/persistent 依赖链；
6. 调整 TMA/TMEM geometry、驻留数和 task mapping；
7. 最后才是 block、stage、warp 和 register cap 微调。

能只减少几条指令却增加 state、spills 或编译图的优化，通常没有端到端
价值。

## 5. 关键失败路线

- 152-program 全局 barrier 超过 Modal 148-SM 安全界，导致 benchmark
  死锁；安全 persistent grid 必须不超过可驻留上限。
- raw-K128 Gluon/TMEM 路线给出本地 172 μs，但线上编译/codegen 总成本
  触发 600 秒限制。
- warp-specialized TF32 history dot 在另一版 Triton 3.7 verifier 上触发
  missing `ttg.partition`；最终只对三个受影响的 case9 reduction 使用
  ordinary pipeline。
- standalone FP4 pack 的物化成本吃掉低精度 MMA 收益；只有生产和消费
  同 epilogue 融合才可能有效。
- n=16384 shared-base residual 在完整实现和真 4 GiB 冷缓存下慢 2.23%；
  E2M1 bridge 也因 tail spill 回退。
- 仅改变 tile/warp/stage 的后期实验大多已处于噪声或资源 cliff 内。

## 6. 合规与完整性

冠军文件：

- 不调用 `torch.linalg` 或其他库 Cholesky；
- 不创建另一条 CUDA execution queue；
- 不重放或缓存输出；
- 可复用 allocation 只承载当前调用 scratch，不复用输入相关结果；
- 不按 benchmark seed 保存答案；
- 不携带预编译 CUBIN；
- `_IA*` 是压缩的静态 PTX/NVVM 计算源码，不是输入或输出数据；
- 通过 KernelGuard default/strict；
- 输出仍是同 shape/device 的 FP32 lower-triangular factor。

CUDA Graph 用于 evaluator replay，PDL 用于同一合法执行依赖链；这两者不等于
创建另一条执行队列。

## 7. 归档规则

- 根目录 `submission.py` 和 `submission_e2e.py` 保持冻结；
- `reports/00_overview.md` 是完整技术总报告；
- `reports/01`–`07` 是数学、kernel、FP4、历程和边界附录；
- `research/` 是未晋升实验和证据档案，不作为提交源；
- 若未来重启，任何候选都必须重新通过 17/17、8/8、15/15、长 replay、
  148-SM residency、两档 KernelGuard、大小限制和真正线上完成测试。

## 8. 冻结后的最后一个研究候选

冠军冻结后又完成了一次低风险 case9 retune，但没有再做线上晋升：

```text
file    research/candidate_current_case9_nonws_w8s5_root.py
SHA-256 c6ba01b431d93c60eb2f1d778d5c2c6dc4664f1a51f042a41e8388191252cfb7
size    999,502 bytes
change  n=2048,batch>=8 ordinary history pipeline: W4/S7 -> W8/S5
```

该改变将 packed/integrated history kernel 的 shared memory 从
229,456 B 降到 163,904 B，并把 72/106 B spills 都降为零。五组双向
paired run 的 pooled case9 ratio 为 `0.951447`，即该单项本地快
4.8553%；折算 15 项 geomean 只约改善 0.61 μs。

它已经通过 bitwise、多 seed、两组 5,000 replay、17/17、8/8、15/15、
两套 Triton 3.7 fresh-cache 和 KernelGuard default/strict，但缺少最关键的
新线上 public+secret 完整结果。因此它只作为精确可复现的研究归档，不替换
已赢得比赛的根目录文件。详细证据和构建入口见
[`notes_current_case9_nonws_w8s5_candidate_root.md`](../research/notes_current_case9_nonws_w8s5_candidate_root.md)。

至此项目以排行榜 #1 状态收尾。
