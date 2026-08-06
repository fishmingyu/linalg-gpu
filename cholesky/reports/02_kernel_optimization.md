# Kernel 优化与当前分发

> 状态说明（2026-07-29）：本篇的 kernel 机制仍有效，但性能表对应较早
> 快照。最终 checkpoint 和最新兼容性状态见
> [`FINAL_REPORT.md`](FINAL_REPORT.md)。

## 1. 总体架构

当前实现由一个 host 端路由器和多组高度特化的 GPU kernel 组成：

```text
custom_kernel
  ├─ 输入族/动态范围/低秩探测
  ├─ 按 n、batch、输入族选择算法
  ├─ 选择输出初始化与 upper-zero 策略
  └─ 调用静态 PTX、Triton 或 Gluon/Blackwell kernel 链
```

使用的硬件/编译原语包括：

- Triton pointer kernel 和 tensor descriptor；
- Gluon Blackwell layout；
- TMA 异步搬运和 TensorMap descriptor；
- TMEM accumulator；
- `tcgen05` FP16/FP8/FP4 MMA；
- mbarrier producer/consumer pipeline；
- PDL 的 `griddepcontrol.wait/launch_dependents`；
- bounded persistent grid 与 device-wide barrier；
- CUDA Graph 下可安全重放的持久 workspace。

这些机制服务于三件事：减少 HBM 状态流量、缩短 panel 依赖链、在寄存器/
shared/TMEM 资源上保持足够 occupancy。

## 2. 当前 15 个 benchmark 的实际路线

下表直接按 [`run_official.py`](../run_official.py) 的 benchmark 顺序列出当前
`custom_kernel` 分发。时间来自与当前 `submission.py` byte-identical 的
[`results_n2048_fused_n8192_g0_join32_candidate_full15_root.txt`](../research/results_n2048_fused_n8192_g0_join32_candidate_full15_root.txt)。
这是一次真实完整 sweep，不应把单次抖动当作稳定排名。

| # | batch × n | 生产入口/核心路线 | mean / best |
|---:|---:|---|---:|
| 0 | 4096 × 32 | `_potrf32_scheduled_kernel`，4 matrices/program 静态 PTX | 11.196 / 11.098 µs |
| 1 | 1024 × 64 | `_potrf64_nvvm_kernel`，单 warp 寄存器 factor | 16.493 / 16.362 µs |
| 2 | 256 × 128 | `_potrf128_static_kernel`，静态分解 | 38.019 / 37.916 µs |
| 3 | 64 × 256 | `_pdl256_cholesky`，固定 panel PDL DAG | 55.525 / 55.388 µs |
| 4 | 16 × 512 | `_polynomial_medium_batch_cholesky128` | 90.347 / 82.014 µs |
| 5 | 640 × 512 | `_blocked32_direct_high_batch_cholesky` | 555.113 / 553.408 µs |
| 6 | 4 × 1024 | `_persistent_jacobi_n1024_momentum9` | 163.520 / 162.526 µs |
| 7 | 60 × 1024 | `_polynomial_high_batch_cholesky128` | 252.691 / 250.560 µs |
| 8 | 2 × 2048 | weighted persistent Jacobi lower/tail | 229.390 / 227.008 µs |
| 9 | 8 × 2048 | left-looking 128 owner/TRSM，前两 solve 与第二 owner 融合 | 413.920 / 410.352 µs |
| 10 | 1 × 4096 | 5 个 packed-FP16 wave + sparse tail bridge | 238.632 / 235.920 µs |
| 11 | 2 × 4096 | 同数学，batch-2 手工 descriptor/raw wave 路径 | 432.971 / 424.160 µs |
| 12 | 1 × 8192 | state-elided mixed E4/FP4 G0 + E4 G1/G2 + persistent tail | 468.270 / 462.272 µs |
| 13 | 1 × 16384 | 4-panel fixed-FP4 history + E4 local three-stage | 1020.997 / 1008.064 µs |
| 14 | 1 × 32768 | fixed-`2^-10` raw FP4 hybrid5 + pair248 tail | 2791.584 / 2788.896 µs |

该 sweep 的 raw mean geomean 为 185.478 µs，best geomean 为
182.849 µs。case 4 有明显 timing tail；当前 checkpoint 用相邻 A/B 归一化
后的投影约为 184.11 µs mean。报告保留原始测量和投影的区别，不把投影视为
新的完整 sweep。

## 3. 小矩阵：让整个 factor 驻留

### 3.1 n=32

每个 program 处理 4 个矩阵。矩阵值、Schur 更新和 pivot recurrence 主要
驻留在寄存器，使用静态嵌入的 PTX body，避免通用 Triton 生成代码的
索引、mask 和 launch 开销。当前 cap 为 64 registers，四 warps。

### 3.2 n=64

高 batch 路径使用 NVVM 优化后冻结的 PTX，单 warp、maxnreg 160。它不依赖
运行时编译器或其他框架 factorization。低 batch/正确性输入仍可走普通
blocked64，以保留数值安全。

### 3.3 n=128

高 batch 使用 4-warp 静态 PTX，maxnreg 192；低 batch 使用递归 16×16
factor/TRSM。优化的关键是把敏感第一叶与后续叶分开：

- 第一叶保留更精确的 diagonal；
- 后续 pivot 可使用 `rsqrt.approx`；
- terminal inverse 以固定阶数完成；
- 避免为每列往返 global memory。

小矩阵上的经验是：静态调度和寄存器生命周期比 tensor-core 峰值更重要。

## 4. n=256：把 panel DAG 变成 PDL 链

`_pdl256_cholesky` 把 256×256 固定分成 4 个 64×64 block，并提前写死
factor、TRSM 和 trailing-update 的依赖关系。PDL 让后继 grid 在前驱发布后
直接开始，减少 host 可见 launch 间隙。

接受路线进一步把最后一次 update 与 factor owner 融合，并允许中间 factor
与两个互不依赖的 trailing tile 重叠。这里不能用“把所有代码放进一个
kernel”替代 DAG：过度融合会延长 live range，降低 occupancy，反而更慢。

## 5. n=512 高 batch：blocked32 与跨 panel wavefront

batch=640 时，每个矩阵很小，但矩阵数量足够多。路线以 64×64 panel 为
单位，在内部再分为 32×32：

1. owner 计算 residual；
2. `_poly_factor_inverse32` 产生两个 32×32 factor/inverse；
3. inverse 暂存在输出的 dead upper 区域；
4. trailing CTA 做 64-row solve，并写 packed-FP16 history；
5. 每个矩阵用自己的 wavefront flag 释放下一 panel；
6. terminal PDL grid 统一清理 upper scratch。

已上线的关键变化包括：

- device-wide panel barrier 改为 per-matrix 依赖；
- owner 不再复制未使用的 diagonal history；
- trailing kernel 不再各自清理镜像 upper tile；
- late owner 的 stages、warps 和 register cap 按 panel 调整；
- 最终 inverse cleanup 与最后 owner 重叠。

这种路径说明，高 batch 下跨矩阵并行已经充足，真正需要缩短的是单矩阵的
panel critical path。

## 6. n=1024：两种 batch 域，两种算法

### 6.1 batch=4

使用 152-CTA bounded persistent grid，内部完成 9 次带 momentum 的 wave，
加一个目标化 lower-right correction。所有 wave 共享持久 flag 和 workspace，
避免 9 次 host launch 以及重复初始化。

### 6.2 batch=60

使用 resident block-row polynomial wavefront。历史保存在 packed FP16，
K64/stage6 tensor-core dot。最终输出采用 pair-major 扩展：先暴露跨 batch
已经就绪的 row pair，再处理同一矩阵的更晚工作，降低尾部不均衡。

同一个 n 不能只靠调 batch grid 覆盖：batch=4 更适合全局迭代，batch=60
更适合 panel owner + polynomial inverse。

## 7. n=2048：减少 owner/TRSM 边界

batch=2 使用 weighted Jacobi 与两段 lower-right history correction，最后
三个 correction 复用一次精确 prefix Gram，避免重复长 K 读取。

batch=8 使用 128-column left-looking 链。当前优化把前两个 TRSM row block
交给第二 factor owner：

- 一个 owner 立即完成前两行 solve 和第二 factor；
- row-2 之后由 disjoint grid 并发完成；
- PDL 发布 trailing solve；
- 下一次普通 launch 边界自然 join 两条分支；
- 没有跨 CTA resident polling loop。

该修改对 factor bitwise 等价，并通过两输入 1,000 轮 graph replay。它的
价值来自删除同步 round trip，而不是改变数学。

## 8. n=4096：删掉全 wave，而不是微调 tile

当前路线用 packed FP16 保存权威状态：

- lower-only 初始化；
- 5 个全局 weighted Gram wave；
- iteration-specific 的 column/diagonal 三次曲线；
- 最后只更新从 block 17 开始的 sparse lower tail；
- 4 个额外边界 tile 修复最坏列；
- prefix 直接从 packed state 解包，不再物化完整 FP32 中间态。

batch=2 还复用一次构建的 TensorMap descriptor pair，避免每个 wave 重建
descriptor。独立 profile 表明四个主 FP16 wave 各约 70 µs 左右；这是
TMA/traffic 与 occupancy 问题，不是 FP16 峰值算力不足。

这里已验证的负面边界包括：

- 一个额外 global Neumann preconditioner 不如同成本普通 wave；
- Aitken/momentum 不能免费删除 wave；
- 两 CTA multicast 因 cluster/shared 资源损失而比普通 kernel 慢 3.3×
  以上。

## 9. n=8192：state elision 与 TMEM128

主路径分为：

1. `_pack_q0_mixed_single_gpu0` 同时准备 E4 和固定 E2M1；
2. G0 对早列用 E4、晚列用 FP4；
3. G0 只提交直接 E4 Q1，不保存完整 FP16 X1；
4. G1 产生 E4 Q2 和 FP16 precombined state；
5. G2 直接输出 FP32 lower；
6. 148-CTA persistent tail 完成后部 causal panel。

最新 kernel 优化把 G1/G2 的 TMEM256 改为只分配实际消费的 TMEM128，
并把 G2 epilogue 从四个 32-column drain 改为两个 64-column drain。相邻
完整路线 A/B 从 484.784 降到 465.177 µs，改善 4.044%。

G0 的四个稳定 32-column TMEM load 仍保留，但相邻两块在寄存器中 join，
形成两个 64-column 数学/store epilogue。直接 64-column TMEM load 在长
graph replay 中偶发 hang，因此没有上线。

## 10. n=16384：以 TMEM 容量决定输出宽度

每个 4096-column panel 分两阶段：

- 固定 E2M1 FP4 计算全局历史；
- E4M3 local Gram 对当前 panel 做修正并输出/重打包。

曾经的 dual-column local kernel 每 CTA 使用 TMEM256。只要 register cap
允许两个这样的 CTA 同驻留，就会在真实跨 shape/graph 压力中偶发损坏；
强制单驻留则稳定但慢。

当前 `_raw_e4m3_singlecol_three_stage_gpu0` 每 CTA 只产出 128 列：

- TMEM128；
- 三个 32-KiB stage；
- shared 98,368 bytes；
- 128 registers，8 warps；
- 两个 64-column drain；
- 可安全双驻留。

虽然 grid work 加倍并重复读取 A tile，完整 n=16384 路线仍获得约 9.7%
相邻改善。这是典型的“少做一半 CTA”不如“跨过一个 residency cliff”。

## 11. n=32768：raw FP4、宽 terminal 与独立 upper clear

当前五段 schedule 是

```text
2048, 3584, 4352, 4352, 18432
```

前三个普通后继 panel 与 terminal 都使用 raw TMA/TMEM MXFP4 pipeline。
terminal kernel 每 CTA 覆盖连续 248 列，以 TMEM256 中的四个 64-ish
窗口排空结果；相较较窄映射显著减少 CTA 和 residency wave。

输出的 strict-upper 约 2.143 GB，使用独立低资源 PDL clear。把 clear
store 融入高资源 factor CTA 会延长 factor critical path：

- terminal-tail fusion 慢约 0.806%；
- first-panel fusion 在 200 轮确认中慢约 0.161%；
- 独立 clear 已接近相同写入量的连续 store 下界。

因此“看起来很大的 300 µs clear”不能靠常规融合消失；除非改变合法输出
表示，否则它接近 compulsory traffic。

## 12. 通用 kernel 优化原则

### 12.1 先画依赖图，再融合

只有 producer/consumer 真正在 critical path 上，融合才可能有收益。PDL
已经能够重叠的两个 grid，简单拼进一个 kernel 往往只会增加 live range。

### 12.2 资源是离散台阶

需要同时记录：

- registers/thread；
- shared bytes/CTA；
- TMEM columns；
- warps；
- spills；
- CTA/SM residency。

128→164 registers、TMEM128→256、98 KiB shared 加 cluster metadata，
都可能跨过 occupancy 台阶。源码层面少一次 load，不代表硬件更快。

### 12.3 省掉状态通常比省掉算术更值钱

已上线的 state elision 包括：

- n=4096 最后一轮不物化 FP32 state；
- n=8192 删除完整 FP16 X1；
- n=1024,b=60 不同时写 FP32 output 和重复 FP16 history；
- n=512,b=640 不复制 dead diagonal history。

这些优化同时减少 write、下一阶段 read 和 cache 污染。

### 12.4 cleanup 也必须放在 DAG 中

upper-zero、inverse scratch clear 和 flags reset 不能被当作“计时外”工作。
输出 checker 要求上三角严格为零；graph replay 还要求每次调用无残留。
当前实现按路径选择：

- 提前全部清零；
- 只清 strict upper；
- resident PDL clear；
- terminal dependent clear；
- factor owner 写 lower、低资源 grid 单独写 upper。

### 12.5 不允许 busy-polling 替代依赖

生产路径优先使用普通 launch 边界、PDL、mbarrier 或 bounded persistent
barrier。无界跨 CTA polling 容易造成 occupancy deadlock，也会在 graph
replay 中暴露跨调用 flag 残留。

## 13. 验证清单

每个可提升候选至少应完成：

1. Python compile 和单文件体积检查；
2. 官方 correctness 17/17；
3. 完整 benchmark reconstruction 15/15；
4. 外部 generator 的 fresh/hard seeds；
5. 相邻、交替顺序的 cold-L2 A/B；
6. 两个独立输入的 captured-graph 交替重放；
7. 输出 bitwise 或 pass/fail parity 审计；
8. resources、spills、TMEM、shared 和 occupancy 记录；
9. KernelGuard default/strict；
10. 确认修改没有把结构化输入误分到 dense 快路径。
