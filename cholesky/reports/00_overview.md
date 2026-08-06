# Batched Dense Cholesky 优化总报告

状态日期：2026-07-30

> 文档定位：本篇保留较完整的技术叙事和历史 profile。最终提交、性能证据
> 边界与项目结论统一以 [`FINAL_REPORT.md`](FINAL_REPORT.md) 为准。

## 0. 一页结论

这个项目最终不是“一个更快的 Cholesky kernel”，而是一套按 `n`、batch、
输入结构、误差余量和硬件资源分发的算法组合。最重要的成果，是把优化从
替换库调用推进到数学工作量、低精度表示、数据流和 Blackwell kernel 的
联合设计。

当前推荐提交：

```text
submission.py
SHA-256 59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560
size     999,456 bytes
gates    correctness 17/17, mini-training 8/8,
         benchmark reconstruction 15/15,
         KernelGuard default/strict zero findings
online   accepted, leaderboard #1 (user-confirmed)
```

性能状态必须区分三件事：

| artifact | 性能 | 状态 |
|---|---:|---|
| 旧 SHA `00ef…` | 用户报告线上约 201 μs | 当前线上 verifier 在 case9 编译失败 |
| 当前 SHA `59e2…` | case9 A/B 曾投影约 202 μs | 线上完整通过，用户确认排行榜 #1 |
| 激进 SHA `8773…` | 本地 172.097 μs | 线上 public/secret 达到 600 秒限制 |

所以不能把 172 μs 当作最终成绩，也不能再把旧 201 μs SHA 当作当前可提交
版本。最终提交是 SHA `59e2…`；真实线上 run 已完成并由用户确认获得 #1。
仓库没有保存该 run 的逐项时间，因此不把此前约 202 μs 的投影写成实测值。

如果只保留五条经验：

1. **先删数学工作，再调 tile。** 少一次全矩阵 Gram/wave，通常比任何
   block、stage 或 warp 微调更重要。
2. **按 shape 和 batch 使用不同算法。** 小矩阵寄存器常驻，中等矩阵使用
   静态 DAG/persistent wave，大矩阵压缩历史并做近似迭代。
3. **精度按误差年龄分配。** pivot、root、accumulator 和最终 correction
   保持高精度；仍有后续修正机会的旧历史才适合 FP8/FP4。
4. **fusion 的目标是删除状态。** 真正收益来自不再物化中间矩阵、不再
   重复 pack/unpack、不再往返 HBM，而不只是少一次 launch。
5. **编译和驻留也是正确性。** 本地数值全过但线上编译超时，或 persistent
   grid 超过可驻留 SM 数，仍然是不可提交实现。

## 1. 问题和硬约束

输入是 `batch × n × n` CUDA FP32 SPD 矩阵。输出必须同 shape、同 device，
为 FP32 下三角矩阵且对角线严格为正。checker 检查

\[
A \approx LL^\mathsf{T}
\]

而不是和某个库逐元素比较。项目常用 scaled residual

\[
s =
\frac{\|A-LL^\mathsf{T}\|_1/\max(\|A\|_1,10^{-30})}
     {n\epsilon_{32}},
\qquad s\le 20.
\]

这个 property gate 给了算法近似空间，但不允许预制或重放输出。

工程约束包括：

- 单文件，十进制大小小于 1,000,000 bytes；
- B200 线上机器为 148 SM，Triton 3.7 系列；
- 不允许另一条 CUDA execution queue；
- 使用 CUDA Graph 和 PDL；
- 不允许 output replay、跨调用 workspace cache 或预编译 CUBIN；
- KernelGuard default/strict 必须零发现；
- correctness、mini-training、15 个 benchmark 和线上编译都属于 gate。

源码中的压缩 `_IA*` 数据是为控制单文件大小而压缩的静态 PTX/NVVM
计算代码，不是输入、输出或 benchmark replay 数据。

## 2. 加速是怎样一步步发生的

### 2.1 去掉库依赖

最初的 `torch.linalg.cholesky_ex(...).L` 被完全替换。输出分配、分发、
factor、TRSM、Gram、量化、清上三角和依赖发布全部在单文件内完成。这让
之后可以控制每一次读写、精度和 launch。

### 2.2 小矩阵静态化

`n=32/64/128` 的主要成本是 launch、索引、mask 和寄存器生命周期：

- `n=32`：一个 program 处理多个矩阵，固定 pivot/update 调度；
- `n=64`：单 warp 静态 NVVM/PTX factor；
- `n=128`：递归 leaf、固定 inverse 阶数和精度分层；
- 敏感首 leaf 保留高精度，后续使用近似 reciprocal root。

这里最重要的是删除通用性，而不是追求 tensor-core 峰值。

### 2.3 中等矩阵变成静态 DAG

`n=256/512` 被拆成 factor owner、TRSM、trailing update 和 cleanup。
PDL 让生产者在 device 上发布后继：

- 独立 trailing tile 可以重叠；
- 最后 update 与 factor owner 融合；
- 小 inverse 驻留寄存器或输出 dead upper 区；
- 有时重算一个很小的 factor，比跨 CTA 等待和重读更快。

### 2.4 有限 Jacobi wave 删除精确顺序工作

`n=1024/2048/4096` 的低 batch 路线初始化近似因子，再并行计算

\[
R^{(t)}=A-L^{(t)}L^{(t)\mathsf T}
\]

和

\[
L^{(t+1)}_{ij}
=L^{(t)}_{ij}
+\alpha_{t,ij}\frac{R^{(t)}_{ij}}{L^{(t)}_{jj}}.
\]

diagonal 使用保持正值的平方/root 更新。步长按 iteration、列位置和
diagonal 单独拟合。真正突破是：

- 完整 wave 从 7、6 次逐步降到 5 次；
- 最后只计算可能触发 worst residual 的 active tail；
- 相邻 wave 复用 history；
- 最终 wave 直接写输出，不再形成下一张完整 FP32 state。

删除一个完整 wave 同时删除大规模 Gram 和全状态读写，是最典型的
数学 + kernel 联合优化。

### 2.5 大矩阵改成 causal panel 和压缩历史

`n=8192/16384/32768` 的主要成本是历史 Gram 和 HBM/TMEM 数据量：

1. 对已完成 panel 做压缩 Gram；
2. 在 FP32 accumulator 中构造当前 panel；
3. 最近历史用更高精度局部 correction；
4. epilogue 直接发布下一阶段需要的压缩 representation。

精度按角色分配：

```text
FP32       ABI、pivot、root、accumulator、输出
TF32/x3    普通或敏感 Schur/update/inverse
FP16/BF16  transient factor、近期 history、局部 solve
E4M3 FP8   causal Gram 和较近的低精度 history
E2M1 FP4   仍会被后续 correction 吸收的旧 history
```

实际并不是“整张矩阵切到 FP4”：

- `n=8192`：G0 后部列使用 FP4，G1/G2 保持 E4；
- `n=16384`：FP4 负责旧 global history，E4 修正当前 panel；
- `n=32768`：固定 `2^-10` FP4 成为主 history；
- `n=4096` differential FP4 active-tail 仍是研究原型。

### 2.6 接近 200 μs 后，稳定性成为主约束

后期很多局部改善被以下成本抵消：

- 更大的源码和编译图；
- Triton/Gluon 版本差异；
- `ttg.partition` verifier 问题；
- ptxas modifier 冲突；
- persistent grid residency；
- 单独 pack、clear 和 validation overlay。

最终选择必须是线上完整结束的最快 SHA，而不是本地最快 SHA。

## 3. 15 个 benchmark 的生产路线

下面是 pre-fix SHA `00ef…` 的 kernel event profile。当前 SHA 只将 case9 的
三个 history reduction 从 warp-specialized 改为 ordinary pipeline；数学
路线不变。event sum 用于定位瓶颈，不等于线上 harness timing。

| # | batch × n | 核心路线 | pre-fix event sum |
|---:|---:|---|---:|
| 0 | 4096 × 32 | 静态 scheduled POTRF | 13.440 μs |
| 1 | 1024 × 64 | 单 warp NVVM POTRF | 22.080 μs |
| 2 | 256 × 128 | shared dual/递归 leaf | 63.295 μs |
| 3 | 64 × 256 | 64-block PDL DAG | 82.495 μs |
| 4 | 16 × 512 | 128-panel factor/solve | 95.781 μs |
| 5 | 640 × 512 | one-CTA polynomial64 | 545.979 μs |
| 6 | 4 × 1024 | 144-program persistent Jacobi | 290.779 μs |
| 7 | 60 × 1024 | polynomial persistent wavefront | 463.328 μs |
| 8 | 2 × 2048 | persistent relaxed Jacobi/tail | 650.062 μs |
| 9 | 8 × 2048 | 128-owner/TRSM/history fusion | 501.961 μs |
| 10 | 1 × 4096 | E4/FP16 waves + sparse tail | 246.819 μs |
| 11 | 2 × 4096 | raw E4/FP16 waves + bridge | 434.336 μs |
| 12 | 1 × 8192 | mixed E4/FP4 G0 + E4 G1/G2 | 456.068 μs |
| 13 | 1 × 16384 | FP4 old history + E4 local | 1044.865 μs |
| 14 | 1 × 32768 | fixed-scale FP4 panels | 2565.120 μs |

剩余瓶颈集中在：

- `n=16384/32768` 的 history/Schur；
- `n=512,b=640` 和 `n=1024,b=60` 的中间状态；
- validation/repair 较重的 `n=1024,b=4`、`n=2048,b=2`。

geometric mean 对每个 case 的相对改善等权，因此只看绝对最慢 case 不够。

## 4. 最重要的数学技术

### 4.1 小块 inverse 将 TRSM 转成 GEMM

只对 32、64 或 128 的局部三角块构造 inverse，使多个 trailing tile 重用，
并用 tensor core 计算 \(B L_{00}^{-\mathsf T}\)。这不是全矩阵求逆；关键
pivot 和 Newton correction 保持高精度。

### 4.2 拟合 Jacobi 只追求固定预算内通过

步长按列位置拟合：

\[
\alpha_{t,j}
=a_t+b_t x+c_t x(1-x)+d_t x(1-x)(2x-1),
\qquad x=j/n.
\]

安全区域不再做多余 wave，危险列得到 sparse repair。误差预算因此变成
可调度的计算预算。

### 4.3 active-tail differential identity

下一步原型保留相邻状态

\[
\Delta=L_4-L_3
\]

并把下一 residual 的两个 cross term 合成一个逻辑 FP4 K256 product：

\[
[L_4,\Delta]\,[\Delta,L_3]^\mathsf T.
\]

真实 B200 consumer 在 `batch∈{1,2}`、`cond∈{2,3}` 上通过，batch 1
约 31–33 μs，batch 2 约 52–53 μs。但 standalone producer/pack 约
35.5 μs，会吃掉收益。只有把 scale reduction 和 E2M1 pack 融进 L4
epilogue、完全删除 materialization，才值得上线。尚未完成的 block64
Gluon producer 不能算已有结果。

### 4.4 causal panel 按误差年龄量化

大矩阵计算

\[
H^{(p)}_{ij}=\sum_{k<p}\widehat L_{ik}\widehat L_{jk}.
\]

旧 history 的误差仍有后续 correction，可以用 FP4；当前 panel 和最终
correction 必须使用 E4/FP16/FP32。这比“哪个 dtype 峰值最高”更重要。

## 5. 最重要的 kernel 技术

### 5.1 TMA、TMEM 和 tcgen05

大 tile 使用 TMA 搬运、`tcgen05` FP16/FP8/FP4 MMA、FP32 TMEM
accumulator。关键资源是 TMEM 列数、shared footprint、K tile/stage、
accumulator drain 和 descriptor 复用。

低精度只有在它改变 geometry、带宽或驻留数时才有收益。仅将已加载 FP32
cast 成低精度通常更慢。

### 5.2 PDL 表达依赖

PDL 让 factor、TRSM、update 和 cleanup 在 device 上发布依赖。好的 fusion
删除一次状态写读；过度 fusion 会扩大 live range 和 shared/register，
反而降低 occupancy。

### 5.3 bounded persistent grid

历史上 `n=1024,b=4` 曾启动 152 个带全局 barrier 的 persistent program，
而 Modal 只有 148 SM。前 148 个到 barrier 后，剩余 4 个无法启动，形成
死锁。降到 144 后恢复。

这说明 residency 是 persistent 算法的正确性前提，不只是性能参数。

### 5.4 shape specialization 和静态代码

固定 shape 允许静态 pivot 顺序、固定 tile mapping、`maxnreg`、多矩阵/
program、upper-zero bitmask 和针对 148 SM 的 grid。专用的是计算方法，
不是输出；最终 KernelGuard 没有 output replay 或 workspace cache 命中。

## 6. 失败方向和教训

| 方向 | 结果 | 根因 |
|---|---|---|
| 152-program barrier | benchmark deadlock | 超过 148-SM 同驻留容量 |
| raw-K128 Gluon/TMEM | 本地 172 μs、线上 600 s | 编译/codegen 过大 |
| warp-specialized TF32 dot | `ttg.partition` error | 线上 3.7 lowering 不兼容 |
| TMEM layout compatibility wrapper | import/type error | 3.7 API 参数差异 |
| PTX `.volatile` + `.cv` | ptxas error | modifier 组合非法 |
| standalone FP4 pack | 端到端不快 | materialization 吃掉算术节省 |
| 固定 FP4 scale | residual 失败 | block 动态范围不一致 |
| 盲目换 tile/warp/stage | 多数无收益 | 瓶颈是工作量和 state |
| Aitken/secant/Neumann | 不稳定或更慢 | 未消除主误差模态 |
| 只减少 launch | occupancy 回退 | live range 和资源 cliff |

接近 200 μs 后，普通 tiling 已基本收敛；到 180/150 μs 必须同时减少计算、
状态和编译复杂度。

## 7. 这次线上 partition 错误为什么发生

旧 SHA 已经有一个“3.7.0 禁用 TMA warp specialization”的能力开关，但它
只接到了 Jacobi 路线。case9 的 `_case9_history139_packed_kernel` 仍把
`WARP_SPECIALIZE=True` 传入 JIT helper 内的 `tl.range`/`tl.dot`。

线上 verifier 看到 parent 已 partition，却发现 helper 内某些比较/算术 op
没有 `ttg.partition` 属性，于是拒绝 IR。本地和线上都显示 3.7.0，但实际
wheel 的 verifier revision 不同，所以本地无法复现。

当前 SHA 将 packed、integrated 和 final owner 三个 history reduction
统一接到兼容开关。30 对 cold-L2 A/B：

| mode | median |
|---|---:|
| 原 warp-specialized | 445.344 μs |
| 3.7-safe ordinary pipeline | 477.376 μs |

case9 约慢 7.19%，折算 15-case geomean 约 +0.47%，由 201 μs 投影到约
202 μs。详细记录见
[`notes_case9_triton370_partition_fix_root.md`](../research/notes_case9_triton370_partition_fix_root.md)。

## 8. 验证体系

候选晋升顺序：

1. Python syntax、Triton 3.7 import、fresh cold compile；
2. official correctness 17/17；
3. mini-training validation 8/8；
4. 15 benchmark reconstruction；
5. cold-L2 相邻 A/B 和 CUDA Graph replay；
6. 148-SM persistent 长 replay；
7. online compatibility 模拟；
8. KernelGuard default/strict；
9. 单文件大小和 forbidden-source scan；
10. 真正线上 public + secret benchmark 完成。

当前 SHA 已完成相关本地 gate，并已完成真正的线上 public + secret
benchmark；用户确认最终排行榜 #1。仓库没有保存最终线上逐 shape 时间，
所以报告只记录“线上完整通过和 #1”，不把约 202 μs 的兼容性投影写成
实测。激进 172.097 μs SHA 正是在第十项达到 600 秒限制。

## 9. 已归档的后续研究边界

项目在冠军版本上正式结束，以下内容只作为未来重启时的研究地图，不是当前
待办，也不是可提交候选：

1. **case9 ordinary-pipeline W8/S5 retune**

   冻结后发现 Triton 3.7 兼容修复虽然关闭了 warp specialization，却仍
   沿用原来的 W4/S7 资源点。W8/S5 将 packed/integrated history 的
   shared footprint 从 229,456 B 降到 163,904 B，并消除全部 spills。
   五组双向 A/B 的 pooled ratio 为 0.951447，即 case9 本地快 4.8553%；
   对 15 项 geomean 的投影收益约 0.61 μs。候选已通过完整本地 gate，
   但没有新的线上 public+secret 完成记录，因此只归档、不晋升。详见
   [`notes_current_case9_nonws_w8s5_candidate_root.md`](../research/notes_current_case9_nonws_w8s5_candidate_root.md)。

2. **n=4096 active-tail producer/consumer 融合**

   block64 dynamic-scale FP4 的数学和 consumer 已有硬件证据。下一步必须
   将 scale reduction、pack 和 L4 epilogue 合并，不能再写 standalone pack。

3. **n=16384/32768 原位 Schur/history 融合**

   目标是让 current factor、packed history 和下一 panel correction 在同一
   ownership 下流动，减少完整 state 的 HBM 往返，同时控制编译图。

4. **高 batch 去中间物化和全局同步**

   让 producer 直接写 consumer 的最终 representation，用 panel-local PDL
   handoff 替代 history expand、独立 upper clear 和 device-wide barrier。

150 μs 相对 201 μs 还需约 25% 改善。单 case 的 5–10 μs tuning 不够；
必须少一次完整 wave/Schur、删除完整 packed history，或让一个 epilogue
同时完成 quantize、repair 和发布。

## 10. 最终提交与证据

当前提交：

```text
submission.py
```

不要提交：

```text
research/candidate_compile_safe_rawk128_n128w1_root.py
research/probe_n4096_differential_fp4_pack_gluon64_root.py
```

权威入口：

- 当前 checkpoint：[`../README.md`](../README.md)
- 最终交接清单：[`08_final_handoff.md`](08_final_handoff.md)
- 当前/旧/激进版本边界：[`../research/README.md`](../research/README.md)
- partition 修复：
  [`notes_case9_triton370_partition_fix_root.md`](../research/notes_case9_triton370_partition_fix_root.md)
- 冻结后的 case9 W8/S5 retune：
  [`notes`](../research/notes_current_case9_nonws_w8s5_candidate_root.md)、
  [`candidate`](../research/candidate_current_case9_nonws_w8s5_root.py)
- pre-fix 四组 profile：
  [`0/4/8/12`](../research/results_current_sha00ef_profile_cases0_4_8_12_root_gpu0.txt)、
  [`1/5/9/13`](../research/results_current_sha00ef_profile_cases1_5_9_13_root_gpu1.txt)、
  [`2/6/10/14`](../research/results_current_sha00ef_profile_cases2_6_10_14_root_gpu2.txt)、
  [`3/7/11`](../research/results_current_sha00ef_profile_cases3_7_11_root_gpu3.txt)
- 本地 172.097 μs：
  [`full15 evidence`](../research/results_compile_safe_rawk128_n128w1_full15_exclusive_r40_root_gpu0.txt)
- 该激进版的
  [`17/17`](../research/results_compile_safe_rawk128_n128w1_official17_root_gpu2.txt)、
  [`8/8`](../research/results_compile_safe_rawk128_n128w1_validation8_root_gpu3.txt)、
  [`KernelGuard default`](../research/results_compile_safe_rawk128_n128w1_kernelguard_default_root.json)、
  [`strict`](../research/results_compile_safe_rawk128_n128w1_kernelguard_strict_root.json)

## 11. 技术重要性排序

1. 删除完整 wave/Gram 和无效 tail；
2. 按误差年龄设计混合精度 representation；
3. 删除中间 state，融合 producer/consumer；
4. 按 shape/batch 选择不同数学路线；
5. PDL/persistent 缩短依赖链和复用状态；
6. TMA/TMEM/tcgen05 资源优化；
7. 静态 leaf、register cap 和 task mapping；
8. 普通 block/stage/warp 微调。

后续如果一个想法只改变第 8 项，却增加编译风险或 state 写读，优先级很低；
如果能改变前 3 项，即使实现困难，也值得继续。

本项目已在 SHA `59e2…` 和排行榜 #1 状态冻结。除非重新开始一轮完整的
本地与线上验证，不再修改根目录 submission。
