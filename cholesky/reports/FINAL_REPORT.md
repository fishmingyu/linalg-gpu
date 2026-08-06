# Batched Dense Cholesky 最终报告

状态日期：2026-07-30

项目状态：比赛结束，排行榜 #1，生产提交冻结

权威范围：本文件统一最终提交、证据边界、技术路线和归档结论

## 1. 最终结论

唯一推荐提交是根目录
[`submission.py`](../submission.py)：

```text
SHA-256  59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560
size     999,456 bytes
format   one Python source file
output   CUDA FP32 lower-triangular Cholesky factor
online   accepted; leaderboard #1（用户确认）
```

`submission_e2e.py` 与它 byte-identical，但正式提交只需要
`submission.py`。不要用 `research/` 中的任何候选替换它。

最终线上 run 已完整结束并取得 #1；仓库没有保存该 run 的逐 shape 时间或
精确 geomean。因此本报告不把任何本地投影写成最终线上成绩。

### 1.1 性能数字应该怎样读

| artifact | 数字 | 证据类型 | 最终决策 |
|---|---:|---|---|
| 当前 `59e2…` | 排行榜 #1 | 线上完整通过，用户确认 | 唯一提交 |
| 旧 `00ef…` | 约 201 μs | 历史线上实测 | 当前 verifier 不兼容 |
| 历史完整 sweep | 185.478 μs mean | 本地 15 项 CUDA event | 旧快照定位用 |
| 历史归一化值 | 约 184.11 μs | 相邻 A/B 投影 | 不是线上成绩 |
| W8/S5 `c6ba…` | case9 快 4.8553% | 本地双向 A/B | 未重新上线 |
| raw-K128 `8773…` | 172.097 μs | 本地完整 15 项 | 线上 600 s timeout |

这里最重要的边界是：

- `#1` 是最终线上结论；
- `201 μs` 属于旧 SHA；
- `184.11 μs` 是旧本地 sweep 的归一化投影；
- `172.097 μs` 是无法在线上完成编译/benchmark 的激进候选；
- 最终 SHA 的精确线上 geomean 未保存在仓库。

## 2. 问题与硬约束

输入是 `batch × n × n` 的 CUDA FP32 SPD 矩阵，输出必须是同 shape、
同 device 的 FP32 下三角矩阵 \(L\)，对角线严格为正，并满足

\[
A \approx LL^\mathsf{T}.
\]

checker 不要求和某个库逐元素相同，而是检查：

- shape、dtype、device；
- 全部有限；
- 上三角为零的下三角结构；
- 正对角线；
- 对原始 FP32 输入的 reconstruction residual。

项目同时满足以下工程约束：

- 单文件，十进制大小小于 1,000,000 bytes；
- 线上 B200 为 148 SM，Triton 3.7 系列；
- 不创建另一条 CUDA execution queue；
- evaluator 使用 CUDA Graph replay，kernel 依赖使用 PDL；
- 不重放、查表或保存 benchmark 输出；
- 不携带预编译 CUBIN；
- KernelGuard default/strict 零命中；
- official correctness、mini-training validation、15 项 reconstruction
  和真正线上完成都是发布 gate。

实现会复用 scratch allocation，但不复用输入相关结果；计数器和中间状态在
读取前由当前调用产生或重置。最终判断以两档 KernelGuard 的零命中结果为准。

## 3. 15 个 benchmark 与生产算法

| # | batch | n | 生产算法族 |
|---:|---:|---:|---|
| 0 | 4096 | 32 | 多矩阵/program 的静态寄存器 POTRF |
| 1 | 1024 | 64 | 单 warp NVVM/PTX POTRF |
| 2 | 256 | 128 | 静态递归 leaf 与局部 inverse |
| 3 | 64 | 256 | 固定 64-block PDL DAG |
| 4 | 16 | 512 | 128-panel factor/TRSM/update |
| 5 | 640 | 512 | 高 batch blocked32 wavefront |
| 6 | 4 | 1024 | 144-program bounded persistent Jacobi |
| 7 | 60 | 1024 | polynomial persistent wavefront |
| 8 | 2 | 2048 | relaxed persistent Jacobi + active tail |
| 9 | 8 | 2048 | left-looking history/owner/TRSM pipeline |
| 10 | 1 | 4096 | packed-FP16/E4 waves + sparse tail |
| 11 | 2 | 4096 | batch-2 raw descriptor wave 路线 |
| 12 | 1 | 8192 | mixed E4/FP4 causal correction |
| 13 | 1 | 16384 | FP4 old history + E4 local correction |
| 14 | 1 | 32768 | fixed-scale raw FP4 causal panels |

这不是一个通用 kernel 的十五组参数，而是四种算法域：

1. 小矩阵完全静态化；
2. 中等矩阵变成 factor/TRSM/update 的 PDL DAG；
3. 中大矩阵用有限 Jacobi wave 删除精确顺序工作；
4. 超大矩阵用 causal panel 和低精度历史压缩 Schur 工作。

## 4. 核心数学

### 4.1 分块 Cholesky 与局部 inverse

对

\[
A =
\begin{bmatrix}
A_{00} & A_{10}^\mathsf T\\
A_{10} & A_{11}
\end{bmatrix},
\]

标准关系为

\[
L_{00}=\operatorname{chol}(A_{00}),\qquad
L_{10}=A_{10}L_{00}^{-\mathsf T},
\]

\[
A'_{11}=A_{11}-L_{10}L_{10}^{\mathsf T}.
\]

实现只对 32、64 或 128 的局部三角块构造 inverse，让多个 trailing tile
把 TRSM 转成可复用的 tensor-core GEMM。它不是全矩阵求逆；pivot、root 和
敏感 correction 保持更高精度。

### 4.2 有限 Jacobi wave

中大矩阵先构造近似 factor，再计算

\[
R^{(t)}=A-L^{(t)}L^{(t)\mathsf T},
\]

\[
L^{(t+1)}_{ij}
=L^{(t)}_{ij}
+\alpha_{t,ij}\frac{R^{(t)}_{ij}}{L^{(t)}_{jj}}.
\]

步长按 iteration、列位置和 diagonal 拟合。目标不是无限迭代收敛，而是在
固定 wave 预算内通过 property checker。真正的工作量突破包括：

- 完整 wave 逐步减少；
- 最后只计算高风险 active tail；
- 相邻 wave 复用 history；
- 最终 wave 直接写输出，不再物化下一张完整 state。

### 4.3 Causal panel

超大矩阵按 panel 构造

\[
H^{(p)}_{ij}
=\sum_{k<p}\widehat L_{ik}\widehat L_{jk},
\qquad
S^{(p)}=A^{(p)}-H^{(p)}.
\]

旧 history 仍有后续 correction 吸收误差，因此可以压到 FP8/FP4；当前
panel、pivot 和最后 correction 必须使用更高精度。低精度是按误差年龄
分配，而不是整张矩阵统一降精度。

## 5. 精度阶梯

| 角色 | 主要精度 | 原因 |
|---|---|---|
| 输入、输出、accumulator | FP32 | ABI 与 residual |
| pivot、root、最终 repair | FP32 / TF32x3 | 误差不可再吸收 |
| 普通 dense Schur | TF32 | 主力吞吐 |
| transient factor / solve | FP16 或 BF16 | 几何与带宽收益 |
| 较近 causal history | E4M3 FP8 | 动态范围与吞吐平衡 |
| 很旧 history | E2M1 FP4 | 后续 correction 可吸收 |

各尺寸的实际选择：

- `n=8192`：G0 后部使用 FP4，G1/G2 保持 E4；
- `n=16384`：FP4 负责旧 global history，E4 修正当前 panel；
- `n=32768`：固定 `2^-10` raw FP4 是主 history representation；
- `n=4096` differential FP4 active-tail 只停留在研究原型。

经验上，低精度只有在改变 tile geometry、HBM 流量、TMEM 宽度或 residency
时才有端到端价值。把已加载的 FP32 临时 cast 到 FP4 通常不会更快。

## 6. 核心 kernel 技术

### 6.1 静态 leaf

`n=32/64/128` 把 pivot 顺序、mask、inverse 阶数和寄存器生命周期写死。
这些 case 的主要敌人是 launch、索引和 register scheduling，而不是
浮点峰值。

### 6.2 PDL DAG

PDL 表达 factor owner、TRSM、trailing update 和 cleanup 的依赖。有效
fusion 的目标是删除一次状态写读或重复 pack；只减少一次 launch、却扩大
live range 和 shared footprint 的融合往往更慢。

### 6.3 TMA、TMEM 与 `tcgen05`

大 tile 使用：

- TMA / TensorMap 搬运；
- mbarrier producer-consumer pipeline；
- TMEM FP32 accumulator；
- `tcgen05` FP16、FP8 和 FP4 MMA；
- 固定 descriptor、task mapping 和 accumulator drain。

资源优化必须同时考虑 shared memory、register、spill、TMEM columns 和
实际 CTA residency；这些资源是离散台阶，不是连续旋钮。

### 6.4 Bounded persistent grid

历史版本在 `n=1024,batch=4` 启动 152 个带全局 barrier 的 persistent
program，而 Modal B200 只有 148 SM。前 148 个 program 等待尚未启动的
四个 program，形成死锁。最终 persistent grid 必须低于可证明的同驻留
上限，并为 PDL dependent 留出余量。

## 7. 加速历程

优化顺序大致如下：

1. 用自有 Triton/PTX 路线替换 `torch.linalg.cholesky_ex`；
2. 将小矩阵 factor 静态化并常驻寄存器；
3. 把中等矩阵改为固定 PDL DAG；
4. 用局部 inverse 把多个 TRSM 转成可复用 GEMM；
5. 用有限 Jacobi wave 替代完整 blocked factorization；
6. 删除完整末尾 wave，只保留 active tail；
7. 对 causal history 引入 FP8/FP4；
8. 融合 producer/consumer，删除中间 state 和重复 pack；
9. 针对 148-SM residency、Triton 3.7 verifier 和线上编译体积硬化；
10. 冻结能够真正完成 public+secret benchmark 的冠军 SHA。

收益优先级非常稳定：

```text
删除完整数学阶段
  > 改变 history representation
  > 删除中间物化/HBM 往返
  > 改变 shape-specific 算法
  > 缩短依赖链
  > TMA/TMEM geometry
  > 普通 warp/stage/tile 微调
```

## 8. 最重要的失败路线

| 路线 | 结果 | 结论 |
|---|---|---|
| 152-program global barrier | benchmark deadlock | residency 是正确性条件 |
| raw-K128 Gluon/TMEM | 本地 172.097 μs，线上 600 s | 编译成本属于端到端成本 |
| warp-specialized case9 dot | `ttg.partition` verifier error | 线上 wheel revision 必须 gate |
| TMEM compatibility wrapper | import/signature error | 实验 API 不能靠猜测兼容 |
| PTX `.volatile` + `.cv` | ptxas 拒绝 | modifier 组合必须按线上工具链验证 |
| standalone FP4 pack | 算术快但整体慢 | pack 必须融进 producer epilogue |
| 固定 FP4 scale | residual 失败 | block 动态范围不能忽略 |
| 盲目扩大 fusion | occupancy/spill 回退 | fusion 必须删除状态 |
| 只微调 tile/warp/stage | 多数在噪声内 | 后期瓶颈已不是普通 tiling |

### 8.1 冻结后的 case9 W8/S5

Triton 3.7 兼容修复关闭 warp specialization 后，原 W4/S7 配置产生
72/106 B spills。研究候选改为 W8/S5：

```text
file    research/candidate_current_case9_nonws_w8s5_root.py
SHA-256 c6ba01b431d93c60eb2f1d778d5c2c6dc4664f1a51f042a41e8388191252cfb7
size    999,502 bytes
```

- shared memory：229,456 B 降到 163,904 B；
- packed/integrated history：spills 降到零；
- 五组双向 A/B pooled ratio：`0.951447`；
- case9 本地快 4.8553%；
- 对 15 项 geomean 的投影收益约 0.61 μs。

它通过本地 bitwise、multi-seed、长 replay、17/17、8/8、15/15、
Triton 3.7 fresh-cache 和 KernelGuard，但没有完成新的线上
public+secret benchmark，所以未替换冠军文件。

### 8.2 最后的 high-batch 同步诊断

取消 history 的 early PDL release、保留全部计算与 counter 后，双向
真 4-GiB A/B 回退 18.24–23.26 μs，即慢约 4.53–5.73%。这证明 per-matrix
history/owner overlap 是 case9 的真实收益，不能用 grid-completion
handoff 简单替代。

随后尝试让每个矩阵最后一个 history CTA 直接执行 owner：

- 直接提前释放 tail 的原型出现 NaN，暴露了全局 PDL 发布与 per-matrix
  readiness 之间的边界；
- 禁止提前发布、等待整个 primary grid 完成的诊断可 bitwise 通过；
- 但时间由 403.840 μs 回退到 676.984 μs。

该原型没有晋升，也没有修改冠军文件。项目在此停止继续优化。

## 9. 验证与发布门禁

候选晋升顺序为：

1. Python syntax、Triton 3.7 import 和 fresh cold compile；
2. official correctness 17/17；
3. mini-training validation 8/8；
4. 15 个 leaderboard shape reconstruction；
5. cold-L2 相邻、交替顺序 A/B；
6. CUDA Graph 长 replay；
7. 148-SM residency 审计；
8. KernelGuard default/strict；
9. 单文件大小和 source scan；
10. 真正线上 public+secret benchmark 完成。

只通过前九项仍不是生产版本。raw-K128 172.097 μs 候选正是在第十项失败。

当前冠军文件的已保存证据：

- Triton 3.7 fresh-cache correctness：17/17；
- mini-training：8/8；
- benchmark reconstruction：15/15；
- KernelGuard default/strict：valid，零命中；
- 单文件大小：999,456 bytes；
- 线上 benchmark 完整结束；
- 用户确认排行榜 #1。

### 9.1 关键证据入口

- case9 Triton 3.7 兼容修复：
  [`notes_case9_triton370_partition_fix_root.md`](../research/notes_case9_triton370_partition_fix_root.md)；
- W8/S5 本地候选：
  [`notes_current_case9_nonws_w8s5_candidate_root.md`](../research/notes_current_case9_nonws_w8s5_candidate_root.md)；
- raw-K128 本地 172.097 μs：
  [`full15`](../research/results_compile_safe_rawk128_n128w1_full15_exclusive_r40_root_gpu0.txt)、
  [`17/17`](../research/results_compile_safe_rawk128_n128w1_official17_root_gpu2.txt)、
  [`8/8`](../research/results_compile_safe_rawk128_n128w1_validation8_root_gpu3.txt)；
- raw-K128 KernelGuard：
  [`default`](../research/results_compile_safe_rawk128_n128w1_kernelguard_default_root.json)、
  [`strict`](../research/results_compile_safe_rawk128_n128w1_kernelguard_strict_root.json)；
- 最终保留 artifact 总索引：
  [`research/README.md`](../research/README.md)。

## 10. 合规性说明

最终文件：

- 不调用 `torch.linalg` 或其他库 Cholesky；
- 不创建另一条 CUDA execution queue；
- 不保存、查表或重放输入对应的 factor；
- 不按 seed 返回预制输出；
- 不包含预编译 CUBIN；
- shape specialization 只选择算法和 kernel geometry；
- `_IA*` 是压缩的静态 PTX/NVVM 计算源码，不是输入或输出数据；
- 输出始终由当前输入计算得到；
- 通过 KernelGuard default/strict。

CUDA Graph 是 evaluator 的合法 replay 机制；PDL 是同一执行链上的硬件依赖，
二者都不代表另建 execution queue。

## 11. 仓库与阅读地图

### 11.1 生产入口

- [`../submission.py`](../submission.py)：唯一提交；
- [`08_final_handoff.md`](08_final_handoff.md)：哈希、大小和交接清单；
- [`../README.md`](../README.md)：仓库入口。

### 11.2 技术附录

- [`01_math.md`](01_math.md)：数学算法；
- [`02_kernel_optimization.md`](02_kernel_optimization.md)：逐 shape kernel；
- [`03_fp4_research.md`](03_fp4_research.md)：FP4 路线；
- [`06_dispatch_and_validity.md`](06_dispatch_and_validity.md)：分发和适用边界；
- [`07_precision_ladder.md`](07_precision_ladder.md)：完整精度阶梯。

### 11.3 历史与研究

- [`00_overview.md`](00_overview.md)：较长的项目叙事；
- [`04_optimization_history.md`](04_optimization_history.md)：checkpoint 历程；
- [`05_research_map.md`](05_research_map.md)：全量 research 导航；
- [`../research/README.md`](../research/README.md)：保留候选和证据。

附录中的“当前”、SHA 和时间可能属于较早快照。发生冲突时，按以下优先级：

```text
FINAL_REPORT.md
  > 08_final_handoff.md
  > 根目录 README.md
  > 00_overview.md
  > 其余技术/历史附录
```

## 12. 项目结语

这次工作的核心不是把标准 Cholesky 原样翻译成 Triton，而是把数学工作量、
误差预算、数据 representation、依赖图和 Blackwell 资源共同设计：

- 小矩阵删除通用性；
- 中等矩阵删除 host-visible 顺序；
- 中大矩阵删除完整 wave；
- 超大矩阵压缩旧 history；
- 所有尺寸都优先删除中间 state；
- 最终以线上可编译、可驻留、可验证为准。

项目以 SHA `59e277…4560`、单文件 999,456 bytes、线上完整通过和
排行榜 #1 的状态结束。
