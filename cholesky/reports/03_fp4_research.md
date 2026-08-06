# FP4 研究、生产路径与边界

> 状态说明（2026-07-29）：本篇记录 FP4 技术主线。最终项目结论以
> [`FINAL_REPORT.md`](FINAL_REPORT.md) 为准；n=4096 differential
> consumer 和未完成 producer 的历史上下文见
> [`00_overview.md`](00_overview.md)。

## 1. 先澄清：FP4 是内部计算格式，不是输出格式

当前 ABI 始终返回 FP32 lower-triangular \(L\)。FP4 用于压缩历史因子和
执行 Gram MMA：

\[
G_{ij}=\sum_k \widehat L_{ik}\widehat L_{jk}.
\]

FP4 accumulator 位于 FP32 TMEM，root、recurrence、最终 factor 和输出
也会在 FP16/E4/FP32 间按阶段提升。因而“FP4 Cholesky”不意味着用 4 bit
存最终 \(L\)，而是让最昂贵的历史乘法尽可能使用 FP4，同时用更高精度
守住 diagonal、局部历史与最终 correction。

## 2. 本项目中的低精度格式

| 名称 | 数据 | scale | 研究/生产用途 |
|---|---|---|---|
| E4M3 / E4 | FP8 E4M3 | 常用固定 ×64 | 最近历史、局部 Gram、n=8192 G1/G2 |
| fixed E2M1 | 两个 FP4 值/byte | 所有 group 共用 \(2^e\) | 当前 n=8192/16384/32768 |
| MXFP4 | E2M1 | 每 32 个 K 值一个 UE8M0 power-of-two scale | Blackwell native block-scaled MMA；生产使用其固定-scale 特例 |
| NVFP4 模型 | E2M1 | 每 16 个值一个正 E4M3/UE4M3 scale | 研究 oracle/原型，未上线 |

对 scale \(s\)，基本量化是

\[
q=Q_{\mathrm{E2M1}}(x/s),
\qquad
\widehat x=sq.
\]

乘法实际计算

\[
\widehat G=
\sum_g
s^{(L)}_g s^{(R)}_g
Q(L_g/s^{(L)}_g)
Q(R_g/s^{(R)}_g)^\mathsf T.
\]

E2M1 只有极少的幅度级，量化误差高度相关；scale 能避免溢出/下溢，却不能
恢复 group 内丢失的相关性。

## 3. 为什么 Cholesky 的 FP4 比普通 GEMM 难

### 3.1 误差递归进入后续 panel

设第 \(p\) 个 panel 产生误差 \(E_p\)。它会在所有后续历史乘法中出现：

\[
(L+E_p)(L+E_p)^\mathsf T
=LL^\mathsf T+LE_p^\mathsf T+E_pL^\mathsf T+E_pE_p^\mathsf T.
\]

所以一次 isolated trailing update 通过，并不能推出递归 panel 路径通过。
n=8192 的单 update FP8 oracle 可以 scaled 13.4/20，但实际 all-FP8 causal
factorization 的相对残差约 0.0360，超过 0.01953125 门槛。

### 3.2 diagonal/root outlier 会污染小值

一组值中 diagonal/root 往往远大于附近 off-diagonal。动态 group scale
若把 root 包进去，会为了容纳 outlier 而放大 scale，使同组的小相关值量化
为零。n=16384 的 NVFP4 group-16 试验因此比固定 `2^-9` 更差。

### 3.3 最后一轮没有吸收误差的机会

早期 FP4 wave 的误差有机会被之后的 E4/FP16 wave 修正；最终 G2 直接决定
输出，不能期待“下一轮”吸收误差。这解释了 n=8192 G0 可大面积 FP4，而
G2 即使只把最后 12.5% 输出列改为 FP4 也无法通过。

### 3.4 算术吞吐不是 end-to-end ceiling

低精度 stage 还包含：

- FP4/E4 pack；
- scale 生成和搬运；
- TMA descriptor/mbarrier；
- principal correction；
- root/recurrence；
- FP16/FP32 state commit；
- 下一 panel 的 repack；
- lower output 与 strict-upper clear。

n=16384 的同 kernel profile 显示，15/16 可删除的 FP8 MMA 只占约
198.52 µs，而 principal repair、输出、转换、repack 和 launch floor
约 566.65 µs。即使 FP4 MMA 理论快 2×，完整 case ceiling 也只有约 4.18%。

## 4. 当前 n=8192：E4/FP4 分段 G0

生产入口是 `_n8192_state_elided_cholesky_gpu0`。

### 4.1 Q0 双格式 pack

`_pack_q0_mixed_single_gpu0` 先构造

\[
Q0_{ij}=
\begin{cases}
A_{ij}/\sqrt{A_{jj}r(j/n)}, & i>j,\\
0, & i\le j,
\end{cases}
\]

其中当前 root curve 为

\[
r(x)=2.198625+(0.515125-2.198625)x
-0.010625x(1-x).
\]

同一 kernel 同时写：

- E4M3：`Q0 * 64`；
- E2M1：`Q0 * 256` 后两个 nibble 合一 byte；
- scale byte `119`，即 \(2^{-8}\)。

融合 pack 的 standalone 试验没有显示正的 FP4 准备成本；一版 fused
E4+FP4 pack 甚至比 E4-only median 快 6.144 µs。这个结果反映具体编译
调度，不能解释成“额外 store 物理上免费”，但足以说明 pack 不是该路径的
首要阻碍。证据见
[`notes_n8192_p1024_fused_e4_fp4_pack_gpu1.md`](../research/notes_n8192_p1024_fused_e4_fp4_pack_gpu1.md)。

### 4.2 G0 的 cut=2304

`_causal_raw_e4_mixed_single_g0_gpu0` 按输出 column block 选择格式：

```text
column block 0..17   -> full causal E4
column block 18..63  -> full causal fixed-E2M1
```

每块 128 列，所以 cut 是 \(18\times128=2304\)。FP4 覆盖输出列
`[2304,8192)`，即 71.875%。这里切的是“输出列”，不是简单切掉一段 K；
晚列使用完整 causal FP4 history。

混合 raw kernel：

- 三个 32-KiB shared stage；
- producer/consumer mbarrier pipeline；
- E4 使用 `tcgen05.mma.kind::f8f6f4`；
- FP4 使用 `tcgen05.mma.kind::mxf4.block_scale.block32`；
- FP32 TMEM accumulator；
- 四个稳定 32-column TMEM load 在寄存器中 join 成两个 64-column
  epilogue。

### 4.3 state elision

当前 recurrence 不保存完整 FP16 X1：

```text
Q0 -> mixed G0 -> direct E4 Q1
Q1 -> E4 G1 -> E4 Q2 + FP16 precombined P
Q2 -> E4 G2 + P -> FP32 output
```

G1 的当前参数包括：

\[
b_1(x)=0.9475(1-0.075(x-0.5)),
\]

G2 blending 使用

\[
w_2(x)=0.54375(1+0.0955(x-0.5)),
\qquad m_2=-0.0778125.
\]

删除完整 FP16 X1 曾减少约 128 MiB 的 write+read，完整 n=8192 路线约改善
2.13%。但 state elision 也改变了数学语义：不能把另一个 dual-commit
oracle 的 G0 直接替换进来。详细差异见
[`notes_n8192_cut2304_state_semantics_gpu2.md`](../research/notes_n8192_cut2304_state_semantics_gpu2.md)。

### 4.4 为什么 G1/G2 仍是 E4

G2 FP4 cutoff 的联合 minimax 结果：

| G2 cut | FP4 输出列比例 | worst scaled residual |
|---:|---:|---:|
| 8192 | 0% | 19.8151 |
| 7168 | 12.5% | 21.0473 |
| 6144 | 25% | 23.7211 |
| 5120 | 37.5% | 26.2030 |
| 4096 | 50% | 28.7264 |
| 3072 | 62.5% | 31.1911 |

独立 scale、Gram gain 和 recurrence damping 都不能修复。结论是保持
full E4 G2。见
[`notes_n8192_state_elision_g2_fp4_boundary_gpu2.md`](../research/notes_n8192_state_elision_g2_fp4_boundary_gpu2.md)。

### 4.5 cut=1792 的状态

state-elided scalar oracle 在 8 个 hard seeds 上找到 cut=1792 的 minimax
worst 19.8151；cut=1536 为 19.8844，已经越过内部 19.85 研究门槛。
cut=1792 会把 FP4 比例从 71.875% 提到 78.125%。

但当前 `submission.py` 仍是 native-gated 的 cut=2304。cut=1792 是明确的
下一研究点，不应在没有完整 native state、graph、15-case 和独立 seed gate
时写成已上线结论。见
[`notes_n8192_state_elision_cut_boundary_gpu2.md`](../research/notes_n8192_state_elision_cut_boundary_gpu2.md)。

## 5. 当前 n=16384：FP4 老历史 + E4 局部修正

生产入口是 `_n16384_onewave_dual_route`，将矩阵分为四个 4096-column
panel。

### 5.1 每个 panel 的两阶段数据流

第一阶段：

- 读取固定 `2^-9` E2M1 的已完成历史；
- 生成当前近似 factor；
- 同时写下一轮 FP4 与 E4 representation；
- 当前 transient factor 多数使用 FP16。

第二阶段：

- 用 E4M3 计算当前 4096-column local Gram；
- 应用 local step；
- 输出 FP32 lower；
- 更新供下一 panel 使用的 FP4/E4 state。

四个 panel 的当前 local steps 为

```text
0.91, 0.91, 0.83, 0.78
```

root 使用带二次项的全局曲线、panel bias、delta 与 internal bend。这个组合
说明 FP4 只负责较平滑的老历史，精度敏感的当前 panel 仍由 E4 修正。

### 5.2 single-column three-stage kernel

当前 `_raw_e4m3_singlecol_three_stage_gpu0` 每 CTA 计算一个 128-column
local product：

| 资源 | 当前值 |
|---|---:|
| shared | 98,368 B |
| TMEM | 128 columns |
| registers | 128 |
| warps | 8 |
| pipeline | 3 stages |
| epilogue | 2 × 64 columns |

旧 dual-column 路径使用 TMEM256。允许双驻留时出现跨 shape/graph 的间歇
损坏，强制单驻留又更慢。TMEM128 版本能安全双驻留，完整目标相邻 A/B
约从 1120.459 降到 1011.618 µs，改善 9.714%。见
[`notes_n16384_local_e4_singlecol_three_stage_gpu0.md`](../research/notes_n16384_local_e4_singlecol_three_stage_gpu0.md)。

### 5.3 为什么动态 MXFP4 没有帮助

对 4,202,496 个有效 lower row/group，动态 block32 scale exponent 分布为：

| exponent | 比例 |
|---:|---:|
| -9 | 92.327% |
| -8 | 4.064% |
| -10 | 3.219% |
| -1 | 0.390% |

`-1` 基本是每行含 planted diagonal root 的 group，且 diagonal pack 不进入
后续 Gram。固定 `2^-9` 已匹配 92% 以上有效 group。相同 MMA 数下：

```text
fixed 2^-9            relative residual 0.0671
dynamic UE8M0 block32 relative residual 0.0672
```

动态 pack+history 的探针还从约 1.96 ms 增到 3.66 ms。更重要的是，即使把
已完成历史全换成 BF16，最佳仍约 0.0458，高于 0.0390625；瓶颈已经是
local panel solve，不是 scale。见
[`notes_n16384_dynamic_fp4_scaling.md`](../research/notes_n16384_dynamic_fp4_scaling.md)。

### 5.4 为什么窄高精度 repair 不经济

固定 E2M1 local K=1024 的 residual 为 0.0402675。首段替换结果：

| repair | 最小通过附近 |
|---|---:|
| E4M3 prefix | 864/1024 K 才约 0.0384486 |
| exact prefix | 768/1024 K 才约 0.0384471 |
| 目标中的“窄 repair” | K≤256 全部不通过 |

因此需要 84.375% FP8 或 75% exact，不再是窄桥。混合 pipeline 和双份
representation 的成本会吃掉 FP4 算力收益。见
[`notes_n16384_local_fp4_narrow_correction.md`](../research/notes_n16384_local_fp4_narrow_correction.md)。

## 6. 当前 n=32768：固定 `2^-10` raw MXFP4

生产入口是 `_n32768_split_fixed10`。

### 6.1 schedule

当前五段为

```text
start     width
0         2048
2048      3584
5632      4352
9984      4352
14336    18432
```

所有历史使用固定 E2M1 scale \(2^{-10}\)。第一段：

- 64×64 tiles；
- root scale 6.0；
- intra-panel fraction 1.0；
- 同时生成 FP32 factor 与 packed FP4。

三个普通 raw panel 的 root line 为：

```text
(base, slope)
(7.650, -4.50)
(7.225, -4.25)
(6.800, -4.00)
```

terminal 使用 32-knot piecewise root curve 和距离系数 `-0.024`。

### 6.2 raw producer/consumer pipeline

普通与 terminal kernel 使用：

- 三阶段 TMA；
- 98,368 B shared；
- 8 warps；
- 128 registers；
- FP32 TMEM256 accumulator；
- 固定 scale 直接灌入 TMEM scale 区，省去动态 scale 生成/加载；
- PDL 串接下一 panel。

terminal 的 pair248 mapping 让一个 CTA 复用左 history 并产生两个连续
112/136-ish 有效列窗口，总体按 248 列覆盖。相比更窄 terminal，CTA 数和
resident wave 显著下降，且 terminal 不再 pack 无后继消费者的 FP4 历史。

### 6.3 数值与性能

hybrid5 候选在 32 个 fresh dense seeds 上 32/32 通过，最坏 scaled
19.6854；1,000 轮双输入 graph replay bitwise stable。独立 case14
cold-L2 A/B：

```text
旧 7×2048 + 18432    2882.223 µs
hybrid5              2780.616 µs
改善                   3.53%
```

详见
[`notes_n32768_hybrid5_3584_fixed10_gpu0.md`](../research/notes_n32768_hybrid5_3584_fixed10_gpu0.md)
和
[`notes_n32768_hybrid5_frozen_gate_gpu1.md`](../research/notes_n32768_hybrid5_frozen_gate_gpu1.md)。

### 6.4 结构化输入不是该 FP4 路径的能力

独立 audit 中，n=32768 的 spectrum、diagonal、lowrank、rowscale、
tridiagonal 均没有被这条 dense FP4 路径正确解决；候选与旧 production
只是保持 fail/pass status parity。当前大尺寸 throughput shortcut 也不会
为这些输入提供通用结构化修复。官方 correctness 集合没有这些 n=32768
结构化 case，因此不能把 hybrid5 描述为通用 n=32768 Cholesky；未来若要
支持，必须先加入安全的大尺寸输入分发或独立 fallback。

### 6.5 one-ordinary superpanel 与 sparse-E4 修正

最新研究尝试把三个 ordinary FP4 panel 合并成一个 12288-column
superpanel：

```text
2048, 12288, 18432
```

work model 预测它可删除 64.04% ordinary program-K256，完整路线理论上从
2806.911 降到 2277.662 µs，ceiling 为 18.855%。但只靠更强 history
representation 仍不能补回 superpanel 内被省略的 Schur 工作：

```text
E4M3 history best      scaled 24.120
FP16 history upper bound      24.111
```

这证明误差来自省掉的 intra-superpanel 数学，不是 FP4 scale。

后续 math oracle 只对 `[6528,14336)` 做 causal sparse-E4 Schur 修正，并让
左 operand 在 E4M3 量化后取 scalar top-2-of-4，最终达到 scaled 19.381。
B200 的 `tcgen05.mma.sp.kind::f8f6f4` 真实支持该算子，但 10,675 个
128×128 输出 tile 的三阶段 raw kernel median 为 1306.752 µs。完整估算：

```text
one-ordinary base          2277.662 µs
sparse-E4 correction      +1306.752 µs
total                      3584.414 µs
current production         2806.911 µs
```

候选比当前慢约 27.7%，因此已拒绝。唯一值得保留的后续假设是把修正代数地
融合进 ordinary panel、直接复用已驻留 history；单独再读一次完整 Gram、
只调 stage 或 occupancy 都不可能追回约 5× 的差距。见
[`notes_n32768_sparse_e4_late_schur_gpu2.md`](../research/notes_n32768_sparse_e4_late_schur_gpu2.md)
和
[`notes_large_panel_schedule_onepass_gpu2.md`](../research/notes_large_panel_schedule_onepass_gpu2.md)。

## 7. NVFP4 研究结论

本项目的 NVFP4 模型使用：

- E2M1 data；
- 每 16 个连续 K 值一个正 E4M3/UE4M3 scale；
- scale 近似 `amax/6` 并量化。

### 7.1 n=8192 large update

单个 split=4096 oracle：

- FP8 固定 scale 64 不 repair 即通过 scaled 13.4；
- NVFP4 无 repair 的 update relative 为 0.0598，Schur 非 SPD；
- 即使 87.5% exact/top-error repair 仍约 0.0214，超过 0.01953125。

所以 NVFP4 对 large history update 已关闭。FP8 的 isolated oracle 虽好，
递归 causal 路径仍需要 86% BF16 prefix 才通过，而且比生产慢。

### 7.2 n=16384 local update

动态 group16 NVFP4 的完整 shifted-local oracle：

- 无 repair：0.04180；
- first FP8 K768：0.03911；
- first exact K768：0.03900 左右；
- 需要 75% exact 或接近 100% FP8 才有极薄余量。

实际 fixed-FP4 16 个 W1024 panel 比 FP8 8 个 W2048 panel 慢 52.8%，说明
现有 lowering 没把名义 FP4 吞吐变成组件收益。完整分析见
[`notes_lowprecision_big_update_fp8_nvfp4_gpu2.md`](../research/notes_lowprecision_big_update_fp8_nvfp4_gpu2.md)。

### 7.3 n=32768 NVFP4 tail bridge

math oracle 找到一个能通过的 20480-tail 构造：

- 10 个 2048×2048 diagonal-block TF32 correction；
- 一个 128×128 prefix correction；
- 共 1361 个 bridge CTA；
- 8 个 dense seeds 最坏 scaled 19.3738。

真实 Triton 路线也通过 4 个 seed，但耗时：

```text
production fixed-FP4 route  3184 µs
NVFP4 + TF32 bridge        12044 µs
```

其中高层 `tl.dot_scaled` NVFP4 panel 本身约 9.8 ms；即使 bridge 免费也无法
接近生产。见
[`notes_n32768_nvf4_tail20480_subset_gpu2.md`](../research/notes_n32768_nvf4_tail20480_subset_gpu2.md)
和
[`notes_n32768_nvf4_tail20480_triton_bridge_gpu2.md`](../research/notes_n32768_nvf4_tail20480_triton_bridge_gpu2.md)。

## 8. FP4 相关方向状态表

| 方向 | 数值 | 真实 kernel | 状态 |
|---|---|---|---|
| n=8192 G0 cut2304，E4 early/FP4 late | 通过多 seed | 当前约 468 µs | 已上线 |
| n=8192 state-elided cut1792 | scalar minimax 通过 19.85 gate | 尚未完成当前同级 native gate | 研究 |
| n=8192 G2 末 12.5% FP4 | worst 21.05 | 无需继续 | 关闭 |
| n=8192 NVFP4 large update | >87.5% repair 仍失败 | 不经济 | 关闭 |
| n=16384 fixed `2^-9` old history + E4 local | 通过 | 当前 single-column three-stage | 已上线 |
| n=16384 dynamic MXFP4 block32 | 无精度改善 | 约 1.9× 慢 | 关闭 |
| n=16384 local FP4 + narrow repair | K≤256 失败 | 混合成本过高 | 关闭 |
| n=16384 two-step FP4+FP8 | oracle 可过 | 3.202 ms vs 1.529 ms | 关闭 |
| n=16384 resident FP4/FP8 one-grid | 可过 | 18.7 ms、spills/资源过高 | 关闭 |
| n=32768 fixed `2^-10` hybrid5 | 多 seed 通过 | 约改善 3.5% | 已上线 |
| n=32768 one-ordinary + sparse E4 Schur | oracle 19.38 通过 | 完整估算慢 27.7% | 关闭 |
| n=32768 dynamic/NVFP4 tail + TF32 bridge | 可构造通过 | 约 12.0 ms | 关闭 |
| n=32768 cluster2 FP4 TMA multicast | barrier 语义已验证 | 仅约 0.4% copy gain | 关闭 |

## 9. FP4 kernel 的硬件经验

### 9.1 scale 计算必须先过数值价值 gate

动态 scale 需要额外 amax、编码、scale matrix store/load 和 TMEM scale
搬运。如果 fixed scale 已覆盖绝大多数 group，优化 raw scale loader 没有
意义。

### 9.2 TMEM 宽度优先于逻辑输出宽度

一 CTA 产出两倍列数会减少 grid work，但 TMEM128→256 可能使 occupancy
掉一档，甚至触发资源边界上的不稳定。n=16384 的 single-column 胜出和
n=8192 G1/G2 的 TMEM128 提升都证明了这一点。

### 9.3 multicast 不是免费带宽

n=32768 terminal-shaped cluster2 TMA multicast 正确实现必须：

1. 每 rank 初始化并发布 expected byte count；
2. cluster barrier 使远端状态可见；
3. rank0 multicast 共同 operand；
4. 每 rank 加载私有 operand；
5. 额外握手防止 stage 被 rank0 提前复用。

正确协议的 copy-only gain 约 0.395%；n=16384 local E4 的完整 cluster2
甚至慢 3.0×。cache 已经便宜地重用共同 operand，而 cluster 调度、remote
barrier 和 shared footprint 付出了更大成本。

### 9.4 epilogue/store 可能比 MMA 更难优化

当前大 kernel 往往已到：

- 98,368 B shared；
- 128 registers；
- 2 CTA/SM 边界；
- TMEM128/256；
- 零或极少 spills。

再融合 upper-zero、第二输出、双格式 commit 或更宽 drain，可能只增加
spills 和 critical path。FP4 优化必须同时测完整 route，不可只报 MMA
吞吐。

## 10. 下一步最可信的 FP4 工作

按现有证据，优先级应是：

1. 对 n=8192 cut1792 做与当前 `submission.py` 完全相同 state semantics
   的 native raw kernel、hard-seed、graph 和 full15 gate；
2. 继续缩短 E4/FP4 stage 的 epilogue/state traffic，而不是直接把 G2
   改成 FP4；
3. 在不增加 representation 的前提下，寻找能删除一次完整 Gram 的
   recurrence；这是比格式替换更大的 ceiling；
4. 只有当新 local solve 数学显著更准时，才重开 n=16384 dynamic/NVFP4；
5. raw cluster primitive 必须先在一个固定 tile pair 上证明比普通 CTA 快，
   再做 full-grid，不再用高层完整路线反复支付 cluster resource penalty。

不建议继续投入的方向：

- 只调 UE8M0/E4M3 scale；
- 小于等于 K256 的 n=16384 repair；
- 直接 FP4 G2；
- 高层 `tl.dot_scaled` NVFP4 tail；
- 把 independent upper clear 融进 FP4 factor owner；
- 在没有真实 native rounding 的 FP32 oracle 上直接宣称可上线。
