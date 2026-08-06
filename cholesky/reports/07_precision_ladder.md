# 完整精度阶梯：从 FP32/TF32 到 E4M3/E2M1

> 状态说明（2026-07-29）：精度角色仍适用。最终项目结论以
> [`FINAL_REPORT.md`](FINAL_REPORT.md) 为准；尚未上线的 n=4096 FP4
> active-tail 历史上下文见 [`00_overview.md`](00_overview.md)。

## 1. 核心观点

当前实现不是给每个 shape 选一个 dtype，而是给每个**运算角色**选精度：

```text
FP32 ABI / diagonal / root / accumulator
    ↓
IEEE FP32 or TF32x3：fallback、inverse correction、敏感 solve
    ↓
TF32：大多数普通 history Gram / update
    ↓
FP16 / BF16：tensor-core factor、packed state、local update
    ↓
FP8 E4M3：最近历史、causal Gram、局部 correction
    ↓
FP4 E2M1：最老、最大、可被后续 correction 吸收的历史
```

这条箭头不是“越低越先进”，也不是全矩阵降精度顺序。生产原则是：

> 越接近 pivot、diagonal、当前 panel 和最终输出，精度越高；越老、越平滑、
> 占计算量越大的历史，才越适合低精度。

FP4 研究进一步证明，低精度的价值取决于它在依赖图中的位置。一次 isolated
FP4 Gram 通过，不代表递归 state commit 后仍通过。

## 2. 格式与计算模式

| 层级 | 有效表示 | 主要优点 | 当前角色 |
|---|---|---|---|
| FP64 | checker/reference | 重建误差审计 | 不进入 production kernel |
| FP32 IEEE | 8 exponent + 23 fraction | 最大数值余量 | ABI、root、fallback、critical correction |
| TF32x3 | 三项 TF32 分解的 dot 模式 | 接近更高精度 FP32 dot | inverse、lowrank、敏感 TRSM/update |
| TF32 | FP32 range、截短乘法 mantissa | FP32 输入/存储下的 tensor-core 吞吐 | 默认 dense Gram/update |
| FP16 | 5 exponent + 10 fraction | 较高尾数精度、2-byte state | 局部 factor/inverse、packed iterate |
| BF16 | 8 exponent + 7 fraction | FP32 级动态范围、2-byte state | 高动态范围 history/TRSM、局部 inner update |
| E4M3 | FP8，4 exponent + 3 fraction | 1-byte state、FP8 MMA | causal/最近 history、local Gram |
| E2M1 | FP4，2 exponent + 1 fraction | 两值/byte、FP4 MMA | 大尺寸较老 history |
| INT8 | signed integer + scale | int8/int32 MMA | 仅研究，未上线 |

TF32 和 TF32x3 在这里是 `tl.dot` 的输入计算模式，不是额外的持久 storage
格式。E2M1 则真的以两个 nibble/byte 存储，并配合 block scale 进入
Blackwell MXFP4 MMA。

## 3. 哪些量必须保持高精度

### 3.1 输入、输出和 accumulator

对外输入和输出始终是 FP32。checker 要求：

- shape/device/dtype 正确；
- finite；
- diagonal 严格为正；
- upper triangle 合法；
- \(LL^\mathsf T\) reconstruction 通过。

低精度 MMA 的 accumulator 仍落在 FP32 TMEM/寄存器中。也就是说 E4/FP4
降低的是 operand/state 精度和带宽，不是把长 K 累加器降成 FP8/FP4。

### 3.2 diagonal、pivot 和 root

Cholesky 的 pivot 是

\[
p_j=A_{jj}-\sum_{k<j}L_{jk}^2,
\qquad L_{jj}=\sqrt{p_j}.
\]

若历史 Gram 有误差 \(\delta p_j\)，root 的一阶扰动约为

\[
\delta L_{jj}\approx\frac{\delta p_j}{2\sqrt{p_j}}.
\]

小 pivot 会放大误差，并通过后续除法进入整列。因此生产中的低精度
representation 通常：

- 不把 diagonal 当普通量化值处理；
- root/recurrence 使用 FP32；
- principal column 使用 source correction 或独立公式；
- 对 pivot floor 和 root curve 单独调参。

INT8 研究甚至显式拆成 \(L=D+S\)，只量化 strict-lower \(S\)，保留 FP32
diagonal \(D\)。即便这样，真实 kernel 仍没有性能价值。

### 3.3 最终 correction

越晚的误差越难被后续迭代吸收。n=8192 的 G2 直接决定输出，所以保持
E4；即使只把最后 12.5% 输出列的 G2 改为 FP4，worst scaled residual
也从 19.8151 增至 21.0473，越过 gate。

相反，G0 的误差仍会经历 G1/G2，因此能让 `[2304,8192)` 输出列使用 FP4。
这就是精度按“误差还有几次修正机会”分配，而不是按矩阵坐标机械分配。

## 4. FP32、IEEE、TF32 与 TF32x3

### 4.1 普通 TF32 是默认 dense workhorse

大量 trailing update 和 history Gram 使用：

```python
tl.dot(left, right, input_precision="tf32")
```

输入和持久 state 可以仍是 FP32；tensor core 乘法按 TF32 处理，结果累加到
FP32。它适合：

- 普通 dense Schur update；
- persistent Jacobi 的 FP32 state Gram；
- left-looking history product；
- 已有足够 reconstruction margin 的 local update。

### 4.2 TF32x3 是精度提升层

代码在以下位置使用 `input_precision="tf32x3"`：

- rank-32 lowrank factor recovery、chunk Gram 和 final dot；
- 高精度 blocked trailing update；
- polynomial inverse 的 Newton residual/correction；
- 关键 panel solve 和 inverse application；
- 高动态范围或 generic fallback。

可把它理解为用多次 TF32 tensor operation 逼近更高精度的 FP32 product。
它比普通 TF32 贵，所以不应覆盖整条性能路径；最有效的用法是修正小型
inverse、owner 或尾部敏感块。

### 4.3 IEEE 模式是 fallback，不是 benchmark 主路径

`_blocked_cholesky(..., high_precision=True)` 把 trailing update 提升到
`input_precision="ieee"`。它在 family score/lowrank certificate 不适合
dense 近似时提供保守路径。

这条路径的重要性不在 leaderboard 性能，而在定义分发安全网。若为了省
launch 或简化分支删除它，就会把输入族错误转化为 reconstruction failure。

## 5. FP16：尾数、state 压缩和 polynomial math

FP16 的主要价值不是单纯把 `tl.dot` 的 operands cast 一次，而是把
producer/consumer 之间的权威 state 也压到 2 bytes，使 K tile 或 pipeline
深度发生变化。

### 5.1 polynomial factor/inverse

n=256 的 PDL polynomial 路线是典型例子：

- 15 次 damped FP16 Jacobi/Gram factor refinement；
- 六阶 FP16 Neumann inverse；
- 一次 TF32x3 Newton correction；
- compensated-FP16 full-inverse TRSM；
- 普通 TF32 trailing update。

这里不是“全 FP16 Cholesky”。FP16 承担可重复的大量 refinement，
TF32x3 守住 inverse，TF32 处理全局 update。证据见
[`notes_n256_b64_pdl_wavefront_gpu1.md`](../research/notes_n256_b64_pdl_wavefront_gpu1.md)。

### 5.2 packed history 必须改变 geometry 才有价值

n=1024,b=60 的 resident wave 把 completed history 写成 packed FP16，并把
K tile 从 32 扩到 64、保留六个 pipeline stage。最终路线提升约 4.01%。

对比实验说明：

- 只把已加载 FP32 转 FP16：慢 12.6%；
- packed FP16 但仍 K32：慢 1.54%；
- packed FP16 + K64 + store order：才形成正收益。

所以 dtype 转换本身不是优化；只有它跨过 shared-memory/issue geometry
边界时才有端到端价值。见
[`notes_n1024_b60_packed_fp16_k64s6_outfirst_gpu2.md`](../research/notes_n1024_b60_packed_fp16_k64s6_outfirst_gpu2.md)。

### 5.3 transient state

n=4096 的 global waves 和 n=16384 的 current factor 都使用 FP16
transient/packed state。n=16384 的研究表明，factor 写 FP32、local Gram
立刻再读 FP32 是不必要的 8 B/element 往返；panel-level FP16 specialization
可以减到 4 B/element，同时避免 per-element precision branch 的寄存器和
lowering 代价。

生产 n=16384 当前四个 4096-column panel 都把 `current_fp16` 作为
factor-to-local 的临时 representation，并由 local E4 kernel 输出最终
FP32 lower。

### 5.4 FP16 的边界

FP16 range 比 BF16 窄。对 rowscale、高 cond 或 root outlier，直接把所有
history/factor 转成 FP16 可能溢出、下溢或让小 pivot 丢失。生产因此不会
把 FP16 视为 BF16 的无条件替代。

## 6. BF16：动态范围优先的 2-byte 层

BF16 与 FP32 共享 8-bit exponent，但尾数比 FP16 少。它适合“值域比局部
分辨率更重要”的 history，尤其是大 K Gram 和动态范围较宽的路线。

当前生产用途包括：

- n=2048,b>=8 left-looking 路径的 BF16 inner pair update；
- n=8192、batch>1 dense-like 路径的 packed-BF16 factor/history；
- generic 大尺寸 `bf16_trsm64`；
- 部分 route code/metadata 存储。

n=8192,b=1 当前 benchmark 路线本身已经换成 E4/FP4 三次 causal
correction；其中 `route_storage` 虽用 BF16 workspace，但主要保存 route
code，不应把它描述成 BF16 history Gram。

### 6.1 BF16 不是自动安全

n=1024,b=4 直接把 persistent dot 转 BF16，不仅 residual 失败到
0.00654，还编译成 16 effective warps、TMEM256 和 172,560 B shared，
约 340 µs。packed FP16 虽通过，也因当前 useful tasks 已在一波内而慢到
约 298 µs。

这说明选择 BF16 要同时看：

- 数值范围；
- state 是否真的 packed；
- shared footprint；
- TMEM columns；
- effective warps；
- 当前 grid 是否能因压缩多驻留一波。

证据见
[`notes_n1024_b4_precision_reblock_gpu0.md`](../research/notes_n1024_b4_precision_reblock_gpu0.md)。

### 6.2 BF16 repair 可能太宽

低精度路线失败后，用一小段 BF16 prefix/tail repair 看似自然。但研究中
常出现“能通过时已经太宽”：

- n=8192 的某些 mixed history 需要 86% BF16 prefix；
- n=16384 的 width-512 路线即使只做有用 BF16 repair，也比 production
  慢；
- n=16384 把 completed history 全换 BF16，仍无法修复 local panel solve
  的主误差。

因此 BF16 应先由 oracle 确认最小 repair 宽度，再写 kernel。

## 7. E4M3：最近低精度历史

E4M3 在当前代码中常配固定 scale 64：

\[
q=Q_{\mathrm{E4M3}}(64x),
\qquad \hat{x}=q/64.
\]

它的 1-byte storage 和 FP8 tensor-core throughput 适合保存已归一化的
factor/history，但 3-bit fraction 仍会让 recurrence 对 rounding order
敏感。

### 7.1 n=8192 的三个 representation

当前 state-elided 数据流是：

```text
Q0: E4 + fixed-E2M1 dual pack
G0: early E4 / late FP4 -> direct E4 Q1
G1: E4 Q1 Gram -> E4 Q2 + FP16 precombined P
G2: E4 Q2 Gram + P -> FP32 output
```

关键不是仅有三个 Gram dtype，而是 state commit：

- Q1 不保存完整 FP16 X1；
- Q2 和 P 分别承担下一次 Gram 与 recurrence 的不同精度角色；
- final off-diagonal 经过 FP16 rounding 后再扩成 FP32 output；
- 不可用理想 FP32 X1 的 oracle 代替 direct-E4 commit。

纯 E4 state 在同系数下 residual 约 0.0265，超过 0.0195；E4 Gram 与 FP16
recurrence view 的双 representation 才通过。见
[`notes_n8192_fp16_state_causal_breakthrough_gpu3.md`](../research/notes_n8192_fp16_state_causal_breakthrough_gpu3.md)。

### 7.2 n=16384 的 local correction

每个 4096-column panel：

1. FP4 计算 completed/old history；
2. FP16 保存 current approximate factor；
3. E4M3 计算 current-panel local Gram；
4. FP32 accumulator 应用 local step 并输出/重打包。

E4 在这里比 FP4 精确，又比 BF16/FP16 更省带宽，是“最近历史 correction”
层，而不是最终 output 格式。

### 7.3 one-code E4 的边界

只靠减小 causal panel 不能让单一 E4 history 通过 n=8192：

| panel width | best relative residual |
|---:|---:|
| 64 | 0.0301 |
| 128 | 0.0349 |
| 192 | 0.0406 |
| 256 | 0.0470 |

门槛是 0.01953125。需要新的 error-correcting representation，而不是继续
缩 panel。见
[`notes_n8192_fp8_causal_panels_gpu0.md`](../research/notes_n8192_fp8_causal_panels_gpu0.md)。

## 8. E2M1 / FP4：只放最能承受误差的历史

FP4 的生产角色详见
[`03_fp4_research.md`](03_fp4_research.md)，这里把它放回完整精度阶梯。

### 8.1 n=8192

- Q0 同时 pack E4 与 fixed-`2^-8` E2M1；
- G0 输出列 `[0,2304)` 使用 E4；
- G0 输出列 `[2304,8192)` 使用 full-causal FP4 history；
- G1/G2 保持 E4。

FP4 覆盖 71.875% 的 G0 输出列，但不进入最后一轮。

### 8.2 n=16384

- completed global history：fixed-`2^-9` E2M1；
- current transient：FP16；
- current-panel local Gram：E4M3；
- accumulator/final output：FP32。

动态 block32 scale 没有改善，因为 92.327% 有效 group 的最佳 exponent
本来就是 -9；动态 scale 的 pack+history 反而从约 1.96 ms 增到 3.66 ms。

### 8.3 n=32768

- completed history 主格式：fixed-`2^-10` E2M1；
- raw MXFP4 TMA/TMEM pipeline；
- FP32 TMEM accumulator、root 和 output；
- 五段 schedule `2048,3584,4352,4352,18432`。

这是 FP4 覆盖最深的生产路线，但其已验证能力是 dense benchmark，不是所有
大尺寸结构化 family。精度激进程度必须与分发边界一起阅读。

n=8192,b=1 的 mixed E4/FP4 路线还在 kernel 内用 first-32 diagonal mean、
correlation、首尾 diagonal ratio 和 corner 生成 device route code；未获
new-dense certificate 的输入执行 legacy persistent fallback。n=16384 和
n=32768 不能自动继承这层保护。完整说明见
[`06_dispatch_and_validity.md`](06_dispatch_and_validity.md#33-n8192b1-有第二层-device-side-gate)。

## 9. approximate sqrt/rsqrt 也是精度阶梯

精度优化不只发生在 GEMM dtype。pivot critical chain 中

\[
\frac{x}{\sqrt p}=x\cdot \operatorname{rsqrt}(p)
\]

可用近似 reciprocal root 替代 `sqrt + divide`，必要时做一次 Newton：

\[
r_1=r_0\left(1.5-\frac12pr_0^2\right).
\]

### 9.1 n=32

静态 PTX 中 32 个 serial pivot 使用 `rsqrt.approx.ftz.f32`，不做 Newton。
512 个跨 dense/spectrum/diagonal/lowrank/rowscale/tridiagonal gate 全通过，
最坏 scaled residual 0.0744；相对 exact `sqrt+divide` 提升约 4.1%。见
[`notes_n32_rsqrt_raw_gpu0.md`](../research/notes_n32_rsqrt_raw_gpu0.md)。

### 9.2 n=64 与 n=128

早期 leaf 对误差最敏感：

- n=64 的 recursive16 研究保留 leaf0 exact，leaves1..3 使用 rsqrt；
- n=128 保留第一 leaf exact，其余七 leaf 使用 direct rsqrt；
- all-leaf approximate 在扩展 dense seed 上有 candidate-only failure。

当前高-batch benchmark 使用冻结的 NVVM/static assembly；其中 n=64
assembly 使用 approximate sqrt，n=128 同时包含 approximate sqrt/rsqrt。
不能简单把历史 recursive mask 逐行等同于当前静态 assembly，但它们共同
证明了同一原则：approximate root 必须按 leaf/pivot 敏感度选择。

### 9.3 n=2048 owner

PDL owner 的两个 64×64 leaf 使用 rsqrt 加一次 Newton。全 leaf mask
`0xf` 在 256 dense seeds 上保持 parity，并相对 exact clone median 提升
约 2.61%；只替换半个 leaf 会同时保留 exact/approx 表达式，register
升到 192/193，反而更慢。

这说明 precision specialization 的粒度也受编译器 live range 影响。见
[`notes_n2048_b8_owner_rsqrt_gpu1.md`](../research/notes_n2048_b8_owner_rsqrt_gpu1.md)。

## 10. INT8：数值可行不等于端到端可行

INT8 不是浮点精度阶梯的一部分，但它是很有价值的对照。

### 10.1 n=2048

研究只量化 strict-lower：

\[
L=D+S,\qquad Q=\operatorname{clip}(\operatorname{round}(sS),-127,127)
\]

并用

\[
LL^\mathsf T\approx
\frac{QQ^\mathsf T}{s^2}+SD+DS^\mathsf T+D^2
\]

恢复 exact diagonal cross terms。前 4/10 或 8/13 waves 的 math gate 可以
通过，但真实 b8 kernel：

```text
weighted FP32       median 1343.09 us
split INT8          median 2250.94 us
```

回退 67.7%。packing、cross term、短 K reduction 和 int32 128×128
accumulator 吃掉了 isolated int8 dot 的优势。方向已关闭。见
[`notes_n2048_int8_strict_lower_gpu3.md`](../research/notes_n2048_int8_strict_lower_gpu3.md)。

### 10.2 n=4096 与 n=8192

- n=4096 最佳 per-wave scale 的 score 仍约 30，过不了 `<18.5` math gate；
- n=8192 fixed INT8 dot 比 BF16 快约 31%，但细粒度 row/K scale 强制
  partial accumulator 落回 FP32；能通过时还需 2304/3584-column BF16
  recent window，没有端到端预算。

对应证据：

- [`notes_n4096_int8_strict_lower_gpu2.md`](../research/notes_n4096_int8_strict_lower_gpu2.md)
- [`notes_n8192_int8_history_gpu0.md`](../research/notes_n8192_int8_history_gpu0.md)

## 11. 当前 benchmark 路径的主精度地图

下表只列每条路线最有区分度的 representation，不表示 kernel 内每一条指令
都是该精度：

| shape | factor/current state | history/update | correction/output |
|---:|---|---|---|
| n32 | FP32 registers | scalar FP32 FMA | approximate rsqrt，FP32 output |
| n64 | FP32 registers/static NVVM | scalar FP32 | approximate sqrt，FP32 output |
| n128 | FP32 registers/static assembly | scalar FP32 | selective approximate roots |
| n256,b64 | FP16 polynomial | TF32 update | TF32x3 inverse Newton |
| n512,b16 | FP16 polynomial/local inverse | TF32/FP16 tensor work | FP32 output |
| n512,b640 | FP16 polynomial block32 + packed FP16 history | FP16 direct solve/history | FP32 root、accumulator/output |
| n1024,b4 | FP32 persistent state | TF32 Gram | FP32 recurrence/output |
| n1024,b60 | FP32 output + packed FP16 history | FP16 K64 history | FP32 output |
| n2048,b2 | FP32 persistent state | TF32 Gram | FP32 recurrence/output |
| n2048,b8 | FP16 local factor/inverse | TF32 history + BF16 inner update | TF32x3 solves、rsqrt+Newton |
| n4096 | packed FP16 authoritative state | FP16 global waves | sparse higher-precision bridge、FP32 output |
| n8192 | E4/FP4 Q0，E4 Q1/Q2，FP16 P | mixed FP4/E4 G0，E4 G1/G2 | FP32 accumulator/output |
| n16384 | FP16 current，E4 local，FP4 old history | fixed-`2^-9` FP4 + E4 | FP32 accumulator/output |
| n32768 | fixed-`2^-10` FP4 history | raw MXFP4 MMA | FP32 accumulator/root/output |

## 12. 精度提升与降级规则

可以把生产经验整理成以下决策顺序。

### 12.1 降精度前

1. 先区分 storage、operand、accumulator 和 output；
2. 用真实 rounding order 跑完整 recurrence oracle；
3. 找出 first failing wave/panel/output-column；
4. 确认 pack/scale/state traffic 后仍有性能预算；
5. 检查 dtype 是否改变 shared/TMEM/occupancy 台阶。

### 12.2 优先降哪些量

优先级从较安全到较危险：

```text
old history
→ early correction wave
→ current transient state
→ local Gram
→ final correction
→ inverse/pivot/diagonal
```

### 12.3 失败时如何提升

不要立刻把整条路径升回 FP32。依次尝试：

- 保留 diagonal/root FP32；
- 只提升 principal column；
- E2M1 → E4M3；
- E4M3 → FP16/BF16；
- ordinary TF32 → TF32x3；
- 给 inverse 加一次 Newton；
- 提升最后一轮或边界 tile；
- 若 repair 已覆盖大多数 K，关闭该低精度方向。

### 12.4 promotion gate

一个低精度候选至少要同时通过：

- external generator/checker；
- fresh/hard multi-seed；
- 完整递归 factorization；
- family status parity；
- graph replay；
- cold-L2 end-to-end A/B；
- resources/spills/TMEM/shared 审计；
- dispatch 适用域审计。

单组件吞吐、math oracle 或一个官方 seed 只能证明“值得继续”，不能证明
“值得上线”。

## 13. 还可以继续讲的研究问题

围绕完整精度阶梯，后续最有价值的叙事不是继续枚举 dtype，而是回答：

1. **误差年龄**：一个 panel 的量化误差还有几轮可被吸收？
2. **representation 双轨**：Gram view 与 recurrence view 是否应使用不同
   dtype？
3. **scale economics**：动态 scale 的数值收益是否大于生成、搬运和
   partial drain 成本？
4. **repair 宽度**：最小高精度 bridge 占总 K 的多少，超过多少就应关闭？
5. **资源台阶**：FP16/FP8/FP4 是否真的换来更多 CTA residency 或更宽 K？
6. **分发联动**：更激进的精度路线需要什么 classifier 才不会伤害
   spectrum/lowrank/rowscale？

这六个问题把数值分析、kernel economics 和适用边界连成一条完整研究线。
