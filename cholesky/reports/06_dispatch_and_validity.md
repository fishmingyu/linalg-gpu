# 分发器、输入族与适用边界

> 状态说明（2026-07-29）：本篇用于理解分发风险，不单独代表最终性能。
> 最终项目结论以 [`FINAL_REPORT.md`](FINAL_REPORT.md) 为准；历史
> checkpoint 见 [`00_overview.md`](00_overview.md)。

## 1. 结论先行

当前 `submission.py` 不是“一个对所有 SPD 输入使用同一数学的 Cholesky
kernel”，而是一个按形状和输入特征选择算法族的组合：

```text
shape shortcut / family probe
  ├─ 三对角 Möbius scan
  ├─ rank-32 低秩递推
  ├─ IEEE/TF32x3 blocked fallback
  ├─ covariance-like Jacobi
  ├─ dense-throughput 专用路线
  └─ 通用 left-looking / blocked 路线
```

这里必须分清三件事：

1. `custom_kernel` 的分发规则是什么；
2. 哪些输入已经被官方或独立 gate 覆盖；
3. 哪些输入只是因为 shape 命中 dense 快路径，并没有被证明属于其数值
   适用域。

当前 artifact 的官方 correctness 是 17/17，完整 benchmark reconstruction
是 15/15；这证明指定测试集合通过，不等价于“所有尺寸、所有 SPD 家族均
正确”。大尺寸结构化输入已有明确的生产失效记录，本报告把这些失效视为
能力边界，而不是候选之间的普通性能差异。

## 2. 分发器实际读取的三个信号

### 2.1 32×32 归一化相关性

`_correlation_route_probe_kernel` 只读取第一个矩阵左上角的 32×32 block，
计算

\[
c=\frac{1}{32\cdot31/2}
\sum_{i>j}
\frac{A_{ij}^{2}}{A_{ii}A_{jj}}.
\]

生产代码随后频繁使用

\[
\rho=nc
\]

作为尺度无关的 family score。当前主要区间是：

| \(\rho=nc\) | 代码中的解释 |
|---:|---|
| `< 0.7` | covariance-like |
| `0.7 <= ρ < 3` | benchmark dense-like 候选 |
| `>= 3` | 对大 n 倾向高精度 fallback |

这些阈值是算法选择规则，不是 SPD 矩阵族的数学定理。尤其是 dense 与
planted-spectrum 的 score 会重叠。n=8192 的 1,024+1,024 seed 审计中：

```text
dense:             n*c = 0.7845 .. 1.2017
planted spectrum:  n*c = 1.0469 .. 1.6467
```

所以不能只靠 \(nc\) 安全区分两者。证据见
[`notes_n8192_dense_spectrum_safe_dispatch_gpu3.md`](../research/notes_n8192_dense_spectrum_safe_dispatch_gpu3.md)。

### 2.2 首尾 diagonal 比值

同一 probe 计算

\[
r_d=\frac{|A_{n-1,n-1}|}{\max(|A_{0,0}|,\mathrm{tiny})},
\]

但 host 端只保留三档：

| 原始 \(r_d\) | `diagonal_ratio` |
|---:|---:|
| `>= 0.5` | `1.0` |
| `0.001 <= r_d < 0.5` | `0.1` |
| `< 0.001` | `0.0` |

当前 dense 专用大矩阵路径通常要求 `diagonal_ratio >= 0.5`；rowscale 或
强动态范围输入可以借此避开部分拟合路线。

注意这不是 first-32 diagonal mean。研究中 first-32 mean 对
dense/spectrum 有很强分离度；当前 `submission.py` 没有把它接入通用
host 分发，但 n=8192,b=1 的专用 route 内部已经有一层使用该统计量的
device-side gate，见第 3.3 节。

### 2.3 右上角零值 sentinel

probe 精确读取第一个矩阵的 `A[0,n-1]`。若该值严格等于零，编码结果直接
设为负数，host 端进入 `_structured_parallel_cholesky`。

这对官方三对角生成器有效，因为远离带宽的元素严格为零；它并不构成
“任意稀疏 SPD”检测器。一个普通带状矩阵、block diagonal 矩阵或恰好右
上角为零的 dense-like 矩阵，也会被送入只生成 diagonal 和第一条
subdiagonal 的三对角专用输出。

因此该 sentinel 的真实契约是：

```text
A[0,n-1] == 0  =>  假设整个输入族是三对角
```

而不是：

```text
A[0,n-1] == 0  =>  已证明矩阵为三对角
```

## 3. throughput shortcut：性能形状为什么不做 probe

当 `n >= 256` 且满足下列任一条件时，代码完全跳过 correlation 和
low-rank probe：

```python
data.numel().bit_length() >= 23
or n.bit_length() >= 13
or batch.bit_length() >= 6
```

换成普通整数边界：

| 条件 | 实际边界 |
|---|---|
| total elements | `batch*n*n >= 2^22 = 4,194,304` |
| n size class | `n >= 4096` |
| batch | `batch >= 32` |

shortcut 直接伪造

```text
family_score = 1/n
diagonal_ratio = 1
lowrank route = 1
```

所以 \(\rho=n c\) 被固定为 1，恰好落入 dense benchmark 区间
`[0.7,3)`。

### 3.1 对官方 benchmark 的影响

15 个 benchmark 全部绕过通用 host 输入族 probe：

- n=32/64/128 因为 `n < 256`，根本不 probe；
- n=256,b=64 因为 `batch >= 32`；
- n=512,b=16 和 n=1024,b=4 恰好达到 \(2^{22}\) elements；
- 其余中等形状达到 element/batch 条件；
- n>=4096 无条件命中 size-class shortcut。

因此 benchmark 分发表述应写成：

> 这些 shape 被路由器指定为 dense-throughput 域。

不应写成：

> probe 已确认这些输入是 dense。

15 个形状的具体生产入口见
[`02_kernel_optimization.md`](02_kernel_optimization.md#2-当前-15-个-benchmark-的实际路线)。

### 3.2 shortcut 的收益与代价

收益是消除一个 probe launch 和一次 device-to-host `.item()` 同步，避免
它进入每个性能 case 的关键路径。代价是：

- 大 n 不再进行通用 host 结构检测；
- 高 batch 不再进行 low-rank 检测；
- 动态范围编码被强制为 1；
- 所有 batch 共享一个 shape-based dense 假设。

n=8192 的 device-side classifier/fallback profile 表明保留条件 fallback
只约增加 1.1 µs；删除 fallback 会按构造破坏 non-dense 输入。见
[`notes_n8192_device_dispatch_launch_profile_gpu0.md`](../research/notes_n8192_device_dispatch_launch_profile_gpu0.md)。
这说明“大尺寸安全分发一定太贵”并没有被实验支持，但任何新分发仍需放进
完整 graph 中计时。

### 3.3 n=8192,b=1 有第二层 device-side gate

当前 `_n8192_state_elided_cholesky_gpu0` 是 throughput shortcut 之后的一个
重要例外。`_pack_q0_mixed_single_gpu0` 的第一个 tile 调用
`_n8192_new_dense_predicate`，重新读取第一个矩阵的：

- 32×32 correlation score；
- first-32 diagonal mean；
- 首尾 diagonal ratio；
- `A[0,n-1]` corner。

只有同时满足

```text
corner != 0
mean(first 32 diagonal) >= 0.5
diagonal ratio >= 0.5
0.7 <= n*score < 3
```

时，route code 才写成 `8`，表示 new-dense。三次 mixed E4/FP4 causal
kernel 后，`_persistent_n8192_barrier12864_kernel` 读取同一 BF16 route
code：

- `route_code > 4`：new-dense，persistent legacy body 跳过；
- 其他 code：执行 legacy persistent fallback，覆盖/完成合法输出；
- mean 在 `[0.3,0.5)` 的 spectrum 另有 cond1 code。

因此更准确的表述是：

> n=8192 绕过了通用 host probe，但当前 b=1 特化内部重新做了无 host
> `.item()` 的 device certificate，并保留 legacy fallback。

这层 gate 不能自动推广到 n=16384/32768，也不能改变所有其他 throughput
shape 的 shortcut 边界。

## 4. low-rank certificate

只有不在 throughput shortcut 内、且 `family_score > 0.01` 时，代码才运行
`_fixed_family_probe_kernel`。

它做两个 rank-32 certificate：

```text
block 0..31   -> probe row 32
block 32..63  -> probe row 64
route = min(relative certificate error)
```

每个 certificate 假设

\[
A\approx D+UU^\mathsf T
\]

并使用 `_cond2_damping(i,n)`：

\[
D_i=0.01\,2^{-6.643856189774724\,i/(n-1)}.
\]

当 `route < 0.05`：

- n=256 进入 high-precision blocked Cholesky；
- n>=512 进入 rank-32 专用 `_lowrank_cholesky`；
- chunk 按 n 和 batch 选择 64 或 128。

专用路线从 64 个候选行中选择 32 个 pivot，恢复 rank-32 factor，再用
32×32 状态递推完成 Cholesky。它不是一般 rank-\(r\) 自适应算法：

- rank 固定为 32；
- certificate 只看两个局部 block；
- damping 曲线写死；
- 整个 batch 仍由第一个矩阵的 probe 结果统一分发。

## 5. 当前 decision tree

省略 output workspace 选择后，主数学分发可概括为：

```text
if n < 256:
    small static/recursive route
else:
    if throughput shortcut:
        force rho=1, ratio=1, lowrank=false
    else:
        correlation/ratio probe
        if corner == 0:
            tridiagonal Möbius scan
        if c > .01:
            rank-32 certificate

    if lowrank certificate < .05:
        rank-32 route or high-precision blocked fallback
    elif c > .01:
        high-precision blocked fallback
    elif n >= 2048 and 0 < c < .01 and n*c >= 3:
        high-precision blocked fallback
    elif n*c < .7:
        covariance-like Jacobi / packed low-precision route
    elif .7 <= n*c < 3 and ratio >= .5:
        dense benchmark specializations
    else:
        generic left-looking / blocked route
```

在 dense-like 分支中再按 `n.bit_length()`、batch 和 workspace 策略细分：

- n=256：PDL 或 resident64；
- n=512/1024：polynomial、blocked32、persistent Jacobi；
- n=2048：weighted persistent 或 PDL owner/TRSM；
- n=4096：packed-FP16 wave；
- n=8192：state-elided E4/FP4 或 batch>1 packed-BF16；
- n=16384：fixed-FP4 history + E4 local；
- n>=32768：fixed-`2^-10` FP4。

### 5.1 `bit_length` 不是 exact-shape equality

`size_class = n.bit_length()` 是区间分类。例如：

```text
size_class 14  <=>  8192 <= n <= 16383
size_class 15  <=>  16384 <= n <= 32767
```

但许多内部 panel width、grid 和 workspace 只在目标 power-of-two shape
上做过 gate。host 条件覆盖一个区间，并不表示区间中每个非标准 n 都有
同等级验证。

类似地：

```text
batch.bit_length() == 1  <=> batch == 1
batch.bit_length() == 2  <=> batch in {2,3}
```

阅读分发时不能把 bit-length 条件误写成单一 shape。

### 5.2 output 初始化也是分发的一部分

路由器在数学 kernel 前还选择：

- 全部清零；
- 只清 strict upper；
- PDL 异步 strict-upper clear；
- n=8192 resident clear；
- 复用 workspace；
- 由 factor kernel 融合 upper-zero。

checker 对 upper triangle、finite 和 positive diagonal 都有要求，所以
output allocation/clear 不是与正确性无关的后处理。一个新数学 route
若复用了错误的 output 策略，即使 lower factor 正确，也可能在 graph
replay 中因旧 workspace 残留而失败。

## 6. 官方 correctness 真正覆盖了什么

当前 17-case 集合是：

| family | 覆盖形状 |
|---|---|
| dense | b16×n32、b16×n64、b16×n128、b8×n256、b4×n512、b2×n1024、b1×n2048 |
| spectrum | b32×n32、b16×n64、b8×n128 |
| diagonal | b32×n32、b16×n64、b8×n128 |
| lowrank | b4×n256、b2×n1024 |
| rowscale | b4×n512 |
| tridiagonal | b4×n512 |

因此 17/17 直接证明的是这些点。它没有直接覆盖：

- n>=4096 的任何结构化 family；
- 高 batch spectrum/lowrank；
- n=8192/16384/32768 的非-dense 输入；
- 同一个 batch 内混合不同 family；
- 非 power-of-two n；
- 任意稀疏或任意 SPD 分布。

完整 15-case benchmark reconstruction 又补充证明 15 个 dense 性能 shape，
但没有扩展结构化 family 覆盖。

## 7. 已知适用边界与失效证据

### 7.1 n=512,b=640：shortcut 已暴露 family 限制

独立外部 gate 的 production baseline 在 dense、diagonal、rowscale 和
tridiagonal 上通过，但 spectrum 与 lowrank 为 NaN/Inf。note 明确把原因
归于 high-batch dense-throughput shortcut，而不是候选修改：

[`notes_n512_b640_blocked32_direct_external_gate_gpu1.md`](../research/notes_n512_b640_blocked32_direct_external_gate_gpu1.md)。

这证明 `batch >= 32` 不能被解释成 family-independent 的安全域。

### 7.2 n=4096,b=2：部分结构通过，部分失败

外部每族四个 seed 的 production baseline 状态为：

| family | production |
|---|---:|
| spectrum | 0/4 |
| diagonal | 4/4 |
| lowrank | 0/4，NaN/Inf |
| rowscale | 4/4 |
| tridiagonal | 0/4 |

候选复现相同 pass/fail 状态不等于结构化正确；它只表示没有新增回归。见
[`notes_n4096_descriptor_pair_reuse_gate_gpu1.md`](../research/notes_n4096_descriptor_pair_reuse_gate_gpu1.md)。

### 7.3 n=8192：dense score 不能单独代表 spectrum

近期 safe-dispatch 审计证明：

- dense/spectrum 的 \(nc\) 区间重叠；
- 一条通过广泛 dense gate 的三次 causal-E4 路线在真实 spectrum seed
  上 residual 约 0.0302/0.0308，高于 0.01953125；
- first-32 diagonal mean `<0.5` 可以分离该 generator family；
- 通用 host throughput shortcut 在 n=8192 绕过 probe。

这项结果针对相应冻结候选，不应挪用成当前 state-elided 路线在同 seed 上的
精确 residual；但它足以证明“低精度 dense route 可自然推广到 spectrum”
这个推论无效。当前代码已经把 first-32 mean 加入 n=8192 专用
device predicate，并让未获 new-dense certificate 的输入回到 legacy
persistent body；这正是该研究对生产设计的影响。

### 7.4 n=32768：当前大尺寸 route 不是结构化通用解

独立 gate 中的 production baseline 在外部五个结构化 spot 上全部失败：

| family | production relative residual |
|---|---:|
| spectrum | 0.0968 |
| diagonal | 5.00 |
| lowrank | 12.1 |
| rowscale | 0.103 |
| tridiagonal | 6.29 |

该 n 的 checker limit 是 0.078125。候选保持 pass/fail parity 并不能把
这些结果写成支持。见
[`notes_n32768_hybrid5_frozen_gate_gpu1.md`](../research/notes_n32768_hybrid5_frozen_gate_gpu1.md)。

## 8. batch 级假设

两种 probe kernel 都只发一个 program，地址计算中没有 matrix batch
offset。因此：

- correlation、corner 和 diagonal-ratio 来自 batch[0]；
- low-rank certificate 也来自 batch[0]；
- 整个 batch 使用同一 route。

官方 generator 的一个 batch 来自同一 family，所以该假设成立。若调用者
把 dense、lowrank、tridiagonal 混在同一张 batch tensor 中，分发结果只由
第一个矩阵决定。这是当前 ABI 行为的重要限制。

若未来要支持 mixed-family batch，可选方案是：

1. 要求 API 明确同质 batch；
2. 为每个矩阵生成 route code 并让 kernel 内分支；
3. 按 route 做 device-side compaction；
4. 取消近似特化，统一走高精度 fallback。

前两种需要额外 metadata 和同步，第三种会显著扩大实现面，第四种最简单但
牺牲性能。

## 9. 如何表述当前能力

建议在论文、README 或提交说明中采用以下措辞：

### 已验证

- 官方 17-case correctness 全通过；
- 官方 15 个 dense benchmark reconstruction 全通过；
- 每条 promoted route 具有对应 dense multi-seed、graph replay 和资源
  gate，详见各 note；
- 指定的小尺寸 lowrank/rowscale/tridiagonal case 有专门 fallback。

### 不应扩大为

- 对所有 SPD 矩阵通用；
- 对所有 advertised family 的所有 n 通用；
- n>=4096 的结构化正确；
- throughput shortcut 是输入族证明；
- status parity 等于 correctness。

### 研究状态

- 大尺寸 dense/spectrum 的安全 device dispatch 是可行方向；
- 大尺寸 lowrank、rowscale、tridiagonal 需要各自 fallback 或更强
  classifier；
- mixed-family batch 和非标准 n 尚未形成验证矩阵。

## 10. 下一步最值得做的分发工作

### 10.1 建立 route × family × shape 矩阵

至少对

```text
n = 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
family = dense, spectrum, diagonal, lowrank, rowscale, tridiagonal
```

记录：

- 命中的 route；
- finite/structure/positive-diagonal；
- scaled reconstruction residual；
- 与 high-precision fallback 的状态差；
- classifier 特征；
- 单独和 mixed-batch 结果。

这比只追加 dense seed 更能定义真实适用域。

### 10.2 把“shape shortcut”与“family certificate”分离命名

代码和报告中可以显式区分：

```text
benchmark_shape_assumption
family_certificate
```

避免把 `dense_throughput_domain` 误读为已验证的 dense family。若保持现有
行为，至少应把它记录成竞赛 shape prior。

### 10.3 优先 device-side safe dispatch

大尺寸 host `.item()` 会同步；更可信的方向是：

- 小 probe 生成 uniform route code；
- PDL/普通 launch 边界发布；
- dense CTAs 只读 route code；
- non-dense 保留 fallback；
- 完整计入 classifier、flag 初始化和 no-op fallback 成本。

n=8192 的约 1.1 µs profile 说明这个方向有现实预算。

### 10.4 classifier 必须按“零假阴性”设计

对于 dense 专用近似，classifier 的首要目标不是总体 accuracy，而是不要把
已知会失败的 family 送入快路径。评估至少应报告：

- dense false negative：损失性能；
- structured false positive：损失正确性；
- 分布外输入；
- cond 和 seed 外推；
- 对 adversarial corner/diagonal 的敏感性。

性能 classifier 可以容忍少量 dense 回退；正确性 classifier 不能容忍
structured false positive。
