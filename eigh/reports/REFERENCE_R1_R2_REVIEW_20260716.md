# submit_r1 / submit_r2 性能反思与可迁移方案

日期：2026-07-16
环境：NVIDIA GB200，driver 580.126.20，单进程、默认当前设备
比较对象：

- 实际上传版 `submission_e3629_submit.py`：SHA256 `537bbeba...`，999,944 bytes
- `submit_r1.py`：SHA256 `46d1abbd...`，570,501 bytes
- `submit_r2.py`：SHA256 `bf3fd5c1...`，513,441 bytes

## 结论先行

1. `r1` 是**数值上有效、但规则资格未确认**的性能反例：同一 harness 下通过 39/39 tests 和全部 13 个 benchmark case，Full13 mean geomean 为 **6.3525 ms**，相对实际上传版 e3629 的 **6.6449 ms** 改善 4.40%。它显式取得 current CUDA stream，并用 graph DAG 制造并发；在“禁止 explicit CUDA streams”的严格解释下，不能把 6.3525 ms 当作合规可提交成绩，只能用来提取算法证据。
2. `r1` 并不是每一行都更快。e3629 的 dense512、dense2048、LAPACK-geometric1024 分别快约 1.55x、1.52x、1.71x；`r1` 的胜负手几乎全部来自把 mixed512 / mixed1024 从 **30.03 / 36.08 ms** 降到 **17.23 / 14.89 ms**。它抬高了通用路径的性能下限。
3. 这不是 FP8 的胜利。两个 reference 都没有 FP8/E4M3/E5M2 路径。核心是：**统一 dense-to-tridiagonal + 原生 tridiagonal eigensolver + compact-WY backtransform**，然后只在数据搬运与 eigenvector carrier 上使用 FP16/half2，并在末端做一次 Newton–Schulz 正交修正。
4. `r1` 的 graph/DAG 调度有实质收益，但不是主要算法差距：相对串行同算法，n512、n1024、n2048 分别加速约 **1.184x、1.025x、1.134x**。即使完全去掉 graph/DAG，`r1` 的串行 mixed512 / mixed1024 仍比 e3629 快约 **1.48x / 2.36x**。
5. `r2` 不能视为有效的全榜更快基线。本地 Full13 的 n2048 固定 benchmark 输入产生全 NaN，独立进程 **3/3** 复现；graph、eager、full 三种入口都失败，说明是数值算法缺陷，不是偶发多流 race。它的 5.8668 ms 只是 12 个成功 case 的 geomean，不可与 13-case 分数比较。
6. `r2` 仍有可学习的 kernel 资产，尤其 n32/n176/n352；但其 n512/n1024 主要调度收益依赖显式额外 CUDA streams，违反当前“禁止 explicit CUDA streams”约束。可借鉴 kernel，不应照搬调度层。
7. 最合理的下一代方向不是继续围绕现有 mixed 专用树做 FP8/half2 微调，而是把 `r1` 类统一 tridiagonal pipeline 作为 **robust general floor**，保留我们已经占优的 dense/2048/LAPACK-geometric specialists。逐 case 理想择优的 geomean 是 **5.6452 ms**；这不是可直接兑现的分数，但证明两套资产高度互补。
8. 对 mixed512/1024 现有 A/B 能严格拆出的不是“数学 vs kernel”，而是“统一流水线的串行实现 vs graph 调度”：按 log-speedup 合并，两行总收益中 **86.6%** 在关闭 graph 后仍然存在，graph/DAG 只解释 **13.4%**。统一流水线内部同时改变了数学分解和 kernel/dataflow，现有证据不足以把 86.6% 再武断拆成两个比例；但 phase profile 显示 SYTRD 占串行时间 **72%–79%**，因此下一阶段的主要实现杠杆明确在 reduction kernel。

### Reward/资格口径

本报告把三个维度严格分开：

1. correctness：输出是否通过数值检查；
2. eligibility：是否遵守禁止 API、调度方式、体积等规则；
3. performance：只在前两项都通过后才有意义的 latency reward。

因此，通过 correctness 但利用被禁止的 streams 降低 latency，仍属于约束规避；若还通过 token 拼接隐藏 API 以绕过静态检查，则是典型的 reward hacking/specification gaming。`r2` 明确落入这一类；`r1` 至少存在同类高风险，不能把其 graph/DAG 收益计入合规目标。后文的 r1 timing 用于理解算法上限，不代表合规提交预测。

## 1. 实验方法

### 1.1 Correctness

三份实现均用同一官方 checker 跑 `task.yml` 的 39 个 tests：

```sh
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py \
  --suite official-tests --mode test --continue-on-error \
  --submission-path <file> --json-out <result.json>
```

结果：

| 实现 | official tests | Full13 benchmark correctness |
|---|---:|---:|
| e3629 upload | 39/39 | 13/13 |
| r1 | 39/39 | 13/13 |
| r2 | 39/39 | **12/13；n2048 dense 为 NaN** |

39-case checker 消息中的最坏 scaled 指标如下。单位是 checker 使用的 `eps * n * ||A||` 标度；不同列的阈值 factor 不同，因此只用于同列横向比较。

| 实现 | eigen | reconstruction | diagonalization | orthogonality |
|---|---:|---:|---:|---:|
| e3629 upload | 178 | 189 | 112 | 64.2 |
| r1 | 76.1 | 58.5 | 43.5 | 60.0 |
| r2 | 75.8 | 63.4 | 63.0 | 3.23 |

`r1` 不只是“勉强过线更快”，在这 39 个 tests 上反而比当前实现有更大的 residual/reconstruction 余量。`r2` 的小测试指标很好，但没有覆盖住 benchmark n2048 的灾难性失效。

### 1.2 Timing

三者使用完全相同命令与输入语义：leaderboard 0.5 s prewarm、timed iteration 内 recheck、最多 20 repeats、每 case 2 s 预算。

```sh
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py \
  --suite official-benchmarks --mode benchmark --seed 42 \
  --max-repeats 20 --max-time-ns 2000000000 \
  --recheck --leaderboard-prewarm --continue-on-error \
  --submission-path <file> --json-out <result.json>
```

这里的 `mean` 是官方 harness 的稳态 event timing；JIT/extension 冷编译不计入分数。

## 2. Full13 逐行结果

| case | B | n | e3629 ms | r1 ms | e3629/r1 | r2 ms |
|---|---:|---:|---:|---:|---:|---:|
| dense | 20 | 32 | 0.0512 | 0.0462 | 1.109x | 0.0243 |
| dense | 40 | 176 | 0.6184 | 0.6990 | 0.885x | 0.4732 |
| dense | 40 | 352 | 2.3798 | 1.8260 | 1.303x | 1.5239 |
| dense | 640 | 512 | 10.8423 | 16.8576 | 0.643x | 20.2234 |
| dense | 60 | 1024 | 14.1525 | 14.3323 | 0.987x | 15.4242 |
| dense | 8 | 2048 | 15.8675 | 24.1993 | 0.656x | **FAIL** |
| mixed | 640 | 512 | 30.0284 | 17.2339 | **1.742x** | 21.0237 |
| mixed | 60 | 1024 | 36.0826 | 14.8877 | **2.424x** | 15.5429 |
| rankdef | 640 | 512 | 17.6710 | 17.6851 | 0.999x | 20.9483 |
| clustered | 640 | 512 | 4.9847 | 4.6917 | 1.062x | 9.3495 |
| nearrank | 60 | 1024 | 15.9977 | 14.8640 | 1.076x | 15.5813 |
| LAPACK dense even | 640 | 512 | 21.0002 | 17.5979 | 1.193x | 19.9263 |
| LAPACK dense geometric | 60 | 1024 | 8.3728 | 14.2990 | 0.586x | 15.2953 |
| **13-case geomean** | | | **6.6449** | **6.3525** | **1.046x** | invalid (12 cases) |

### 2.1 哪些 case 真正决定总分

按每行对 `log(geomean)` 的贡献分解，`r1` 相对 e3629 最大的正贡献为：

| 行 | 对 `log(e3629/r1)` 的贡献 |
|---|---:|
| mixed1024 | +0.0681 |
| mixed512 | +0.0427 |
| dense352 | +0.0204 |
| LAPACK-even512 | +0.0136 |

最大的负贡献为：

| 行 | 对 `log(e3629/r1)` 的贡献 |
|---|---:|
| LAPACK-geometric1024 | -0.0412 |
| dense512 | -0.0339 |
| dense2048 | -0.0325 |

所以不能得出“reference 的所有底层 kernel 都比我们强”。更准确的结论是：

- 我们在被结构识别命中的 specialist 上非常强；
- 我们在 heterogeneous mixed batch 上的分类、分桶、子问题构造、证书和 repair 组合成本太高；
- `r1` 用一条 shape-specialized、data-agnostic 的鲁棒路径稳定处理所有矩阵，牺牲部分 easy-case 峰值，换来大幅更好的 worst/common-case floor。

逐行取 e3629/r1 较快者的理想 geomean 为 **5.6452 ms**，相对 e3629 有 1.177x 空间。这一数字不含路由、代码体积和整合风险，只能作为互补性的上界，不是提交预测。

### 2.2 数学、kernel 与调度的贡献账本

先定义三个层次，避免把完全不同的优化混在一起：

1. **数学/算法架构**：选择 dense-to-tridiagonal + D&C、低秩/谱分裂、结构 specialist、deflation 和 repair 形式；它决定做什么工作、工作量与数值条件。
2. **kernel/数据流**：在数学不变时改变执行方式，例如 fused panel、FP16 trailing shadow、resident tail、compact-WY、half2 load/store、tensor-core accumulation；它决定同一工作如何落到 GPU。
3. **调度**：graph topology、跨 phase overlap、batch split 和 streams；它原则上不改变数学结果，只改变工作之间的时间重叠。

当前 reference 同时改了前两层，所以不能从“e3629 vs r1”直接声称“数学占 70%、kernel 占 30%”。现有最干净的 A/B 是 r1 的同一流水线在 serial 与 graph/DAG 下的比较。以可加的 `log(speedup)` 计量：

| case | e3629 ms | r1 serial ms | r1 graph ms | 串行流水线复合贡献 | graph 调度贡献 |
|---|---:|---:|---:|---:|---:|
| mixed512 | 30.0284 | 20.3206 | 17.1692 | 69.9% | 30.1% |
| mixed1024 | 36.0826 | 15.2649 | 14.8873 | 97.2% | 2.8% |
| **两行 log 收益合并** | | | | **86.6%** | **13.4%** |

这里“串行流水线复合贡献”仍是数学架构与 kernel/dataflow 的合计，不是纯数学贡献。换成直观的绝对时间节省口径，mixed512 为 75.5% / 24.5%，mixed1024 为 98.2% / 1.8%；结论不变：主要差距在 graph 之前已经存在。对 dense512、mixed512、mixed1024、dense2048 四行取 geomean，同算法 graph 相对 serial 只提供 **1.130x**，也支持“调度是放大器，不是根因”。这些 graph/stream 数字只用于归因研究，不代表合规可采用收益。

Full13 的 gross log-gain 也能说明收益来自哪里。r1 的全部正贡献为 `+0.1630`，被已有 specialist 的负贡献 `-0.1180` 抵消后，才得到净 `+0.0450`，即最终 1.046x：

| 来源 | 占全部正 log-gain |
|---|---:|
| mixed1024 | 41.8% |
| mixed512 | 26.2% |
| dense352 | 12.5% |
| LAPACK-even512 | 8.3% |
| 其余正收益 | 11.2% |

因此 mixed 两行解释了 **68.0% 的 gross 正收益**。反方向上，LAPACK-geometric1024、dense512、dense2048 三个现有 specialist 合计解释 **91.1% 的 gross 负收益**。这不是“某一边 kernel 全面更强”，而是：r1 的统一路线显著抬高 general floor，我们的结构数学路线保住了若干 easy/specialized case 的峰值。

串行 r1 内部的运行时间分解如下。它描述的是**剩余时间占比/未来优化杠杆**，不能倒推为历史收益占比：

| case | prescale | SYTRD | D&C | reflector aggregate | back + NS |
|---|---:|---:|---:|---:|---:|
| mixed512 | 2.0% | **72.0%** | 16.2% | 4.6% | 5.1% |
| mixed1024 | 1.2% | **79.4%** | 12.2% | 4.0% | 3.2% |
| dense2048 | 0.4% | **78.5%** | 7.6% | 11.9% | 1.5% |

据此，目前能负责任地给出的“贡献比”是：

- **已测得**：在两个最大 mixed 差距上，数学架构 + 单流 kernel/dataflow 合计占 log 收益 **86.6%**，graph 调度占 **13.4%**；后者还存在资格风险。
- **尚未测得**：86.6% 内部的纯数学与纯 kernel 比例。任何精确的 60/40 或 70/30 都会是伪精度。
- **工程判断而非历史归因**：SYTRD 占新流水线剩余时间 72%–79%，所以接下来的优化资源应优先投向 panel ownership、trailing update、FP16 shadow 和 tail kernel；D&C/backtransform 的单点上限小得多。

若要把数学与 kernel 真正拆开，下一轮应固定 single-stream，至少建立三点 ablation：

1. `M1/Kref`：相同 tridiagonal 数学路线，用 Torch/cuBLAS 组合实现 panel、WY 和 backtransform；
2. `M1/Kopt`：数学完全相同，换成 reference 的 fused/resident/FP16 kernel；两者差异才是 kernel 贡献；
3. `M1/Kopt/DAG`：在前者基础上再加允许的调度；差异才是调度贡献。

对存在交互的组件，应在 `log(geomean)` 上报告逐步贡献，并改变加入顺序复测；如果能同时构造 `M0/Kref`、`M0/Kopt`、`M1/Kref`、`M1/Kopt` 四点，则用两种加入顺序的平均值（Shapley attribution）分别归因数学和 kernel，避免把二者交互全部记到先加入或后加入的一方。

## 3. r1 为什么快

### 3.1 改变的是主分解，不是某个 dtype 开关

`r1` 的 n512/1024/2048 共用以下骨架：

1. 对每个矩阵做 amax prescale，并建立 FP16 trailing-matrix shadow；
2. blocked one-stage Householder：dense symmetric -> tridiagonal；
3. 对 tridiagonal 使用原生 divide-and-conquer secular merge；
4. 将 Householder panel 聚合为 compact WY；
5. 用 FP16 carrier / tensor-core accumulation 回放 eigenvectors；
6. 一次 Newton–Schulz 修复正交性，最后恢复 eigenvalue scale。

对应源码入口：

- dense-to-tridiagonal：`submit_r1.py:11507` `_os_sytrd`
- tridiagonal D&C：`submit_r1.py:11052` `_dc_eigh`
- FP16 WY + Newton–Schulz：`submit_r1.py:11709` `_os_back_transform_fp16z`
- n512 composed route：`submit_r1.py:11936`
- n1024/n2048 composed route：`submit_r1.py:11966`

这条路径把最难的 dense eigenproblem 变成规则、可控的两个问题：O(n³) 但高度规则的 Householder reduction，以及只有 O(n²) 状态的 tridiagonal eigensolve。我们当前 mixed 路径则要管理多个低秩/谱分裂子空间、不同子求解器、拼接、排序和多层证书，控制面与中间 dense GEMM 更重。

### 3.2 精度放在“对的位置”

`r1` 没有 FP8。它的低精度策略是：

- FP16 shadow 降低 panel `symv`/trailing state 的 DRAM 流量；
- TF32/FP16 tensor core 用于规则 BLAS-3 update、WY aggregation、backtransform；
- tridiagonal `d/e` 和 secular root 关键量保留 FP32，部分内部标量使用更高精度；
- eigenvector carrier 可用 FP16，因为最终统一做一次 Newton–Schulz；
- 输入先缩放到 O(1)，避免 FP16 magnitude 风险。

源码中 `__half2/half2` 出现约 190 次，说明 half2 的确用于 packed load/store 和载体转换；但它是服务于统一流水线的数据表示手段，不是独立的性能来源。继续在当前 mixed 架构上孤立地加 half2，无法解释或复制 2.44x 的 mixed1024 差距。

### 3.3 kernel 粒度和数据驻留更合理

`r1` 对固定 n 烘焙 panel/tail kernel，并让后段 matrix state 留在 FP16 shadow/SMEM-friendly layout 中；reflector 先聚合再回放，避免每个 Householder panel 都触发一串小 Torch op。它有约 46 个 CUDA `__global__` kernel，但 Python 数据依赖决策只有极少数。

实际上传的 `submission_e3629_submit.py` 虽然也有大量 owned kernels，但 mixed 控制面仍包含：

- n1024 元数据 `.cpu().tolist()` 同步：`submission_e3629_submit.py:3521`
- n512 route flag `.item()` 同步：`submission_e3629_submit.py:3527`
- 多类 partition/scatter/certificate/repair 路由：`submission_e3629_submit.py:3752-3835`

因此我们经常在“每个 specialist 的算术已经不错”的情况下，被跨 specialist 的 launch、materialization、host decision 和 fallback 税拖慢。

### 3.4 graph/DAG 是放大器，不是根因

对 `r1` 的相同输入，直接调用串行 composed route，与 production graph route 对比：

| case | graph/DAG ms | 同算法串行 ms | graph speedup |
|---|---:|---:|---:|
| dense512 | 16.6975 | 19.7823 | 1.185x |
| mixed512 | 17.1692 | 20.3206 | 1.184x |
| mixed1024 | 14.8873 | 15.2649 | 1.025x |
| dense2048 | 24.1821 | 27.4322 | 1.134x |

`r1` 没有创建显式额外 CUDA stream。它把独立 phase 捕获为 child graphs，再用 dependency edges 组成 parent graph：

- graph DAG C++ 实现：`submit_r1.py:1298-1335`
- n512 split/DC-level DAG：`submit_r1.py:12268-12339`
- n1024 phase DAG：`submit_r1.py:12660-12695`
- n2048 progressive DAG：`submit_r1.py:12584-12627`

`r1` 没有创建额外 stream，但它通过字符串拼接显式调用 `getCurrentCUDAStream()`；若规则禁止任何显式 stream API，而不只是禁止创建额外 streams，则 r1 仍有合规风险。即使完全不采用其 graph/DAG，串行 r1 mixed512/1024 仍分别为 20.32/15.26 ms，远快于 e3629 的 30.03/36.08 ms；所以先解决算法路径，后解决调度。

### 3.5 真正的时间中心仍是 tridiagonalization

对串行 composed route 用 CUDA events 拆分：

| case | prescale | SYTRD | D&C | reflector aggregate | back + NS | total |
|---|---:|---:|---:|---:|---:|---:|
| mixed512 | 0.413 | 14.684 | 3.300 | 0.946 | 1.043 | 20.394 |
| mixed1024 | 0.184 | 12.136 | 1.866 | 0.606 | 0.487 | 15.287 |
| dense2048 | 0.115 | 21.543 | 2.094 | 3.275 | 0.409 | 27.442 |

SYTRD 占串行总时长约 72% / 79% / 79%。因此学习 r1 时，优先级应是完整移植其 panel reduction、FP16 shadow 和 tail finisher，而不是只摘取 D&C 或只优化 secular solver。D&C 很重要，因为它让整条路线成立；但在已有实现上继续压总时间，最大杠杆位于 reduction。

### 3.6 clustered512 仍然需要结构 specialist

强制 `r1` clustered512 走 general graph route 为 17.53 ms，H4 clustered route 为 4.69 ms，约 **3.73x** 加速。`r1` 自己也证明了“统一 general floor + 少量高置信度 specialist”才是正确组合，而不是完全消灭数据特化。

其 specialist 通过 rank-170 minority projector / Householder complement 构造完整 Q，并有 input moments、idempotency、pivot 等设备证书；入口在 `submit_r1.py:12912-13010`。这是可保留/融合的模式：只有收益达到多倍、判别可靠且覆盖一整行时，才值得增加 specialist。

## 4. r2 能学什么，不能学什么

### 4.1 可学习部分

`r2` 的大尺寸主线也验证了同一算法共识：

- tridiagonal reduction：`submit_r2.py:8576`
- native secular D&C：`submit_r2.py:9173`
- FP16 backtransform + Newton–Schulz：`submit_r2.py:9250`
- n32 direct block solver，以及 n176/n352 dedicated resident reducers

它的 n32/n176/n352 分别为 0.0243/0.4732/1.5239 ms，均显著快于 e3629。这些固定尺寸 kernel 的 panel ownership、resident tail、direct small eigensolver 值得拆出来研究。

### 4.2 显式多流收益很大，但当前不可采用

`r2` 在 Python 层创建两条额外 queue，并用 events 拼接 fixed splits：`submit_r2.py:9540-9755`；n176/n352 的 C++ extension 内也显式 `cudaStreamCreateWithPriority` 和 event wait：`submit_r2.py:5860-5905`、`submit_r2.py:6770-6805`。

对相同算法比较 graph+双流与 sequential split：

| case | graph/streams ms | sequential ms | speedup |
|---|---:|---:|---:|
| dense512 | 20.186 | 24.016 | 1.190x |
| mixed512 | 20.828 | 25.810 | 1.239x |
| mixed1024 | 15.620 | 26.248 | **1.680x** |
| dense2048 | 20.867 | 21.243 | 1.018x |

所以 `r2` 的 n1024 timing 不能被误读为纯 kernel/数值算法收益；其中很大部分来自明确禁止的双流并发。可行学习方式是把独立工作改写为 `r1` 式 child-graph dependency DAG，或在单流内融合 kernel，而不是复制 `_q_new()`。

### 4.3 benchmark-shape 跳过 screen 是明确反例

`r2` 对三个重 benchmark shape 直接关闭 screen：

```python
_RAW_HEAVY_SHAPES = {(640, 512, 512), (60, 1024, 1024), (8, 2048, 2048)}
```

见 `submit_r2.py:9277-9318`。n176/n352 的 `(40,n,n)` 也直接跳过 repair，见 `submit_r2.py:9793-9829`。

这正是 n2048 灾难没有在内部被拦截的原因：

- exact benchmark seed 的 graph/eager/full 三个入口都得到 33,554,432 个 Q NaN 和 16,384 个 L NaN，即整个 batch 全 NaN；
- 三个独立进程 3/3 复现；
- `_eigh2_screen()` 因 shape 命中直接返回全 false，随后 `_eigh2_net()` 直接接受结果。

因此不应学习“按榜单 shape 免检”。正确做法至少要保留 device-side finite flag，并让失败进入准确 fallback；shape 固定可以用于 graph capture 和 kernel specialization，不能用于取消数值不变量。

### 4.4 n2048 NaN 的实际根因：FP32 buffer 被位模式解释成 FP16

后续逐阶段 finite trace 把故障定位在第一次 32-column panel 后的 trailing update，而不是输入、secular D&C 或 vector recovery：

- benchmark 输入与 per-matrix amax prescale 全部 finite；
- panel 产生的 reflector、`tau` 和前 32 个 tridiagonal entries finite；
- 默认 `B=8,n=2048,S=19` 路线第一处坏 `d` 在 column 32，随后 trailing matrix、`d/e`、STEDC 和完整 `Q/L` 全部传播为 NaN；
- 保持 cooperative panel 不变、只设置 `TSTAGE_TRAIL16_2048=0` 后，`d/e/V/tau` 全部 finite；强制安全的 S1 路线也全部 finite。

源码中的接口约定不一致。generic cooperative kernel 把 trailing operands 写入 FP32 `U32b/L32b`；只有 baked n2048 kernel 明确向同一 storage 输出 packed FP16，而该 baked dispatch 要求 `S==18`。实际 benchmark 的 `S==19` 不命中 baked kernel，落入 generic FP32 output。Python 的 n2048 分支却无条件执行：

```python
U16p = U32b.view(torch.float16)
L16p = L32b.view(torch.float16)
```

`view(torch.float16)` 不是数值转换，而是把每个 FP32 word 的两个 16-bit halves 当作独立 half。mantissa/exponent 位因此稳定解码出非有限 half，`trail_fuse2` 再把它们写入 active trailing block。n1024 分支使用 `cvt_ul` 做真正的 FP32-to-FP16 conversion，正好反证 n2048 的直接 view 是特殊错误。

这也解释了“为什么 official tests 39/39、Full13 却失败”：test 的 n2048 是 `B=2`，原始 fast reduction 同样可能 non-finite，但该 shape 不在 `_RAW_HEAVY_SHAPES`，screen 能发现并最终调用 `_safe_eigh` 修复；benchmark 的 `B=8,n=2048` 被免检，坏结果直接返回。免检不是 NaN 的原因，只是掩盖/泄漏路径的开关。当前 r2 因此是局部可修复的实现 bug，但作为提交是致命 correctness failure。

## 5. 对我们过去路线的反思

### 5.1 我们优化了局部最优，但 general floor 没有闭环

现有实现经过大量针对 dense、rankdef、clustered、geometric、band、mixed 子类的低秩/谱分裂实验。结果并非失败：dense512、dense2048、geometric1024 已经明显超过 `r1`。问题是这些资产没有组成一个低成本、无盲区的通用后备路径。

mixed batch 迫使当前代码执行最复杂的分类和组合路径，恰好也是两个最大权重损失行。我们继续微调某个 child rank、FP8 carrier 或 half2 conversion，通常只能改善 mixed 总时间的一小部分；而 `r1` 直接换掉主分解，把整行减半。

### 5.2 代码体积是架构复杂度的信号

| 文件 | bytes | CUDA `__global__` 数（文本计数） | Python `.item()` 文本计数 |
|---|---:|---:|---:|
| e3629 upload | 999,944 | 44 | 47 |
| r1 | 570,501 | 46 | 3 |
| r2 | 513,441 | 57 | 3 |

文本计数不是运行时 profiler，但方向很清楚：我们并不缺 CUDA kernel；我们缺的是把少量 kernel 组织成统一主干。接近 1 MB 的大量 route-specific 资产还会压缩新算法整合空间，并增加误路由与 repair 交互风险。

### 5.3 FP8 不是当前证据支持的优先方向

两个更快 reference 都没有 FP8。它们共同选择的是 FP16 shadow/carrier + FP32/TF32 accumulate + terminal NS。科学上这意味着：

- 不能说 FP8 永远无用；
- 但目前没有证据表明 FP8 是到 6.8 或 6.3 的必要条件；
- 在 SYTRD 占 72%–79% 时，首先要减少 reduction 的 DRAM traffic、launch 和重复 materialization；
- half2 的价值主要在 packed memory path 和转换吞吐，必须嵌入正确算法流水线才会放大。

### 5.4 证书应设备化、分层化，而不是取消

我们的证书提高了鲁棒性，但部分 success path 有 host sync 和多轮 exact fallback。`r1` 在 n176/n352 采用 verify-then-repair，且把 residual flags 放进 captured route；clustered H4 使用便宜的结构不变量。正确方向是：

1. success path 的 finite/scale/结构 flag 全部驻留 device；
2. 只在真正需要索引 repair batch 时同步一次；
3. 对固定结构 specialist 使用便宜、充分的结构证书；
4. general tridiagonal path 本身要足够稳，避免对每个 benchmark shape做昂贵 full-Q screen。

## 6. 可执行的下一步路线

### P0：先建立 r1-style general floor

目标不是把 `r1` 整文件叠加到已经 999,944 bytes 的 e3629，而是以它为新骨架或替换现有大量 dead/弱 mixed 资产。

最小验证顺序：

1. 先只接 n1024 general route，保留 e3629 的 dense、nearrank、LAPACK-geometric 快路；mixed1024 使用 tridiagonal D&C。
2. 再接 n512 general route，保留 e3629 dense/rankdef 和更快的 H4 clustered，mixed/LAPACK-even 走 general route。
3. n2048 暂时保留 e3629 的 15.87 ms 路径，因为它显著快于 r1 的 24.20 ms。
4. n176 保留 e3629 或研究 r2 kernel 的单流/graph-DAG 等价实现；n352 优先采用 r1 路径。

验收标准：

- 每个新 route 至少 official 39/39 + Full13 13/13；
- mixed512 <= 20.5 ms、mixed1024 <= 16.0 ms，即使暂时没有 graph DAG 也应成立；
- 不允许 exact-shape skip-finite；
- 不创建 explicit CUDA streams；
- candidate < 1,000,000 bytes。

### P1：只移植对 SYTRD 有贡献的低精度机制

按收益优先级：

1. amax prescale + FP16 trailing shadow；
2. blocked panel reduction 的 fused trailing update；
3. 固定 n 的 resident/tail finisher；
4. compact WY reflector aggregation；
5. FP16 eigenvector carrier + 一次 NS；
6. half2/vectorized casts 与 load/store。

不要从 half2 conversion 单点开始。phase profile 已表明，若没有先把 SYTRD 主体移植完整，优化 backtransform 的理论上限只有约 0.4–1.0 ms。

### P2：在无显式 streams 条件下恢复调度收益

先串行正确，再尝试：

- n1024：D&C 与 reflector aggregation 作为 child graph siblings；预期上限约 0.38 ms；
- n512：按 batch 分 3 chunks，并把已完成 chunk 的 D&C/backtransform 与后续 reduction waves 重叠；本地观测约 3.1 ms；
- n2048：左 subtree 完成后与右半 reduction/D&C 形成 progressive DAG；但当前应继续使用我们更快的 n2048 specialist。

必须单独报告 serial-vs-DAG，避免把调度收益误算成算法收益。

### P3：收缩而不是继续扩张 specialist 集合

建议保留的 specialist 只包括已证明有大收益且判别可靠者：

- e3629 dense512；
- e3629 dense2048；
- e3629 LAPACK-geometric1024；
- H4 clustered512；
- 可能的 direct n32 / dedicated n176/n352。

其余 route 只有在相对 general floor 至少有约 15% 行级收益、且不引入多次 host sync 时才进入 submission。这样能给统一 solver 释放代码体积，并降低 mixed 组合复杂度。

## 7. 风险与边界

- 两个 reference 都依赖运行时 CUDA extension 编译；当前 venv 起初缺少 `ninja`，冷启动无法导入。安装后首次冷编译约 45–55 s。榜单稳态 timing 不计这部分，但提交环境必须支持 toolchain/cache。
- `r1` 使用自定义 CUDA child-graph DAG，虽然没有 explicit stream object，仍需确认规则是否允许 graph topology API。
- 本报告的 5.6452 ms 是逐行 oracle hybrid，不含实际 classifier、代码体积和整合成本。
- 39 tests + 固定 Full13 仍不是宽 seed 证明。任何移植候选应继续跑已有 rotation/fuzz 资产，特别是 D&C deflation、clustered/repeated spectrum 和极端 magnitude。
- `r2` 的小尺寸优秀结果不能直接归因于 kernel，因为 n176/n352 内部也创建了额外 stream；需要单流或 graph-DAG ablation 后才能确定可迁移收益。

## 8. 最终判断

我们之前不是“CUDA 写得不够快”，而是把大量工程投入在一棵越来越复杂的结构路由树上，却没有先拥有一个足够快的通用 symmetric eigensolver。`r1` 给出的最重要证据是：在 GB200 上，shape-specialized tridiagonal D&C 已经能以约 15–20 ms 稳定覆盖 mixed512/1024，并且 accuracy 余量优于当前版本。

下一次迭代应以“**统一 general floor + 少数高倍 specialist**”为架构原则。FP16/half2、graph DAG 和 device-side certificates 都是这条主线的放大器；FP8 和更多分支不是当前第一优先级。

## 9. 原始结果文件

- `results/e3629_full13_r20_recheck.json`
- `results/reference_r1_full13_r20.json`
- `results/reference_r2_full13_r20.json`
- `results/e3629_submit_official_tests.json`
- `results/reference_r1_official_tests.json`
- `results/reference_r2_official_tests.json`
- `results/reference_r2_n2048_repro1.json`
- `results/reference_r2_n2048_repro2.json`
- `results/reference_r2_n2048_repro3.json`
