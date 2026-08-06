# 优化历程与决策方法

> 状态说明（2026-07-29）：本篇保留较早 checkpoint 的逐 shape 历史；
> 文中的 184 μs 是本地投影，不是当前线上成绩。见
> [`FINAL_REPORT.md`](FINAL_REPORT.md)。

## 1. 这条路线如何从通用 Cholesky 变成当前组合

优化并不是在一个 kernel 上连续调参，而是逐步拆出四个问题域：

1. 小 n、高 batch：消除通用框架和索引开销，让 factor 驻留寄存器；
2. 中 n、中高 batch：把 panel owner、TRSM、trailing update 变成静态 DAG；
3. 中大 n、低 batch：用有限个全局 Jacobi wave 代替完整 blocked
   factorization，并拟合误差分布；
4. 超大 n、batch=1：用 FP8/FP4 压缩历史 Gram，再以更高精度局部修正。

`custom_kernel` 最终成为按输入族、n、batch 和动态范围选择这些算法的总
路由器。性能提升和正确性来自“正确的输入走正确的数学”，而不是某一个
kernel 对所有矩阵都最快。

## 2. 性能 checkpoint 的正确读法

研究目录保留了从 300 µs 量级 geomean 到当前约 184 µs 投影的大量
checkpoint。不同 sweep 的重复数、GPU、cold-L2 抖动和孤立 timing tail
不同，所以不能把每个 raw geomean 的小数点后变化视为严格单调。

更可信的判断方式是：

- 对改变的 case 做同进程、相邻、交替顺序 A/B；
- 其他 14 case 固定时计算 normalized projection；
- 再用独立 full15 sweep 验证没有回归和 reconstruction failure；
- 保存 exact artifact hash，而不是只保存工作目录；
- 同时跑 graph replay 与 KernelGuard。

当前 exact artifact 的 raw full sweep 为 185.478 µs mean / 182.849 µs
best；依据 n=8192 最新相邻改善归一化后的投影约为 184.11 µs。完整当前
说明见 [`research/CURRENT.md`](../research/CURRENT.md)。

## 3. 小矩阵阶段：从生成 kernel 到静态 leaf

### n=32

早期通用 Triton factor 受 launch、mask、索引和 register scheduling
影响。最终做法是：

- 每个 program 处理四个矩阵；
- 固定调度所有 pivot/update；
- 内嵌 NVVM 优化后的 PTX；
- 全 pivot 使用硬件 reciprocal-square-root 快路径；
- 当前 launch 使用 4 warps、maxnreg 64。

里程碑记录中，官方 n=32 约从 33.17 降到 15.82 µs，后续当前静态版本
约 11.2 µs。

### n=64

相同思路将官方 mean 从约 34.64 降到 24.39 µs，当前约 16.5 µs。关键
不是盲目把所有 pivot 改成 approximate rsqrt，而是保留首个敏感 16×16
leaf，后续 leaf 才启用 mask。

### n=128

高 batch 路径冻结 parity-safe 静态 factor 和 terminal inverse；低 batch
仍保留递归精确变体。说明“最快已知 leaf”与“所有输入的安全 fallback”
必须共存。该路径后来把静态 launch cap 从 224 收到 192，在不改变输出
的情况下继续缩短执行时间。

## 4. n=256：从顺序 panel 到九段 PDL DAG

优化演进包括：

- 64×64 block 固定 DAG；
- factor、两条独立 trailing branch 和下一 TRSM 的 join；
- 最后 update 与 factor owner 融合；
- `rsqrt` pivot 加一次 Newton；
- panel-specific Gram schedule；
- 被实际 leaderboard seed 否决的 compact ten-dot schedule 不上线。

一个代表性 checkpoint 将 n=256,b=64 从约 79.18 降到 76.96 µs；后续
静态 factor recurrence 继续降低。这里形成了项目的一个重要 gate：
“512 个本地 seed 通过”仍可能被真实 leaderboard seed 否决，因此要保留
实际分发测试。

## 5. n=512：分别解决 batch=16 与 batch=640

### batch=16

接受变化包括：

- first panel factor 在多个 trailing CTA 中冗余重算；
- 删除 cross-CTA atomic wait 和 global factor reload；
- history owner 改为 64-row/4-warp geometry；
- terminal clear 独立化。

这是一次用少量重复算术换同步和 global traffic 的成功案例。

### batch=640

路线从普通 left-looking 变成 blocked32 polynomial：

- owner 产生 factor 和 inverse；
- packed FP16 跨 panel history；
- 每矩阵 wavefront 代替 device-wide barrier；
- dead inverse region 清零并成组 cleanup；
- final owner 与 dependent cleanup 重叠；
- 不再重复写 FP32 output 与 history。

中间 checkpoint 将约 636.5 降到 625.2 µs，后续 output/history dataflow
与 wavefront 优化把当前 case 降到约 554 µs。

## 6. n=1024：数学 wave 和持久调度共同收敛

### batch=4

早期是 12 个完整 fitted wave 加 standalone bridge。之后：

- 12 wave 降为 10 个 quadratic-schedule wave；
- lower-right tail 放入 resident kernel；
- 第二 barrier phase 只修复 21 个选定 strict-lower atom；
- 最终收敛为 9-wave momentum 路线；
- 152 CTA 保证 bounded persistent barrier 安全。

代表性 case 从约 197/176 µs 继续降到当前约 163.5 µs。

### batch=60

从八 panel global chain 变成一个 120-CTA block-row resident kernel；
之后又引入：

- packed FP16 causal history；
- K64/stage6 tensor dot；
- owner-history fusion；
- history-only output + dependent FP32 expand；
- matrix-major 改 pair-major terminal task order。

主要阶段曾从约 316.9 降到 294.0，再到约 254 µs，当前 sweep 约
252.7 µs。

## 7. n=2048：从 launch 数量转向数据复用

### batch=2

关键演进：

- 9 个完整 fitted wave + 一个 tail；
- 8 个完整 wave + 两个 hybrid-history correction；
- parent-128 wave 内嵌 dependency subset；
- 最后三个 correction 只计算一次 prefix Gram 并重用两次。

其中 prefix Gram 持久化的 A/B 从 250.367 降到 239.602 µs；后续当前
约 229 µs。

### batch=8

优化焦点是 owner/TRSM：

- 128 factor owner；
- exact local 128-column update 融进 owner/waiter；
- 47 launches 降到 39；
- final history 与 first factor owner 融合；
- 一个 atomic counter 替代两个 readiness words；
- 前两个 TRSM row block 与第二 factor owner 融合。

最后一个变化的相邻完整路线从 416.825 降到 413.307 µs。小于 1% 的
case 改善仍有价值，因为它是 bitwise-equivalent 的纯调度缩短。

## 8. n=4096：每次真正的跃迁都删除大块工作

演进路径大致为：

1. 7 个 full wave + 小 bridge；
2. 6 个 packed-FP16 wave + 253-tile late bridge；
3. quadratic column/diagonal schedule，把 bridge 从 block 10 推到 16，
   253 tiles 降到 136；
4. 5 个 full wave + cubic row-position schedule；
5. final wave 不再写完整 FP32 state；
6. bridge start 推到 block 17，只保留 124/更少目标 tile；
7. batch=2 用共享 descriptor pair 和 raw three-stage pipeline。

六 wave quadratic 版本曾把 batch1/2 的直接 A/B 从约 319.14/662.86
降到 303.98/608.30 µs。当前五 wave 路线约 238.6/433.0 µs。

关闭方向同样重要：

- 4 wave + full bridge 在训练 seed 上接近通过，但 unseen inputs 仍失败；
- Aitken、secant、global Neumann 无法低成本删除 wave；
- sparse causal K suffix 减少的 tensor work 太少；
- cluster2 multicast 的理论 bandwidth ceiling 没转化成 occupancy 收益。

## 9. n=8192：从 persistent panel 到三次 global causal correction

早期 one-grid persistent panel 已把 launch 几乎压到最低，但完整 case 仍约
700 µs；继续做 host-level fusion没有足够 ceiling。突破来自数学与状态：

1. 三个 causal E4 Gram 替代较长 persistent factor 主体；
2. X1 与 precombined state 使用 FP16；
3. 第二 update 不再显式物化 X2；
4. final Gram 与 FP16-rounded output 融合；
5. G0 late output columns 切到 fixed E2M1；
6. 删除完整 FP16 X1，只保留 direct E4 Q1；
7. cut 固定为多 seed 安全的 2304；
8. G1/G2 从 TMEM256 收到 TMEM128；
9. G2 和 G0 epilogue 合并 32-column drain。

里程碑从约 704.35 到 551.25 µs，state elision 进一步到约 543 µs，
cut2304 和资源/epilogue 调整把当前稳定区域推到约 465–468 µs。

这里最重要的教训是 storage semantics 属于数学：`Q8(X1_fp32)` 与
`Q8(FP16(X1))` 有 129,141 个 strict-lower entry 不同，不能把“同一个 X1”
当作可互换状态。

## 10. n=16384：先改变 panel 数学，再处理资源 cliff

主要演进：

- 固定 FP4 global history；
- E4 local Gram 修正；
- 从 8×2048 panel 改为 6 段 `(2048,2048,3072,3072,3072,3072)`；
- 多数 transient state 改 FP16；
- 后续当前路线重组为 4×4096 panel；
- dual-column local E4 尝试以 TMEM256 减 grid；
- 压力测试发现双驻留资源点间歇损坏；
- 改为 single-column、TMEM128、three-stage，安全双驻留。

六段路线先消除四个 major launch 并获得约 2.48% graph 改善，FP16
transient 再获得约 4.99%。最新 TMEM128 local kernel 对完整 case 再改善
约 9.7%，当前约 1.02 ms。

动态 MXFP4、resident FP4/FP8 one-grid、two-step local 和 narrow repair
都有 math 或 kernel 原型，但分别被精度、资源或 2–10× 性能回归关闭。

## 11. n=32768：从 panel 数到 terminal 几何

早期 production 是：

```text
7 × 2048 ordinary + 18432 terminal
```

优化有两条：

### 11.1 缩短 panel schedule

hybrid5 改为：

```text
2048, 3584, 4352, 4352, 18432
```

配套使用 fixed `2^-10`、新的 root line 和 terminal distance correction，
减少三个 ordinary panel，完整 case 改善约 3.5%。

### 11.2 扩宽 terminal work unit

terminal 从较窄输出变成 pair248：

- 一个 CTA 复用 history A；
- TMEM256；
- 四段寄存器 drain；
- CTA 从 10,440 降到约 6,028；
- residency wave 从 36 降到 21；
- terminal 不再写无消费者的 FP4 state。

对应 checkpoint 的 official-style timing约从 3186.56 降到 3086.46 µs；
叠加 hybrid5 后当前约 2.79 ms。

已经关闭的“显眼优化”：

- upper clear 融入 terminal 或 first owner；
- cluster2 multicast；
- NVFP4 + diagonal bridge；
- one-ordinary superpanel 单靠 E4/FP16 history 仍为 scaled 24.12/24.11；
- 使该 superpanel 通过的 sparse-E4 Schur 修正需要约 1.307 ms，完整路线
  反而慢 27.7%；
- invariant 4:8 sparse-right；
- 更宽 TMEM512 owner。

它们共同说明 terminal 已处在 shared/register/TMEM 双驻留边界。下一次大
收益必须减少 history 数学或改变输出表示，而不是继续扩 CTA。

## 12. 贯穿所有尺寸的成功模式

### 模式 A：删除完整阶段

- 少一个 Jacobi wave；
- 少一个 panel；
- 少一次 prefix Gram；
- 少一份 FP16/FP32 state；
- 少一次 standalone bridge。

这是最大的、最可迁移的收益来源。

### 模式 B：用冗余小算术换同步

- n=512,b=16 重算 first factor；
- owner 本地重建 inverse；
- 小块 reciprocal root + Newton。

当同步/global round trip 比几十个小 FMA 更贵时，这种交换成立。

### 模式 C：让依赖由硬件表达

- PDL；
- mbarrier；
- ordinary launch join；
- bounded grid barrier；
- per-matrix wavefront counter。

不使用无界 busy polling，也不依赖“通常会先完成”的隐式顺序。

### 模式 D：围绕资源台阶优化

- TMEM256→128；
- 分开 high-resource compute 与 low-resource clear；
- panel-specific register cap；
- 减少 spills；
- 允许两个 CTA 安全同驻留。

### 模式 E：把失败写成边界

研究目录保留了 124 篇明确含 reject/closed/no-candidate 结论的笔记。
这些文件防止团队重复投入：

- 只在单 seed 通过的系数；
- 只在 math oracle 通过的低精度格式；
- 只在固定 tile pair 正确、full grid 死锁的 barrier；
- 只在 profiler event sum 好看、end-to-end 更慢的融合。

## 13. 一个候选从想法到上线的标准流程

1. 用精确或高层 oracle 求理论数值边界；
2. 把实际 quantization/rounding/state commit 加入 oracle；
3. 做单组件真实 kernel，记录 resources 与 cold-L2；
4. 若组件 ceiling 足够，再接完整 route；
5. fresh seeds、hard seeds、condition families；
6. alternating graph replay 与 cross-shape transition；
7. adjacent A/B，至少一个独立 GPU/进程确认；
8. full correctness 17/17 与 benchmark 15/15；
9. KernelGuard、静态扫描、单文件大小；
10. 冻结 exact artifact、hash、日志和一篇结论笔记；
11. 只修改 `submission.py` 的生产路径，不把 research probe 当提交依赖。
