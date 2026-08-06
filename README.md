# Linalg：从定义到 GPU 实现

维护者：fishmingyu · 1661342068@qq.com

这里的目标不是重复 leaderboard 调参记录，而是提供一条可反复走的路径：

1. 运行 `demos/recap.py`，看到每个分解实际满足的等式；
2. 阅读对应的 `RECAP.md`，把数学对象、数值前提和高性能边界连起来；
3. 需要性能实现时，再进入各子项目的 `submission.py` 与正式 benchmark。

从仓库根目录运行：

```sh
python3 -m pip install -r demos/requirements.txt
python3 demos/recap.py --operation all --size 8 --seed 0
```

这个 demo 只依赖 NumPy，故意不导入 GPU submission；它验证的是数学契约，而不是
Blackwell 上的速度。使用 `--operation qr`、`eigh` 或 `cholesky` 可单独复习。

| 主题 | 要回答的核心问题 | 数学契约 | 实现入口 |
|---|---|---|---|
| [QR](qr/RECAP.md) | 如何把任意矩阵拆成正交基与上三角因子？ | `A = QR`，`Q^TQ = I` | `qr/submission.py` |
| [Eigh](eigh/RECAP.md) | 如何对称对角化实对称矩阵？ | `A = QΛQ^T`，`Q^TQ = I` | `eigh/submission.py` |
| [Cholesky](cholesky/RECAP.md) | 如何利用正定性获得三角平方根？ | `A = LL^T`，`diag(L) > 0` | `cholesky/submission.py` |

## 阅读时的共同检查表

- **输入结构**：一般矩阵、实对称矩阵、严格正定矩阵分别允许什么算法？
- **输出表示**：输出是显式矩阵，还是把中间因子压缩存放？
- **验证方式**：重构残差和结构残差（正交性或三角性）必须同时看。
- **性能边界**：算法的数学依赖不能被 kernel fusion 消除；GPU 优化是在正确的依赖图上减少读写和 launch 开销。

## 快照来源

| 模块 | 快照 | 备注 |
|---|---|---|
| QR | `527ec55` | 来自 `fishmingyu/qrv2-gpu-mode` 的公开当前提交 |
| Eigh | `66a48a1` | 本机 `eigh-submission` 当前提交快照 |
| Cholesky | `cc430d9` | 本机 `cholesky-submission` 当前提交快照 |

性能数值只在其原始环境、完整 gate 和对应源码哈希下有意义。这里不把历史实验文件当作当前结论；各项目根 README 和 `reports/` 才是实现细节与证据的来源。

## 可视化：从算法形状到真实 GPU 空洞

不要把它做成泛泛的“矩阵被吃掉”动画。三张视图使用同一份 tile trace，才有可验证的叙事：

1. **Tile replay**：一个 `5×5` tile 矩阵随时间着色；颜色表示 kernel 种类，而非抽象步骤。
2. **DAG**：同一事件的依赖边；展示可并行宽度和关键路径。
3. **Gantt**：同一事件的 `stream / start / end` 投影；直接暴露 panel 引起的 GPU 空洞，以及 lookahead 是否填平它们。

Cholesky 的 tile 语法用四种颜色：`POTRF`（对角）、`TRSM`（panel）、`SYRK`（对角 trailing 更新）和 `GEMM`（非对角 trailing 更新）。QR 也用四类串行 tile kernel，但 panel 的顺序依赖更长、DAG 更受限。把两者并排，再播放同一规模的 trace，就能自然解释为什么 trailing GEMM 很快而 panel 是 GPU 的瓶颈。

Eigh 不复用这套 tile 动画。它应是一张 phase breakdown：`dense → band/tridiagonal`、`tridiagonal eigensolve`、`back-transform` 三段 stacked bar，标出各段 BLAS level 和 roofline 位置。two-stage reduction 的价值正是把第一段从 BLAS-2 型瓶颈推向 BLAS-3；三对角求解则是另一类问题。

推荐的 demo 顺序是：Cholesky tile replay 与同步增长的 DAG → QR 并排 DAG → 同一 trace 的 Gantt（关闭/开启 lookahead）→ Eigh 的 phase breakdown。动画文件不能手画；采集 `(kernel, tile_i, tile_j, stream, t_start, t_end, dependencies)`，再将其投影为 SVG/canvas 的三个视图。`demos/trace-schema.json` 给出了可稳定生成这些图的最小事件格式。

现在可直接打开 [`visualizer/index.html`](visualizer/index.html) 运行这一套浏览器 demo。它会从调度规则生成 Cholesky/QR 的逻辑 trace；页面显式标作 **model trace**，不冒充 GPU profiler 数据。也可以选择本地 JSON 导入真实 trace，复用同一套 tile、DAG 和 Gantt 渲染器。
