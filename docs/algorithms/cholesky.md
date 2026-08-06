# Cholesky recap：正定性带来的三角平方根

## 先记住什么

对实对称正定矩阵 `A`，存在唯一的下三角矩阵 `L`（对角元为正），使得

`A = LL^T`。

它比通用 LU 更少工作量，并直接给出一系列稳定的三角求解步骤。关键前提不是“看起来对称”，而是严格正定：对任何非零 `x`，都有 `x^TAx > 0`。半正定或不定矩阵可能在分解中遇到非正 pivot。

## 从数学到实现

按块分解可写为

`A = [[A11, A21^T], [A21, A22]]`，先分解 `A11 = L11 L11^T`，再求
`L21 = A21 L11^{-T}`，最后对 Schur complement 做更新：
`A22 ← A22 - L21L21^T`。

这解释了 GPU 的自然结构：对角块需要可靠的 `potrf`，面板是 triangular solve，尾部是对称 rank-k/GEMM 更新。该项目的生产 checkpoint 是单文件 `submission.py`；报告会区分已完成线上 gate 的路径和仅有局部优势的研究候选。

## 怎么运行与验证

```sh
qr/.venv/bin/python demo/math/recap.py --operation cholesky
```

目标 CUDA 环境中，按项目根 README 建立 `uv` 环境后：

```sh
make cholesky-smoke
cholesky/.venv/bin/python cholesky/run_official.py --correctness
cholesky/.venv/bin/python cholesky/run_official.py --bench --repeats 20
```

至少同时检查 `||A - LL^T||`、`L` 的下三角结构与正对角元。对实际数据，遇到失败应先确认正定性或考虑正则化，而不是把失败当作普通数值误差。本地 harness 的输入/检查契约来自公开 reference commit，但原官方 evaluator 未在导入快照中，因此性能结果始终标记为 **local evaluator-compatible**；具体边界见 [`REPRODUCING.md`](../../REPRODUCING.md)。
