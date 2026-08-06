# QR recap：Householder、压缩表示与分块更新

## 先记住什么

对 `A ∈ R^(m×n)`，QR 分解写成 `A = QR`：`Q` 的列正交，`R` 为上三角（或上梯形）。
它把“找一组正交方向”和“解三角系统”分开，是最常用的稳定正交化工具之一。

本项目输出的不是显式 `Q`，而是与 `torch.geqrf` 相同的紧凑 Householder 表示 `(H, tau)`：
`H` 的上三角存 `R`，严格下三角存 reflector 尾部；`tau` 存每个 reflector 的系数。
需要 `Q` 时才按 reflector 链重建。这是减少存储和写回的关键接口选择。

## 从数学到实现

第 `k` 个 Householder reflector 选择 `v_k, τ_k`，使得

`P_k = I - τ_k v_k v_k^T`

消去当前列对角线以下的元素。连续相乘得到 `Q = P_0 P_1 …`（具体乘法方向取决于约定），并把 `R` 留在上三角。单 reflector 的更新有顺序依赖；优化的重点是把一段 reflector 组成 panel。

当前实现的层次是：小的 `n=32` 与 `n=176` 使用完整矩阵的 Householder megakernel；更大的形状使用递归/分块 panel，利用 compact-WY 表示与 Tensor-Core trailing update；`n=4096` 则有受条件检查保护的 Gram/CholeskyQR 风格路径。完整边界见 [`qr/ALGORITHM.md`](../../qr/ALGORITHM.md)。

## 怎么运行与验证

先运行总览中的 CPU demo：

```sh
qr/.venv/bin/python demo/math/recap.py --operation qr
```

在目标 CUDA 环境中运行该项目的正式 gate：

```sh
make qr-smoke
python3 scripts/reproduce.py public --algorithm qr
```

验证不能只看 `||A - QR||`；本提交还重建 `Q`，以 FP64 检查重构残差和正交性。GPU 路径只针对 QR2 的指定方阵 shape 优化，其他形状回退到 `torch.geqrf`。
