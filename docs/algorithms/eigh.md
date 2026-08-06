# Eigh recap：对称性、正交谱分解与分治

## 先记住什么

若 `A = A^T` 是实对称矩阵，则存在正交矩阵 `Q` 与实对角矩阵 `Λ`，使

`A = QΛQ^T`。

`Λ` 的对角线是特征值，`Q` 的列是对应特征向量。对称性保证特征值为实数且可以选取正交特征向量；这也是 `eigh` 与一般 `eig` 的根本区别。

当前 submission 的接口是 `custom_kernel(data) -> (Q, L)`：输入为批量 CUDA FP32 对称矩阵，输出的 `Q` 按列存特征向量，`L` 为升序 FP32 特征值。

## 从数学到实现

典型主线是先用正交相似变换把稠密对称矩阵规约为带状或三对角结构，再解小而结构化的谱问题，最后把特征向量反变换回来。任一步近似都必须保住两条不变量：

- 谱残差：`||AQ - QΛ||`；
- 正交性：`||Q^TQ - I||`。

这个项目按 shape 和输入结构调度不同的规约、谱求解、修复/guard 路径。读源码时优先从 [`eigh/README.md`](../../eigh/README.md)、[`eigh/reports/README.md`](../../eigh/reports/README.md) 和 production artifact 开始。完整实验史保存在 `research-history` 分支，不进入主阅读路径。

## 怎么运行与验证

先运行基础数学 demo：

```sh
qr/.venv/bin/python demo/math/recap.py --operation eigh
```

目标环境为 GB200 / CUDA 13；项目内的环境与正式检查命令在根 `README.md`。最小本地单元测试是：

```sh
make eigh-smoke
python3 scripts/reproduce.py public --algorithm eigh
```

特征值升序、残差和 `Q` 的正交性都属于接口，而不仅是测试细节。
