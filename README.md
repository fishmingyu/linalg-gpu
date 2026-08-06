# linalg-gpu

GPU 线性代数的可复现实现与教学型 recap，覆盖 QR、实对称特征分解和 Cholesky。

维护者：fishmingyu · 1661342068@qq.com

这个仓库同时回答三个不同的问题：

1. **数学上是什么**：分解的契约、残差和适用条件；
2. **GPU 上为什么难**：panel、trailing update、关键路径与 arithmetic intensity；
3. **这里实际跑了什么**：shape-specific dispatcher、源码身份、环境和逐 case 结果。

三层内容不会混用。Demo 中的 tile/DAG 是经典算法模型；production benchmark 和 profiler 数据则单独标识为实测证据。

## Quick start

目标复现环境为 NVIDIA GB200 / CUDA 13。首次运行会在仓库内安装带 C headers 的 uv-managed Python，并为三个实现分别建立虚拟环境：

```sh
make setup
make smoke
make serve
```

然后访问 <http://localhost:8000/demo/>。完整公开 benchmark：

```sh
make benchmark
```

详细环境、命令和证据边界见 [REPRODUCING.md](REPRODUCING.md)。

## Implementations

| 算法 | 数学契约 | Production 入口 | 本机公开套件 |
|---|---|---|---|
| [QR](docs/algorithms/qr.md) | `A = QR`, `QᵀQ = I` | [`qr/submission.py`](qr/submission.py) | 12/12，0.9519 ms mean geomean |
| [Eigh](docs/algorithms/eigh.md) | `A = QΛQᵀ`, `QᵀQ = I` | [`eigh/submission.py`](eigh/submission.py) | 39/39 correctness；13/13，5.9834 ms mean geomean |
| [Cholesky](docs/algorithms/cholesky.md) | `A = LLᵀ`, `diag(L) > 0` | [`cholesky/submission.py`](cholesky/submission.py) | 17/17；15/15，0.2573 ms（local evaluator-compatible） |

源码来源、派生关系和仍待确认的第三方署名见 [PROVENANCE.md](PROVENANCE.md)。性能测试方法见 [docs/benchmark-methodology.md](docs/benchmark-methodology.md)。

## Repository map

```text
qr/          QR production artifact、checker 与 benchmark
eigh/        Eigh production artifact、evaluator-compatible harness 与核心报告
cholesky/    Cholesky production artifact、reference contract 与本地 harness
docs/        数学导读、实现路线和测试方法
demo/        Learn / Implementation / Evidence 浏览器演示
results/     纳入版本控制的原始结果与环境元数据
scripts/     bootstrap、复现和结果校验
```

完整实验工作区没有丢失，固定在 Git 分支 `research-history`；主分支只保留理解和复现最终实现所需的资产。

## Citation and license

引用信息见 [CITATION.cff](CITATION.cff)。仓库尚未选择开源许可证；在维护者明确许可证且第三方派生代码的许可关系核清前，不应推断存在再分发或商用授权。
