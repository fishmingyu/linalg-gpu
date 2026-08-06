# Production code map

这一层只做入口索引，绝不复制一份“最终代码”造成漂移。每个算法只有一个推荐 production artifact；研究候选保留在其原项目内，不被 recap runner 误执行。

| Algorithm | Canonical production entry | Readable source / assembly | Reproduction gate |
|---|---|---|---|
| QR | [`../qr/submission.py`](../qr/submission.py) | 单一 submission；包含公开 wide-panel kernel 与本项目的递归、调度、guard 组合 | `cd ../qr && uv run python benchmark.py --mode test --case 20,32,1,dense,43214` |
| Eigh | [`../eigh/submission.py`](../eigh/submission.py) | [`../eigh/src/submission_parts/`](../eigh/src/submission_parts/) 按序拼接；`scripts/build_submission.py --check` 验证 artifact | `cd ../eigh && uv run python scripts/build_submission.py --check`，再运行 README 的 gate |
| Cholesky | [`../cholesky/submission.py`](../cholesky/submission.py) | 单一冻结 production artifact | `cd ../cholesky && uv run python smoke.py`；完整 17-case gate 仍需外部 evaluator |

QR 和 Eigh 的“混合最好 kernel”不是把候选文件散落地拼起来：QR 的 dispatcher 统一组合小尺寸 megakernel、递归 Householder panel、Tensor-Core update 和受保护的大矩阵路径；Eigh 的 canonical source 则是 `00`–`90` 十一个按词典序组装的 source parts。两者的组合边界必须由原项目的 correctness gate 保护。

仓库根目录提供统一命令：`make check` 检查布局与可见 GPU，`make qr-smoke`、`make qr-public-benchmark`、`make eigh-assembly`、`make eigh-smoke`、`make eigh-public-benchmark` 和 `make cholesky-smoke` 分别进入各自环境执行 gate；`make serve` 在 <http://localhost:8000> 提供可视化页面。
