# Source snapshots

这些目录是源码副本而非 Git submodule 或嵌套仓库。固定版本在导入时记录，方便复现和追溯，但此 recap 只有一套版本控制边界。

| Directory | Origin | Imported commit |
|---|---|---|
| `qr/` | <https://github.com/fishmingyu/qrv2-gpu-mode> | `527ec55cfffeed8eefa5e1500c80d00265e99721` |
| `eigh/` | local `eigh-submission` snapshot | `66a48a1` |
| `cholesky/` | local `cholesky-submission` snapshot | `cc430d9` |

更新某个实现时，直接替换对应目录的工作树，并更新本表、模块 `RECAP.md` 与验证记录；不要在模块目录内重新初始化 Git 仓库。

