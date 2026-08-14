# Provenance and artifact identity

This document records code identity and derivation separately from performance claims. A passing benchmark does not by itself establish authorship or license compatibility.

| Module | Production SHA-256 | Imported source |
|---|---|---|
| QR | `9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a` | `fishmingyu/qrv2-gpu-mode` commit `527ec55cfffeed8eefa5e1500c80d00265e99721` |
| Eigh | `67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603` | local `eigh-submission` commit `66a48a1`; E3631 hybrid |
| Cholesky | `8af90018954e05509b8025d4b1b2e14c1df2620abd576377962adf979cebe45b` | maintainer workspace revision `edf015…`, archived W8/S5 large-shape schedules, and an embedded Cake-Weave `n=16384` tail |

## QR

The wide-panel Householder leaf kernels adapt gau.nernst's QR2 GPU MODE submission, identified in the source by the [GPU MODE QR v2 leaderboard](https://www.gpumode.com/leaderboard/774?tab=rankings). The `zhongmingee` online submission is #4 on B200 as verified on 2026-08-14. The current repository adds shape-specialized full-matrix kernels, recursive panel composition, terminal tails, compact-WY/Tensor-Core updates, conditioning dispatch and graph replay. Detailed boundaries are recorded in [`qr/README.md`](qr/README.md) and [`qr/ALGORITHM.md`](qr/ALGORITHM.md).

The leaderboard attribution does not itself state a source license. The original QR2 source URL and redistribution terms remain unresolved publication metadata; do not infer a license from public visibility.

## Eigh

The production artifact is E3631, a standalone default-stream hybrid assembled from a local `submit_r1` general floor and selected E3629 specialists. Its SHA-256 is `67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603`. The `zhongmingee` online submission is #4 on the [GPU MODE Eigh B200 leaderboard](https://www.gpumode.com/leaderboard/775?tab=rankings), verified on 2026-08-14. A fresh current-machine gate passed all 39 correctness cases and all 13 benchmark rows at a 5.9834 ms mean geomean.

The available reports identify the imported algorithm families and hashes but do not identify public URLs or authors for `submit_r1` / `submit_r2`. Those upstream identities and licenses remain an explicit publication blocker. Do not replace this statement with an inferred attribution.

## Cholesky

The [GPU MODE Cholesky B200 leaderboard](https://www.gpumode.com/leaderboard/776?tab=rankings) lists `zhongmingee` submission 923166 at #1 with a 0.201531 ms score, 11,103 source lines, and full 8/8 post-validation, verified on 2026-08-14. The public API does not expose that source or a source hash. A retained handoff labels SHA `59e277…` as an accepted checkpoint, while the retained `edf015…` workspace revision happens to have the same 11,103-line count as the online record; neither fact proves byte identity, so this repository does not bind the online rank to either SHA.

The current production artifact keeps the `edf015…` revision's small/mid-size routes, restores the archived explicit uniform-descriptor TMA/TMEM schedules for `n=16384` and `n=32768`, and replaces the first three `n=16384` off-diagonal tail updates with an embedded Cake-Weave CUDA implementation. The resulting SHA `8af900…` passed a fresh local 17/17 correctness and 15/15 benchmark gate at 0.207054 ms, but it has not been rerun on the online public/secret evaluator. The online #1 is therefore attributed only to submission 923166, not to this local successor. The exact official case order and leaderboard metadata are retained in [`results/gb200/gpumode-online-snapshot.json`](results/gb200/gpumode-online-snapshot.json).

## Research history

The initial snapshot commit `e76f9f5` and branch `research-history` retain the imported archives, candidate generators, experiment logs and raw research files removed from the curated main branch.
