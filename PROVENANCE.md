# Provenance and artifact identity

This document records code identity and derivation separately from performance
claims. A passing benchmark does not by itself establish authorship or license
compatibility. Original repository work is MIT-licensed; named third-party
components retain the terms listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

| Module | Production SHA-256 | Imported source |
|---|---|---|
| QR | `9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a` | `fishmingyu/qrv2-gpu-mode` commit `527ec55…`; partially adapts gau.nernst submission `844219` |
| Eigh | `67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603` | local `eigh-submission` commit `66a48a1`; partially references teelaitila submission `877642` |
| Cholesky | `8af90018954e05509b8025d4b1b2e14c1df2620abd576377962adf979cebe45b` | maintainer workspace revision `edf015…`, archived W8/S5 large-shape schedules, and an embedded Cake-Weave `n=16384` tail |

## QR

QR's primary external reference is gau.nernst's GPU MODE QR v2 submission
`844219`, recorded on the
[problem-774 leaderboard](https://www.gpumode.com/leaderboard/774?tab=rankings).
The wide-panel Householder leaf design is partially adapted from that solution.
The current repository adds shape-specialized full-matrix kernels, recursive
panel composition, terminal tails, compact-WY/Tensor-Core updates, conditioning
dispatch, and graph replay. Detailed boundaries are recorded in
[`qr/README.md`](qr/README.md) and [`qr/ALGORITHM.md`](qr/ALGORITHM.md).

The public source record is part of GPU MODE's KernelBot linear-algebra dataset
and retains its June 9 Researcher Reciprocity License. The `zhongmingee` online
submission is #4 on B200 as verified on 2026-08-14. Attribution and license
links are preserved in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Eigh

Eigh's primary external reference is teelaitila's GPU MODE submission `877642`
on the [problem-775 leaderboard](https://www.gpumode.com/leaderboard/775?tab=rankings).
The r1-style general eigensolver floor partially references that public
solution. E3631 combines the floor with selected E3629 specialists and removes
the imported graph/DAG stream machinery to form a standalone default-stream
hybrid. Its SHA-256 is
`67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603`.

The public source record is distributed in GPU MODE's KernelBot
linear-algebra dataset under the June 9 Researcher Reciprocity License. The
`zhongmingee` online submission is #4 on B200, verified on 2026-08-14. A fresh
current-machine gate passed all 39 correctness cases and all 13 benchmark rows
at a 5.9834 ms mean geomean. The exact upstream record and modification boundary
are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Cholesky

The [GPU MODE Cholesky B200 leaderboard](https://www.gpumode.com/leaderboard/776?tab=rankings) lists `zhongmingee` submission 923166 at #1 with a 0.201531 ms score, 11,103 source lines, and full 8/8 post-validation, verified on 2026-08-14. The public API does not expose that source or a source hash. A retained handoff labels SHA `59e277…` as an accepted checkpoint, while the retained `edf015…` workspace revision happens to have the same 11,103-line count as the online record; neither fact proves byte identity, so this repository does not bind the online rank to either SHA.

The current production artifact keeps the `edf015…` revision's small/mid-size routes, restores the archived explicit uniform-descriptor TMA/TMEM schedules for `n=16384` and `n=32768`, and replaces the first three `n=16384` off-diagonal tail updates with an embedded Cake-Weave CUDA implementation. The resulting SHA `8af900…` passed a fresh local 17/17 correctness and 15/15 benchmark gate at 0.207054 ms, but it has not been rerun on the online public/secret evaluator. The online #1 is therefore attributed only to submission 923166, not to this local successor. The exact official case order and leaderboard metadata are retained in [`results/gb200/gpumode-online-snapshot.json`](results/gb200/gpumode-online-snapshot.json).

The successor is intentionally described as **reference-informed**: after the
competition, some route choices were revised after studying other contestants'
publicly released solutions. This describes design influence, not a claim that
the current Cholesky artifact is a verbatim copy of another submission. The
retained implementation combines the repository's archived schedules with its
generated CUDA tail; code-derived third-party components elsewhere in the
repository are enumerated in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Research history

The initial snapshot commit `e76f9f5` and branch `research-history` retain the imported archives, candidate generators, experiment logs and raw research files removed from the curated main branch.
