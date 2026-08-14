# Batched dense Cholesky on Blackwell

This directory contains a locally promoted successor associated with the
`zhongmingee` **#1 B200** record on the
[GPU MODE Cholesky leaderboard](https://www.gpumode.com/leaderboard/776?tab=rankings).
The verified online record is submission 923166 at 0.201531 ms. Its exact 15
case definitions are retained in
[`../results/gb200/gpumode-online-snapshot.json`](../results/gb200/gpumode-online-snapshot.json).

## Production artifact

Submit [`submission.py`](submission.py).

- SHA-256: `8af90018954e05509b8025d4b1b2e14c1df2620abd576377962adf979cebe45b`
- size: 1,091,590 bytes
- `submission.py` is the retained submission entrypoint
- target: NVIDIA Blackwell / Triton 3.7.0
- no precompiled binary and no auxiliary CUDA stream

The public leaderboard API reports 11,103 source lines but does not expose the
online source or its hash. The retained handoff calls SHA `59e277…` an accepted
checkpoint, and the retained `edf015…` revision also has 11,103 lines, but
line count is not proof of byte identity. The rank claim is therefore attached
only to online submission 923166.

The current artifact starts from the `edf015…` revision, retains its
small/mid-size routes, and restores the archived explicit uniform-descriptor
TMA/TMEM pipelines for `n=16384` and `n=32768`. Its `n=16384` route additionally
uses an embedded Cake-Weave CUDA tail for the first three panels. This is a
post-competition, reference-informed successor: after the contest, we studied
implementation ideas from other contestants' solutions and used them while
reworking these routes alongside our own archived schedules and generated
tail.

A same-allocation 30-round graph A/B with a 1 GiB L2 flush improved the
restored `n=16384` and `n=32768` routes by 6.79% and 5.38%, respectively. The
fresh 15-row, 200-repeat-cap local-compatible run reached a 0.207054 ms mean
geomean and a 0.195673 ms best geomean. The best value is numerically below the
historical 0.201531 ms online score, but the local harness and statistic differ;
it is not presented as a new leaderboard result. This successor has not been
rerun online.

## Reproduce locally

From the repository root:

```sh
make setup
make cholesky-smoke
uv --cache-dir .uv-cache run --project cholesky python cholesky/run_official.py --correctness
uv --cache-dir .uv-cache run --project cholesky python cholesky/run_official.py --bench --repeats 200 --no-recheck
```

[`task.py`](task.py) mirrors the input generator and checker from
`gpu-mode/reference-kernels` commit
`51e22db671d36c1c76091c43c36a44546ba324a1`. [`eval.py`](eval.py) supplies the
missing local timing loop. Because the original official evaluator was absent
from the imported snapshot, timing results are labeled **local
evaluator-compatible**, not official.

## Implementation shape

The artifact is a fixed-shape portfolio rather than one generic blocked POTRF.
It dispatches among fused Triton/CUDA paths, persistent small-matrix kernels,
mixed-precision causal-panel methods and guarded large-size routes. The classic
POTRF/TRSM/SYRK/GEMM tile graph remains the right teaching model, but it should
not be presented as a literal profiler trace of this fused implementation.

Start with [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md) for the
curated technical account. The original long-form notes remain available on
the `research-history` branch.

## Research history

The experiment archive, rejected candidates and raw gates are preserved on Git
branch `research-history` at the original curation snapshot. The promoted
artifact passed a fresh 17/17 correctness gate, targeted large-shape A/B, and
a 15/15 local benchmark gate before replacing `submission.py`.
