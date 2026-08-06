# Batched dense Cholesky on Blackwell

This directory contains the frozen single-file Cholesky implementation that
completed the GPU MODE online run and reached leaderboard rank #1
(user-confirmed).

## Production artifact

Submit [`submission.py`](submission.py).

- SHA-256: `59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560`
- size: 999,456 bytes
- `submission.py` and `submission_e2e.py` are byte-identical
- target: NVIDIA Blackwell / Triton 3.7.0
- no precompiled binary and no auxiliary CUDA stream

The final accepted per-shape online timings were not retained, so this
repository does not manufacture an online geometric mean.  Historical local
numbers are documented as historical, not substituted for that missing result.

## Reproduce locally

From the repository root:

```sh
make setup
make cholesky-smoke
cholesky/.venv/bin/python cholesky/run_official.py --correctness
cholesky/.venv/bin/python cholesky/run_official.py --bench --repeats 20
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

Start with the concise handoff in
[`reports/08_final_handoff.md`](reports/08_final_handoff.md), then use
[`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) for the full technical
account. The report index marks older links and measurements explicitly.

## Research history

The experiment archive, rejected candidates and raw gates are preserved on Git
branch `research-history` at the original curation snapshot. They are not
production entrypoints and must not replace `submission.py` without a complete
new gate.
