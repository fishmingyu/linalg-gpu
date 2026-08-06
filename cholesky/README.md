# Batched dense Cholesky submission

Single-file Blackwell/Triton implementation of batched dense FP32 Cholesky
factorization for the GPU MODE benchmark.

## Submission checkpoint

Submit [`submission.py`](submission.py).

- SHA-256:
  `59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560`
- size: 999,456 bytes
- `submission.py` and `submission_e2e.py` are byte-identical
- local Triton 3.7 fresh-cache gates: correctness 17/17, mini-training 8/8,
  benchmark reconstruction 15/15, KernelGuard default/strict zero findings
- online completion: accepted; leaderboard rank #1 (user-confirmed)

The previous SHA
`00ef600fe6061bfa6b84830eb3446d012d850f2a96600719197c49fa4bf75293`
had a reported online geometric mean of approximately 201 microseconds, but
the current online verifier rejected its warp-specialized `n=2048,b=8`
history kernel. The current checkpoint disables warp-specialized lowering
only for the three affected case-9 history reductions on Triton 3.7.0. The
final online run completed successfully and the user confirmed leaderboard
rank #1. The exact final per-shape timing is not stored in this repository.

The source is deliberately kept below the decimal 1,000,000-byte limit. It
does not contain a precompiled binary or use an alternate CUDA execution
queue.

## Local environment

The pinned development environment is described by `pyproject.toml` and
`uv.lock`:

```sh
uv sync
```

The official evaluator supplies `eval.py`. With that module on
`PYTHONPATH`, the local harness can run correctness or the 15 public
benchmark shapes:

```sh
.venv/bin/python run_official.py --correctness
.venv/bin/python run_official.py --bench --repeats 40
```

## Final archive

The multi-gigabyte working archive under `research/` is intentionally not
versioned wholesale. The commit retains the current production checkpoint,
the strongest locally gated but online-timing-out candidate, compact gate
evidence, and the active-tail FP4 math probes. See
[`research/README.md`](research/README.md).

Optimization is closed after the accepted #1 result. The frozen handoff,
including artifact identity, evidence boundaries, core techniques and
compliance notes, is [`reports/08_final_handoff.md`](reports/08_final_handoff.md).
Research files are historical evidence and must not replace the root
submission without a new complete online gate.

One post-freeze research candidate is retained separately:
[`research/candidate_current_case9_nonws_w8s5_root.py`](research/candidate_current_case9_nonws_w8s5_root.py).
It removes case-9 ordinary-pipeline spills and is about 4.86% faster on that
single local case, but it has not completed a fresh public+secret online run.
It is therefore an archive, not the recommended submission.

## Technical report

The authoritative Chinese project report is
[`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md). It separates online
measurements, local sweeps, projections, and rejected candidates, then
summarizes the algorithms, Blackwell implementation, optimization history,
validation, compliance, and final artifact decision.

[`reports/00_overview.md`](reports/00_overview.md) is the longer historical
narrative; `reports/01` through `07` are technical appendices.
