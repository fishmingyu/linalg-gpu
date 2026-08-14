# GB200 reproduction evidence

These are checked-in raw evaluator rows, not hand-copied tables.

| File | Artifact | Suite | Result |
|---|---|---|---|
| `gpumode-online-snapshot.json` | GPU MODE public API, verified 2026-08-14 | problems 776, 775 and 774; exact Cholesky case definitions | Cholesky #1; Eigh #4; QR v2 #4 |
| `qr-public.json` | QR `9bc07b…` | 12 public benchmark rows, correctness recheck, 20-repeat cap | 12/12; 0.9519 ms mean geomean |
| `eigh-public.json` | E3631 `67a86e…` | 13 public benchmark rows, leaderboard prewarm, correctness recheck, 20-repeat cap | 13/13; 5.9834 ms mean geomean |
| `eigh-correctness.json` | E3631 `67a86e…` | official 39-case correctness suite, global seed 42 | 39/39 |
| `cholesky-public-local.json` | Cholesky `8af900…` | 15 public shapes, local evaluator-compatible, initial correctness check, 200-repeat cap | 15/15; 0.2071 ms mean / 0.1957 ms best geomean |
| `cholesky-correctness-local.json` | Cholesky `8af900…` | 17-case local replay of the reference contract | 17/17 |
| `environment.json` | host capture | four visible GB200 GPUs and per-project package versions | metadata only |

All geometric means and case counts can be independently recomputed with `python3 scripts/validate_results.py`. The validator also checks that Cholesky case indices 0–14 and every `(batch, n, cond, seed)` tuple agree across the GPU MODE snapshot, `run_official.py`, and the retained local rows. Cholesky uses the public reference generator/checker contract but a locally reconstructed timing harness; its 0.2071 ms local result is not labeled official or substituted for the 0.201531 ms online score.

The Cholesky best geomean is retained because the post-competition successor
can reach 0.1957 ms locally. It is a best-of-run value from the reconstructed
harness, not a new online score; route-level speedup claims rely on controlled
same-allocation A/B measurements documented in the technical report.
