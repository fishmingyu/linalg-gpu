# GB200 reproduction evidence

These are checked-in raw evaluator rows, not hand-copied tables.

| File | Artifact | Suite | Result |
|---|---|---|---|
| `qr-public.json` | QR `9bc07b…` | 12 public benchmark rows, correctness recheck, 20-repeat cap | 12/12; 0.9519 ms mean geomean |
| `eigh-public.json` | E3631 `67a86e…` | 13 public benchmark rows, leaderboard prewarm, correctness recheck, 20-repeat cap | 13/13; 5.9834 ms mean geomean |
| `eigh-correctness.json` | E3631 `67a86e…` | official 39-case correctness suite, global seed 42 | 39/39 |
| `cholesky-public-local.json` | Cholesky `59e277…` | 15 public shapes, local evaluator-compatible, correctness recheck, 20 repeats | 15/15; 0.2573 ms mean geomean |
| `cholesky-correctness-local.json` | Cholesky `59e277…` | 17-case local replay of the reference contract | 17/17 |
| `environment.json` | host capture | four visible GB200 GPUs and per-project package versions | metadata only |

All geometric means and case counts can be independently recomputed with `python3 scripts/validate_results.py`. Cholesky uses the public reference generator/checker contract but a locally reconstructed timing harness; its numbers are not labeled official or substituted for the accepted online result.
