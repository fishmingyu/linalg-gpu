# 25 ms Optimization Goal

## Objective

Reach a geometric mean runtime of **25 ms or less** over the 13 official
`eigh_py` benchmark cases while satisfying all of the following:

- all 39 official correctness cases pass;
- outputs remain CUDA FP32 `(Q, L)` with ascending eigenvalues;
- the main implementation is Triton or repository-owned GPU code;
- correctness and performance do not require a newer system cuSOLVER than the
  online evaluator provides;
- `torch.linalg.eigh` may remain as a guarded fallback while custom coverage is
  built out.

The active robust candidate is **24.8654 ms** and the measured PyTorch baseline
is **48.1703 ms**.  The target requires another 9.5% geometric-mean reduction
from the active candidate.  Across the 13 rows this is a combined runtime-ratio
The 25 ms target is complete with 39/39 correctness and 13/13 benchmark rows.

## Per-shape Runtime Budget

This is a planning budget, not a requirement that every row hit exactly the
listed number. It yields a projected geometric mean of **22.80 ms**, leaving
margin for paths that miss their individual target.

| Benchmark row | Current | Planning target |
| --- | ---: | ---: |
| `n=32` dense | 0.15 ms | 0.15 ms |
| `n=176` dense | 5.51 ms | 5.30 ms |
| `n=352` dense | 12.26 ms | 12.50 ms |
| `n=512` dense | 64.23 ms | 35 ms |
| `n=1024` dense | 48.52 ms | 30 ms |
| `n=2048` dense | 70.62 ms | 70 ms |
| `n=512` mixed | 116.99 ms | 60 ms |
| `n=1024` mixed | 89.23 ms | 50 ms |
| `n=512` rankdef | 86.63 ms | 60 ms |
| `n=512` clustered | 20.09 ms | 20 ms |
| `n=1024` nearrank | 58.89 ms | 45 ms |
| `n=512` LAPACK even | 83.13 ms | 60 ms |
| `n=1024` LAPACK geometric | 23.89 ms | 24 ms |

The five `n=512` rows carry the largest leverage, followed by the four
`n=1024` rows. Small shapes still matter because ranking uses a geometric mean.

## Milestones

1. **Triton foundation**: fused `n=32` Jacobi, stress correctness, evaluator
   integration.
2. **Block-Jacobi feasibility**: `n=512`, block size 16, one round with measured
   off-diagonal reduction and runtime.
3. **Completed checkpoints**: 40 ms and 35 ms were crossed with 39/39
   correctness; the current robust single-file candidate is 24.8654 ms.
4. **30 ms checkpoint**: completed by numerical-low-rank geometric1024 and a
   one-level repository-owned 2048-to-1024 spectral split.
5. **25 ms target**: extend the custom leaf and graph schedule to n=1024 and
   add a competitive n=2048 path.

## Promotion Gate

A candidate becomes the active `submission.py` path only after:

1. targeted stress cases pass;
2. all official correctness cases pass;
3. every official benchmark case passes its recheck;
4. its full-suite geometric mean is reproducibly better than the current
   active candidate.

Every experiment should record the source file, command, correctness result,
per-case runtime, geometric mean, and the decision to promote or reject.
