# Triton 3.7 case-9 partition compatibility fix

Date: 2026-07-29

## Failure

The online benchmark rejected the pre-fix SHA
`00ef600fe6061bfa6b84830eb3446d012d850f2a96600719197c49fa4bf75293`
while compiling `_case9_history139_packed_kernel` for `n=2048,b=8`.
The verifier reported that the `tl.dot` inside
`_case9_history139_task` contained operations without the required
`ttg.partition` attribute.

The packed kernel is fragile because a warp-specialized reduction lives in
a JIT helper invoked twice from one parent program. The local and online
wheels both report Triton 3.7.0, but the local wheel accepts the pre-fix IR;
their verifier/lowering revisions therefore differ behind the same public
version string.

## Fix

The root files route these reductions through the existing
`_TRITON_TMA_WARP_SPECIALIZE_SAFE` gate:

- `_case9_history139_packed_kernel`;
- `_case9_history139_integrated_kernel`;
- `_final_history_owner_tma_kernel`.

On Triton 3.7.0 the reductions retain ordinary software pipelining but do
not create partitioned warp-specialized IR. No mathematical update, task
mapping, precision, output layout, or dependency protocol changed.

## Frozen artifact

```text
submission.py SHA-256
59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560

size
999,456 bytes
```

`submission.py` and `submission_e2e.py` are byte-identical.

## Gates

- Python syntax/import under Torch 2.12.0 + Triton 3.7.0: pass.
- Fresh-cache `n=2048,b=8`: pass, scaled residual 16.
- Four independent fresh caches, all 15 benchmark shapes: 15/15.
- Official correctness: 17/17.
- commit-51e22d mini-training validation: 8/8, fully validated.
- KernelGuard default/strict: valid, zero findings.
- KernelGuard code hash: `bd5cb54550831f84`.
- Forbidden source-token scan: zero.
- Decimal size limit: pass.

Online completion is still required before calling this artifact accepted.

## Performance cost

Thirty alternating 1-GiB-cold pairs on one GB200:

| case-9 history mode | mean | median | best | worst |
|---|---:|---:|---:|---:|
| original warp-specialized | 453.150 μs | 445.344 μs | 436.928 μs | 598.368 μs |
| Triton-3.7 safe pipeline | 480.349 μs | 477.376 μs | 471.456 μs | 527.424 μs |

The median case penalty is 32.032 μs, about 7.19%. Since this affects one of
15 equally weighted entries, the projected total geometric-mean penalty is
about 0.47%. Applied to the user-reported 201-microsecond result, the
projection is approximately 202 microseconds.

This projection assumes all other online cases are unchanged and is not a
substitute for a completed online benchmark.
