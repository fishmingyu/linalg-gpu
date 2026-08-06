# Batched dense Cholesky: production technical report

## Frozen artifact

The production entrypoint is [`../submission.py`](../submission.py).

```text
SHA-256  59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560
size     999,456 bytes
target   NVIDIA Blackwell, Triton 3.7.0
result   accepted online; leaderboard rank #1 (user-confirmed)
```

`submission_e2e.py` is byte-identical, but `submission.py` is the only
submission entrypoint. The final online run's per-shape timings were not
retained, so this repository does not claim an online aggregate for this SHA.

## Contract and mathematical structure

For each real symmetric positive-definite FP32 input matrix `A`, the artifact
returns an FP32 lower-triangular factor `L` satisfying

`A = LL^T`, with `diag(L) > 0`.

A classical blocked step factors a diagonal block, solves the block column,
and updates the trailing submatrix:

```text
Akk = Lkk Lkk^T                         POTRF
Lik = Aik Lkk^-T                        TRSM
Aii = Aii - Lik Lik^T                   SYRK
Aij = Aij - Lik Ljk^T                   GEMM
```

This POTRF/TRSM/SYRK/GEMM graph is the teaching model used in the browser
Demo. The production artifact fuses and reshapes many of these boundaries, so
the model must not be presented as a literal profiler trace.

## Production portfolio

The artifact is a benchmark-shape portfolio rather than one generic blocked
factorization:

| Size family | Main implementation strategy |
|---|---|
| `n = 32, 64, 128` | Static register-resident factors, NVVM/PTX paths, and recursive small leaves |
| `n = 256, 512` | Static factor/TRSM/update task graphs with programmatic dependent launch |
| `n = 1024, 2048, 4096` | Finite Jacobi-style waves, active-tail handling, history reuse, and final-state elision |
| `n = 8192, 16384, 32768` | Causal panels, compressed mixed-precision history, and higher-precision local correction |

Shape, batch size, and matrix-derived structure select guarded routes. TMA,
tensor memory, `tcgen05`, barriers, and bounded persistent grids are used to
control movement, accumulation, dependencies, and residency on Blackwell.

## Precision and optimization principles

The public output remains FP32. Lower precision is assigned by role and error
age rather than applied uniformly: recent or numerically sensitive state is
kept at higher precision, while older history may use BF16, FP8, or FP4 with
scaling and local correction.

The largest improvements came from deleting work and state transitions:

1. remove complete waves, unused tails, or redundant Gram work;
2. compress history when its error contribution is bounded;
3. fuse producer/consumer boundaries to avoid materialization and HBM traffic;
4. choose a different mathematical route for a shape or batch regime;
5. shorten dependent-launch or persistent critical paths;
6. tune TMA geometry, residency, warps, stages, and register pressure only
   after the higher-level ownership is correct.

A bounded persistent grid is a correctness requirement as well as a tuning
choice: a grid that cannot be simultaneously resident can deadlock at a global
barrier. Similarly, an isolated FP4 matrix multiply is not automatically a
win if packing and materialization cost more than the saved arithmetic.

## Validation and evidence boundary

The retained local reproduction checks reconstruction, triangular structure,
and positive diagonal entries. On the current GB200 environment it passes:

- 17/17 correctness cases;
- 15/15 public-shape rows in the local evaluator-compatible harness;
- 0.2572833561 ms mean geomean for that local run.

The input/check contract mirrors `gpu-mode/reference-kernels` commit
`51e22db671d36c1c76091c43c36a44546ba324a1`. The imported snapshot did not
contain the official evaluator, so local timing is never labeled official.
Historical KernelGuard gates and rejected candidates are retained on
`research-history`; they do not replace a current run or the frozen SHA.

Reproduce the retained checks from the repository root:

```sh
make setup
make cholesky-smoke
cholesky/.venv/bin/python cholesky/run_official.py --correctness
cholesky/.venv/bin/python cholesky/run_official.py --bench --repeats 20
```

See [`../../REPRODUCING.md`](../../REPRODUCING.md) for environment details and
[`../../PROVENANCE.md`](../../PROVENANCE.md) for artifact origin and licensing
boundaries.
