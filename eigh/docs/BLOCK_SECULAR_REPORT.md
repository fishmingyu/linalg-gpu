# Positive rank-32 block-secular report

## Decision

A true rank-32 block-secular merge avoids 32 sequential scalar rank-one
updates, but robust root finding requires too many full weighted-Gram
evaluations. The measured top-level floor exceeds the 8 ms gate by nearly an
order of magnitude, so the hierarchical implementation is not built.

## Real top-state reference

The top state was captured from the passing hierarchical BD&C reference after
both n512 children had been solved. It has the form

```text
H = diag(D) + U U^T,  D in R^1024, U in R^(1024 x 32).
```

For each shift, the block secular matrix is

```text
M(lambda) = I + U^T (diag(D) - lambda I)^-1 U.
```

Haynsworth inertia additivity gives

```text
neg(H - lambda I) = neg(diag(D) - lambda I) - neg(M(lambda)).
```

All 1024 roots were bracketed using rank-32 interlacing. Direct eigenvectors
were synthesized from the smallest-magnitude eigenvector of each secular
matrix.

## Required root schedule

| inertia evaluations | max root error | max orthogonality error | checker |
|---:|---:|---:|:---:|
| 20 | 3.38e-6 | 1.00 | fail |
| 28 | 1.31e-8 | 0.933 | fail |
| 32 | 8.16e-10 | 0.274 | fail |
| 36 | 5.03e-11 | 0.0309 | fail |
| 40 | 3.11e-12 | 4.42e-5 | pass |

Eigenvectors are substantially more sensitive than eigenvalues because the
secular null vector approaches poles. The complete top merge first passes at
40 FP64-reference evaluations.

## GPU floor

A TF32 weighted-Gram Triton kernel computes every rank-32 secular matrix for
the exact31 top merge in 1.94 ms per evaluation. This excludes 32-by-32
inertia, root updates, null vectors, direct eigenvector synthesis, and
orthogonality repair.

The weighted-Gram-only projection is therefore

```text
40 x 1.94 ms = 77.6 ms.
```

Even a hypothetical 5x CUDA improvement remains above 15 ms and cannot meet
the 8 ms top-merge gate. This is an algorithmic evaluation-count rejection,
not a reason to tune the current Triton tiling further.

## Reusable assets

- `research/e1647_block_secular_weighted_gram.py`: TF32 weighted-Gram floor.
- `research/e1648_block_secular_reference.py`: real top-state inertia, roots,
  and direct vectors.

The next target is resident block Jacobi for n176/n352, where regular sweeps,
small local diagonalizations, and block GEMM application align better with GPU
execution and avoid high-accuracy secular root finding.
