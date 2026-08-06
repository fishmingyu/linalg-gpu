# Direct-band block divide-and-conquer research report

## Decision

The hierarchical block divide-and-conquer (BD&C) formulation is mathematically
valid and numerically robust for the logical band matrices produced by E1632,
but its scalar-secular GPU workload cannot meet the promotion budgets. It is
therefore archived as a proved algorithm with a measured performance rejection,
not promoted into `submission.py`.

The next research target is a band-aware Sylvester/Newton correction of the
existing fast coarse eigensolver.

## Mathematical result

The logical dense-reduced matrix has semibandwidth 63; native benchmark band
matrices have semibandwidth 32. Splitting into 64-by-64 blocks produces a block
tridiagonal matrix. An SVD of every neighboring coupling permits the positive
rank-one representation

```text
A = blockdiag(A_i - V_i Sigma_i V_i^T - U_i Sigma_i U_i^T)
    + sum_j Z_j Z_j^T.
```

A balanced merge tree with 64-by-64 leaf eigensolvers and scalar secular
updates reconstructs the complete eigendecomposition. The full mixed1024
`exact31` wave passes with a relative interface-SVD threshold of `3e-3`:

- retained interface rank: 27 to 32, mean 30.76;
- scaled eigen residual: 8.04 / 200;
- scaled reconstruction residual: 10.2 / 400;
- scaled orthogonality residual: 11.2 / 100.

The more aggressive `1e-2` threshold also passes all 31 matrices with scaled
eigen/reconstruction/orthogonality residuals 35.3 / 38.4 / 0.00808 in the
high-accuracy reference.

Repeated poles and zero update components require deflation. A deterministic
lifting at `1e-12` relative scale removes the degeneracy far below the FP32
checker tolerance.

## Secular solver result

Plain bisection needs many iterations because Cauchy eigenvectors are much more
sensitive to root error than the eigenvalues themselves. A two-pole rational
iteration based on LAPACK `xLAED4` reduces the active-root convergence schedule:

| iterations | fraction of active roots |
|---:|---:|
| 1 | 2.95% |
| 2 | 14.90% |
| 3 | 39.91% |
| 4 | 29.92% |
| 5 | 8.83% |
| 6 | 2.71% |
| 7+ | 0.80% |

The mean is 3.38 evaluations, with only 11 roots reaching iteration 12 across
the complete exact31 hierarchy.

Direct FP32 Cauchy vectors can fail when an absolute eigenvalue rounds onto a
pole. Reconstructing corrected weights using the LAPACK `xLAED9` product formula
reduces the representative n128 rotation orthogonality error from NaN to
`9.2e-7`. Stable pole-relative shifts must be retained rather than subtracting
rounded absolute roots.

## Performance rejection

The optimistic root-only Triton floor excludes leaves, SVDs, rotations,
remaining-interface transforms, basis accumulation, panel replay, routing, and
scatter:

| workload | rational root only | promotion budget |
|---|---:|---:|
| n1024 exact31, rank 32 | about 20.6 ms | 15 ms total |
| n512 batch640, rank 32 | about 127.6 ms | 6 ms total |

For n1024, corrected rotation synthesis adds an independently measured
approximately 42 ms if every scalar update is materialized. Fusing rotation
application can remove much of that write traffic, but it cannot remove the
already-over-budget root workload. The n512 batch geometry is a decisive
rejection.

## Reusable assets

- `research/e1638_bdc_secular_reference.py`: hierarchical FP64 BD&C reference,
  deflation lifting, truncation, and rational secular iteration.
- `research/e1639_bdc_exact31_reference.py`: complete exact31 truncation check.
- `research/e1640_rank1_secular_kernel.py`: Triton bisection/rational roots and
  corrected-weight Cauchy synthesis.
- `research/e1643_bdc_rational_exact31.py`: full exact31 rational schedule and
  convergence histogram.
- `research/e1644_bdc_gpu_floor.py`: reproducible rejection floor.

The strongest reusable ideas are positive-rank coupling decomposition,
rank-32 interface truncation, rational root iteration, pole-relative shift
storage, and corrected Cauchy weights. They remain relevant for smaller batches
or for a future block-secular implementation that avoids 32 scalar solves.
