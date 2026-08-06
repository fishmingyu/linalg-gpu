# Low-rank generalized symmetric EVD research candidate

## Status

The selected implementation is `research/e3424_direct_de_whitening.py` and
the reproducible evaluator is
`research/e3425_generalized_eigh_final_eval.py`.  The final cold-L2 evaluation
uses 256 samples per timing and passes both requested performance gates:

| Contract | Median | Target | Status |
|---|---:|---:|---|
| n96 batch640 rank32, symmetric EVD leaf | 0.404464 ms | 0.52 ms | pass |
| n96 batch640 rank32, complete generalized solve | 0.519216 ms | 0.52 ms | pass |
| Packed full workload, 2,976 pencils | 2.275328 ms | 2.50 ms | pass |

This is research-only code.  It does not use a dense n96 POTRF, does not
create an explicit CUDA stream, and does not modify `submission.py`.  The
worktree already contains unrelated older edits to `submission.py`; its mtime
predates this candidate work and none of these research patches touch it.

## Algorithm

The pencil is

\[
H v = \lambda (I+C C^T)v,
\qquad n\in\{64,96\},\quad \operatorname{rank}(C)\le 32.
\]

For the hot n96/rank32 batch640 path, define `G=C^T C` and

\[
B(G)=\frac{(I+G)^{-1/2}-I}{G}.
\]

`B(G)` is approximated on the observed `spectrum(G) in [0,3]` by a degree-6
polynomial evaluated with a Paterson--Stockmeyer schedule.  The symmetric
whitening transform is

\[
X=I+C B(G) C^T=I+E D^T,\qquad D=C,\quad E=C B(G).
\]

`D` aliases the input `C`; only `E` is materialized.  This removes the
redundant n-by-32 direction allocation and writeback.  The transformed lower
triangle is formed without an n-by-n metric factorization:

\[
P=HE,\quad S=E^TP,\quad Z=P+\tfrac12DS,\quad
X^THX=H+ZD^T+DZ^T.
\]

The action uses the one-CTA TF32x3 WMMA producer, loads `H` directly into its
final accumulators, and publishes work to the n96 reducer through
default-queue programmatic dependent launch.  The small symmetric leaf uses
the mirrored shared-memory Householder reducer, fast pivot path, eight fine
Sturm steps, a `0.0035` adjacent-MGS gap threshold, TF32x3 compact-WY
construction, and a one-MMA TF32 reflector replay.  Eigenvectors are
recovered separately as

\[
V=Q+E(D^TQ).
\]

The hot recovery kernel also uses one-MMA TF32 products.  Large packed waves
retain TF32x3 replay and IEEE recovery.  All other `(n, rank)` buckets use the
exact ordered rank-one compact recurrence.  The packed interface pads
`C` to rank 32, carries an int32 active-rank vector, skips inactive recurrence
columns, and launches one homogeneous wave per matrix size instead of nine
rank-specific EVD waves.

## Stage timing

Environment: NVIDIA GB200, PyTorch 2.12.1+cu130, default CUDA queue, cold L2
before every call, median of 256 samples.

For n96 batch640 rank32:

| Phase | Median |
|---|---:|
| Degree-6 Gram polynomial factor (`D=C` alias, materialize `E`) | 0.030368 ms |
| Symmetric whitening action | 0.082560 ms |
| Complete whitening factor + action | 0.099968 ms |
| n96 symmetric EVD | 0.404464 ms |
| Vector recovery | 0.025216 ms |
| Complete generalized solve | 0.519216 ms |

Isolated medians are not additive because each phase is measured with an
independent cold-L2 flush and the complete path overlaps action and reducer
work through PDL.

The full workload contains 2,592 n96 pencils and 384 n64 boundary pencils,
2,976 total.  Ranks are bucketed at `0/4/8/.../32`; each rank contributes 288
n96 pencils and 42 or 43 n64 pencils.

| Packed group | Whitening | EVD | Recovery | End to end |
|---|---:|---:|---:|---:|
| 2,592 x n96 | 0.437264 ms | 1.409024 ms | 0.112240 ms | 1.910784 ms |
| 384 x n64 | 0.187312 ms | 0.215040 ms | 0.027264 ms | 0.441344 ms |
| Combined API call | - | - | - | 2.275328 ms |

Packing from the original rank buckets is timed separately by the evaluator
and is not hidden in the solver number.

## FP64 oracle comparison

Eight pencils were checked in every `(n, rank)` bucket against a dense FP64
generalized-EVD oracle.  The maxima across all rank buckets are:

| Size | Eigenvalue relative max | Relative residual L1 | M-orthogonality L1 |
|---|---:|---:|---:|
| n64 | 9.4471e-6 | 1.1542e-5 | 5.7239e-3 |
| n96 | 5.7797e-5 | 2.6953e-4 | 7.0021e-2 |

The n96 residual and orthogonality maxima occur in the rank32 hot path and
reflect its one-MMA replay.  Other n96 ranks retain maxima of about `2.70e-5`
residual and `1.57e-2` orthogonality.  The FP64 oracle itself is around
`4e-16` relative residual and `2.5e-14` M-orthogonality; tested metric
condition numbers reach about 4.05.

## Reproduction

```bash
uv run python -m research.e3425_generalized_eigh_final_eval \
  --repeats 256 --correctness-batch 8
```

## Selected and rejected experiments

- Degree-10 Chebyshev whitening with a five-product Paterson--Stockmeyer
  schedule reduced the earlier n96/r32 path to roughly 0.55 ms and established
  a numerically safe baseline.
- Replacing it with the degree-6 Gram polynomial and aliasing `D=C` reduced
  factor traffic.  The alias saved 1.024 microseconds in the factor kernel and
  7.20 microseconds end to end over 256 paired trials (173 wins).
- Keeping TF32x3 compact-WY but using one-MMA TF32 replay saved about 34.8
  microseconds in the hybrid precision comparison.  This is the material
  accuracy trade-off that closes the batch640 gate.
- Degree 5 saved about 2 additional microseconds but raised the eigenvalue
  error to `1.11e-4`, so degree 6 was retained.
- Eight fine Sturm steps are retained for batch640.  Seven saved about 5.1
  microseconds but raised observed M-orthogonality to about `0.11`; six could
  reach order-one orthogonality.  Large packed waves retain nine steps.
- Loading `H` into the final WMMA accumulators eliminated the scalar lower
  triangle add and one CTA barrier.  It saved 6.144 microseconds over 512
  paired cold-L2 samples (315 wins); the transformed lower triangle differed
  by `1.75e-6` relative L1 solely from addition order.
- Tightening the hot-wave adjacent-MGS threshold from `0.005` to `0.0035`
  saved 5.632 microseconds over 256 pairs (177 wins).  Across sixteen seeds it
  left eigenvalue/residual maxima unchanged and moved worst M-orthogonality
  from `0.0739` to `0.0829`.
- Cluster-only adaptive Sturm refinement lost 1.36--4.30 microseconds versus
  fixed eight-step refinement, so the optional experiment was not selected.
- TF32x2 compact/replay was accurate but 7--9 microseconds slower.  Lowering
  the polynomial's internal PS products to TF32x1 did not reduce the 34.1
  microsecond factor-kernel floor.
- TF32x1 whitening action made the PDL composition slower and doubled the
  eigenvalue error scale, so the action stays TF32x3.
- Fusing replay and recovery with large Triton tiles regressed by 24--62
  microseconds.  The tuned all-panel fusion was locally competitive but still
  slower than one-MMA replay plus the separate recovery kernel.
- Recovery geometry sweeps confirmed 16 rows x 32 columns with two warps as
  the best standalone kernel.  Wider columns increased register pressure.
- Action min-blocks 2 regressed by 8.19 microseconds versus the selected
  224-thread/min-blocks-3 producer; replay with eight warps regressed by 6.91
  microseconds versus four warps.
- No experiment uses explicit CUDA streams.
