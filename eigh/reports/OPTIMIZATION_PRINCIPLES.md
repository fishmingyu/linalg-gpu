# Eigh optimization principles

This document is the decision framework for the batched symmetric EVD work.
Every optimization should answer three questions before implementation:

1. Does it reduce mathematical work, or only make the same work faster?
2. Which intermediate tensors, launches, and synchronization boundaries can be removed?
3. Which measured kernel or phase limits the end-to-end geometric mean?

## 1. Mathematical work

For a general dense symmetric matrix with a full dense eigenvector output,
practical algorithms remain cubic.  The output itself is quadratic, but forming
all eigenvectors and applying accumulated orthogonal transforms dominates at
roughly `O(n^3)`.  The useful choices are therefore about constants, hardware
efficiency, and structure.

| Algorithm family | Effective work | Best use in this submission |
|---|---:|---|
| Householder to tridiagonal + tridiagonal EVD + backtransform | `O(n^3) + O(n^2) + O(n^3)` | Robust arbitrary dense matrices; small persistent CUDA kernels |
| Point Jacobi | `O(s n^3)` for `s` sweeps | Very small matrices that fit `A` and `Q` in shared memory |
| Block Jacobi | `O(s n^3)` but GEMM-like | Medium matrices if tiles converge in few sweeps |
| Recursive spectral divide | `O(k n^3)` at each level, geometrically decreasing by level | Replace low-throughput reduction with tensor-core GEMMs |
| Low-rank/range decomposition | `O(n^2 r + r^3)` plus null-space completion | PSD, rank-deficient, and near-rank-deficient profiles |
| Cluster/projector decomposition | `O(k n^3)` with no need to resolve vectors inside a repeated eigenspace | Repeated and clustered spectra |
| Diagonal/banded specializations | `O(n^2)` to `O(n^2 b)` before dense backtransform | Exact diagonal and narrow-band inputs |

The only genuine order reductions come from numerical rank, repeated
eigenspaces, or sparse/banded structure.  For arbitrary dense inputs, the main
strategy is to replace memory-bound or launch-heavy cubic work with blocked
GEMM, lower precision, and early stopping, followed by small invariant-based
repairs.

### Recursive spectral divide accounting

For a balanced split, a cubic phase follows

`T(n) = C_root n^3 + 2 T(n/2)`.

The total cubic coefficient over all levels is

`C_root * (1 + 1/4 + 1/16 + ...) = 4/3 C_root`.

An extra level is useful only when the saved exact leaf solve exceeds the new
projector, orthogonalization, and backtransform work.  This must be decided by
phase timing, not by matrix dimension alone.

## 2. Fusion boundaries

### Householder path

One reflector conventionally performs a norm reduction, reflector scaling,
`A @ v`, a second dot product, and a symmetric rank-2 update.  A persistent
kernel can keep the active matrix and reflector state in shared memory and fuse
all of these operations.  Reflectors should overwrite the eliminated triangle
instead of using a separate workspace.

The tridiagonal stage should fuse Gershgorin bounds, Sturm bisection, twisted
eigenvectors, selective reorthogonalization, sorting, and permutation.  This
stage is quadratic and is not worth splitting into many library calls.

The expensive boundary is the eigenvector backtransform.  Applying one
reflector at a time creates one cluster barrier per reflector.  Grouping
reflectors into compact-WY blocks reduces synchronization and turns the update
into tile operations.  Sorting and the final permuted store should be fused
into the last backtransform kernel.

### Spectral-divide path

- Do not materialize `P = (I - sign(A)) / 2`; apply it as
  `0.5 * (Y - sign(A) @ Y)`.
- Fuse polynomial/sign epilogues with the producing GEMM.  Two dependent GEMMs
  cannot be fully fused without a persistent global synchronization scheme,
  but their elementwise updates need not be separate kernels.
- Treat CholeskyQR as one phase: `Y.T @ Y`, diagonal ridge, small Cholesky or
  inverse, triangular application, and the optional QR2 pass.
- Form only the two diagonal child blocks.  Never form a full transformed
  matrix if the off-diagonal block is discarded.
- Backtransform low and high children with two dense products directly into
  their output column ranges; avoid a zero-padded block-diagonal matrix.
- Reuse `A @ Q` between Rayleigh values, residual certification, and local
  Rayleigh--Ritz repair whenever the full product is already required.
- Fuse sort, gather, and final output layout conversion.

### Dispatch and certification

A cheap classifier kernel is not cheap if `.item()` serializes a queue of
independent inputs.  Prefer a solver that is robust for the entire shape.  When
classification is unavoidable, use continuous matrix invariants, keep the
classifier to one device kernel, and retain exact fallback.

Certification should target the failure geometry of the algorithm.  Random
projections miss single-column residual spikes.  Split-window checks or
adaptive tight-gap columns are cheaper and more reliable for the current
solvers.  Certification should be integrated with an existing `A @ Q` or
Rayleigh stage rather than launching a second full residual calculation.

## 3. Current measured bottlenecks

All numbers below are from E038 on GB200 and use official-sized inputs.

### Small paths

| Path | Current time | Dominant phases |
|---|---:|---|
| `b20,n32` E038 | 0.105 ms | Eight shared-memory Jacobi sweeps; synchronization between 31 cyclic rounds |
| `b20,n32` device-converged | 0.083 ms | Six dense sweeps; in-CTA off-diagonal test; up to eight hard-case sweeps |
| `b40,n176` E038 | 3.60 ms | Householder reduction and reflector backtransform |
| `b40,n352` E038 | 11.00 ms | Root spectral split about 5.1 ms; exact `2 x n176` children about 5.9 ms |
| `b40,n176` packed/tiled final | 1.43 ms | Packed lower A, tiled rank-2 update, global-WY reflector spill |
| `b40,n352` packed children | 6.46 ms | Root spectral split; one-wave batch-80 packed n176 children |

For the n176 CUDA solver, the initial phase counters were approximately 3.20M
cycles for reduction, 0.49M for tridiagonal eigenpairs, 3.26M for
backtransform, and 0.009M for sorting.  The tridiagonal eigensolver is already
small; optimizing it cannot materially change the score.

The selected packed-A/compact-WY kernel changes these phase counters to about
2.15M / 0.41M / 0.87M cycles.  Three changes compound: a logical lower triangle
halves the symmetric rank-2 update, a block of ten reflectors amortizes cluster
barriers, and aliasing packed A with Q reduces shared memory from 200 KiB to
80 KiB.  The last change is especially valuable for n352 because all 80 child
matrices now fit in one scheduling wave.  This is an example where occupancy at
the parent algorithm boundary matters more than isolated child latency.

A later 16x16 lower-triangle tile mapping raises the active reduction threads
from about 88/256 to nearly the whole CTA and reduces the reduction phase from
2.15M to 1.39M cycles.  FP16/BF16 reflector scratch was rejected: raw storage
breaks residuals, while renormalization costs more barriers than it saves.

For n32, a separate classifier would cost most of the two-sweep saving and add
a host-visible decision.  The selected kernel instead reduces the relative
off-diagonal maximum inside the resident CTA after sweep six and exits
uniformly when converged.  This preserves seven/eight sweeps for hard spectra,
reduces the dense case to about 0.083 ms, and demonstrates that convergence is
also a profitable fusion boundary.

### n512 paths

| Path | Time | Main measured costs |
|---|---:|---|
| dense | 63.7 ms | root split 27.7; child split 14.4; exact n128 leaves 14.3; certification 1.1 |
| mixed | 112.2 ms | exact 160-matrix subgroup 51.3; dense subgroup 31.6; PSD/rowscale 15.5 |
| rank-deficient | 90.2 ms | positive-rank recursion 51.6; TRSM 17.9; batched GEMM 22.8; leaf EVD 9.7 |
| LAPACK even | 70.4 ms | root 24.3; child 18.2; exact n128 leaves 14.7; guards about 4.2 |

The common exact n128 leaf solve and the mixed exact subgroup are more valuable
than shaving another fraction of a millisecond from certification.

The final n512 routes add three order/constant reductions:

- one-CTA packed n96/n128 leaves use 48/80 KiB shared memory and avoid DSM;
- rank-deficient matrices use short logspace splits plus sparse Rayleigh--Ritz,
  reducing the official row to about 69.7 ms;
- true bandwidth-16 matrices use an owned 8-CTA band reduction, one-launch
  Sturm/twisted solve, and a shared-resident backtransform.  The band solver is
  15.75 ms, and two-stage overlap lowers mixed512 to about 104.1 ms.

### n1024 and n2048 paths

The current dense path is about 49 ms.  Root plus child splits consume about
27.8 ms.  Exact n256 leaves consume about 18.4 ms.  Six CholeskyQR calls total
about 14.0 ms, including roughly 3.0 ms of TRSM and several milliseconds of
Cholesky work.  The complete profile contains roughly 1,235 launches and 14
host-visible item/stream synchronizations.

This makes exact n256 leaves and CholeskyQR fusion the first targets.  Further
tuning of route statistics or output certification is second order.

The other measured large cases sharpen the algorithm choices:

| Path | Time | Main measured costs |
|---|---:|---|
| mixed n1024 | 89.2 ms | exact heterogeneous path; Householder reduction about 69.1 ms |
| near-rank n1024 | 43.6 ms | positive-rank recursion 32.2 ms; 18 CholeskyQR calls 18.4 ms inclusive |
| geometric n1024 | 26.1 ms | rank-384 exact EVD 14.6 ms; compact-WY 3.1 ms; Cholesky 1.8 ms |
| dense n2048 | 72.1 ms | two exact n1024 children 50.3 ms; root split 19.5 ms |

Splitting mixed n1024 into independent dense and exact subgroups and running
them on two CUDA streams improves that official path from about 89.4 to
85.6 ms.  Applying the same resource-complementary overlap to the exact and
dense sub-DAGs of mixed n512 improves about 120.4 to 108.8 ms.  Three-way
overlap was rejected because the structured solver competes for the same
resources and regresses.  A
second spectral split at n2048 failed shifted-seed residual gates unless made
so conservative that it became slower.  Directly scaling the two-CTA n176
kernel to n128 or a four-CTA scalar Householder to n256 was also rejected:
shared-memory occupancy and serial reflector work made them slower than the
current leaf solver.  Medium leaves require blocked/two-stage reduction, not a
dimension-parameterized copy of the small persistent kernel.

The blocked dense-to-band stage was ultimately successful (2.94 ms for b60
n384 and 9.8 ms for b16 n1024, similarity error near 1e-6), but the ordered
band-to-tridiagonal stage remained 6.7/52 ms and was closed.  For the geometric
case, a robust rank-352 cutoff plus padded compact-WY completion removes 32
modes.  Only its two broad A-squared range products use tensor-core `high`;
CQR, compact-WY, and projected EVD remain at highest precision.  This reduces
the final geometric row to about 22.64 ms while 25 fuzz seeds stay at scaled
eigen residual 179/200 or below.

## 4. Triton versus CUDA

Use Triton when the work is regular and independently tiled:

- continuous input classifiers and reductions;
- selected-column residual checks;
- projector application and polynomial epilogues;
- regular Gram matrices and small fixed tile transforms;
- gather, scatter, packing, sorting helpers, and layout conversion;
- GEMM-like work where a fused epilogue removes an HBM round trip.

Use CUDA when the algorithm needs execution control that Triton cannot express
efficiently:

- thread-block clusters, distributed shared memory, and cluster barriers;
- persistent kernels with hundreds of dependent rounds;
- explicit shared-memory bank layout and more than 100 KiB per CTA;
- warp shuffle recurrences, cyclic Jacobi schedules, and in-place rotations;
- TMA multicast, PDL launch attributes, and exact occupancy control;
- device-side convergence loops or scalar Sturm/twisted recurrences;
- fused Householder reduction and reflector backtransform.

Large dense GEMMs should normally remain on the best available matmul backend
or a CUTLASS-style CUDA kernel.  Reimplementing a standalone GEMM in Triton is
only justified when the surrounding epilogue or unusual layout is the actual
bottleneck.

## 5. Research loop and priority

Every candidate follows this loop:

1. Measure official end-to-end time and phase time on the exact benchmark batch.
2. Record launch count, synchronization count, and top kernels.
3. State whether the proposed change reduces work, HBM traffic, launches, or
   only a constant inside a non-dominant phase.
4. Prototype outside `submission.py`.
5. Test public seeds, evaluator-rotated `+42` seeds, global seed 5907, and broad
   structure seeds.
6. Integrate only after default and strict KernelGuard are clean.
7. Re-run 39 correctness cases and all 13 benchmark cases.

The E074 checkpoint passes 39/39 official correctness cases and all 13
benchmarks in two complete runs at **19.4732 ms** and **19.5092 ms geometric
mean** on the local GB200.  The complete global-seed-5907 suite also passes.
KernelGuard default/strict and the local dispatch audit report no matches.
E074 contains no explicit secondary CUDA execution queue or host worker pool;
the official harness disallows that execution model.  Gains instead come from
packed/tiled small-matrix CUDA, one-warp-per-pair n32 Jacobi, owned rank-176
CholeskyQR for n352, one-CTA leaves, device-side convergence, structure-aware
band solving, short logspace recursion, and mixed-precision range products.

Current priority order:

1. Replace the remaining n256/n352/n1024 exact leaves with a true block
   merge/secular method; the scalar band-to-tridiagonal path is closed.
2. Fuse rank-deficient sparse Rayleigh--Ritz statistics and residual checks so
   `A @ Q` is consumed once without full residual materialization.
3. Continue reducing band16 arithmetic while measuring the combined exact
   batch marginal, not isolated latency.
4. Keep precision changes localized to range-finding GEMMs and require broad
   residual evidence before lowering precision in orthogonalization or EVD.
5. Keep convergence and continuous structure tests on-device; avoid host
   synchronization and shape/seed dispatch.
