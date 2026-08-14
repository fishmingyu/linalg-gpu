# Symmetric eigendecomposition: algorithm notes

## Contract

For a real symmetric matrix `A`, the production entrypoint returns
`(Q, eigenvalues)` such that

`A = QΛQ^T` and `Q^TQ = I`.

The eigenvalues are FP32 and ascending. The columns of `Q` are their
corresponding FP32 eigenvectors. Validation therefore checks three independent
properties: sorted eigenvalues, the residual `AQ - QΛ`, and orthogonality.

## The conventional three-phase model

A dense symmetric eigensolver is commonly explained as:

1. reduce the full matrix to band form and then tridiagonal form;
2. solve the structured tridiagonal eigenproblem;
3. back-transform the eigenvectors through the accumulated orthogonal changes
   of basis.

This is a better visualization than forcing Eigh into a POTRF-like tile
elimination. The first phase can be limited by low-intensity reduction work;
two-stage reduction exists to move more of it into BLAS-3 updates. The middle
phase is a structured eigensolver rather than a dense matrix animation. The
back-transform is again rich in matrix multiplication.

The browser Demo uses equal-width phases only to show order. A timing breakdown
requires phase instrumentation; without it, the Demo makes no percentage
claim.

## What the production artifact actually does

E3631 is a shape- and structure-specialized hybrid. It uses the serial r1
composed eigensolver as a robust floor and selects measured-winning E3629
specialists where guarded routes passed validation:

| Input family | Selected family |
|---|---|
| `n32` | r1 direct block solver |
| `n176` | E3629 guarded native route |
| `n352` | r1 fast route with residual repair |
| dense or rank-deficient `n512` | E3629 specialists with certificates |
| clustered or mixed `n512` | r1 H4 or serial composed route |
| dense or geometric `n1024` | E3629 specialists with certificates |
| mixed or near-rank `n1024` | r1 serial composed route |
| dense `n2048` | E3629 guarded large solver |

Some specialists use spectral divide, low-rank/range structure, compact-WY
transforms, CholeskyQR-style orthogonalization, or local repair rather than a
literal dense-to-tridiagonal pipeline. The conventional three phases are an
honest conceptual baseline, not a claim that every production route executes
the same kernels.

## GPU design rules

- Replace memory-bound scalar reflector work with blocked transformations when
  the extra representation cost is recovered by GEMM.
- Reuse `A @ Q` across Rayleigh values, residual certification, and local
  repair instead of materializing the same product repeatedly.
- Treat classification as real work: a host-visible scalar probe can serialize
  the queue and erase a specialist's gain.
- Certify the failure geometry of each approximation. Orthogonality and
  residual checks are part of the algorithm, not post-processing decoration.
- Measure the parent route. A faster isolated kernel can still lose after
  occupancy, launch, cache, or fallback effects are included.
- Keep an exact or robust floor for matrices that do not satisfy a specialist's
  guard.

## Evidence boundary

The frozen artifact SHA-256 is
`67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603`.
The retained GB200 run passes 39/39 correctness cases and all 13 public rows at
a 5.9833692742 ms mean geomean.

The original r1/r2 source inputs were not included in the imported snapshot,
so this repository does not claim source-level regeneration. The primary
external reference has since been identified as teelaitila's public GPU MODE
submission `877642`; the retained artifact only partially references it and is
a later hybrid. The artifact, hashes, tests, `research-history` snapshot, and
the attribution in [`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)
form the recovery boundary.
