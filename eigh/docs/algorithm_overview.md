# Eigh Optimization Architecture

The active local candidate now passes all invariant checks and improves the
complete benchmark suite from 48.1703 ms to 36.5921 ms geometric mean.  The
main path is a routed tensor-core spectral divide; the two-stage Householder
path remains a numerical reference.

```mermaid
flowchart TD
    A[FP32 symmetric batch A] --> D{cheap structure scan}
    D -->|diagonal / zero / identity| F[direct sorted diagonal factors]
    D -->|supported dense n=512| C[scale and estimate spectral center]
    D -->|unsupported or risky| Z[stable torch.linalg.eigh fallback]

    C --> S[soft matrix-sign iteration]
    S --> P[low/high spectral projectors]
    P --> R[range iteration]
    R --> O[CholeskyQR with 64-block inverse]
    O --> B[Q0.T A Q0: two 256 blocks]
    B --> E[two child eigensolves]
    E --> Q[back-transform eigenvectors]
    Q --> N[one IEEE Newton-Schulz Q correction]
    N --> V[Rayleigh eigenvalues and ascending sort]

    C -. inertia mismatch .-> Z
    V --> G{residual / structure policy}
    G -->|accepted class| OUT[(Q, L)]
    G -->|unsafe class| Z
    Z --> OUT
```

Column normalization inside range iteration is a coalesced Triton kernel with
PDL wait/release.  CUDA Graph replay is useful for the short QR-style custom
DAGs, but not for the large matrix-sign chain where the static-input copy
outweighs launch savings.

The intended repository-owned endpoint replaces both child eigensolves by
recursive spectral divides down to 32x32, then uses the existing Triton Jacobi
kernel. The current blocker is not GEMM throughput: it is finding a split point
whose per-matrix inertia agrees with the fixed batched block size. A center off
by even one eigenvalue can make a sharp projector select an arbitrary
non-invariant subspace.

The alternative exact reference pipeline is:

```mermaid
flowchart LR
    A[Dense A] --> H[14 rank-32 block Householders]
    H --> BT[32x32 block-tridiagonal]
    BT --> BC[Householder bulge chase]
    BC --> T[scalar tridiagonal]
    T --> TE[tridiagonal eigensolver]
    TE --> X[apply stage-2 and stage-1 reflectors]
```

This route is numerically sound, but the current persistent bulge chase alone
costs about 165 ms for b640/n512 and is therefore not the ranked path.
