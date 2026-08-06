# Production route map

This page maps inputs to implementation families. It is a reading guide, not a promise that each family is a single kernel.

## QR

- `n=32`: full-matrix Householder megakernel with graph replay wrapper;
- `n=176`: full-matrix two-CTA cluster megakernel;
- `n=352/512/1024/2048`: fused panel leaves inside blocked or recursive Householder factorizations, compact-WY composition and Tensor-Core trailing updates;
- guarded `n=4096`: Gram/CholeskyQR-style specialization;
- unsupported shapes: `torch.geqrf` fallback.

## Eigh

Eigh is a portfolio dispatcher. Small fixed sizes, dense specialists, low-rank/geometric paths, rank-deficient/clustered paths and guarded large solvers are selected by shape and device-side structural probes. The promoted production artifact and exact route table must be read together with its artifact hash in `PROVENANCE.md`.

## Cholesky

Cholesky dispatches fixed benchmark shapes across fused Triton/CUDA paths and uses additional validation for selected large size classes. Its conceptual POTRF/TRSM/SYRK/GEMM task graph is useful background, but many production boundaries are fused and should not be relabeled as four separate measured kernels.
