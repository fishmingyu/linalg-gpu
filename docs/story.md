# The story: dependency versus throughput

The common thread is not “three matrix animations.” It is the boundary between sequential dependency and throughput-friendly bulk work.

For tiled Cholesky, `POTRF` opens the diagonal tile, `TRSM` opens the panel, then `SYRK` and `GEMM` expose a wide trailing update. QR has the same broad panel/trailing split, but reflector construction and application lengthen the dependency chain. The GPU is excellent at the trailing matrix products and comparatively poor at the narrow, ordered panel work.

Eigh needs a different picture. Its useful high-level decomposition is dense-to-band/tridiagonal reduction, a tridiagonal eigensolver, and eigenvector back-transform. Two-stage reduction exists to move more of the reduction into BLAS-3-like work. A tiled elimination animation alone would hide that fact.

The demo therefore has two evidence classes:

- **Model**: generated task graphs that explain classical dependency structure;
- **Measured**: benchmark rows or profiler events tied to an artifact hash, environment and input case.

They can be connected by algorithmic phase or production route, but model durations must never be presented as measured GPU timing.
