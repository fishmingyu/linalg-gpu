# Eigh recap: symmetry and orthogonal spectral decomposition

## Mathematical contract

If `A = A^T` is real and symmetric, an orthogonal matrix `Q` and a real
diagonal matrix `Λ` exist such that

`A = QΛQ^T`.

The diagonal entries of `Λ` are the eigenvalues; the columns of `Q` are the
corresponding eigenvectors. Symmetry guarantees real eigenvalues and permits an
orthonormal eigenbasis, which is the essential difference between `eigh` and
a general `eig` operation.

The production interface is `custom_kernel(data) -> (Q, eigenvalues)` for
batches of CUDA FP32 symmetric matrices. Eigenvalues are ascending, and
eigenvectors are stored by column.

## A phase model, not a tile elimination

A conventional dense symmetric eigensolver has three phases:

1. reduce the full matrix to band form and then tridiagonal form;
2. solve the structured tridiagonal eigenproblem;
3. back-transform the eigenvectors.

The reduction is difficult to feed efficiently to a GPU when scalar
Householder work dominates. A two-stage full-to-band-to-tridiagonal algorithm
trades extra transformations for more BLAS-3 work. The structured eigensolve
has different scaling and dependencies, while the back-transform is again
matrix-multiplication friendly.

This is why the Demo gives Eigh a phase view instead of pretending it follows a
Cholesky-shaped tile DAG. Phase widths represent timing only when they come
from imported instrumentation.

The production artifact also selects alternative spectral-divide, low-rank,
and guarded specialist routes by shape and matrix-derived structure. Every
approximate route must preserve two invariants:

- spectral residual: `||AQ - QΛ||`;
- orthogonality: `||Q^TQ - I||`.

See [`eigh/reports/ALGORITHM_NOTES.md`](../../eigh/reports/ALGORITHM_NOTES.md)
for the exact production route map.

## Run and validate

Run the small mathematical demonstration with:

```sh
qr/.venv/bin/python demo/math/recap.py --operation eigh
```

Run the production gates on the target CUDA environment with:

```sh
make eigh-smoke
python3 scripts/reproduce.py public --algorithm eigh
```

Sorted eigenvalues, residual, and orthogonality are all part of the public
interface. The full experiment history remains on `research-history`; the
main reading path starts at [`eigh/README.md`](../../eigh/README.md) and
[`eigh/reports/README.md`](../../eigh/reports/README.md).
