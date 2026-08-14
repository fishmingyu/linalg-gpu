# Cholesky recap: the triangular square root of an SPD matrix

## Mathematical contract

Every real symmetric positive-definite matrix `A` has a unique
lower-triangular factor `L` with positive diagonal entries such that

`A = LL^T`.

Cholesky requires less work than a general LU factorization and leads directly
to stable triangular solves. Its important precondition is positive
definiteness, not merely symmetry: `x^TAx > 0` for every nonzero `x`.
Semidefinite or indefinite inputs can encounter a non-positive pivot.

## From equations to GPU tasks

Partition one blocked step as

`A = [[A11, A21^T], [A21, A22]]`.

The step computes:

1. `A11 = L11 L11^T`;
2. `L21 = A21 L11^-T`;
3. `A22 <- A22 - L21 L21^T`.

This produces the familiar tile vocabulary:

| Task | Role | Typical GPU character |
|---|---|---|
| POTRF | factor the diagonal tile | small, sequential, on the critical path |
| TRSM | solve the tile column | exposes the next update frontier |
| SYRK | update diagonal trailing tiles | compute-intensive |
| GEMM | update off-diagonal trailing tiles | wide and compute-intensive |

The diagonal panel limits progress while the trailing update provides abundant
parallel matrix multiplication. Lookahead overlaps the next panel with
remaining updates. Cholesky has a comparatively short critical path because
there is no pivot search and fewer panel constraints than LU or QR.

The production checkpoint is a single frozen `submission.py` containing a
shape-specialized, heavily fused portfolio. The four-color tile diagram is a
teaching projection, not a claim about its literal launch boundaries.

## Run and validate

Run the small mathematical demonstration with:

```sh
qr/.venv/bin/python demo/math/recap.py --operation cholesky
```

Run the production gates on the target CUDA environment with:

```sh
make cholesky-smoke
uv --cache-dir .uv-cache run --project cholesky python cholesky/run_official.py --correctness
uv --cache-dir .uv-cache run --project cholesky python cholesky/run_official.py --bench --repeats 200 --no-recheck
```

Validation must check reconstruction `||A - LL^T||`, strict upper-triangle
zeros, finite values, and a positive diagonal. If a real input fails, confirm
positive definiteness or choose an explicit regularization policy rather than
treating the failure as ordinary roundoff.

The input and checking contract comes from a public reference commit, but the
original official evaluator was missing from the imported snapshot. Local
performance is therefore labeled **local evaluator-compatible**. See
[`../../REPRODUCING.md`](../../REPRODUCING.md) and the
[`production technical report`](../../cholesky/reports/TECHNICAL_REPORT.md).
