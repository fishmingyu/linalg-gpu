# QR recap: Householder reflectors and blocked updates

## Mathematical contract

For `A in R^(m x n)`, a QR factorization writes `A = QR`, where the columns
of `Q` are orthonormal and `R` is upper triangular or upper trapezoidal.
It separates the construction of an orthogonal basis from the solution of a
triangular system and is a standard stable alternative to classical
Gram-Schmidt.

This project returns the same compact Householder representation as
`torch.geqrf`, not an explicit `Q`:

- the upper triangle of `H` stores `R`;
- the strict lower triangle stores reflector tails;
- `tau` stores one coefficient per reflector.

`Q` is reconstructed only when required. Avoiding its eager materialization
reduces storage and writeback.

## From reflectors to panels

At step `k`, a Householder reflector

`Pk = I - tau_k v_k v_k^T`

zeros the entries below the diagonal in the current column. The reflector chain
forms `Q`, while `R` remains in the upper triangle.

One reflector is sequential and has modest arithmetic intensity. A blocked
algorithm groups reflectors into a panel and applies them to the trailing
matrix with a compact-WY representation. This exposes matrix multiplication,
but creates the central GPU tension:

- panel factorization lies on a dependency chain and can leave the GPU
  underfilled;
- the trailing update is wide, parallel, and GEMM-friendly;
- lookahead overlaps the next panel with outstanding trailing work.

The PLASMA-style tile model uses GEQRT, TSQRT, LARFB, and SSRFB tasks to expose
these dependencies. It is useful for comparing DAG width and critical-path
length, but the production artifact fuses many physical launch boundaries.

The current implementation combines full-matrix Householder megakernels for
small `n = 32` and `n = 176`, recursive blocked panels and
compact-WY/Tensor-Core trailing updates for larger cases, and a
conditioning-guarded Gram/CholeskyQR-style route for `n = 4096`. See
[`../../qr/ALGORITHM.md`](../../qr/ALGORITHM.md) for implementation details.

## Run and validate

Run the small mathematical demonstration with:

```sh
qr/.venv/bin/python demo/math/recap.py --operation qr
```

Run the production gates on the target CUDA environment with:

```sh
make qr-smoke
python3 scripts/reproduce.py public --algorithm qr
```

Reconstruction alone is insufficient. The checker reconstructs `Q` from the
compact representation and evaluates both `||A - QR||` and
`||Q^TQ - I||` in FP64. The specialized GPU paths target the specified QR2
square shapes; unsupported shapes fall back to `torch.geqrf`.
