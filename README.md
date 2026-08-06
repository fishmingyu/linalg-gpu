# linalg-gpu

Reproducible GPU linear-algebra implementations and teaching-oriented recaps
for QR, real-symmetric eigendecomposition, and Cholesky factorization.

Maintainer: fishmingyu · 1661342068@qq.com

This repository answers three separate questions:

1. **What is the mathematical contract?** The factorization, residuals, and
   domain assumptions.
2. **Why is it difficult on a GPU?** Panels, trailing updates, critical paths,
   arithmetic intensity, and synchronization.
3. **What ran here?** Shape-specialized dispatchers, immutable artifact
   identities, environments, and per-case results.

These evidence layers are deliberately kept separate. The Demo tile diagrams
and DAGs are models of classical algorithms. Production benchmarks and
imported profiler traces are labeled as measurements and bound to exact
artifacts.

## Quick start

The captured environment is NVIDIA GB200 with CUDA 13. On first use, setup
installs a uv-managed Python with C headers inside the repository and creates
one virtual environment for each implementation:

```sh
make setup
make check
make smoke
make serve
```

Open <http://localhost:8000/demo/>. Run every public benchmark with:

```sh
make benchmark
```

See [REPRODUCING.md](REPRODUCING.md) for the exact environment, commands, cold
start behavior, and evidence boundaries.

## Implementations

| Algorithm | Mathematical contract | Production entrypoint | Retained GB200 evidence |
|---|---|---|---|
| [QR](docs/algorithms/qr.md) | `A = QR`, `Q^TQ = I` | [`qr/submission.py`](qr/submission.py) | 12/12 rows; 0.9519 ms mean geomean |
| [Eigh](docs/algorithms/eigh.md) | `A = QΛQ^T`, `Q^TQ = I` | [`eigh/submission.py`](eigh/submission.py) | 39/39 correctness; 13/13 rows; 5.9834 ms mean geomean |
| [Cholesky](docs/algorithms/cholesky.md) | `A = LL^T`, `diag(L) > 0` | [`cholesky/submission.py`](cholesky/submission.py) | 17/17 correctness; 15/15 rows; 0.2573 ms local evaluator-compatible mean geomean |

The raw rows and machine metadata are under [`results/gb200/`](results/gb200/).
Performance methodology is documented in
[docs/benchmark-methodology.md](docs/benchmark-methodology.md). Source origin,
derivation, and unresolved third-party attribution are recorded separately in
[PROVENANCE.md](PROVENANCE.md).

## Repository map

```text
qr/          QR artifact, checker, benchmark, and algorithm notes
eigh/        Eigh artifact, evaluator-compatible harness, and reports
cholesky/    Cholesky artifact, reference contract, harness, and report
docs/        Mathematical recaps, implementation map, and methodology
demo/        Learn / Implementation / Evidence browser demonstration
results/     Versioned raw results and environment metadata
scripts/     Bootstrap, reproduction, and result validation
```

The complete experiment workspace is preserved at commit `e76f9f5` and on the
Git branch `research-history`. The main branch contains only assets required
to understand and reproduce the final implementations.

## Citation and license

Citation metadata is in [CITATION.cff](CITATION.cff). This repository does not
yet declare an open-source license. Do not infer redistribution or commercial
rights until the maintainer selects a license and the licensing of derived
third-party code has been resolved.
