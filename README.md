# linalg-gpu

Reproducible GPU linear-algebra implementations and teaching-oriented recaps
for QR, real-symmetric eigendecomposition, and Cholesky factorization.

This repository answers three separate questions:

1. **What is the mathematical contract?** The factorization, residuals, and
   domain assumptions.
2. **Why is it difficult on a GPU?** Panels, trailing updates, critical paths,
   arithmetic intensity, and synchronization.
3. **What ran here?** Shape-specialized dispatchers, immutable artifact
   identities, environments, and per-case results.

These evidence layers are deliberately kept separate. The Demo tile diagrams
and DAGs are models of classical algorithms. Retained production benchmarks
are labeled as measurements and bound to exact artifacts and environments.

## GPU MODE placements

The live GPU MODE B200 leaderboards place submissions from `zhongmingee` at:

| Challenge | Placement | Online score | Online record |
|---|---:|---:|---|
| Cholesky | **#1** | 0.201531 ms | [problem 776](https://www.gpumode.com/leaderboard/776?tab=rankings) · submission 923166 |
| Symmetric Eigh | **#4** | 6.916473 ms | [problem 775](https://www.gpumode.com/leaderboard/775?tab=rankings) · submission 877085 |
| QR v2 | **#4** | 1.438939 ms | [problem 774](https://www.gpumode.com/leaderboard/774?tab=rankings) · submission 845164 |

Placements were verified on 2026-08-14. They identify the online submissions;
the exact current repository artifacts and local reproduction runs are tracked
separately below. The checked-in [GPU MODE snapshot](results/gb200/gpumode-online-snapshot.json)
also preserves Cholesky's official case order 0–14.

### Post-competition Cholesky successor

The checked-in Cholesky implementation is newer than the competition upload.
After the contest, its large-shape routes were revised using implementation
ideas studied from other contestants' solutions, then combined with our own
archived schedule restoration and generated CUDA tail. Same-allocation A/B
tests measured 6.79% and 5.38% lower latency on the `n=16384` and `n=32768`
routes. The best retained local geomean is 0.195673 ms, numerically below the
historical 0.201531 ms online score.

That comparison is directional evidence, not a replacement leaderboard score:
the retained local *mean* geomean is 0.207054 ms, and the reconstructed local
harness is not byte-identical to the competition evaluator. Named external
references and their licensing boundaries are recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[PROVENANCE.md](PROVENANCE.md).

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

The checked-in [GitHub Pages workflow](.github/workflows/pages.yml) validates
the static layout and retained evidence before deploying the Git-tracked site
to `https://fishmingyu.github.io/linalg-gpu/`. Enable **Settings → Pages →
Source: GitHub Actions** once the repository is public (or the account plan
supports Pages for private repositories).

## Implementations

| Algorithm | Mathematical contract | Production entrypoint | Retained GB200 evidence |
|---|---|---|---|
| [QR](docs/algorithms/qr.md) | `A = QR`, `Q^TQ = I` | [`qr/submission.py`](qr/submission.py) | 12/12 rows; 0.9519 ms mean geomean |
| [Eigh](docs/algorithms/eigh.md) | `A = QΛQ^T`, `Q^TQ = I` | [`eigh/submission.py`](eigh/submission.py) | 39/39 correctness; 13/13 rows; 5.9834 ms mean geomean |
| [Cholesky](docs/algorithms/cholesky.md) | `A = LL^T`, `diag(L) > 0` | [`cholesky/submission.py`](cholesky/submission.py) | 17/17 correctness; 15/15 rows; 0.2071 ms local evaluator-compatible mean geomean |

The raw rows and machine metadata are under [`results/gb200/`](results/gb200/).
Performance methodology is documented in
[docs/benchmark-methodology.md](docs/benchmark-methodology.md). Source origin,
derivation, and third-party attribution are recorded separately in
[PROVENANCE.md](PROVENANCE.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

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

Citation metadata is in [CITATION.cff](CITATION.cff). Original work in this
repository is released under the [MIT License](LICENSE). Portions that
partially adapt the public GPU MODE submissions by gau.nernst and teelaitila,
the GPU MODE reference contract, and bundled fonts remain under their upstream
terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
