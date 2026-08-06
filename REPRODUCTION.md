# Reproduction log: this GB200 host

This is a status record, not a leaderboard claim. The full public/secret suites and their exact evaluator inputs remain the authority for performance claims.

## Completed

| Module | Environment created here | Gate run here | Result |
|---|---|---|---|
| QR | Torch `2.13.0+cu130` | `benchmark.py --mode test --case 20,32,1,dense,43214` | pass: compact-factor residual and orthogonality gates |
| QR | same | all 12 public shapes, benchmark mode, 20-repeat cap | **12/12 pass**, mean geomean **0.9540 ms**; raw rows in `.build/qr-public-benchmark.json` |
| Eigh | Torch `2.12.1+cu130`, Triton `3.7.1` | `scripts/build_submission.py --check` | pass: the 11 readable parts semantically match the 959,880-byte artifact |
| Eigh | same | `benchmarks/bench_eigh.py --suite smoke-tests --mode test --continue-on-error` | 6/6 pass: dense, rank-deficient, clustered, diagonal, mixed and geometric-spectrum `n=16` cases |
| Eigh | same | all 13 public shapes, leaderboard prewarm, 20-repeat cap | **13/13 pass**, mean geomean **6.6766 ms**; raw rows in `.build/eigh-public-benchmark.json` |
| Cholesky | Torch `2.12.0+cu130`, Triton `3.7.0` | local `smoke.py` | 2/2 pass: dense `b16,n32` and spectrum `b8,n128` |

All four visible GPUs are NVIDIA GB200 with driver `580.126.20`.

## Local Python toolchain

The system Python has no `Python.h` at `/usr/include/python3.12`; direct system-Python environments cannot launch Triton's driver helper. This checkout therefore installs uv's CPython `3.12.13` under `.python/`, which includes its own `Python.h`, and uses it to create the Eigh and Cholesky virtual environments. No system package installation is needed.

To recreate that local toolchain:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv python install 3.12.13 --install-dir "$PWD/.python"
UV_CACHE_DIR="$PWD/.uv-cache" uv sync --project eigh \
  --python "$PWD/.python/cpython-3.12.13-linux-aarch64-gnu/bin/python3.12"
UV_CACHE_DIR="$PWD/.uv-cache" uv sync --project cholesky \
  --python "$PWD/.python/cpython-3.12.13-linux-aarch64-gnu/bin/python3.12"
```

The full Cholesky 17-case official gate still needs the external `eval.py` supplied by its evaluator; it is not in this repository. The local smoke is intentionally separate from that official claim.

## Commands

```sh
make check
make qr-smoke
make qr-public-benchmark
make eigh-assembly
make eigh-smoke
make eigh-public-benchmark
make cholesky-smoke
```

The root `Makefile` pins `UV_CACHE_DIR` to this checkout because this host's default uv cache path resolves through a stale network-filesystem symlink.
