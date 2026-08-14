# Reproducing the results

## Requirements

- Linux on AArch64;
- NVIDIA GB200 (SM100) for the recorded comparison;
- compatible NVIDIA driver and CUDA 13 runtime;
- `uv`, a C/C++ compiler and standard build tools.
- roughly 25 GB free for three Torch environments plus the shared package cache on filesystems without effective hardlink deduplication.

The system Python on the capture host lacked `Python.h`. `make setup` therefore installs CPython 3.12.13 under `.python/`; this is intentional and does not modify the system interpreter.

## From a fresh clone

```sh
make setup
make check
make smoke
```

Each project has its own `.venv` because the retained artifacts require different Torch/Triton versions. Do not merge these environments merely to reduce disk use.

## Public benchmark reproduction

```sh
make benchmark
```

The target runs and then validates all 12 QR rows, all 13 Eigh rows and all 15 Cholesky rows. QR and Eigh use correctness rechecks and a 20-repeat cap; Cholesky performs its obligatory initial check and uses a 200-repeat cap without checker work inside the timed loop. It also writes Eigh's 39-case and Cholesky's 17-case correctness suites. Eigh uses the leaderboard-style 0.5-second per-case prewarm. New results go to `.build/reproduction/`; they do not silently overwrite the checked-in evidence.

The imported Cholesky snapshot omitted `eval.py`. This recap provides a self-contained compatible evaluator. Its input/check contract mirrors `gpu-mode/reference-kernels` commit `51e22db671d36c1c76091c43c36a44546ba324a1`; its timing loop uses the retained CUDA-event, L2-flush and input-pool semantics, with an initial correctness check before timing. Results are still labeled local evaluator-compatible because byte-for-byte parity with the omitted evaluator cannot be proven.

## Captured GB200 evidence

The checked-in rows are in [`results/gb200/`](results/gb200/). Validate their case counts, status flags and recomputed geometric means with:

```sh
make results-check
```

Generate machine metadata for a new run with:

```sh
python3 scripts/collect_environment.py --output .build/environment.json
```

Before promoting results, copy the raw JSON and environment metadata into a new named directory under `results/`, record artifact SHA-256 values, and review the Git diff.

## Cold start versus steady state

The first import may compile CUDA/C++ or Triton helpers and can take tens of seconds. Compilation time is not included in steady-state CUDA-event measurements, but a successful cold import is still part of the reproducibility gate.

## Research recovery

The curated main branch removes experiment scripts and historical candidates. They remain recoverable at commit `e76f9f5` and on branch `research-history`.
