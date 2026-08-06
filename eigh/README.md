# GPU Mode `eigh_py` Submission Harness

This repository develops and evaluates a batched real-symmetric
eigendecomposition kernel. The competition entry point is:

```python
custom_kernel(data) -> (Q, L)
```

`data` is a CUDA FP32 tensor with shape `(batch, n, n)` containing symmetric
matrices. The columns of `Q` are orthonormal eigenvectors and `L` contains the
corresponding FP32 eigenvalues in ascending order.

## Stable checkpoint

E3156 is the current fully gated and recoverable checkpoint:

- online benchmark: **6960 us**;
- local Full13 geomean: **6.710992, 6.673548, and 6.636125 ms**;
- local median: **6.673548 ms**;
- generated artifact size: **959,880 bytes**;
- `submission.py` SHA256:
  `2b995dc14f865d31be471f6e3f356402dbc0c45621d2b7ae2375210651e32090`;
- readable-source SHA256:
  `afdc7c2e76866d7410196bc7054c3847ea62b7b7ae1ea9587dae58a12f5db2be`.

The exact identity and validation record is in
[`checkpoints/e3156-stable-online6960.json`](checkpoints/e3156-stable-online6960.json).
The standalone recovery archive is
[`archive/e3156_6p6735_online6960_stable_20260711.tar.gz`](archive/e3156_6p6735_online6960_stable_20260711.tar.gz).

This artifact passed:

- semantic AST build and the 1,000,000-byte limit;
- KernelGuard and the default-queue-only audit;
- pytest 46/46;
- official correctness 39/39;
- four official seed rotations, 156/156;
- the historical failure corpus, 23/23;
- n2048 route-equivalence checks, 304/304.

Any source or artifact change creates a candidate, not a new stable baseline.
Promote a candidate only after it passes the same gates and improves the online
benchmark.

## Source and build

Do not edit the generated root artifact directly. The eleven lexically ordered
files under `src/submission_parts/` are the canonical development source.
`scripts/build_submission.py` concatenates them and applies conservative
minification without renaming symbols, changing signatures, folding constants,
or removing annotations.

Check that the generated artifact matches the canonical source:

```bash
.venv/bin/python scripts/build_submission.py --check
```

Regenerate it after an intentional source change:

```bash
.venv/bin/python scripts/build_submission.py
```

The builder compares the complete Python AST and enforces the one-million-byte
submission limit.

## Environment

The target is NVIDIA GB200 (SM100). The locked core environment uses Python
3.12, PyTorch 2.12.1 with CUDA 13.0, and Triton 3.7.1.

Create the standard project environment with `uv`:

```bash
uv sync
source .venv/bin/activate
```

Or use a conventional virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Check CUDA availability, SM100 support, and the minimum correctness path:

```bash
PYTHONPATH=. .venv/bin/python scripts/check_env.py
```

## Correctness and checkpoint audit

Run the local unit suite:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q
```

Run the official 39-case correctness suite:

```bash
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py \
  --suite official-tests --mode test --continue-on-error
```

Verify the stable hashes without running GPU gates:

```bash
PYTHONPATH=. .venv/bin/python scripts/checkpoint_audit.py \
  --manifest checkpoints/e3156-stable-online6960.json --stage verify
```

Run the public quick gate:

```bash
PYTHONPATH=. .venv/bin/python scripts/checkpoint_audit.py \
  --manifest checkpoints/e3156-stable-online6960.json --stage quick
```

Use `--stage correctness` to add the four official rotations and
`--stage regression` to add the historical failure corpus. The audit verifies
the source and artifact hashes both before and after the gates so that results
cannot be attached to code that changed during a run.

## Benchmark

Run the two small baseline shapes:

```bash
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py --suite quick
```

Run all thirteen ranking shapes:

```bash
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py \
  --suite official-benchmarks \
  --leaderboard-prewarm \
  --json-out results/full13_local.json
```

`--leaderboard-prewarm` reproduces the leaderboard's per-case warmup behavior.
Cold runs can overestimate multi-GEMM and multi-kernel routes by several
milliseconds.

The evaluator adds 42 to the declared seed for every benchmark input. Profiling
and fuzzing tools must use the resulting input seed rather than the displayed
seed alone. Do not dispatch on a seed, case name, or benchmark tuple.

Only the default CUDA queue is allowed. The production artifact must not use
explicit or hidden CUDA streams or graph capture.

## Repository map

- `src/submission_parts/`: canonical implementation split by algorithm family;
- `submission.py`: generated single-file upload artifact;
- `scripts/build_submission.py`: conservative builder and size gate;
- `scripts/checkpoint_audit.py`: hash-locked promotion gates;
- `scripts/check_failure_corpus.py`: historical regression and fallback ledger;
- `checkpoints/`: identity manifests and the historical failure corpus;
- `reference.py`: official input generator and FP64 residual checker;
- `benchmarks/bench_eigh.py`: local wrapper with evaluator-compatible semantics;
- `archive/`: recoverable checkpoints that are not active source;
- `research/REPORT.md`: detailed experiment lineage and closed directions.

The core report index and mathematical transformation map are in
[`reports/README.md`](reports/README.md). The optimization history from roughly
20 ms to the current family is in
[`reports/EVOLUTION_REPORT.md`](reports/EVOLUTION_REPORT.md). The reusable
conclusions, closed approaches, and promotion protocol from the E3156 cycle are
in [`reports/LESSONS_LEARNED_20260711.md`](reports/LESSONS_LEARNED_20260711.md).

When recovering an old checkpoint, inspect [`archive/INDEX.md`](archive/INDEX.md)
and extract the archive into a temporary directory. Never extract an archive
over a dirty working tree.
