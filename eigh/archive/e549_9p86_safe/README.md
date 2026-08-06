# E549 9.86 ms Safe Checkpoint

This directory preserves the E549 submission that preceded the current stable
line. The competition interface is:

```python
custom_kernel(data) -> (Q, L)
```

`data` is a CUDA FP32 tensor with shape `(batch, n, n)` containing symmetric
matrices. The columns of `Q` are orthonormal eigenvectors and `L` contains the
corresponding FP32 eigenvalues in ascending order.

The archived submission SHA256 is
`4ee7e99c1fefdd8df460fa1c7a518c23e2ef6499f7c4c46a1aaa54d3ca1e3053`.
Its final two exclusive Full13 measurements were **9.8612 and 9.8615 ms**, both
covering all 13 cases.

E549 passed official correctness 39/39, four official seed rotations 156/156,
pytest 46/46, and the local KernelGuard/default-queue audit. E205 remains the
earlier checkpoint that was also audited by the server-side default and strict
KernelGuard configurations.

The promotion evidence at the time was:

- `results/e549_full13_run3_solo.json`;
- `results/e549_full13_run4_solo.json`;
- `results/e549_official39_final.json`;
- `results/e549_seed_rotations_final.json`;
- `results/e549_integrated_mixed1024.json`;
- `results/geometric_active352_promotion.json`;
- `results/e526_dense2048_probe5_paired.json`.

The harness files were derived from GPU Mode
[`reference-kernels`](https://github.com/gpu-mode/reference-kernels/tree/main/problems/linalg/eigh_py)
at commit `1217abfd70913a3b3e6bb349078829e58399a4a6`.

## Historical environment

The target was NVIDIA GB200 (SM100), using Python 3.12, PyTorch 2.12.1 with
CUDA 13.0, and Triton 3.7.1.

```bash
uv sync
source .venv/bin/activate
PYTHONPATH=. .venv/bin/python scripts/check_env.py
```

## Historical validation commands

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py \
  --suite official-tests --mode test --continue-on-error
PYTHONPATH=. .venv/bin/python benchmarks/bench_eigh.py \
  --suite official-benchmarks \
  --leaderboard-prewarm \
  --json-out results/e549_full13_local.json
```

The evaluator adds 42 to each declared benchmark seed. Historical profiling
must therefore use the actual generated input seed. The implementation was a
single file, used only the default CUDA queue, and contained no explicit CUDA
streams.

This directory is a recovery checkpoint, not active source. Copy or extract it
into a temporary workspace before inspection; do not overwrite the current
root `submission.py`.
