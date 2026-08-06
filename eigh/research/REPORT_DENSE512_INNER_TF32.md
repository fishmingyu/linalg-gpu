# Dense512 E083 projected-EVD profiling and TF32 Newton candidate

Date: 2026-07-03. Device binding for every measurement and check:
`CUDA_VISIBLE_DEVICES=1` (physical GPU1). No extra CUDA streams, seed/position
dispatch, or edits to root `submission.py` were used.

## Current route and profile

Official benchmark `data_list` has one item for this shape. `eval.py` increments
the declared seed 1029 before generation, so the actual input is seed 1071,
`batch=640, n=512, cond=2, case=dense`.

Representative E083 phase profile on that input:

| Phase | ms |
|---|---:|
| outer complete QR | 4.077 |
| seven sign iterations | 1.297 |
| three n160 CQR checkpoints | 3.060 |
| Householder complement | 2.591 |
| two child n160 EVDs | 4.566 |
| inner n320 Newton | 1.686 |
| outer n512 Newton | 1.368 |
| complete copied route | 23.615 |

The inner Newton was entirely under `torch.set_float32_matmul_precision("highest")`.
It is followed by another full n512 Newton step, making the inner update an
appropriate location for TF32 while preserving the mathematical correction.

## Candidate

Uniformly change the inner n320 Newton precision in `_e083_split320` from
`"highest"` to `"high"` for both `vectors.mT @ vectors` and the following
`torch.baddbmm`. All inputs in the route receive the same algorithm.

The integration delta is one setting change immediately before:

```python
gram = vectors.mT @ vectors
vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
```

## Full-row result

Using the current root source hash
`38b509185919363764b4c1b4d2f5040f51c9d3fbe10c8fd174e5d53ec5255fa7`:

| Version | median full `custom_kernel` time |
|---|---:|
| baseline | 24.5015 ms |
| candidate | 23.1774 ms |
| improvement | **5.713%** |

An earlier seven-repeat run gave 23.9258 -> 22.7297 ms (**5.262%**), so the
improvement reproduced across runs despite the absolute clock shift.

The official full batch passed with candidate maxima:

- scaled eigen residual: 191 / 200
- scaled reconstruction residual: 126 / 400
- scaled orthogonality residual: 50.2 / 100

Validation:

- 21 independent cond2 seeds, direct candidate E083 core, batch32: 21/21 pass.
- 21 seeds spanning cond1/2/3 through actual `custom_kernel`: 21/21 pass.
- Official full benchmark input, batch640: pass.

## Rejected pass removals

| Ablation | Result |
|---|---|
| delete inner Newton | fails orthogonality (scaled 1740) |
| keep FP32 Gram, TF32 update only | passes, but only ~2.1% direct gain |
| remove one of three subspace CQR checkpoints | fails eigen residual (scaled 793) |
| six rather than seven sign iterations | fails orthogonality (scaled 171) |
| remove boundary32 repair | fails eigen residual (scaled 207) |

This identifies the precision switch—not a pass deletion—as the safe >=5%
candidate. Reproduction scripts are `profile_dense512_split.py`,
`test_dense512_ablations.py`, and `validate_dense512_inner_tf32.py`.
