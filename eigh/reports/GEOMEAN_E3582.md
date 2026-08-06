# E3582 overall-geomean research candidate

## Decision

Keep `E3386 Cuppen + FP16 m128/n32 consumer` as the current net-new research
candidate.  Do not include the dense1024 or dense2048 FP8 branches in this
combined candidate.

The control is the unchanged current stable source:

`9157bf06bc0621af69bec34f6b37e956b1f75eb2de31c7d3eba4a3bb91df1dd7`.

The generated candidate source is:

`f5158b741355cf23670ecb38cee4fe2bab40c8bfd2a7557cb187a57efd3d4125`.

The candidate starts from `research/candidates/e3386_submission.py`.  Its
Cuppen consumer changes the basis/Cauchy tensor-core dot from TF32 inputs to
FP16 inputs with FP32 accumulation, and changes the output geometry from
`BLOCK_M=64, BLOCK_N=32` to `BLOCK_M=128, BLOCK_N=32`.  It uses eight warps,
two stages, the default CUDA queue, and no explicit streams.

## Net result versus current stable

The official mixed1024 parent was measured in five 31-pair rounds after
symmetric prewarming:

| Round | Current ms | Candidate ms | Delta ms | Wins |
|---:|---:|---:|---:|---:|
| 1 | 36.4419 | 35.8288 | -0.6131 | 31/31 |
| 2 | 36.3996 | 35.8548 | -0.5447 | 31/31 |
| 3 | 36.3919 | 35.8032 | -0.5887 | 31/31 |
| 4 | 36.3722 | 35.8244 | -0.5477 | 31/31 |
| 5 | 36.3836 | 35.8094 | -0.5743 | 31/31 |

The median mixed1024 speedup is `1.016113x`, with 155/155 paired wins.  Since
Full13 is an equal-weight geometric mean, the projected overall speedup is
`1.001230x`, or a `0.1229%` runtime reduction.  Applied mechanically to the
6960-us score, this projects to about `6951.4 us`.

The candidate passes Full13 13/13.  The official mixed1024 checker reports
scaled eigen/reconstruction/diagonalization/orthogonality residuals of
`159 / 101 / 97.4 / 46.3`.  Both FP16 geometries screened in E3580 passed all
five benchmark seed rotations; the selected geometry was faster.

Relative to the original archived 6960 source, the broader E3576 comparison
also includes already-landed improvements in the current stable source and
shows about `1.16%` local geomean speedup.  That figure is not net-new and must
not be attributed solely to this candidate.

## Excluded branches

- Dense1024 two-step FP8 saved about `0.060 ms` against the archived 6960
  source, but only `0.004 ms` against current stable.  It is neutral in the
  actual combined baseline.
- Dense2048 `b32 x 512` FP8 passed five seed rotations, but saved only about
  `0.010 ms` in the parent, contributing roughly `0.003%` to Full13.
- Mixed1024 `b34 x 512` FP8 was locally fast but parent-level timings were not
  robust.
- Three-step dense1024 FP8 failed one of five seed rotations.

## Reproduction

```sh
.venv/bin/python -m research.e3575_cuppen_mixed1024_recheck
.venv/bin/python -m research.e3579_cuppen_fp16_geometry_sweep
.venv/bin/python -m research.e3580_cuppen_fp16_winner_gate
.venv/bin/python -m research.e3582_current_cuppen_fp16_final_gate
```

Primary evidence:

- `results/e3575_cuppen_mixed1024_recheck.json`
- `results/e3579_cuppen_fp16_geometry_sweep.json`
- `results/e3580_cuppen_fp16_winner_gate.json`
- `results/e3582_current_cuppen_fp16_final_gate.json`

All work is research-only.  `submission.py` remains unchanged at the control
SHA above.
