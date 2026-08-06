# E856 dense512 structure / GB200 decision

Source lock: read-only `/tmp/e856_d7692a21/submission.py`, SHA256
`d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8`.
All new measurements used physical GPU3 (GB200, 152 SMs), the default CUDA
queue, and no foreign process.  This branch did not modify production.

## Hard profile

The scored `batch=640,n=512,cond=2,dense,seed=1029` parent measured 17.9987
ms.  Important inclusive stages and optimistic parent-context perfect
deletions were:

| Stage | Inclusive (ms) | Perfect deletion (ms) |
|---|---:|---:|
| active320 complete QR | 3.2933 | 3.2303 |
| complete split320 | 12.1991 | 12.1597 |
| sign schedule | — | 1.2338 |
| retained CQR checkpoint 1 | 0.9370 | 0.8676 |
| retained CQR checkpoint 2 | 1.2313 | 1.1472 |
| Householder complement | 1.1727 | 1.0975 |
| n160 children | 4.2606 | 4.2159 |
| child compact-WY replay | 0.8230 | 0.7536 |
| inner / outer Newton | — | 0.3395 / 0.6842 |
| final finite scan / scan+host guard | 0.1460 | 0.0974 / 0.1585 |

The largest kernels are the child n160 reducer (2.2373 ms), child cluster2
solve (1.2000 ms), two FP32 TRSM uses (1.0107 ms), three POTRF160 uses
(0.9718 ms), and five replay kernels (0.5511 ms).  Route, Lanczos, one
quintic step, merge, and final finite checking are below the 0.25-ms gate.

## CQR deletion is already closed

The two current CQRs are the old checkpoint-1 half2 CQR and checkpoint-2 FP32
CQR; checkpoint 0 is already speculatively skipped behind the inner finite
fallback.

- Deleting current CQR0 is BW491's `skip_middle`.  It fails the actual parent
  immediately: scaled eigen residual 2.94e3.  Replacing it with normalization
  also fails the actual parent at 1.04e3.
- Deleting current CQR1 is E754's final-CQR ownership experiment.  Letting an
  active160 complete QR own the range fails the actual input: raw completion
  has scaled orthogonality 1.81e4; an extra projector still has scaled eigen
  residual 753; projector plus normalization is catastrophic.
- Deleting the already-skipped checkpoint-0 without its finite fallback is
  known to produce nonfinite output on rotation 20260703.  The guard is part
  of correctness ownership, not optional control overhead.

No rotation-first rerun is needed because both retained-checkpoint deletions
already fail the unrotated actual input.

## Complete-QR panel scheduling is below the prototype gate

An isolated profile measures 3.3158 ms for active320 complete QR.  Its three
single-CTA, globally ordered factor panels cost 1.3189 ms total; T96/T128
builders cost 0.1780 ms.  Each panel launches 640 CTAs, or 4.2105 useful waves
on 152 SMs followed by the fifth-wave tail.  Even a perfect cross-panel
scheduler that removes every tail hole can save at most 0.2082 ms, below the
0.25-ms gate.

Panel `j+1` consumes the Gram/T/trailing update after panel `j`, so ordinary
launch overlap is illegal.  A cluster2 split doubles CTAs while preserving
the per-matrix work and aggregate shared footprint at this already saturated
batch; it cannot remove a wave.  Fusing Gram/T into panels 1 and 2 can delete
at most about 0.187 ms of measured kernels.  Panel 0 needs 197,760 bytes of
dynamic shared before T construction; adding the 36,864-byte T scratch would
need 234,624 bytes, above the measured 233,472-byte SM pool.  Therefore an
all-panel resident-T design does not fit, while the fitting subset is below
gate.  The current implementation has also already promoted active320 column
elision and compact 512x320 panel strides (E405/E570).

## Decision

No uncovered stage deletion or CTA-ownership change has a credible parent
budget of at least 0.25 ms.  Direct320, persistent n160 replay, wider/WMMA
TRSM, Newton deletion, and mechanical CUDA rewrites are prior NO-GOs.  Close
E856 without a production candidate.

Evidence:

- `results/e856_dense512_hard_profile_d7692a21.json`
- `results/e856_complete_qr_breakdown_d7692a21.json`
- `results/bw491_dense512_checkpoint_complement_screen.json`
- `results/e754_dense512_inner_cqr_ownership.json`
- `results/e847_dense512_direct320_parent.md`
- `results/e777_dense512_persistent_n160_replay.md`
