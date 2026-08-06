# E853 current30db small-row decision

Source lock: `30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7`
from `archive/e849_source_30db17d9/freeze.tar.gz`.  Measurements used physical
GPU3 (GB200, 152 SMs), the default CUDA stream, and no foreign GPU process.
The active `submission.py` was not imported or changed by this branch.

## n176

The scored parent median was 0.7702 ms.  CUDA profiling attributed 0.4423 ms
to the 40-CTA packed reduction, 0.1634 ms to the 80-CTA solve, and 0.0833 ms
inclusive to compact-WY replay.  Parent-paired deletion saved only 0.0520 ms
for the output guard plus host synchronization and 0.0776 ms for perfect
replay deletion, both below the 0.08-ms gate.  The reduction has visible SM
underfill, but the previously tested n176 DSM rank-one assistance and cluster
tile remapping were slower, with DSM FP32 partial combine 1.75--2.75x worse.
Without a new ownership or mathematical DAG, n176 is closed.

## n352

The scored parent median in this run was 2.6870 ms.  Nested stage times and
parent-context perfect-deletion savings were:

| Stage | Nested time (ms) | Parent perfect deletion (ms) |
|---|---:|---:|
| route/Lanczos probe | 0.1134 | 0.0404 |
| seven-step symmetric sign | 0.2220 | 0.0722 |
| CQR 0 | 0.2691 | 0.0725 |
| CQR 1 | 0.2464 | 0.1024 |
| CQR 2 | 0.2803 | 0.0871 |
| all three CQRs | 0.7958 | 0.4370 |
| child n176 EVD | 0.8099 | 0.3094 |
| complete split | 1.7641 | 1.7482 |

Probe, sign, every individual CQR, and child compact-WY replay are below the
0.25-ms candidate gate.  The three CQRs pass only as a hypothetical aggregate
and are strictly serial: CQR1 consumes CQR0's projected result, and CQR2
consumes the low basis created by CQR1.  The child leaf passes as a whole, but
its dominant 0.4320-ms one-CTA-per-child reduction and 0.1950-ms two-CTA solve
have no uncovered ownership change; cluster/DSM alternatives are already
closed.  The old persistent CUDA matrix-sign experiment is also slower than
the tiled Triton implementation.

Decision: no actionable candidate clears 0.25 ms, so the E853 small-row
branch closes without a production change.  Full data are in
`results/e853_small_rows_hard_profile_30db17d9.json` and its companion log.
