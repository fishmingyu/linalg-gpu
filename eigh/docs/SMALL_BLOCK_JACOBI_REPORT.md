# Resident block-Jacobi n176/n352 report

## Decision

Block Jacobi converges rapidly for the public dense n176/n352 matrices, but the
dependent local eigensolves and block applications cannot meet the promotion
budgets. A full DSM megakernel is not justified by the measured component
floors.

## Convergence

The best common four-block schedules are:

| shape | block | rounds/sweep | passing sweeps | dependent rounds |
|---|---:|---:|---:|---:|
| n176 | 44 | 3 | 3 | 9 |
| n352 | 88 | 3 | 3 | 9 |

The final scaled residuals pass comfortably. The mathematical algorithm is not
the limitation.

## Component floors

For 40 matrices, each round contains 80 local problems:

| shape | local EVD/round | three block applies/round | nine-round projection | target |
|---|---:|---:|---:|---:|
| n176 | 0.312 ms (padded n96) | 0.084 ms | 3.56 ms | 0.50 ms |
| n352 | 0.727 ms (n176) | 0.115 ms | 7.57 ms | 1.80 ms |

The projection excludes gather/scatter, two-sided layout transitions, schedule
synchronization, sorting, and output stores. Reaching the targets requires a
roughly 7x and 4x end-to-end reduction respectively.

A forced single-CTA dense n176 scalar-Jacobi calibration passes after eight
sweeps but takes 30.95 ms. Four and six sweeps take 15.73 and 23.36 ms and fail.
Shared residency alone is therefore insufficient; tensorized block application
and an unrealistically faster local eigensolver would both be required.

## Score economics

If achieved, n176 0.624 to 0.50 ms would move a 7.472 ms geomean to about
7.35 ms. n352 2.323 to 1.80 ms would move it to about 7.33 ms. The score value
is real, but the measured implementation distance makes the expected return
lower than optimizing the existing correct pipelines.

The next target is dependency-aware optimization of the current mixed1024
band chase plus n352 split/CQR fusion, with a 7.35 ms Full13 promotion gate.
