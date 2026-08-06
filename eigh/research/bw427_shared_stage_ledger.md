# BW427 shared-stage ledger

All times are CUDA-event milliseconds on real benchmark inputs. Stage values are inclusive and can overlap through nesting.

| Parent | Variant | Total | Spectral split | CQR | Leaf | Dense→band | Band→tri | Leaf replay | Checker |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense1024 | production | 23.681 | 17.381 | 8.413 | 3.250 | 0.000 | 0.000 | 0.331 | PASS |
| dense1024 | diagonal_only | 23.968 | 17.502 | 8.389 | 3.264 | 0.000 | 0.000 | 0.331 | PASS |
| dense2048 | production | 35.346 | 19.028 | 10.894 | 13.600 | 2.563 | 7.847 | 1.878 | PASS |
| dense2048 | diagonal_only | 35.292 | 18.792 | 10.716 | 13.797 | 2.734 | 7.866 | 1.885 | PASS |
| nearrank1024 | production | 39.778 | 25.308 | 13.300 | 0.692 | 0.000 | 0.000 | 0.128 | PASS |
| nearrank1024 | diagonal_only | 39.198 | 24.965 | 13.140 | 0.691 | 0.000 | 0.000 | 0.128 | PASS |

## Cold paired parent result

| Parent | Production | Candidate | Reduction | Speedup | Gate |
|---|---:|---:|---:|---:|---:|
| dense1024 | 23.422 | 23.433 | -0.04% | 0.9996 | FAIL |
| dense2048 | 33.626 | 33.607 | 0.06% | 1.0006 | FAIL |
| nearrank1024 | 32.890 | 33.054 | -0.50% | 0.9950 | FAIL |

Candidate: diagonal-only Rayleigh child projection. It avoids the two discarded cross blocks and does not change split, CQR, leaf, or backtransform mathematics.

Decision: close: diagonal-only projection did not clear checker+3% on all three shared parents
