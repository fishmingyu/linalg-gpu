# BW429 dense1024 CQR checkpoint ablation

| Variant | Checker | Production ms | Candidate ms | Reduction | Gate |
|---|---:|---:|---:|---:|---:|
| call2_normalize | PASS | 25.2691 | 113.6613 | -349.80% | FAIL |
| call2_newton | PASS | 25.3254 | 113.8653 | -349.61% | FAIL |
| call2_reuse_factor | PASS | 24.9008 | 49.7342 | -99.73% | FAIL |
| call3_normalize | PASS | 24.7183 | 112.9398 | -356.91% | FAIL |
| call3_newton | PASS | 24.6935 | 113.1627 | -358.27% | FAIL |
| call3_reuse_factor | PASS | 24.5007 | 113.8208 | -364.56% | FAIL |

Decision: close: no call2/call3 checkpoint replacement passed checker and 3%

All apparent checker passes came from parent recovery rather than a valid
fast-path deletion.  Normalize/Newton and call3 factor reuse returned the
near-exact residual signature of the backend fallback and cost about 113 ms.
Call2 factor reuse caused six observed n512 CQR calls instead of three,
evidence of a complete specialist rerun, and cost about 50 ms.
