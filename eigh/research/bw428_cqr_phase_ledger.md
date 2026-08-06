# BW428 CQR phase ledger

CUDA-event timings on real parent inputs. Production phase profiles include event overhead and are intended for attribution; promotion uses uninstrumented cold paired timings.

## Production phases

| Parent | Phase | Calls | Total ms |
|---|---|---:|---:|
| dense1024 | e084_n512.factor_trsm | 3 | 0.6316 |
| dense1024 | e084_n512.gram | 3 | 0.6575 |
| dense1024 | e084_n512.output_alloc | 3 | 0.0065 |
| dense1024 | e084_n512.potrf0 | 3 | 1.0220 |
| dense1024 | e084_n512.potrf1 | 3 | 0.9718 |
| dense1024 | e084_n512.rhs_trsm0 | 3 | 1.4698 |
| dense1024 | e084_n512.rhs_trsm1 | 3 | 1.5014 |
| dense1024 | e084_n512.rhs_update | 3 | 0.2768 |
| dense1024 | e084_n512.scale | 3 | 0.0364 |
| dense1024 | e084_n512.schur_update | 3 | 0.0947 |
| dense2048 | e084_n512.factor_trsm | 3 | 0.2761 |
| dense2048 | e084_n512.gram | 3 | 0.0647 |
| dense2048 | e084_n512.output_alloc | 3 | 0.0065 |
| dense2048 | e084_n512.potrf0 | 3 | 0.9915 |
| dense2048 | e084_n512.potrf1 | 3 | 0.9603 |
| dense2048 | e084_n512.rhs_trsm0 | 3 | 0.4161 |
| dense2048 | e084_n512.rhs_trsm1 | 3 | 0.4225 |
| dense2048 | e084_n512.rhs_update | 3 | 0.0957 |
| dense2048 | e084_n512.scale | 3 | 0.0306 |
| dense2048 | e084_n512.schur_update | 3 | 0.0442 |
| dense2048 | generic.eye_alloc | 3 | 0.0221 |
| dense2048 | generic.gram | 3 | 0.1725 |
| dense2048 | generic.potrf | 3 | 4.4128 |
| dense2048 | generic.rhs_trsm | 3 | 2.4643 |
| dense2048 | generic.ridge_alloc | 3 | 0.1489 |
| nearrank1024 | generic.eye_alloc | 5 | 0.0357 |
| nearrank1024 | generic.gram | 5 | 1.2648 |
| nearrank1024 | generic.potrf | 5 | 2.3860 |
| nearrank1024 | generic.rhs_trsm | 5 | 4.4181 |
| nearrank1024 | generic.ridge_alloc | 5 | 0.2222 |

## Candidate gate

| Parent | Production | Packed | Reduction | Checker | Gate |
|---|---:|---:|---:|---:|---:|
| dense1024 | 23.4686 | 23.4067 | 0.26% | PASS | FAIL |

Decision: close at dense1024 gate; other candidate parents intentionally skipped
