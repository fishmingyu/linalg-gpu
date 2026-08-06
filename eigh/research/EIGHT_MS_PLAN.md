# Full13 8-ms execution plan

## Objective and frozen reference

The external target is a stable Full13 geometric mean at or below 8.0 ms.
The engineering target is 7.7--7.8 ms so ordinary device-frequency variation
does not erase the result.

### Current validated B200 candidate (E912)

The active source is SHA256
`fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39`,
archived at `archive/e912_candidate_fbf45750_freeze.tar.gz`.  Its two
exclusive Full13 means are **8.6163 and 8.5761 ms**.  E912 pairs nearrank's
four n96 complete-QR replay nodes into two T192 nodes, saving0.367 ms at the
parent with21/24 wins.  All release gates pass.

### Previous validated B200 candidate (E908)

The active secret-hardened source is SHA256
`c3be9baf95931906ec5690023e1bc14b5573d32cec96ce646b8b21252b0faf65`,
archived at `archive/e908_candidate_c3be9baf_freeze.tar.gz`.  It retains
E906's 8.6115/8.5743-ms performance stack and fuses repeated512 Sylvester
rotation construction with an internal risk flag.  An extra benchmark-size
rotation that failed E906 now passes; official39, rotations156, pytest46,
KernelGuard default/strict, and no-stream audit also pass.  Parent A/B is
slightly positive, so the guard has no measured performance tax.

### Previous validated B200 candidate (E906)

The active submit-safe source is SHA256
`428b7090da7c84e76cbc885ecd706aa91ba39281ce7c9a11f2b1ca54b415e53d`,
archived at `archive/e906_candidate_428b7090_freeze.tar.gz`.  Its two
GPU0-exclusive Full13 means are **8.6115 and 8.5743 ms**.  Official39,
rotations156, pytest46, current KernelGuard default/strict, and the
no-stream/Event scan pass.

E906 prebuilds accurate H64 operators for mixed512 and replays each with a
three-term FP16 residual split, preserving production-level band residuals
without polar refinement.  The live replay stage drops from about1.76 to
1.00 ms and the parent paired saving is0.885 ms.  At the 8.5929-ms two-run
mean, the remaining gap is0.929 aggregate log units: 6.90% uniformly or
14.35% across six large rows.  The next lane should address the newly
reproduced mixed512 non-band rotation failure while seeking a grouped-wave
performance win, or move to a shared n1024/dense2048 asset with at least
0.5-ms parent impact.

### Previous validated B200 candidate (E902)

The active submit-safe source is SHA256
`e66a53601423f7927b0136162b7a44c89dda6409bf235327e1af93dc51b3a659`,
archived at `archive/e902_candidate_e66a5360_freeze.tar.gz`.  Its two
GPU0-exclusive Full13 means are **8.6297 and 8.6173 ms**.  Official39,
rotations156, n1024 fuzz16, pytest46, KernelGuard default/strict, and the
no-stream/Event scan pass.

E902 co-designs mixed1024's exact31 H64 builder/replay around FP16 tensor
inputs and FP32 accumulation without standalone casts.  Complete replay is
1.75--1.78 ms versus roughly2.92 ms at E886, and the mixed1024 parent saves
about1.25 ms.  The two-run mean is 8.6235 ms, a small improvement over E886's
8.6358-ms two-run mean, though E886 retains the best individual 8.6029-ms run.
At 8.6235 ms the remaining 8-ms gap is0.976 aggregate log units: 7.79%
uniformly or17.66% across six large rows.  The next work must improve a
second large row; the replay's remaining builder/clone/apply ledger is only
about0.409/0.046/1.329 ms and adjacent-operator fusion regresses.

### Previous validated B200 candidate (E886)

The active submit-safe source is SHA256
`c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896`,
archived at `archive/e886_candidate_c2a2cdf3_freeze.tar.gz`.  Its two
GPU0-exclusive Full13 means are **8.6687 and 8.6029 ms**.  The complete
correctness, fuzz, pytest, KernelGuard, and no-stream gates pass.  E886 removes
synchronous Cholesky error checks only inside the already-certified
dense2048 and nearrank1024 routes, saving about 0.72 and 2.18 ms respectively
at paired parents.

The remaining 8-ms gap is 0.945 aggregate log units: 7.01% uniformly or
14.57% over six large rows.  Full n2048 Householder completion and last-low-CQR
polar substitution are now measured negative boundaries.  The next major
work must reduce arithmetic/dependency depth in mixed512/mixed1024 or share a
new solver level across rankdef/LAPACK/dense rows; further unchecked-factor
expansion is below the parent gate.

### Previous validated B200 candidate (E879)

The active submit-safe candidate is SHA256
`3d079df5860a8c2c9da93643bea4b3d573b7350d506e51e4db5cd3e2e6c5b475`,
archived at `archive/e879_candidate_3d079df5_freeze.tar.gz`.  Its two
same-device exclusive Full13 mean geomeans are **8.7076 and 8.7040 ms**.
Official39, rotations156, n2048 fuzz16, pytest46, KernelGuard default/strict,
and the no-stream/Event scan all pass.  E879 removes two dense2048 root GEMMs
by forming the trailing-coordinate complement directly; paired parent saving
is 0.6591 ms with 22/24 wins.

The remaining 8-ms gap is 1.097 aggregate log units, equivalent to 8.09%
uniformly or 16.81% across six large rows.  The next lane is a cluster4
n2048x1024 Householder completion, gated first by a measured stage model: it
must replace enough of the current root finish to save at least 2 ms at the
complete parent.  E864 is the preceding frozen recovery point.

### Previous validated B200 candidate (E854)

The active candidate is SHA256
`d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8`,
archived at `archive/e854_candidate_d7692a21_freeze.tar.gz`.  It retains the
E843 B200 stack below and adds two route-local, source-attributed wins:

- mixed512 lowrank children reuse the fixed CUDA n192 solver, deleting the
  n192-to-n96 split, four n96 leaves and their merge; the enclosing n512
  Newton also makes the internal root Newton redundant.  Full parent paired
  saving is 1.161 ms with 20/20 wins and six route rotations pass;
- LAPACK-even's root replaces three cubic sign updates with a corrected
  quintic followed by one cubic.  The isolated root saves 3.043 ms and the
  full parent saves 0.668 ms with 16/16 wins; base plus six rotations preserve
  empty safe-rerun and exact-fallback masks.

The exact SHA passes official 39/39, rotations 156/156, pytest 46/46,
KernelGuard, and the no-stream/event scan.  Three exclusive Full13 mean
geomeans are 8.8929, 8.9708, and 8.9127 ms (median 8.9127; mean 8.9254), with
best-sample geomeans 8.8472, 8.9160, and 8.8643 ms.  The remaining 8-ms gap is
1.404 log units: 10.24% uniformly, or 20.87% over six rows.

E843 remains the previous B200 recovery point.  Its cluster/DSM entry-sharded
Gram, `cp.async` tile pipelines and reflector-chain double buffer are still
the largest architecture-specific wins in the current source; the E854
changes demonstrate that the next gains are increasingly route-algorithmic.

### Previous validated B200 candidate (E836)

The active recoverable candidate is now SHA256
`0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98`,
archived at `archive/e836_candidate_0fa22f38/freeze.tar.gz`.  It combines two
B200-specific, source-attributed wins on the mixed1024 exact route:

- four-CTA cluster/DSM **entry sharding** of the strict-lower panel Gram; each
  entry preserves the production scalar k-order, all 31 dense-to-band states
  are bitwise, and the full parent saves 1.50 ms median (19/20 wins);
- `cp.async` tile staging/reuse in the band32 chase; tridiagonal and reflector
  outputs are bitwise, the stage falls from 26.45 to 24.95 ms, and the full
  parent saves another 1.56 ms median (12/12 wins).

The exact SHA passes official 39/39, four rotations 156/156, pytest 46/46,
KernelGuard, and the no-stream/event scan.  Three usable Full13 mean geomeans
are 9.0129, 9.0065, and 8.9520 ms (median 9.0065; mean 8.9904); best-sample
geomeans are 8.9627, 8.9341, and 8.9149 ms.  Multi-GPU simultaneous Full13
runs are excluded because the node's shared power domain slows unrelated rows.

At the 9.0065-ms median, the remaining 8-ms gap is 1.541 log-ms units: 11.18%
uniformly over all 13 rows, or 22.64% over six large rows.  Even a hypothetical
2x speedup of mixed1024 alone only reaches 8.539 ms.  The next wave therefore
must include mixed512 and nearrank/rankdef/large dense rows; another isolated
mixed1024 micro-cleanup cannot finish the target.

One concrete six-row allocation illustrates the scale of the remaining work:

| Full13 row | current median ms | 22.64%-faster target ms |
|---|---:|---:|
| dense2048 | 24.821 | 19.200 |
| mixed512 | 46.172 | 35.716 |
| mixed1024 | 61.093 | 47.258 |
| rankdef512 | 25.540 | 19.756 |
| nearrank1024 | 25.963 | 20.083 |
| LAPACK-even512 | 26.333 | 20.370 |

These are allocation targets, not independent forecasts.  They show why the
remaining work is algorithmic: each selected parent needs roughly 5--14 ms,
not a few microseconds of launch or scatter cleanup.

The current recoverable source is:

- SHA256: `504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841`;
- archive: `archive/e813_candidate_504cd8ce/submission.py`;
- official correctness: 39/39;
- four global rotations: 156/156;
- pytest: 46/46;
- KernelGuard and no-explicit-stream audit: PASS;
- three source-locked Full13 means: 9.3101, 9.1880, and 9.1133 ms;
- best recorded best-sample geomean: 9.0339 ms.

Same-process parent A/B is authoritative for source-change attribution.  The
three route-scoped corrected-quintic promotions project the current algorithm
to about 9.0181 ms from the clean predecessor.  From there the remaining
log-speedup is 1.557, equivalent to 11.3% on every row or 22.9% on six large
rows.  Small kernel cleanups cannot close this gap alone.

## Ordered workstreams

| lane | target | measured bottleneck | serious parent gate | implementation boundary |
|---|---|---|---:|---|
| A | mixed1024 | exact31 49.51 ms; B32 CUDA chase 26.39 ms | 8.75 ms | new reduction/solver DAG; CUDA only for cluster or serial ownership |
| B | mixed512 | about 9.03 ms route/control/materialization plus six serial route families | 6.65 ms | Triton dataflow first; CUDA only for persistent device scheduling |
| C | dense2048 | root 12.27 ms then child 6.13 ms | 4.0 ms | remove a dependency level; keep regular GEMMs in SM100 libraries |
| D | nearrank1024 | positive768 recursion 8.15 -> 7.94 -> 4.25 ms | 4.0 ms | redesign recursion; fixed-rank CQR is already CUDA |
| E | rankdef/LAPACK | sign/range/CQR dependency chains | 3.0 ms each | share/delete a stage; existing RR/POTRF/TRSM stay CUDA |
| F | dense512/1024/geometric | recursive split/leaf ownership | 1--2 ms each | portfolio contributions after A--E establish headroom |

The lanes run independently in research harnesses.  No lane edits the shared
`submission.py` until it clears its complete parent gate.

## B200 decision rule

Use handwritten CUDA when the algorithm requires one of the following:

1. thread-block clusters, DSM, cluster barriers, or TMA multicast;
2. a persistent device-side scheduler that eliminates host count sync;
3. one owner for a fixed-rank serial dependency such as pivoted Cholesky,
   exact selection/packing, or a compact local eigensolver;
4. a fused stage whose intermediate state remains resident and whose CTA
   count preserves or improves the production wave structure.

Use Triton for route packing/scattering, pointwise/projector ownership,
masked fixed grids, and tensor-dot dataflow it lowers efficiently.  Keep
ordinary GEMMs in PyTorch/CUTLASS/cuBLAS.  A Triton-to-CUDA translation is not
a candidate unless it changes ownership, removes a dependency, or enables a
B200 feature that the original program cannot express.

Low occupancy is not by itself sufficient.  The stage must have enough
absolute budget: dense2048's 64-CTA leaf occupies only 42% of the SMs, but an
impossible 2x speedup is still below the promotion gate.  Conversely,
mixed1024's 26.39-ms serial cluster chase is worth redesigning even though it
already uses CUDA.

## Experiment and promotion gates

Every candidate follows the same sequence:

1. Freeze the input source or import an archived source; record start and
   finish SHA256, physical GPU UUID, and default-stream state.
2. State the mathematical work reduction, expected traffic reduction, CTA
   count, cluster count, and wave occupancy before implementation.
3. Run a micro/stage A/B with alternating order.  Stop immediately if the
   candidate misses the lane's minimum useful budget.
4. Verify bitwise output where required, otherwise official checker margins,
   finite values, and repair/fallback-mask equivalence.
5. Run the complete parent paired A/B.  A micro win without a parent win is
   rejected.
6. Run actual input plus rotations 17, 5907, 99173, 20260703, 271828, and
   314159; add route-specific fuzz when a guard or polynomial changes.
7. Only after the parent and rotation gates, integrate once into a fresh copy
   of the frozen source.
8. On one exact SHA run official39, four full rotations (156 cases), pytest,
   KernelGuard, no-stream/API scan, and at least two Full13 passes.
9. Archive the exact validated `submission.py` before any further edit.

All timings use the default CUDA stream.  Cross-GPU parallel experiments use
distinct physical devices and record UUIDs.  Absolute Full13 runs are used
for the final score; source attribution uses same-process paired A/B to avoid
frequency drift.

## Current negative boundaries

- Mechanical CUDA solve+replay fused ownership removed a 124-MiB clone but
  changed 496 replay CTAs into 124 long CTAs: 6.02 -> 24.52 ms.
- A Triton solve64+replay64 fusion preserved all 496 programs but duplicated
  the serial 42-step Sturm/LDL chain: 6.02 -> 9.24 ms.
- Packet/block-WY on the current mixed1024 chase would have to reduce the
  update work by at least 68--75%; measured exact sparse-WY work does not meet
  that bound.  The optimistic serial p2 model saves only 5.95 ms versus the
  8.75-ms lane gate.
- A 16-block divide-and-conquer alternative is closed by the secular-root
  floor: the top merge alone is much slower than the complete current chase.
- mixed512 device descriptors plus a bitwise fused Triton scatter remove only
  0.607 ms; most of the formerly unattributed 9.03 ms is real route-local
  arithmetic, not D2H synchronization.
- A direct four-way dense2048 split needs at least 21.5--30 full-root GEMM
  equivalents versus production's 16 and cannot remove the child level.
- Direct/system collapse of nearrank's positive768 recursion takes 35.7--56.8
  ms versus production's 27.2 ms; its median logspace gap also requires a
  very high-degree filter.
- Oracle-splitting mixed1024 exact31 into dense20 plus native-band11 is
  correct but takes 98.0 ms versus production's 43.1 ms.
- Full tensor-core Gram materialization is slower than the fused scalar
  strict-lower Gram/T32 builder: 8.86--12.59 ms versus 7.51 ms for the full
  20-row dense-to-band stage.
- Local POTRF/TRSM retile, cluster substitution, and leaf occupancy changes
  repeatedly save below 0.5 ms at the parent and are not primary lanes.

## Near-term operating sequence

1. Finish the B200 cluster2/4/8 row-split strict-lower Gram/T32 test.  It must
   speed the full 20x31 panel sequence by at least 1.5 ms and then clear the
   exact31 parent and rotation gates.
2. Replace the closed mixed1024 packet/D&C ideas with a genuinely different
   band eigensolver: block Sturm/inverse iteration or an exact-core bypass for
   a safely classified subgroup.  Do not retile the existing chase again.
3. Design a positive768 alternative that is not direct system EVD or a
   low-degree median filter.
4. Reopen mixed512 only for a shared lower-work solver DAG; descriptor,
   synchronization, and scatter rewrites have insufficient Amdahl budget.
5. In parallel, design a shared root/child range construction for
   rankdef/LAPACK.
6. Integrate only independent parent winners, then recompute the log-speedup
   ledger.  Stop investing in sub-0.1-ms changes unless they are bitwise,
   shared across several Full13 rows, and essentially free to validate.
