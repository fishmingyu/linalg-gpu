# Batched symmetric EVD research state

Last consolidated: 2026-07-04, GB200 / SM100.

This is the authoritative research document.  E205 remains the fully audited
fallback, while E549 is the current robust performance candidate.  The
current-to-8.0 ledger below supersedes older target budgets later in this file.  Historical
sections remain only as a negative-result and asset index; the current
`submission.py` and current validation evidence always win.

## 0. E205 fallback, current working candidate, and 8-ms objective

E205 is the frozen secret-safe baseline:

- Full-13 geometric mean: **11.897531 / 11.849357 ms**;
- official correctness: **39/39**;
- global rotations `17`, `5907`, `99173`, `20260703`: **156/156**;
- pytest: **46/46**;
- KernelGuard default/strict: `should_filter=false`;
- zero explicit/hidden CUDA streams;
- SHA256:
  `14c0f953467637cb07d88d6c76c899dd8582d785d840f62ecf59d0b57e767b89`;
- freeze: `archive/e205_11p9_secret_safe/submission.py`.

The current working `submission.py` is SHA256
`4ee7e99c1fefdd8df460fa1c7a518c23e2ef6499f7c4c46a1aaa54d3ca1e3053`.
E549's clean exclusive Full-13 runs measured **9.8612 / 9.8615 ms**.  A
concurrent multi-GPU run entered a node-power-limited 14.96-ms regime and is
excluded; single-GPU exclusive measurements and same-process parent-paired
evidence remain authoritative for attribution.
Its E470 stack contains four parent-paired promotions for dense1024,
mixed512, rankdef/LAPACK-even512, and geometric1024 while retaining E457's
n160 win; E475 adds the bit-exact geometric CQR assembly, E484 adds the two
bit-exact/grouped changes below, and E486 adds the dense projector and guarded
LAPACK changes below.  E503 replaces dense2048's serial-heavy exact n512
leaves with the recursively split backend documented below.  E520 removes
inactive QR columns from mixed512's dense subgroup and a route-local redundant
dense1024 leaf Newton step.  E527 tightens dense2048's inertia probe budget and
adds a true active-rank CUDA completion for geometric1024.
The earlier stable evidence also remains: the n512 sparse-WY retile improves
mixed512 by 1.13% and dense2048 by 1.06%, while mixed1024's one-pack grouped
partition improves that parent by about 0.9%.  The combined current stack passes
official
correctness 39/39, four official seed rotations 156/156, pytest 46/46, and
the local
KernelGuard/no-explicit-stream audits.  E429's prior
25/25 extra mixed-spectrum rotations and five formerly failing complete
mixed512 parent rotations remain mathematically unchanged.
E549 passes official correctness 39/39, four official seed rotations 156/156,
the local KernelGuard/no-stream audits, and a 40-seed exact-core sweep.  E205
remains the server-default/strict-audited recovery point.

The external target is now **8.0 ms**.  Use **7.7--7.8 ms** as the engineering
budget so normal measurement variation does not erase the result.  Starting
from the best clean current run, 8.0 ms requires cumulative log-speedup

```text
13 * log(9.8612 / 8.0) = 2.719
```

The following deliberately aggressive row budget projects to about **7.72
ms**.  Small rows are held at their current timings; reaching 8 ms therefore
requires algorithmic changes on the large rows rather than cosmetic launch
tuning.

| route | current clean ms | 7.7-ms budget |
|---|---:|---:|
| n32 | 0.0549 | 0.0549 |
| n176 | 0.7637 | 0.7637 |
| n352 | 2.4576 | 2.4576 |
| dense512 | 19.6656 | 13.8 |
| dense1024 | 22.6037 | 15.8 |
| dense2048 | 25.5637 | 22.5 |
| mixed512 | 49.0087 | 31.0 |
| mixed1024 | 76.8912 | 49.0 |
| rankdef512 | 30.7584 | 21.5 |
| clustered512 | 7.4199 | 7.4199 |
| nearrank1024 | 29.9542 | 19.5 |
| LAPACK-even512 | 30.5142 | 21.5 |
| geometric1024 | 9.0620 | 6.8 |

Priority order:

1. a genuinely whole-batch or grouped-persistent mixed1024 algorithm, with
   fused origin-preserving block-Jacobi or a redesigned B32 two-stage path;
2. shared n1024 range/CQR/exact-leaf assets for dense1024, nearrank1024,
   geometric1024, and dense2048;
3. mixed512 algorithm/scheduling changes large enough to move 51 to about
   31 ms;
4. shared dense512/rankdef512/LAPACK-even512 recursion and exact-leaf assets;
5. freeze n32/n176/n352/clustered unless a change is shared by a major row.

### E549 mixed1024 owned B32 promotion

E549 replaces the 31-matrix system-Xsyev remainder of the mixed1024 route
with a single-file owned two-stage solver.  Dense matrices first reduce to
bandwidth 32 using one-product TF32 updates.  A four-CTA-per-matrix CUDA
cluster chase produces the tridiagonal, a 42-step twisted inverse iteration
solves it, and Triton compact-WY replays the sparse band reflectors.  Two
`high`-precision polar steps are applied in tridiagonal coordinates before
replay; this is much cheaper than rebuilding rank-256/384 nullspaces or doing
an output-space `A @ Q` Rayleigh correction.

The four truly clustered matrices retain a projector/CQR specialist, while
dense and repeated profiles keep their established routes.  The parent
reuses the route's existing statistics and stays entirely on the default CUDA
queue.  No seed, benchmark position, or public tuple is used for dispatch.

- one-product TF32 exact31 without repair: about 53.6 ms but only 2/12 mixed
  seeds pass because tightly spaced vectors can lose orthogonality;
- two `high` polar steps plus 42 inverse-iteration steps: 40/40 exact-core
  seeds pass, worst observed orthogonality score about 11/100;
- same-process parent A/B before integration: 82.5651 to 76.8614 ms, paired
  median saving 5.7356 ms, 20/20 pairs faster;
- integrated official mixed1024: 76.12--77.21 ms versus about 82.5--83.4 ms;
- two exclusive Full-13 runs: **9.8612 / 9.8615 ms**;
- official39: 39/39; four rotations: 156/156; local KernelGuard and zero-stream
  source audits pass;
- two random mixed seeds that exposed an existing dense-specialist small-EVD
  convergence exception now conservatively rerun only that subgroup through
  system exact, without changing the benchmark hot path.

The frozen artifact is `archive/e549_9p86_safe/submission.py`, SHA256
`4ee7e99c1fefdd8df460fa1c7a518c23e2ef6499f7c4c46a1aaa54d3ca1e3053`.

### E527 dense2048 probe budget and Blackwell active-352 completion

E527 adds two route-local wins on top of E520.  Dense2048's recursive n512
leaf uses the uniform-density Newton center introduced by E503.  Five inertia
probes retain the same selected center quality as seven while deleting two
probe applications.  A strict 40-pair old/new parent run changes 26.8618 to
26.6600 ms, with paired median saving 0.1785 ms, 31/40 pairs faster, and a
0.751% independent-median improvement.  Ten additional dense2048 seeds pass.

Geometric1024 previously padded its rank-352 range to 384 columns before a
two-panel CUDA compact-WY completion.  The promoted Blackwell path is a true
active-rank implementation: it retains the first V192/T192 panel, factors the
remaining 160 columns as fixed 96+64 CUDA panels, builds T64/T160 in owned
kernels, replays V160, and preserves the same final high-precision Newton
correction.  No general compact-WY consumer changes.

- Newton-before proof: changing the old trailing 32 coordinate columns, or
  comparing active352 with padded384, leaves the first 352 Q columns bit-exact;
- completion stage: 2.7146 to 2.6588 ms, paired saving about 0.0810 ms;
- first parent run: 9.1423 to 9.0208 ms, 36/36 faster, 1.329% improvement;
- independent parent run: 10.2806 to 10.1090 ms, 33/40 faster, 1.670%;
- actual, twelve production-executable rotations, and raw seed 99173 all pass
  both direct and complete-parent gates; worst eigen score is 179/200;
- static audit finds no explicit stream, event, callback, or queue switch.

Integrated SHA256
`55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d`
passes official 39/39, four rotations 156/156, pytest 46/46, KernelGuard, and
the no-stream/Event audit.  Clean Full-13 evidence is **9.8850 / 9.9318 /
9.9425 ms**, with
dense2048 25.9493 ms and geometric1024 9.0534 ms.  The first post-compile run
was 10.4174 ms in a globally slower regime and is retained as noise evidence,
not as change attribution.

### E520 active-320 mixed QR and route-local dense1024 leaf ablation

E520 promotes two independently parent-paired changes.  Mixed512's dense
subgroup formerly appended 64 coordinate columns to a rank-320 range before
complete Householder QR.  Because the QR is left-looking, those trailing
columns cannot affect `Q[:, :, :320]`; current-hash A/B confirms the first
320 columns and all projected eigenvalues are bit-exact.  Factoring the active
rank alone deletes the final panel and its trailing updates.  The full
complement basis may differ, as expected, but spans the same tail space.

- captured mixed dense subgroup `[248,512,320]` QR: 2.8539 to 2.0413 ms,
  32/32 pairs faster;
- mixed512 parent: 50.4515 to 50.0382 ms, 31/32 pairs faster, 0.819% faster;
- an independent parent run measured 1.092%, with 30/32 pairs faster;
- actual and the four standard mixed512 rotations pass.

Pure dense1024's n256 leaf solver performed an accurate polar step even
though its parent immediately supplies the authoritative full n1024 Newton
correction.  E520 exposes a separate skip-Newton leaf callback and passes it
only from the `route_flags & 8` pure-dense dispatch.  Mixed callers retain the
old callback, while E503 dense2048 continues to call the shared E208 leaf with
its Newton step enabled.

- dense1024 parent: 24.4292 to 24.0678 ms, paired median saving 0.3127 ms,
  28/32 pairs faster, 1.280% faster;
- actual plus twelve production-executable global rotations: 13/13 pass;
- worst observed scaled residuals: eigen 169/200, reconstruction 86.8/400,
  orthogonality 32.1/100.

Integrated validation on SHA256
`b9a6cc950aa02163d6e6f51496f66a0339e5d29f81502c3a55561bf43ffe1549`:
official 39/39, four rotations 156/156, pytest 46/46, KernelGuard PASS, and
no explicit Stream/Event API.  Clean Full-13 runs are 10.1422 and **9.9868
ms**; the latter measures dense1024 at 22.6730 ms and mixed512 at 49.4019 ms.

### E503 recursive dense2048 leaf promotion

E503 is part of the current production hash; the 26.2-ms dense2048 row is not
an unattributed library regime.  The former two-level n2048 splitter ended in
32 serial-heavy owned n512 dense-to-band/tridiagonal leaves.  E503 instead
splits each spectral-quartile leaf once more with a uniform-density Newton
center, six low-precision sign steps, eight range steps, and one accurate
polar correction, then solves the resulting n256 children with the existing
owned CUDA leaf kernel.  The parent n2048 Newton/Rayleigh stage remains the
authoritative final correction.

This is the useful Blackwell mapping: regular projector, CQR, and replay work
stays on high-throughput tensor GEMMs, while the dependency-heavy n256 leaf
remains in owned CUDA.  It is an algorithmic remapping, not a mechanical
Triton-to-CUDA translation.

- captured n512 leaf: 14.6650 to 10.5709 ms;
- dense2048 parent: 34.0474 to 28.5412 ms, a 1.193x speedup;
- targeted official timing after promotion: 25.5060 ms;
- six additional dense2048 seeds: 6/6 pass;
- clean current Full-13 repeats: 26.1194, 26.2295, and 26.2802 ms for this
  row across the E503/current runs;
- current combined validation, run after E503 entered `submission.py`:
  official 39/39, rotations 156/156, pytest 46/46, KernelGuard, and the
  no-stream/Event audit.

### E486 dense projector fusion and narrower certified LAPACK repair

E486 first applies the E483 sign-to-projector pattern to the generic FP32
splitter used by dense1024.  Root `[60,1024,1024]` and child
`[120,512,512]` projector outputs are bitwise identical.  Their combined
stage changes 0.3724 to 0.1341 ms; an isolated-GPU parent rerun has paired
median saving 0.1866 ms and 29/31 pairs faster.  Actual plus four rotations
pass.

The LAPACK range16 guard retains its rank-128 local Rayleigh-Ritz repair,
exact post-repair residual, and hard safe fallback, but selects at most the 16
highest-risk rows instead of 1/20 of the large batch (32 rows).  Parent timing
changes 31.0182 to 30.7085 ms, with paired median saving 0.2793 ms and 30/32
pairs faster.  Actual, the four standard rotations, and twelve broader global
seed rotations all pass; worst observed scaled eigen residual is 152 against
the 200 gate.

The then-combined hash (including E503) passed official 39/39, rotations
156/156, pytest 46/46, KernelGuard, and the no-stream/Event audit.  Two
exclusive Full-13 runs are 10.0783 and 10.0334 ms.  Attribution of E486 itself
remains the paired dense1024/LAPACK evidence above; dense2048 attribution is
the E503 experiment immediately above.

### E484 projector fusion and mixed512 leaf-wave pooling

E484 stacks two independent promotions on E475.  The first fuses the
sign-to-projector pointwise boundary shared by rankdef512 and LAPACK-even512.
Rankdef combines FP16-to-FP32 conversion, identity subtraction, and scaling;
LAPACK synthesizes the shifted diagonal and final projector in one kernel.
Both projector outputs are bitwise identical to their former multi-kernel
expressions, and all sign GEMMs, iteration counts, and checkpoints are intact.

- rankdef projector: 0.5888 to 0.1362 ms; parent 31.2347 to 30.7743 ms,
  25/25 pairs faster;
- LAPACK projector: 1.2645 to 0.2386 ms; parent 31.8279 to 30.8030 ms,
  25/25 pairs faster.

The second promotion splits the spectrum and PSD/rowscale specialists at their
common n256 leaf boundary, pools the actual 104+125 leaves into one batch229
wave, then resumes the original continuations.  Actual and four rotations are
bitwise identical to production.  A stable 40-pair parent run changes 49.8954
to 49.5770 ms, with paired median saving 0.2936 ms and 38/40 pairs faster.

The combined hash passes official 39/39, rotations 156/156, pytest 46/46,
KernelGuard, and the no-stream/Event audit.  Its clean Full-13 is 10.1726 ms;
paired ratios projected onto the prior clean row set give about 10.138 ms,
which brackets the cross-run noise without replacing the measured score.

### E475 geometric CQR assembly promotion and current B200 boundary

E475 keeps E470's two n176 POTRF panels, TRSM, Schur update, full FP32
triangular solve, and every downstream checkpoint unchanged.  It combines the
three strided Gram block copies into one Triton launch, reuses the dead full
Gram allocation as the lower-factor destination, and combines three factor
slice assignments into one launch.  The CQR output is bit-exact.

- isolated CQR, 40 alternating pairs: 1.3786 to 1.3564 ms, 38/40 faster,
  paired median saving 0.0230 ms;
- geometric parent, 36 alternating pairs: paired median saving 0.1336 ms,
  with the same sign in both observed GPU performance regimes;
- actual, four rotations, and raw seed 99173 all pass direct and parent gates;
- integrated validation: official 39/39, rotations 156/156, pytest 46/46,
  KernelGuard PASS, and no explicit stream/Event API.

The current B200 conclusion is selective, not negative.  CUDA/NVRTC wins for
dependency-heavy fixed-size work where Triton cannot express cluster DSM,
CTA-wide barriers, persistent dynamic work ownership, or exact register/shared
memory lifetimes.  Production already uses cluster2/DSM/TMA factor panels,
CUDA MGS, and a 19-warp shared-memory-limited POTRF.  Regular dense updates
remain better as Triton/cuBLAS tensor paths: ordinary `tl.dot` already lowers
to MMAv5/tcgen05, explicit tcgen05, descriptor-TMA replay, and mechanical WMMA
rewrites were slower in measured parent paths.

The remaining credible B200-scale opportunity is a grouped-persistent
mixed-batch scheduler, not a file-wide Triton-to-CUDA conversion.  Current
mixed512 phase timing is 51.48 ms and serially accumulates band/exact 11.83,
lowrank 8.50, spectrum 8.49, dense 8.06, PSD/rowscale 5.77, repeated 4.87,
and clustered 2.39 ms.  E484 now promotes the first cross-branch wavefront,
pooling its two bit-exact n256 leaf waves (104+125); substantially larger
grouped scheduling changes are still required for the 31-ms row budget.

Closed in the same pass: six exact35 Xsyev orderings peaked at only 0.061%;
n128 packed-factor addressing slowed shared CQR by 2.4--4.2%; WMMA TRSM96/128/
192 slowed rankdef512 by 2--20%; n1024 block-Jacobi needs five or more sweeps,
while its best batch35 fused CUDA round is 3.44 ms versus a sub-0.667-ms
budget; and a TF32x3 WMMA rewrite of geometric's tall solve was 16.9% slower.

The latest parallel pass also closes several plausible follow-ups.  Xsyev
same-handle splitting regresses even at the best 1+34 partition; padding
exact35 to 36, 40, 48, 56, 64, or 72 rows regresses 1.9--55.6%.  A complete
owned B32 leaf-repair optimization projects to only 0.25% parent gain.
Mixed512's remaining bit-exact projector fusions improve its parent by only
0.064%, and a tighter geometric sign radius reaches only 0.276%.  Running the
dense1024 approximate solver before exact35 fails an internal n96 EVD and then
pays 16.6 ms before all 35 rows fall back, making the branch about 25% slower.
Replacing dense1024's last child CQR with one to three Newton steps also sends
all 60 rows to exact repair because the complement Gram has near-zero modes.

### E470 four parent-paired promotions

E470 adds four changes on top of E457.  Each was selected from an isolated
stage experiment and then re-measured with alternating old/new parent calls on
the default CUDA queue; none changes a spectral checkpoint or introduces a
second stream.

- The n320 close-adjacent repair now uses the same two-color MGS schedule as
  n160.  Its captured leaf changes 5.708 to 5.407 ms.  The current-code
  mixed512 replay changes 50.7965 to 50.5139 ms, with a paired median saving of
  0.3477 ms and 31/32 pairs faster.
- POTRF256 uses 19 owner warps / 608 threads.  Its output is bit-exact to the
  prior kernel, while the isolated factor changes 0.3790 to 0.3451 ms and the
  dense1024 parent changes 24.1947 to 24.0793 ms, with 11/12 pairs faster.
- Fixed-rank Householder complements for ranks 96/128/192 fuse the
  `frame @ transform` result with identity injection instead of materializing
  a full eye/head tensor.  Rankdef512 changes 31.7289 to 31.1657 ms (13/13
  faster), and LAPACK-even512 changes 31.9123 to 31.7566 ms (13/13 faster).
- Geometric1024's first n352 CQR uses two owned n176 factor panels and preserves
  the production triangular solve, sign iteration, double projection, and
  checkpoint.  An explicit old-route/current-route A/B changes 9.6367 to
  9.1835 ms, a 4.70% gain with a paired median saving of 0.4253 ms and 40/40
  pairs faster.

The combined SHA above passes base official correctness 39/39, four rotations
156/156, pytest 46/46, KernelGuard, and a source audit for explicit stream or
Event APIs.  Three Full-13 runs are 10.2252, 10.1920, and 10.2017 ms.

Closed candidates from this integration round:

- n160 remains best at 12 warps / 384 threads; the n320 repair remains best at
  16 warps / 512 threads;
- sparse active-gap distributions make the same two-color repair slower for
  n256 and band512;
- narrowing dense1024's certificate window did not produce a stable 0.5% parent
  gain;
- separate batch-keyed Xsyev handles did not remove mixed1024's batch-size
  transition and substantially regressed the parent;
- a true n1024 bandwidth-16 reduction was slower than bandwidth 32 in both
  stages (13.38 versus 12.61 ms dense-to-band and 33.97 versus 28.03 ms bulge
  chase); its cluster sweep was also incorrect and no faster than 40.31 ms;
- the geometric sign23/project-once leaf was faster but failed a rotated
  orthogonality gate and raw seed 99173, so it must not be revived.

### E457 n160 two-color MGS promotion and backend boundary

E457 changes only the close-adjacent eigenvector repair inside dense512's
n160 leaf.  The old loop repaired one path edge at a time with two CTA
barriers per accepted gap.  The promoted CUDA kernel colors the path by edge
parity and lets the CTA's twelve warps repair disjoint pairs concurrently.
The Sturm schedule, inverse iteration, compact-WY replay, eigenvalues, and
parent DAG remain unchanged.

- captured `[1280,160,160]` leaf: 4.5098 -> 4.2765 ms, 11/11 pairs faster;
- dense512 parent: 19.9300 -> 19.6966 ms, 15/15 pairs faster;
- base official correctness 39/39, four rotations 156/156, pytest 46/46;
- KernelGuard passes and the source contains no explicit stream/Event API.

The same round sharpened the Triton-versus-CUDA boundary.  A new NVRTC/WMMA
rewrite of dense2048's n512 compact symmetric update regressed the isolated
stage from 4.030 to 4.688 ms.  Geometric1024's completion is not a monolithic
Triton bottleneck: about 1.77 ms is already in CUDA factor panels using
cluster2/DSM/TMA, while replay and Newton are tensor GEMMs.  Retiling those
panels from vec4/12-warps to vec8/6-warps was bit-exact but only tied in paired
measurements.  Mechanical CUDA rewrites are therefore not a current path to
8 ms; CUDA remains appropriate for dependency-heavy fixed-size kernels such
as the promoted MGS, while Triton/library tensor paths should be retained for
regular dense updates.

Closed algorithmic candidates in this round:

- peeling rankdef/nearrank5 from mixed1024 made the parent 85.001 -> 128.755
  ms because its complete specialist cost 46.995 ms while shrinking Xsyev
  saved only 5.307 ms;
- a rowscale7-only peel was correct but lost to the exact35 steady state and
  incurred a 4--5 ms Xsyev batch-size transition penalty;
- hierarchical rank1024 CQR and two rank256 TRSM substitutions triggered
  guarded recovery, raising parents to 118--168 ms;
- cluster/DSM warp-owned B32 prototypes did not complete even a one-matrix,
  one-column isolation within 20 seconds and were killed without parent runs;
- E440--E452's custom n1024 spectral/tridiagonal routes were either incorrect,
  non-finite, or much slower than the grouped Xsyev fallback.

### E432 Blackwell/default-queue promotions

E432 stacks three independently paired changes on E429 without changing the
single-default-queue execution model:

- compact-WY n256/n320 replay uses TF32 only where the existing parent Newton
  or repair stages recover the approximation; dense1024 and mixed512 both
  pass rotated checker gates;
- mixed1024's exact35 partition uses CUDA-13 `cusolverDnXsyevBatched` with
  BF16x9 math, a grow-only workspace, and no explicit stream API, then packs
  dense/repeated/exact once and scatters the ordinary and transposed exact
  outputs with two Triton kernels;
- the shared n512 sparse-WY replay uses a 16-column/2-warp consumer and a
  2-warp factor builder instead of 64 columns/8 warps and 4 factor warps.
  On an isolated GPU this changes mixed512 50.802 to 50.229 ms (31/32 pairs
  faster) and dense2048 32.668 to 32.321 ms (32/32 pairs faster).

Rejected in the same round: secondary-stream overlap was 3.12% faster but is
forbidden by the execution model; a legal factor-build/replay fusion regressed
the parent by 4.9%; packed CQR factors saved only 0.26%; deleting a CQR
checkpoint triggered 50--114 ms recovery paths; TMA, cluster16/8, and manual
tcgen05 variants remained slower than the selected implementations.

### E429 mixed-spectrum robustness repair

E394's mixed512 spectrum specialist passed the public timing seed but failed
five of 25 additional benchmark-seed rotations.  FP16 matrix-sign iteration
settles into a quantization cycle, but changing the fixed step count or adding
one/two FP32 finishing steps merely moved the failures to other seeds.  The
deeper issue was range extraction: selecting exactly 256 coordinate columns
from an approximate rank-256 projector occasionally produced a poorly
conditioned square sketch.

Rejected repairs included dynamic checker-aligned exact fallback (about a
1--7 ms queue bubble from host-visible dynamic indexing), fixed top-k system
exact (5--18 ms), a second complete owned solver (about 5.4 ms), sign-state
selection by involution/commutator probes, and adaptive local Rayleigh repair
up to 256 columns.  These either remained seed-sensitive or cost too much.

The promoted repair performs one extra `P @ low` followed by the existing
n256 CQR, then one extra complementary-projector application to `high`,
removes its low-range component, and only normalizes its columns.  A second
high CQR was unnecessary.  Evidence:

- spectrum subgroups: 25/25 rotated mixed batches pass;
- complete parents: 5/5 formerly failing b640 mixed512 rotations pass;
- official tests/rotations: 39/39 and 156/156;
- clean Full-13: 10.3551 ms, versus E394 10.3529 ms;
- clean mixed512 row: 51.0178 ms;
- no system exact fallback, host synchronization, or extra CUDA stream.

Important mixed1024 evidence already established on the pre-E205 primitives:

- dense/repeated/exact partitioning regressed because the system exact
  remainder lost whole-batch throughput;
- a uniform recursive/CQR owned route reached 28--60ms only by producing NaNs
  or scaled residuals in the thousands;
- adding the first sufficiently global n512 repair raised the route to
  78.23ms while worst scaled residual remained about 5900.

Therefore, do not repeat uniform split/CQR tuning.  Revisit mixed1024 only
through actual-seed subgroup economics, profile-specific fully-owned solvers,
or a genuinely new whole-batch exact1024 DAG.

### E206 mixed1024 actual-seed profile

The evaluator's first input is seed `770044`, not the declared `770002`.
Its profile counts are dense17, band11, repeated8, rowscale7, spectrum4,
PSD4, clustered4, nearrank3, rankdef2.  E205 measures:

| phase | ms |
|---|---:|
| route statistics + host flag | 0.178 |
| exact/repeated packing | 0.248 |
| system exact52 | 82.730 |
| repeated8 Krylov | 3.811 |
| repeated Newton | 0.659 |
| scatter/tail | 0.588 |
| complete current parent | 88.026 |
| whole-batch system60 | 88.536 |

The system EVD batch curve is strongly throughput-amortized: batch32 costs
64.49ms, batch40 71.48ms, batch48 80.00ms, batch52 82.71ms, and batch60
88.43ms.  Therefore, reducing the exact remainder from 52 to 32 saves only
18.22ms before paying any specialist, gather, or scatter cost.  A sequential
partition cannot reach the 58ms budget unless all specialists for the removed
20 matrices cost less than that 18.22ms combined.  Existing dense and exact
specialists already exceed this lower bound.  The next viable experiment is a
new whole-batch exact1024 DAG (two-stage dense-to-band plus vector formation),
or a genuinely grouped persistent heterogeneous solver—not another Python
subgroup partition.

## 1. Objective and hard constraints

The target is a robust, single-file, single-default-queue batched FP32
symmetric eigensolver with an official 13-case geometric mean at or below
8.0 ms, using a 7.7--7.8 ms engineering budget for measurement margin.

Required properties:

- return FP32 eigenvectors and ascending FP32 eigenvalues;
- satisfy eigen-equation, reconstruction, and orthogonality gates against the
  original FP32 matrix;
- support heterogeneous and secret matrix structures, not only random dense
  inputs;
- use no explicit secondary CUDA streams;
- avoid seed, benchmark-position, or exact benchmark tuple dispatch;
- pass KernelGuard default and strict;
- promote only after official correctness, rotated seeds, broad structural
  fuzz, full benchmark, and source audits.

The prior 12 ms objective was achieved by E205, and the 10 ms performance
threshold is now within reach of E394.  The active research objective is 8 ms.

## 2. Historical E163 snapshot (superseded by Section 0)

The only active submission artifact is `submission.py`.

The latest promoted research candidate is E163-era code in that file.  Its
current evidence is:

- official correctness: **39/39**;
- complete official 13-row geometric mean: **14.9516 ms**;
- four complete global seed rotations: **156/156** cases;
- local unit/structural tests: **46/46**;
- latest KernelGuard default/strict: `valid`, zero matches;
- no explicit or obfuscated CUDA queue API or identifier in `submission.py`;
- raw driver kernels launch only on the null/default queue handle;
- submission SHA256:
  `fbc6e0a181bf1baef5be8f74d1a2c97e18c9a5be822afe3b1e81699517297049`.

Representative E163 full-run rows:

| route | mean ms | current dominant limitation |
|---|---:|---|
| n32 dense | 0.0559 | in-CTA Jacobi round barriers |
| n176 dense | 0.8026 | serial Householder reduction |
| n352 dense | 3.5565 | sign/range plus 2x176 leaves |
| dense512 | 32.8981 | CQR160, GEMMs, and n160 reduction |
| dense1024 | 37.6781 | CQR256 factor/solve chain |
| dense2048 | 70.9667 | exact 1024 leaf |
| mixed512 | 82.2166 | heterogeneous exact/structured work |
| mixed1024 | 88.5362 | remaining whole-batch exact subset |
| rankdef512 | 67.1754 | mandatory repeated CQR checkpoints |
| clustered512 | 7.7098 | initial rank170 CQR and final Newton |
| nearrank1024 | 36.5838 | recursive ranges and CQR |
| LAPACK-even512 | 58.2076 | recursive split after n128 leaf |
| geometric1024 | 16.5561 | low-rank range plus n352 band chase |

The safe frozen fallback remains E098:

- checkpoint: E098;
- SHA256:
  `b739227332ae421795eb4f9808e2fe81b3ee230d8b3f9dfde44d002b407e338b`;
- official correctness: 39/39;
- additional global seed rotations tested for E098: 156/156 cases;
- direct n352 seed sweep: 12/12 cases;
- full mixed b640 cross-checks: seven seeds, all passing;
- classifier scan: 9,600 mixed matrices, one unknown rankdef matrix, which
  passes the owned exact route;
- KernelGuard default/strict: `valid`, zero matches;
- explicit stream/Event/current-stream source audit: clean.

E098 retains E095's replacement of mixed512's system exact fallback with the
first complete owned
n512 exact core.  Its rank-deficient/near-rank-deficient eigenspace repair
uses a stateless hash-Rademacher complement, three projections, and four
owned n128 CholeskyQR passes.  No system QR, POTRF, TRSM, or EVD remains in
that fallback.  E096 additionally replaced the generic n352 three-step
Lanczos bounds path with a single-CTA fused kernel containing row matvecs,
CTA reductions, and an analytic symmetric 3x3 endpoint solve.  The isolated
stage fell from about 1.192 to 0.057 ms.  A paired 30-run comparison reduced
n352 from 5.5419 to 4.5062 ms (18.7%).  E097 then fixes occupancy in the
batched n96 and n128 leaf megakernels.  Constraining n128 from 168 to 128
registers/thread enables two resident CTAs and reduces that leaf from 13.65
to 8.62 ms.  Constraining n96 to 48 registers/thread and its exact 44 KiB
shared footprint enables five resident CTAs.  E098 applies the same
resource-aware treatment to dense512's clustered n160 leaf: compacting unused
shared regions, using WY8 replay, and constraining registers enables four CTA
residency; the leaf falls from 14.315 to 8.440 ms.  Four-resident n160 POTRF
removes another 0.8--1.0 ms.  Dense512 falls from a paired 50.41 to 43.30 ms.
Two complete final E098 runs measured geometric means of 17.3927 and 17.3759
ms; a same-period E097 run measured 17.6141 ms.  Absolute clocks remain
variable, so paired and repeated measurements are the reliable claims.

Representative frozen E098 full-run rows:

| route | mean ms | dominant limitation |
|---|---:|---|
| n32 dense | 0.0636 | launch and in-CTA Jacobi dependency |
| n176 dense | 1.1460 | one-stage Householder dependency |
| n352 dense | 4.3346 | sign/range dependency after fused bounds |
| dense512 | 43.4065 | CQR160 and tensor work after leaf occupancy fix |
| dense1024 | 40.4234 | recursive split and owned leaves |
| dense2048 | 71.0575 | exact 1024 leaf |
| mixed512 | 100.6128 | owned exact138 plus heterogeneous specialists |
| mixed1024 | 88.7196 | whole-batch exact solver |
| rankdef512 | 68.2445 | mandatory repeated CQR checkpoints |
| clustered512 | 11.4221 | structured range construction |
| nearrank1024 | 38.6740 | recursive ranges and CQR |
| LAPACK-even512 | 63.2793 | spectral split/CQR after n128 occupancy fix |
| geometric1024 | 19.6053 | low-rank range plus owned n352 leaf |

## 3. Current algorithm map

```text
input A
  |
  +-- n32   -> one-CTA adaptive warp-pair Jacobi
  +-- n176  -> two-CTA packed Householder -> tridiagonal twisted solve
  +-- n352  -> guarded spectral split 352 -> 2x176 -> boundary RR
  +-- n2048 -> guarded low-rank/two-level route, otherwise exact
  |
  +-- n1024 device statistics
  |     +-- diagonal   -> sort diagonal
  |     +-- geometric  -> low-rank352 + owned exact n352 leaf
  |     +-- nearrank   -> null/positive recursive solver
  |     +-- dense      -> owned root/child CQR + owned n256 leaves
  |     +-- otherwise  -> whole-batch exact fallback
  |
  +-- n512 device/host structural routing
        +-- dense      -> split320 + owned n160/n256 assets
        +-- repeated/clustered/PSD/rowscale/band -> specialists
        +-- rankdef/LAPACK-even -> guarded recursive solvers
        +-- mixed otherwise -> owned B32 exact core + clustered-space repair
        +-- homogeneous otherwise -> exact fallback
```

The router uses scale-invariant matrix statistics and output certificates.
It does not use batch size, seed, or benchmark index as an algorithm key.

## 4. Promoted ideas that remain valuable

### Robust routing and certification

- E075 established the robust baseline: 39/39, twelve global rotations,
  2000+ structural/shape/seed crosses, LAPACK magnitude variants, and clean
  KernelGuard.
- Dense routes use row-energy spread plus trace/Frobenius invariants.
- Risky approximate routes inspect residual columns at structural boundaries,
  not only random projections.
- Whole-batch economics matter: a fast subgroup solver can lose after it
  shrinks the remaining system batch.

### Small owned solvers

- n32 adaptive warp-pair Jacobi is the correct crossover; fixed sweeps and a
  Householder specialization did not beat it robustly.
- n176 uses a two-CTA persistent packed Householder/tridiagonal solver.  The
  selected column-distributed backtransform reduced the row to about 1.09 ms.
- E096 fuses n352's three-step Lanczos bound estimator into one CTA, including
  all reductions and the analytic 3x3 endpoint solve.  This removes a chain of
  framework operations and a tiny system EVD while preserving the surrounding
  guarded spectral split.
- E097 makes the batched n128 leaf two-resident with
  `launch_bounds(256,2)`, and the n96 leaf five-resident with
  `launch_bounds(256,5)` plus a measured 44 KiB shared footprint.  The n128
  kernel falls from 13.65 to 8.62 ms on 2,560 LAPACK-even leaves; the paired
  parent row falls from 67.96 to about 62.9 ms.  The n96 change lowers the
  paired rankdef parent from 69.74 to about 67.82 ms.
- E098 compacts the n160 leaf's shared layout from 80 to 56 KiB, reduces its
  replay aggregation from WY16 to WY8, and uses `launch_bounds(512,4)`.
  Registers fall from 128 to 32/thread, enabling four resident cluster CTAs;
  the leaf falls from 14.315 to 8.440 ms.  A separate
  `launch_bounds(256,4)` specialization lowers n160 POTRF from two to four
  resident CTAs.  Across both changes dense512 falls from 50.41 to 43.30 ms.
- owned n96/n128/n160/n176/n256/n320/n352 assets are useful as leaves, even
  when their parent experimental algorithm was rejected.

### E106--E125 performance-engineering promotions

- Dense-panel compact-WY replay is now one Triton kernel per panel:
  `Q -= V @ (T.T @ (V.T @ Q))`.  Projection and the triangular intermediate
  stay on chip.  On the E095 n512 exact leaf, replay fell from about 3.70 to
  1.36 ms; the selected tile is 32x32, four warps, two stages.
- The first two n160 CholeskyQR checkpoints use a fused FP32-load/FP16-shared
  half2 TRSM.  Four early solves fell from about 1.315 to 0.741 ms in the
  representative microbenchmark while later checkpoints remain FP32.  Five
  dense512 seeds pass with eigen residuals 170--180/200.
- Scalar Householder replay was removed from the n96, n128, n160, and n176
  leaf megakernels.  A shared generic path builds 32-reflector FP32 compact-WY
  control matrices, shrinks the active row range panel by panel, and applies
  tensor-dot replay.  Representative leaf changes are n96 3.30->2.66 ms,
  n128 7.74->5.88 ms, n160 5.94->about 4.58 ms, and n176
  1.46->1.18 ms.  Values are unchanged and Q differs from scalar replay by
  roughly 5e-7--7e-7 relative.
- Packed symmetric reductions at n160/n176 update adjacent column pairs per
  thread.  This halves column-loop/address-generation work and is bitwise
  identical on valid reflector entries.  Explicit `fma.rn.f32x2`, four-wide,
  and eight-wide variants were slower.
- Band32 replay at n352/n512 now uses two warps and four Q columns per CTA.
  It removes the one-warp CTA-count occupancy ceiling while preserving
  bitwise output.  Larger CTA groupings regress.
- The n256 WMMA TRSM now fuses the two 16-column RHS halves.  A warp loads and
  converts one factor tile once, then updates two accumulators.  The
  representative b120 x 1024 solve fell from 1.048 to 0.916 ms with bitwise
  output; dense1024 best time improved by about 0.9 ms.
- n32 starts its existing off-norm convergence check after sweep five rather
  than sweep six.  Easy dense inputs save a sweep; rankdef, nearrank,
  repeated, clustered, mixed, and LAPACK-geometric stress inputs continue up
  to eight sweeps and all pass.
- Mixed1024 routes repeated-spectrum matrices (device-classified with
  magnitude guards) to a width-112 Krylov solve plus one FP32 Newton step,
  leaving the remaining matrices in one exact batch.  This saves about 1 ms
  on the public mixed row without misclassifying high/low LAPACK cases.

### E126--E162 algorithm/kernel co-design promotions

- Mixed512's dense rank320 leaf now uses a split one-CTA packed Householder
  reduction, two-CTA tridiagonal solve, and external tensor compact-WY replay.
  Keeping the reduction CTA independent prevents an idle cluster rank; the
  actual mixed parent fell from roughly 92 ms to 83 ms.  A guarded clustered
  eigenspace repair was added to the bandwidth16 route for rotated seeds.
- The n176 public path launches 768 threads, pairs packed updates, performs 23
  rather than 24 safe Sturm steps, and speculatively enqueues compact-WY replay
  before reading the dense-route flag.  This removes a default-queue host
  bubble without removing the robust fallback; the row is about 0.81 ms.
- The n352 route splits the n176 reduction and solve kernels, reuses the
  optimized 176 leaves, and retains the required 24-column boundary
  Rayleigh--Ritz correction.  Widths below 24 failed the public residual gate.
- Geometric1024's projected n352 band chase uses two clustered CTAs per
  matrix.  Both ranks redundantly build the short reflector chain and split
  independent band tiles, requiring only one cluster barrier per output
  column.  This is bitwise identical to the one-CTA chase; cluster4 was faster
  in isolation but slower in the complete parent and was rejected.
- Clustered512 reduced its active QR from padded256 to 176 columns.  The
  96+80 panel kernels now use a rectangular 512x176 leading dimension instead
  of clearing two 512x512 workspaces.  The first replay exploits `V.T @ I =
  V.T`, and a Triton identity fill avoids reading a broadcast eye.  Fused
  n512 row statistics and one route-flag reduction remove repeated scans and
  host synchronizations.  The strong rank/row gates select the path while the
  existing output-risk guard remains authoritative.  The row fell from about
  10.6 ms to 7.7 ms.
- Dense512 and the matching mixed rank320 route no longer use a generic
  full-matrix sort/gather to insert 192 known zero eigenvalues.  A streaming
  merge counts negative top eigenvalues and inserts the zero-tail basis in one
  pass.  The n320 final strict permutation uses a specialized near-identity
  Triton gather (about 0.087 ms versus 0.195 ms for the generic gather).
- TMA/cluster experiments are promoted only where the parent batch is
  under-occupied and tile work is independent.  Elementwise TMA reduce is not
  a dot-product primitive; fine-grained DSM reductions and cluster sizes above
  the selected points were slower.

Rejected late experiments include FP16 final Newton (cast and normalization
cost dominated), TF32x1 rank170 Gram (lost positive definiteness), a custom
tf32x3 Gram (accurate but CTA-scheduling bound), one-panel cluster QR176
(DSM synchronization dominated), approximate block Newton (high-high
orthogonality missed the checker), and cluster4 geometric reduction (won only
in isolation).

### CholeskyQR

- n176, n256, and n512 fixed-rank CQR checkpoints have owned CUDA kernels in
  the submission.
- Keep the large Gram matrix product as a tensor-core GEMM.
- POTRF wants a dependency-aware shared-memory kernel; TRSM wants many
  independent RHS CTAs and should not be fused into a long-lived factor CTA.
- Deleting rankdef checkpoints is numerically unsafe: tested schedules caused
  592--640 fallbacks or outright checker failures.

### Exact two-stage EVD assets

- dense-to-band32 compact-WY reduction is regular and tensor-core friendly.
- Sturm bisection plus twisted tridiagonal eigenvectors is fast: on the
  historical literal-seed exact114 batch it costs about 1.54 ms, and on the
  authoritative timed-seed exact138 batch about 1.59 ms.
- reflector replay must keep a Q column tile resident.  For bandwidth32,
  changing from 64 to 8 eigenvector columns per CTA reduced replay from about
  16.69 to 8.68 ms with bit-identical output.
- E095 closes the n512 numerical gap: discard the ill-conditioned first 128
  twisted vectors, project a stateless hash-Rademacher basis against the good
  remaining 384 vectors, then apply shifted CQR, an unshifted CQR, and two
  more projection+CQR pairs.  Rayleigh diagonals suffice inside the near-zero
  cluster; no n128 EVD is required.
- the owned n128 packed POTRF/TRSM CQR costs about 0.413 ms per pass on the
  actual b138 shape versus about 0.549 ms for system CQR.

### Structure-specific solvers

- geometric1024: retain a rank352 range and solve its Rayleigh quotient with
  an owned exact n352 solver;
- mixed512: PSD/rowscale, clustered, repeated, and true banded matrices have
  useful specialists;
- dense512/dense1024: owned split and CQR work removed several high-latency
  system boundaries.

## 5. Current bottleneck classification

### Latency bound

- n32 and small control kernels;
- repeated host `.item()` route decisions, now partly fixed in E094;
- tiny leaf solver dispatches when a batch is fragmented.

### Dependency bound

- n176 one-stage Householder reduction;
- n352 matrix-sign/range iterations;
- rank384 POTRF panel chain;
- band-to-tridiagonal bulge/reflector chain;
- Householder exact fallbacks in mixed1024 and dense2048.

### Memory/traffic bound

- reflector replay when Q is reread or rewritten per reflector;
- repeated dense-panel backtransform materializations;
- TRSM designs that write the complete RHS after every panel.

### Poor GPU mapping

- scalar CUDA-core Schur updates instead of tensor tiles;
- treating local DSM addresses as remote cluster addresses;
- one-matrix persistent kernels with insufficient batch or SM occupancy;
- block algorithms whose local eigensolves cost more than the original small
  problem.

The E096 follow-up profile of dense1024 measured 38.55 ms of device work:
9.84 ms in generic BMMs, 6.49 ms in the owned n256 tensor TRSM, 3.34 ms in
owned POTRF, and 6.90 ms in the n256 band reduction plus replay.  Simply
doubling the TRSM CTA from four to eight warps (same ROWS=32 and arithmetic)
made the complete row 43.44 ms, with a 41.46 ms best sample, versus the
roughly 40.3 ms frozen row.  Shared-memory occupancy and extra warp residency
outweigh more parallel trailing jobs.  Combining two 16-column dependency
panels into one 32-column panel also regressed the row to 47.14 ms (42.76 ms
best): fewer CTA barriers did not compensate for the longer serial panel and
larger per-stage dependency span.  The original 4-warp/P16 mapping was
restored.

After E098, directly scaling the n256 WMMA TRSM to n160 passed dense512
correctness but cost 10.07 ms versus 9.18 ms for the existing SIMT kernel;
N=160 has too few trailing tiles to amortize staging and tensor-core setup.
TF32x3 was not pursued because it would add two MMA terms to an already slower
mapping.  The experiment was fully reverted.

Doubling the n160 SIMT TRSM RHS tile from 32 to 64 also passed correctness but
regressed dense512 from about 43.30 to 43.90 ms: halving factor reloads did not
offset the drop from eight to five resident CTAs.  ROWS32 was restored.

## 6. Completed medium-exact result: mixed512 exact138

The evaluator advances the benchmark seed by 42.  On the actual public timed
input, the mixed512 exact fallback has 138 matrices:

- 52 spectrum;
- 44 rank-deficient;
- 42 near-rank-deficient.

The older exact114 measurement used the literal spec seed and remains useful
historical evidence, but exact138 is the authoritative promotion target.
System `torch.linalg.eigh` costs about 38.81 ms on exact138.  E095's owned
solver costs 34.41--35.20 ms depending clock state.  A cold-L2 phase profile
is:

| phase | median ms |
|---|---:|
| dense -> band32, tf32x3 similarity updates | 5.17 |
| band32 -> tridiagonal | 12.18 |
| Sturm/twisted tridiagonal eigensolve | 1.59 |
| clustered eigenspace repair | 2.88 |
| bandwidth32 replay, 8 cols/CTA | 10.36 |
| dense compact-WY replay, FP32 | 4.12 |
| complete owned call | 35.20 in that phase run |

The phase medians do not sum exactly to the complete call because every phase
was independently cold-flushed.  The paired end-to-end exact measurement is
34.4074 versus 38.8067 ms.

The repair is now closed numerically:

1. keep the individually accurate last 384 twisted vectors;
2. generate a stateless hash-Rademacher 512x128 seed on device;
3. project it against the retained block;
4. run shifted CQR, then unshifted CQR;
5. repeat projection+CQR twice to suppress cross-block error caused by the
   retained block's small nonorthogonality;
6. use Rayleigh diagonals for the near-zero cluster and keep original vectors
   for nonclustered spectrum matrices.

Four hash constants passed the public exact batch and the hardest b64
nearrank stress.  The final fixed hash passed six exact-subgroup mixed seeds,
seven complete mixed b640 seeds, official correctness, and four global
rotations.  A PSD sample initially escaped the specialist because its row
dynamic range was 5.755 versus the old 5.0 upper bound; widening the
scale-invariant PSD window to 8.0 routed the 256-near-zero-spectrum case to
the correct existing specialist.  A 9,600-matrix classifier scan found no
remaining unknown PSD sample.

## 7. Important negative results

### n176 block Jacobi

Block Jacobi reduced scalar dependency depth but increased total spectral
work.  Robust schedules were:

- block48: 8 rounds + top-48 RR;
- block64: 8 rounds + top-48 RR.

The owned n96 local solver alone costs about 0.538 ms per required batch80;
eight rounds therefore have a free-transform lower bound near 4.3 ms, versus
the current complete n176 solver near 1.10 ms.  Do not revisit at n176.

### n176 two-stage Householder

Padded192 dense-to-band32 costs 1.61 ms and band-to-tridiagonal another 1.39
ms before eigensolve or backtransform.  It is below the two-stage crossover.

### n352 oversampled spectral split

The original equal-rank spectral prototype occasionally produced NaNs on the
real geometric1024 projected leaf.  The failure was not primarily the median
estimate: independently filtered low and high bases had a worst cross product
of about 0.464, so projecting one against the other destroyed invariance.
Constructing only the low range and obtaining the high side as its exact
orthogonal complement fixes the mathematics.  With a zero split center,
eight matrix-sign steps, rank-208 oversampling, two four-power checkpoints,
one Newton correction, and exact child solves, all 60 public projected
352-order matrices pass.  The projected checker margins were scaled residuals
60.8/200 (eigen), 49.1/400 (reconstruction), and 23.3/100 (orthogonality).
Rank 224 and 256 improve the eigen residual to 40.9 and 30.2 respectively.

This is nevertheless closed as a performance route.  The rank-208 diagnostic
prototype spent 3.57 ms in sign construction, 0.54 ms in range applications,
2.93 ms forming the oversampled Rayleigh quotient, 2.56 ms forming the two
children, 1.69 ms in the owned 2x176 leaves, and 0.46 ms in selection and
assembly.  These non-QR costs already exceed the 10.87 ms complete owned exact
n352 leaf.  Generic QR/eigh added another 140+ ms, but even ideal replacements
cannot repair the arithmetic lower bound.  Do not implement an oversampled
completion kernel unless the projector and both Rayleigh formations are
removed by a different mathematical DAG.

### rank384 CholeskyQR

- naive two-CTA DSM POTRF: about 37 ms;
- WMMA plus local shared-address correction: about 5.88 ms;
- blocked Triton POTRF: 3.84--3.95 ms, factor residual around 8e-7;
- system POTRF: about 2.02--2.40 ms;
- persistent TF32x1 TRSM: about 4.75 ms but insufficient orthogonality;
- globally tiled Triton TRSM: accurate but about 20.6 ms because it writes the
  RHS after every panel.
- E096 follow-up assembled rank384 CQR as a 3x3 block-Cholesky from the
  validated owned n128 POTRF/TRSM kernels.  It passed the public rankdef row,
  but measured 70.95 ms versus 69.81 ms paired baseline: twelve n128 SIMT
  solves cost 7.19 ms and the Schur GEMMs/copies erased the system-call saving.
  Replacing the three tall solves with 64x64 block inverses was faster in
  isolation, but changed the checkpoint enough to trigger the guarded safe
  route and raised the row to 90.50 ms.  The experiment was fully reverted.

Only a Blackwell-native WGMMA/tcgen design or a different orthogonalization
DAG justifies reopening this branch.

### Block Jacobi at n512

Exact114 with block64 required roughly five sweeps and measured around 170 ms
in the vectorized prototype.  Local EVD cost dominates.  A useful future
block method must diagonalize/merge blocks without repeatedly solving complete
128-order local EVDs.

### TMA reduction and cluster reduction boundary

PTX `cp.reduce.async.bulk.tensor` and the FP32 form of
`cp.reduce.async.bulk` perform elementwise shared-to-global reduction; they do
not compute dot products.  The shared-to-cluster bulk-reduction form does not
support FP32 add.  A GB200 microbenchmark of an already-shared update reduced
into global memory was essentially tied with ordinary vector read-add-write:
0.079 versus 0.079 ms at 36.2M elements, 0.073 versus 0.077 ms at 32.8M, and
0.122 versus 0.119 ms at 62.9M.  Once the required shared store/barrier is
included, it cannot improve the current register-resident compact-WY epilogue.

DSM two-CTA FP32 partial-vector combination was 1.75--2.75x slower than a
single-CTA read/add/write for 128--8192 elements.  It is useful only when the
second CTA also supplies enough independent upstream computation.  Concrete
algorithm tests agree:

- n176 DSM rank-one assistance and cluster tile remapping lose to the selected
  one-CTA reduction / two-CTA solve division;
- a four-CTA row-distributed n32 Jacobi passes every stress case but costs
  0.289 ms versus 0.105 ms because each Jacobi round needs two cluster
  barriers and remote DSM row updates;
- cluster-based partial Householder dot products without WGMMA lose badly to
  the Triton tensor-dot kernel.

Do not use TMA/cluster merely as a replacement for an in-CTA reduction.  The
valid future use is coarse split-K/partial-tile combination where computation
between cluster barriers is large.

### B32 second-stage local remapping

Fine-grained profiling separated the 12.18 ms single-CTA reduction into
about 3.30 ms for reflector-chain/prefix construction and 8.32 ms for tile
updates.  Several apparently natural Blackwell mappings were rejected:

- a numerically correct eight-CTA cluster used about 90.03 ms because b138
  already saturates the GPU with one CTA per matrix; eight CTAs create eight
  scheduling waves while the reflector chain remains serial;
- processing independent tiles together inside one CTA was correct, but the
  best 8-warp-per-tile variant took 12.73 ms versus 12.20 ms because scattered
  tile traffic and longer live state outweighed fewer barriers;
- directly mirroring the symmetric cross tile took 13.95 ms because it
  converted row-coalesced writes into column-strided writes;
- removing barriers appeared to reach 11.87 ms, but reused shared projection
  buffers introduced a latent race; the variant was removed;
- assigning 2--8 Q columns to one replay warp did not beat one column per
  warp; reflector loads were already cache-resident;
- logical bandwidths 8, 16, 32, and 64 took 29.13, 17.89, 12.17, and 14.42
  ms.  Intermediate non-power-of-two widths were worse.  B32 is the local
  optimum for this scalar chase.

Conclusion: further progress needs fewer mathematical column dependencies or
an aggregated sparse-WY/block-banded eigensolver, not another local mapping
of the same chase.

### Batch partitioning

- mixed1024 dense21 + exact39 was 95--96 ms; the whole exact batch is about
  89 ms;
- mixed512 spectrum38 owned + lowrank76 system was 48.57 ms; whole system114
  is 34.38 ms on the historical literal-spec seed.

Never promote a subgroup speedup without measuring the new total DAG.

### Other closed branches

- n2048 two-level 4x512 leaves became 72--75 ms once robust repair was added;
- compact-WY rankdef complement was about 84 ms versus 68 ms for CQR;
- rankdef checkpoint deletion caused widespread fallback/failure;
- scalar/narrow-band cluster wavefront tuning did not change the fundamental
  bulge-chain dependency;
- TF32 exact reduction often passed one leaf but failed rotated official
  seeds; tf32x3 is the safe tensor precision for similarity updates.

## 8. Highest-probability next directions

### A. Change the second-stage mathematical DAG

The n512 repair is complete.  The current mixed profile still spends about
12.09 ms in E095's B32 reduction and 6.85--7.09 ms in B32 replay, plus another
10.16/3.40 ms B16 reduction/replay in a separate specialist and 6.30/4.60 ms
in the n320 path.  Local scalar remapping of the exact chase is exhausted.
Explore:

- packet several consecutive output-column reflectors into sparse block
  compact-WY factors, preserving their support structure rather than treating
  V as dense;
- solve the bandwidth32 matrix as a 16-block tridiagonal problem via a block
  divide-and-conquer/secular merge;
- block Sturm/inverse iteration that produces band-basis eigenvectors directly
  and removes scalar tridiagonalization plus replay together.

The kill criterion is a combined reduction+vector-formation budget below
roughly 17 ms on exact138; shaving another few percent from either existing
kernel is insufficient for the 15 ms global objective.

### B. Reuse the exact core without fragmenting batches

The n512 core now wins while preserving the full fallback batch.  Scale only
the parts whose batch economics remain favorable to:

- mixed1024 whole-batch exact;
- dense2048's exact 1024 leaves;
- larger projected n352/n384 leaves.

Measure the complete parent route each time.  Merely replacing a system leaf
is not enough if it creates more small batches or repair work.

### C. n352 resident sign step

A separate high-risk path is a resident DSM/WGMMA matrix-sign step keeping the
352x352 state across `X^2`, `X^3`, and the Newton epilogue.  The n512 repair
prerequisite is now satisfied; this is again a valid parallel research branch.

E096 follow-up closed the cheap iteration-count shortcut.  With the fused
Lanczos bounds, reducing the n352 sign loop from eight to seven iterations
passed six initial dense seed/condition checks but saved only about 0.05 ms on
the complete row (roughly 0.02 ms after 13-row geometric-mean weighting).
Six iterations failed the public benchmark seed's eigen-equation gate
(`0.674 > 0.673`).  Keep eight iterations unless the sign polynomial itself is
redesigned; iteration deletion is neither robust nor material.

## 9. Experiment rules

## 9. n32 megakernel study (GPU2, GB200, 2026-07-03)

The current 512-thread, 16-warp round-robin Jacobi kernel remains the local
optimum at **0.05364 ms** for `batch=20,n=32,cond=1,dense`.  Its dense path
needs six sweeps; broad testing over 14 structures and three seeds needs seven
for a fixed-sweep kernel.  Fixed 2/3/4/5/6/7-sweep measurements were roughly
23/36/48/58/69/79 us, although these fixed variants have different compiler
unrolling from the production adaptive loop.  Five sweeps missed the dense
gate (`scaled eigen residual 469`, gate 200), while six passed the benchmark
seed.

Closed kernel mappings:

- 256 threads (two pairs per warp): 0.0675 ms;
- 1024 threads (separate A and Q warps): 0.0854 ms;
- fused direct `G^T A G` tile update: 0.0761 ms with shared angles/two
  barriers and 0.0978 ms with redundant angles/one barrier;
- FP32x2 packed FMA: 0.05373 ms, no win over scalar code generation;
- per-pair skip branches: at least 0.0601 ms and no robust improvement;
- block-2 and block-4 Jacobi: 0.06--0.13 ms before convergence, and still
  require about as many outer sweeps as scalar Jacobi;
- round-order permutations changed residuals but not the sweep count/runtime;
- split-phase CTA mbarrier prototypes deadlocked for both 512-thread arrival
  and 16 warp-leader arrival variants and were not promoted.

A synthetic 512-thread barrier kernel puts 310 CTA barriers at about 12.4 us
(including launch and minimal shared work), so barriers are important but not
the whole 53.6 us.  Halving warps increases per-thread critical work; doubling
warps makes CTA barriers substantially worse.  This explains the stable
16-warp optimum.

A mathematically lower-complexity Householder-tridiagonal + implicit-QL
megakernel is preserved in `research/tmp_n32_tridiag.py`.  It passes all 14
tested structures at three seeds with excellent dense margins (scaled
eigen/reconstruction/orthogonality about 0.44/0.69/2.2), but is 0.228--0.248
ms.  Phase isolation gives 0.0355 ms for tridiagonalization alone and about
0.235 ms through implicit QL: approximately 87 QL iterations and their serial
bulge rotations dominate.  This proves the complexity reduction is
numerically sound, but a parallel tridiagonal eigensolver (divide-and-conquer,
MRRR, or robust batched bisection plus clustered inverse iteration) is required
before it can challenge Jacobi.

Practical conclusion: **<=0.035 ms is not reachable by another scalar-Jacobi
mapping or threshold tweak.**  The next credible route is a parallel small
tridiagonal eigensolver coupled to a more aggressively blocked Householder
reduction; otherwise 0.050--0.054 ms is the realistic ceiling of the current
Jacobi DAG on this device.

## 10. Experiment rules

Every new experiment should record:

1. exact input subgroup and batch size;
2. mathematical complexity and expected traffic;
3. phase timing against the marginal baseline, not an isolated call;
4. launch count and host synchronizations;
5. invariant residual margin across multiple seeds;
6. whether it preserves whole-batch throughput;
7. a kill criterion before kernel micro-tuning.

Promote only after two full benchmark passes, official correctness, global
seed 5907 plus multiple rotations, broad generator fuzz, KernelGuard
default/strict, and the no-secondary-stream audit.

## 11. Archive map

Historical material is recoverable but deliberately removed from active
search/context:

- `archive/research_raw_20260703.tar.gz`: 509 research files;
- `archive/results_raw_20260703.tar.gz`: 842 result entries;
- `archive/legacy_submission_files_20260703.tar.gz`: 61 old submission files;
- `archive/build_scripts_20260703.tar.gz`: 20 historical builders;
- `archive/legacy_benchmarks_20260703.tar.gz`: 2 obsolete research benchmarks;
- `archive/e094_freeze_20260703.tar.gz`: E094 plus its key validation evidence.
- `archive/e095_freeze_20260703.tar.gz`: E095 submission, consolidated report,
  and promotion evidence.
- `archive/e096_freeze_20260703.tar.gz`: E096 submission, consolidated report,
  and promotion evidence.
- `archive/e097_freeze_20260703.tar.gz`: E097 submission, consolidated report,
  and promotion evidence.
- `archive/e098_freeze_20260703.tar.gz`: E098 submission, consolidated report,
  and promotion evidence.

Inspect without extracting:

```bash
tar -tzf archive/research_raw_20260703.tar.gz
```

Restore into a temporary directory, never over the active tree:

```bash
mkdir -p /tmp/eigh-history
tar -xzf archive/research_raw_20260703.tar.gz -C /tmp/eigh-history
```
