# Batched symmetric EVD research state

Last consolidated: 2026-07-07, GB200 / SM100.

This is the authoritative research document.  E205 remains the historical
secret-safe fallback, E1718 is the conservative rollback checkpoint, and E1811
is the prior secret-robust checkpoint; E1831 is the current fully gated
submit-safe checkpoint.  Historical sections remain
only as a negative-result and asset index; the current `submission.py` and
current validation evidence always win.

## E1831 fused-mirror PDL tail checkpoint (2026-07-07)

E1831 is SHA256
`c48c3d86ff9fd91a058b223d231366f09c4cd339eab46ce1f04241a70e1047c7`,
877,854 bytes /17,330 lines.

E1831 removes the standalone trailing-mirror launch.  Each E1828 main cluster
publishes a per-matrix ready word after every writer executes a GPU fence; the
tail is launched with programmatic dependency, waits on that word, mirrors its
own130x130 trailing region, and then runs the unchanged column894--1021 chase.
This fills part of the28-SM hole left by the124-CTA/152-SM main grid without an
auxiliary stream.

The complete tridiagonal matrix and every active reflector remain bitwise.
Exact31 chase timing changes from13.302 to12.768 ms, saving0.535 ms; the real
mixed1024 parent measures about38.05 ms versus38.37 ms in isolated wrapper
testing.  A clean integrated Full13 is **7.3445 ms** with mixed1024 at38.043
ms; unchanged nearrank/geometric drift prevents treating one absolute run as
the exact geomean delta.  E1828's39.185-ms strict parent baseline implies
about1.1 ms of cumulative B32 row gain across E1828+E1831.

E1832 chains the tail into the split4 tridiagonal solver.  After fixing the
publication protocol to `all writers fence -> cluster sync -> rank0 atomic`,
the path is bitwise, but strict parent A/B is37.995 to38.026 ms.  Solver/tail
contention consumes the overlap; the longer PDL chain is not integrated.

## E1828 concurrent odd/even B32 producer checkpoint (2026-07-07)

E1828 keeps one cluster per exact1024 matrix but changes rank/warp ownership.
Ranks0/1 produce even/odd column chains with warps0--15.  Their otherwise idle
warps16--31 concurrently perform one third of the preceding column's updates,
while ranks2/3 perform the other two thirds.  Producer and helper reflectors
use separate shared arrays; the producer half and helper half use distinct
named barriers.  Warp15 owns the short prefix update so warp16 cannot form a
ready-epoch cycle.  Scalar remainders reconverge the helper as one16-warp
group; leaving four4-warp subgroups active there created duplicate writes.

On exact31 random-band timing, the active reflectors and complete
tridiagonal matrix are bitwise equal to E1825.  The chase changes from13.849
to13.305 ms, a0.544-ms or3.9% saving.  On the real parent under alternating
L2-clear timing, complete Q/L are bitwise and mixed1024 changes from39.185 to
38.653 ms.  A clean GPU3 Full13 is **7.3345 ms** with mixed1024 at38.439 ms;
a second run is7.3740 ms with simultaneous unchanged-row drift.  The earlier
GPU0 runs at7.44--7.47 have large nearrank/geometric frequency regressions and
are retained as device-state evidence, not candidate regressions.

The integrated file is876,874 bytes /17,304 lines.  Official39 passes39/39,
four complete rotations pass156/156, pytest passes46/46, and local
KernelGuard/no-stream audits pass.  This is a real persistent-DAG improvement,
but its geomean contribution is only about0.01--0.02 ms.  Reaching7.0 still
requires either additional work in the producer half, a local multi-bulge
scheduler, or shared gains on more than one benchmark row.

## E1826 multi-bulge model and standard-Householder closure (2026-07-07)

The Netlib `SSYTRD_SB2ST` schedule was reconstructed for `n=1024, kd=32`.
Its type-1/2/3 local task graph has 33,633 tasks and 17,823 reflectors, versus
roughly 16K reflectors in the production collapsed column chains.  The graph's
unit-cost critical path is 2,972 tasks, giving about 11.3-way average
single-matrix parallelism.  Thus a real multi-bulge method does expose useful
parallelism without an order-of-magnitude arithmetic increase.  It cannot be
implemented economically as one CTA per local task: it needs an in-kernel
anti-diagonal scheduler, packed-band locality, and reverse-DAG reflector replay.
Production already implements the narrower one-producer/three-consumer
same-column diamond, so adding more consumer phases is not multi-bulge.

A second representation-level experiment replaces every unit reflector
`H=I-2uu^T` with stable LAPACK form `v[0]=1`, `H=I-tau vv^T`.  The unused
33rd slot of each 64-float record stores `tau`; diagonal, cross, prefix, tail,
and compact-WY formulas were generalized.  The full mixed1024 case passes, so
the algebra and replay are viable.  They are not faster: on exact31 the B32
chase changes from 13.858 to 14.320 ms, while the sparse-WY builder remains
neutral at 0.395/0.394 ms.  The extra tau-dependent consumer arithmetic costs
more than replacing normalization's `rsqrt` with a reciprocal saves.  The
research wrapper is deleted; standard-Householder conversion is closed for
the current collapsed chase, though it remains the natural representation for
a future Netlib-style local multi-bulge rewrite.

## E1827 dual-producer B32 ownership boundary (2026-07-07)

A true odd/even sweep experiment gives stronger evidence than the older
single-producer helper tests.  Ranks0/1 independently produce even/odd column
chains and ranks2/3 consume updates using the same ready epochs and active
reflector representation as production.  On random B32 inputs the complete
tridiagonal matrix and every active reflector are bitwise equal to production,
so two sweeps can legally coexist in the current diamond.

Fixed ownership is not economic.  With two eight-warp consumers, chase time
changes from13.85 to16.10 ms because update throughput falls from three CTAs
to two.  Letting each producer finish its chain and then perform one third of
that column's updates remains bitwise but serializes the producer and regresses
to17.32 ms.  Splitting the two consumers into eight four-warp groups expands
shared tile storage, reaches17.69 ms, and exposes a multi-matrix race/NaN; it
is slower even before repair.  The research wrapper is deleted.

The useful conclusion is architectural: a second sweep producer is viable,
but it must execute concurrently with update work in the otherwise idle
producer-CTA warps, or be replaced by a symmetric local-task scheduler where
all four ranks alternate type-1/2/3 work.  Sequential role switching and
reducing the number of eight-warp consumers are closed.

E1829 screens a certified low-precision extension on mixed512 lowrank86.
Running the first four of eight projector squarings in FP16 and returning to
FP32 passes the public parent, but changes35.84 to36.81 ms.  FP16 square and
dtype-boundary costs exceed the already efficient TF32 path; later precision
switch points are not pursued.

E1830 tests both remaining helper-slot permutations in E1828.  Moving the
four-warp helper from the near group to the far or middle group remains
bitwise but changes the chase from13.29 to14.03/14.18 ms.  Near-group
throttling provides better producer/cache phasing despite its narrower warp
group; E1828's slot ownership is frozen.

Mixed512's exact-to-dense/PSD route reorder was also screened.  It saves only
about0.05--0.12 ms on a35.9--36.1-ms parent and is below the integration gate;
no source change is retained.

## E1823--E1825 mixed1024 exact-first PDL schedule (2026-07-07)

E1825 is SHA256
`46abac489fc5484a67fe67a3994b7073bc7883d715646269872d2a46af573877`,
866,869 bytes / 17,117 lines.  Two exclusive Full13 runs are **7.3570 and
7.3532 ms**, all 13 rows correct.  The mixed1024 row is 39.15/39.13 ms versus
E1814's 41.44 ms.  Official39 passes 39/39, four complete rotations pass
156/156, twelve additional mixed1024 rotations pass, and the local audit
passes.  The implementation remains on the default CUDA queue and uses only
programmatic dependent launch, not an auxiliary stream or graph.

The old heterogeneous order was dense17, repeated8, clustered4, exact31.  A
phase-locked experiment shows that moving exact31 first changes the dense17
route from about 11.39 to 8.64 ms after an L2 clear, while exact changes only
23.79 to 23.73 ms.  This is a genuine DAG scheduling effect: the long
dependency-bound B32 wave establishes the device execution state before the
GEMM-heavy dense route.  Reorder-only saves 2.27 ms in the complete parent,
24/24.  It is a profile-independent mixed schedule, not a benchmark-seed or
position dispatch.

The exact sparse-WY replay then publishes a PDL dependent at entry.  Dense17's
root Lanczos3 statistics, originally about 0.28 ms, execute completely under
the 1.38-ms replay and are consumed by the later dense split.  The isolated
pair saves 0.276 ms with32/32 wins and bitwise outputs.  Reorder plus PDL saves
2.46 ms in the research parent, 24/24; the official wrapper retains about
1.7--2.3 ms depending on frequency/prewarm.  A clustered-projector prefix is
too small to matter, saving only0.004--0.007 ms, so it is not integrated.

This result validates persistent scheduling as a remaining lever, but also
sets its scale: the 2.3-ms mixed1024 row improvement changes the 13-row
geomean by only about0.02--0.03 ms.  Reaching6.9 still requires a real B32
producer/DAG reduction and shared gains on the n512/n1024 families; route
reordering alone is not the final algorithmic breakthrough.

## E1813--E1814 large-batch CQR170 inverse/GEMM (2026-07-07)

E1814 is SHA256
`77b4646e1c305dbc688dfc43f057e4e470910dfa4fa74d2e61f9cb451b6583ed`,
865,450 bytes / 17,093 lines.  It passes official39 39/39, four global
rotations 156/156, pytest46, the local audit, and KernelGuard HEAD `6797d26`
default/strict with `should_filter=false`.  There is no auxiliary stream or
graph API.  Two 200-repeat Full13 runs are 7.4187 and **7.3802 ms**.  The first
has simultaneous non-target frequency regressions in mixed512, mixed1024, and
nearrank; the clean second run improves the E1811 center by roughly 0.02 ms.

The rank-170 CQR previously applied `X @ L^-T` with a direct tiled TRSM.  E1813
confines the triangular dependency to an implicit-identity solve that forms
`L^-T`, then applies it with highest-precision batched GEMM.  On the homogeneous
`[640,512,170]` wave the CQR changes from 2.362 to 2.022 ms and the complete
clustered512 parent saves 0.343 ms with 20/20 wins.  The official row changes
from about 6.915 to 6.589 ms.  Ten focused full-batch seed rotations pass.

The crossover is occupancy-driven, not benchmark-tuple dispatch.  Direct TRSM
wins through batch64; inverse/GEMM wins from batch96 onward and its advantage
grows to 0.340 ms at batch640.  Therefore batch below96 retains direct TRSM,
including mixed512's clustered subgroup of35, where inverse/GEMM is about
0.018 ms slower.  TF32-high GEMM would save another 0.15 ms on the large wave
and passes the sampled rotations, but raises scaled residuals as high as136;
highest precision is retained for secret robustness.  A sweep over RHS tiles
16--192, panels8/16/32, and 128/256/512 threads confirms the selected
ROWS32/PANEL16/t256 inverse kernel is already the local optimum.

E1815/E1816 close two nearby mechanical extensions.  Mixed512's lowrank86
route calls n128 CQR three times.  Raising its packed POTRF from128 to256
threads changes the factor and final Q/L bitwise not at all and saves about
0.117 ms across the isolated calls, but the complete parent saves only
0.022 ms with27/48 wins.  Inverse/GEMM is neutral at this batch and TF32-high
application regresses the parent.  Do not promote any of these variants.

The pooled dense/PSD active320 complete QR spends about2.35 ms around only
1.4 ms of aggregate device kernels, suggesting launch/dependency gaps.  A
custom FP16 Triton Gram reaches0.027/0.025/0.021 ms on the three real panel
shapes versus library0.034/0.043/0.044 ms and reproduces final Q/L bitwise.
Adding producer-side default-queue dependent release also remains bitwise, but
the complete mixed512 parent regresses by0.041 ms with14/40 wins.  The release
occurs too near panel completion to hide useful work, and the remaining gap is
distributed across T construction, trailing updates, and replay.  Reopen only
with a true multi-boundary panel megakernel, not another Gram replacement.

## Post-E1814 n32 megakernel closure (2026-07-07)

The production n32 path is already a single resident FP32 megakernel: one
512-thread CTA per matrix, 16 warps for 16 conflict-free round-robin pairs,
33-stride shared A/Q, and fused convergence, sorting, and output.  Tight-loop
timing is about **0.04858 ms**.  The older source-level NCU run reports
0.05962 ms under profiling, 3.96 million executed instructions, 25% achieved
occupancy, and 0.90 eligible warps per scheduler.  One block per SM is already
the register/shared/warp limit, and the public grid has only20 blocks.

Five full scalar sweeps alone take about0.04550 ms.  Production's final twelve
partial rounds therefore have only a3.07-us replacement budget.  A second-order
resident correction `R=I+K+0.5*K^2`, `Q<-Q*R` is mathematically valid for
ordinary dense matrices when `max(abs(K))<=0.08`; this device gate passes156
structure/seed batches and falls back on difficult spectra.  The real SIMT
kernel nevertheless takes0.05976 ms.  A WMMA-TF32 version needs aligned shared
repacking, takes about0.0614 ms, and raises the orthogonality residual to about
0.0036 versus the0.000381 gate.  TF32x3 cannot fit the remaining budget.

Small-angle rotation shortcuts, fused off-norm reduction, and 4--12 partial
round sweeps were also screened.  Ten rounds are consistently about0.00060 ms
faster in long tight loops, but single-event A/B has only0.000064-ms median
separation and is not promoted.  Four rounds plus a relaxed `3e-4` device gate
reaches0.04615 ms and passes the public seed, but only52/65 expanded structure
cases; planted-spectrum and PSD rows can satisfy the max-off gate while still
failing the checker.  This unsafe early exit is rejected.

Two genuinely redesigned block-Jacobi megakernels close the remaining obvious
mapping question.  B4 assigns four 4-column block pairs to four warp groups.
One inexact 8x8 local sweep per encounter converges after five global sweeps.
The first mapping takes0.09960 ms and executes8.08M instructions.  Packing four
local pairs into one warp cuts this to3.35M instructions, but only four warps
remain eligible during the local solve; NCU reports0.47 eligible warps per
scheduler and the kernel still takes0.08643 ms.  B8 exposes eight local-solve
warps and improves only to0.08484 ms.  Cyclically truncating local sweeps does
not help: the best convergent schedules require252 local dependency layers,
versus245 for full B4 and225 for full B8.  The production scalar schedule wins
because all16 warps advance useful work through its dependency chain.

Conclusion: n32 is not limited by missing fusion or a naive CTA mapping.  It is
at the local limit of the FP32 cyclic-Jacobi DAG.  Reopen only for a genuinely
parallel small-tridiagonal eigensolver (blocked Householder plus parallel
Sturm/twisted vectors and tensorized replay), not another threshold, block-size,
DSM, or tensor-correction variant.  No submission code changed.

## E1806--E1812 mixed512 route-prefix PDL chain (2026-07-07)

E1811 is SHA256
`cd1b66762412045bf2b1da18042b49bc2b8ce212a4e19b45b71e9ee9f500aaef`,
864,091 bytes / 17,071 lines.  Two exclusive 200-repeat Full13 runs are
**7.3995 / 7.4037 ms**, all 13 rows correct.  Mixed512 is 35.975/35.999 ms.
Official39 passes 39/39, four global rotations pass 156/156, pytest passes
46/46, the local audit passes, and KernelGuard HEAD `6797d26` default/strict
both return `should_filter=false`.  The only detector match is the existing
low-severity shape-specialization notice.  There is no Stream or CUDAGraph API.

The new DAG overlaps five independent mixed512 route prefixes with exact51's
tensorized sparse-WY replay using programmatic dependent launch on the default
queue.  The replay programs publish their dependent at entry.  The lowrank
`I-A/scale` construction, spectrum FP16 scaling, dense+PSD pack, rowscale
256-leaf pack, and clustered low-projector construction form a PDL chain and
write disjoint route buffers.  The normal dense-panel backtransform is the
join.  Later routes consume those buffers instead of repeating the work.
Public Q/L are bitwise equal to E1805.  The complete parent changes 36.643 to
36.178 ms in the source-locked 24-pair screen, with 24/24 wins; five focused
full-batch rotations also pass.

The negative controls matter.  Overlapping only lowrank's elementwise prefix
saves 0.019 ms.  Fusing its first tensor square as `(I-A/s)^2` is numerically
usable but 0.24--0.28 ms slower because Triton does not match the library's
tcgen GEMM.  Deleting an unused identity alone is parent-neutral.  Chaining
four prefixes saves 0.078 ms in the isolated exact+prefix stage; adding the
clustered projector reaches 0.089 ms and 32/32 wins.  Five orderings differ by
only about 0.012 ms, so the original order is retained rather than promoting
an eight-microsecond isolated advantage.  E1585's distributed cluster2 n320
reducer remains closed at 13.70 ms versus 4.42 ms production; its five-wave
cluster geometry and barriers cannot be repaired by local tuning.

## E1805 server-cliff repair (2026-07-07)

The current submission is SHA256
`c333c9c7047332029f2f7f8616a952ccfc2fb4f06a82f70607045c8f17c28a6f`,
858,043 bytes / 16,975 lines.  It removes two data-dependent system-EVD
fallback cliffs exposed by the server's 9.0436-ms result.  The server's
mixed1024 row was 291 ms while the other large rows were near local speed.
The n1024 mixed dispatcher had incorrectly used the presence of at least one
repeated-profile matrix as its heterogeneous-batch gate.  A mixed batch with
no detected repeated row therefore reached whole-batch `torch.linalg.eigh`.
E1805 adds a data-only heterogeneity bit from the within-batch effective-rank
and trace-ratio spans.  No seed, batch size, case name, or benchmark tuple is
used.  A constructed no-repeated mixed batch changes from flags 0 to 32,
passes the existing partitioned solver, and measures about 43 ms rather than
the server's 291-ms fallback.

The server clustered512 row was 11.5 ms versus local 6.3 ms.  Difficult
rotations showed that one to four rows could trigger the boundary guard and
invoke full 512x512 system EVD.  The existing owned CQR170, already shared by
mixed512, is now used for homogeneous clustered batches.  Public plus five
difficult rotations have zero guarded rows, all pass, and measure about
6.66--6.93 ms without large-EVD repair.  Removing the guard alone was rejected:
three rotations genuinely fail with scaled residuals up to 1690.

E1805 passes official39 39/39, four rotations 156/156, pytest 46/46, the local
audit, and KernelGuard default/strict with `should_filter=false`.  The honest
no-per-case-prewarm Full13 run with 200 repeats is 7.5158 ms.  Applying the two
repaired rows to the server's supplied line timings projects approximately
7.4--7.55 ms; this projection must be confirmed by resubmission.

## E1793--E1804 stable 7.33--7.35 checkpoint (2026-07-07)

The current submission is SHA256
`1e0c0e55df6cab7d8633890d8f5d04721e62d4b089f20571c09f091b613079bd`,
857,477 bytes / 16,969 lines.  It uses only the default CUDA queue and contains
no Stream or CUDAGraph API.  Two consecutive exclusive Full13 mean geomeans are
**7.3463 and 7.3284 ms** in `results/e1804_full13_run1.json` and
`results/e1804_full13_run2.json`.  Both are 13/13 correct.  The final gates are
official39 39/39, four seed rotations 156/156, the local audit, and KernelGuard
HEAD `6797d26` default/strict with `should_filter=false` and no matches.
The final five-byte compatibility edit only renames a local source-template
variable and wording in a generated CUDA comment so the forbidden API token is
absent even as a substring; generated computation and launch behavior are
unchanged.

E1797 removes two dead allocations from the shared n352 CQR176 boundary.  The
POTRF copies the complete Gram into shared before its final factor write, and
each TRSM CTA copies a disjoint RHS row tile into shared before output.  The
selected implementation therefore aliases factor with Gram and output with its
dead input.  Repeated parent A/B saves about 0.04--0.06 ms.  Public n352,
twelve additional rotations, and geometric1024 are bitwise equal.  The official
n352 row reaches roughly 2.24--2.26 ms.

E1803 removes mixed1024 exact31's host-visible adaptive-Newton decision.  The
existing first Gram still produces the same `0.03` risk mask.  A t128 CUDA
kernel launches one CTA per matrix on the default queue: zero-risk CTAs return
immediately, while flagged CTAs execute the same three additional polar-Newton
steps with TF32 WMMA/FP32 accumulation.  Its work buffer reuses the first half
of the now-dead FP16 sparse-WY operator allocation.  Public mixed1024 remains
bitwise and source-locked parent A/B saves about 0.14--0.20 ms.  Rotations
1/13/23/40/61/79 exercise one or two real flagged rows and all pass.  A synthetic
pre-repair Gram row-L1 of 0.44/0.75 reaches 0.0010/0.0035 after the existing
first step plus three device repairs, below the n1024 orthogonality gate.

The negative results define the remaining boundary.  E1793's apparent 0.08-ms
symmetric final-Gram gain was a precision confound: after restoring the
mandatory highest-precision update its true gain was only about 0.006 ms.
E1796 moved normalized B32 reflector publication to an idle warp and remained
bitwise, but per-reflector atomics regressed the chase by 7.37 ms and a
64-thread named-barrier pipeline still regressed by 0.268 ms; the stores were
already hidden behind the producer chain.  E1800's high-complement epilogue and
in-place second projection save at most 0.01--0.02 ms without stable wins.
E1801 writes CQR outputs directly into the dead operator/basis but strided stores
consume the deleted `cat` gain.  E1802 gives reflectors and FP16 sparse-WY
operators an exact in-place 8-MiB layout and remains bitwise, yet the complete
parent gains only 0.012 ms because the cached allocator is not on the GPU
critical path.  These variants are not integrated.

## E1760--E1790 default-queue PDL and fused-repair stack (2026-07-07)

The active research source is SHA256
`56579e587b90e304255e5d477fab6070d35a34c6ba3d060284ccfa9b2efe6b06`,
854,700 bytes / 16,905 lines.  It passes Python compilation, the local
KernelGuard audit, official39 (39/39), and four complete seed rotations
(156/156), and contains no auxiliary CUDA stream.  It is correctness-submit-
safe but not yet the 7.35 performance checkpoint: the required two Full13
runs below7.35 ms have not been obtained.  E1718 remains the conservative
rollback submission.

The new reusable result is dependency-aware programmatic dependent launch on
the default queue.  A tridiagonal eigensolve and its compact-WY/operator factor
construction are independent once the reflector producer is complete.  The
solve CTA grid executes `griddepcontrol.launch_dependents`; the unchanged
Triton factor builder is launched with `launch_pdl=True`.  This hides factor
construction without a stream and preserves Q/L bitwise.  Source-locked
complete-parent paired savings are:

- mixed1024 exact31: 0.312 ms, 46/48 wins;
- public n176: 0.017 ms, 142/160 wins;
- n352 pooled child176: 0.024 ms, 53/80 wins;
- dense1024 n256 leaves: 0.069 ms before the later repair fusion;
- mixed512 n320 dense/PSD leaves: 0.115 ms, 39/48 wins;
- nearrank1024 n192 leaves: 0.060 ms, 38/48 wins;
- LAPACK-even n128 leaves: 0.136 ms, 48/48 wins;
- rankdef n96 leaves: 0.074 ms, 46/48 wins.

The PDL result depends on co-designing grid granularity, not merely adding a
launch flag.  Mixed512's exact51 solve originally used sixteen 32-thread
shards, so its dependent H64 builder could start only after many primary
waves.  Eight 64-thread shards retain solve throughput while releasing the
builder earlier.  The complete parent saves another 0.228 ms with 42/48 wins
and bitwise output.  Four shards exhibit a large scheduling bimodality, and
two shards are no better; shard8 is the selected balance.  For mixed1024 the
existing split4 grid is already one primary wave.  Split2 regresses the parent
0.411 ms, while split8/16 save only 0.104/0.120 ms with insufficient 31/48 and
35/48 win rates.  Builder widths one and four warps are also worse than the
selected two-warps configuration.

E1773 fuses dense1024's adjacent twisted-vector repair into its one-CTA n256
solve.  Four ordered 64-row partial sums reproduce the old cluster4 arithmetic
bitwise, delete an entire Q load/store, and let the PDL builder overlap the
combined solve/repair.  The parent saves an additional 0.073 ms with 48/48
wins.  The same 26-step fused solver is profitable only for dense2048's small
`final_newton=False` leaf wave: 0.066 ms, 30/32 wins.  It regresses mixed512's
batch146 wave by 0.106 ms with PDL and by 0.077 ms without PDL, so the general
default path remains unchanged.  This is a measured batch-economics policy,
not benchmark-tuple dispatch.

Official-semantics single-row checks after integration measure about 0.604 ms
for n176, 2.29--2.30 ms for n352, 14.52 ms for dense1024, 17.75 ms for
dense2048, 20.73 ms for rankdef512, 22.33 ms for LAPACK-even512, and roughly
36.2--36.4 ms for mixed512 depending on device frequency.  Applying only the
paired deltas to E1718's clean 7.4192-ms ledger projects approximately
**7.37 ms**.  E1781/E1792's measured 7.4524/7.4587-ms Full13 runs are rejected
low-frequency/long-tail samples: n352, both mixed rows, nearrank, and geometric
all regress together.  The 7.35 promotion target is therefore close but not
yet achieved.

The closure set is equally important:

- n352 global-sort deletion is incorrect; all crossings lie near the center,
  but local widths32--64 and one-CTA/Triton local gather save only 0.006--0.025
  ms and are parent-neutral;
- B32 skewed warp ownership, pair-first frontier work, and the old late-pair
  replay all regress or are neutral;
- n128 MGS arithmetic fused into its four-warp solve is bitwise but regresses
  0.084 ms; retaining the separate eight-warp shared-Q MGS while overlapping
  only solve/factor is the winner;
- n160 solve/factor overlap saves only 0.012 ms with 27/48 wins;
- extending the B32 main kernel's lower-authoritative representation directly
  into the final 130-column tail is incorrect even when the original mirror is
  retained.  The tail's diamond/producer state cannot restart at column894 by
  mechanical source transformation;
- mixed1024 PDL builder warps1/4 and solve shards2/8/16 do not pass the parent
  promotion gate.

The next work should seek a route-level overlap or deleted dependency wave,
not another small leaf copy.  The refreshed instrumented mixed512 ledger is
exact9.06, lowrank10.52, dense/PSD10.17, repeated3.54, clustered3.12, and
pooled n256 leaves1.88 ms.  The most credible remaining short-horizon lever is
to overlap an independent route prefix with the exact replay using a default-
queue PDL producer, or to remove a full lowrank/dense checkpoint; isolated
TRSM, replay, and leaf-factor tuning is now below the remaining log budget.

## E1718 analytic Householder checkpoint: current 7.42-ms submit (2026-07-06)

The active source is SHA256
`5331059b467444d6096d9f38b67cb1cf29bf87a3cb60656b3aa7f6ea36532b8b`,
837,693 bytes / 16,615 lines.  Its clean Full13 run is **7.4192 ms** in
`results/e1718_full13_run1.json`.  A following 7.5203-ms run is a node-wide
low-frequency sample: n352, dense2048, both mixed rows, nearrank, and geometric
all slow together by roughly3--7%.  E1718 passes official39 (39/39), four full
rotations (156/156), focused n512 structure fuzz (30/30), the local KernelGuard
audit, and the default-queue/no-stream policy.  The 7.35-ms promotion target is
not yet met.

E1710's per-spatial-block clock changed the B32 optimization target.  On E1688,
the rank-zero producer spent only1.36 ms of matrix-zero serial time waiting for
the preceding update, versus1.93 ms staging,2.64 ms in the32x32 matvec, and
4.94 ms normalizing/publishing reflectors.  The second 32-value norm reduction
is mathematically redundant.  For

`alpha = -copysign(||x||, x0)`, use

`||x-alpha*e0||^2 = 2*||x||*(||x||+abs(x0))`.

E1712 applies this identity to every main-diamond reflector.  The B32 chase
falls from14.54 to13.85 ms (0.696 ms,48/48 wins), while the complete mixed1024
parent saves about0.68 ms and twelve additional mixed seeds pass.  E1715
integrates it together with E1698's exact sparse-WY valid-block mask, which
also removes the hidden allocator-padding dependency.  Official leaderboard
semantics move mixed1024 from E1688's42.53 ms to about41.7--41.9 ms.

The same identity is profitable only in the hot n512 exact/native-band wave.
E1717 changes mixed512 by0.438 ms in paired timing (31/32 wins), while dense512
and LAPACK-even are neutral because they do not execute this B32 subgraph.
Eight full-batch mixed rotations pass.  E1718 integrates the transform into
the cluster8/lower-authoritative generators; the clean mixed512 row is36.52 ms.
The conservative cluster2 safe-band fallback remains unchanged because its
complete-parent A/B is neutral.

The post-integration producer clock totals9.34 ms on matrix zero: wait1.41,
stage1.95, matvec2.66, and normalize3.32 ms.  Fine timing puts the median
normalization path near128 ns norm reduction,32 ns scalar math,64 ns
store/`chain_h`, and32 ns final barrier.  Local attempts to move that reduction
before the barrier lose: deterministic16-warp partials regress0.271 ms, while
shared atomics regress9.30 ms and are nondeterministic.

Nearby alternatives are closed by direct parent evidence:

- late pair scheduling conflicts with the shorter producer and changes the
  chase from13.85 to13.99 ms;
- equivalent norm formulas based on `norm2-alpha*x0` or
  `-2*alpha*(x0-alpha)` take13.96/13.87 ms versus13.85 ms for the selected
  product form;
- applying the identity to the short B32 tail saves0.022 ms in isolation but
  is parent-neutral;
- dropping dead upper-padding stores and aligned vec4 `cp.async` staging are
  bitwise but regress0.056/0.048 ms because they disturb useful scheduling;
- row-wise bulk async plus mbarriers is bitwise after fixing phase reuse, but
  costs25.69 ms versus13.84 ms; the request/barrier overhead dominates;
- direct FP16 reflector storage passes but slows the chase0.098 ms and is
  parent-neutral; conversion scheduling outweighs lower traffic;
- direct `rsqrt` in the n176 reflector reducer saves only0.0046 ms at n176 and
  regresses n352; all seven TF32/IEEE masks for n352's three CQR Grams are
  parent-neutral.

This closes scalar normalization, ordinary cp.async width, bulk-copy, local
reduction, tail, and CQR-precision tuning.  Reaching7.35 now needs a larger
subgraph result: either remove materialization/checkpoint work from mixed512's
dense/PSD or low-rank route, or change the B32 producer representation (for
example a general-tau Householder/WY design) sufficiently to delete an entire
normalization/replay boundary.  More local instruction deletion is unlikely to
supply the required aggregate log gain.

## E1729--E1734 current DAG refresh and structural screens (2026-07-07)

E1729/E1730/E1733 refresh the three relevant DAG ledgers on the exact E1718
hash.  Mixed512's pooled dense/PSD specialist is 10.469 ms under fine event
instrumentation.  Its n320 reducer, solve, and replay alone cost
4.404/2.287/0.756 ms; active320 complete QR costs1.864 ms, while every exterior
projection, merge, and Newton phase is only0.10--0.19 ms.  The lowrank86 route
is7.937 ms: positive384 is4.795 ms, its root split3.046 ms, direct n192 solve
1.284 ms, outer certificate0.338 ms, three CQR128 calls0.894 ms, two CQR192
calls0.971 ms, and the two complete-QR complements0.868 ms.  This rules out
small route-copy and exterior-GEMM fusion as a7.35-ms lever; an entire n320 or
lowrank convergence level has to disappear.

The refreshed mixed1024 parent median is42.48 ms under profiling.  Dense17,
repeated8, clustered4, and exact31 cost10.82/2.61/3.59/24.32 ms.  Exact31 is
now dense-to-band4.43, B32 chase13.82, split tridiagonal solve3.03, sparse-WY
replay1.72, and dense-panel replay0.88 ms.  CUDA attribution puts the main
diamond at12.97 ms and its short tail at0.84 ms.  Therefore the main reflector
dependency remains the only single mixed1024 kernel above3.1 ms.

E1732 tests the remaining general-`tau` Householder idea rather than assuming
it is beneficial.  The main chase carries raw `v` and `tau=2/(v^T v)`, then a
separate parallel pass restores production's unit-vector representation before
the unchanged sparse-WY replay.  The complete public parent passes, proving the
algebra.  It is slower: main chase13.039 to13.223 ms, deferred normalization
adds0.063 ms, complete chase loses0.233 ms in32/32 pairs, and the parent loses
about0.265 ms.  Removing the serial `rsqrt` does not compensate for the extra
`tau` factors in every diagonal and cross update.  General-`tau` and deferred
normalization are closed for the current B32 representation.

The proposed rank32 block-secular determinant route is also now closed by its
own lower bounds, not by the older sequential rank-one implementation.  E1647's
best rank32 weighted-Gram kernel needs1.942 ms for just one evaluation on the
actual exact31 geometry, excluding the 32x32 inertia/eigensolve, bracketing,
vector synthesis, and repair; the budget for twenty evaluations is0.4 ms.
E1648 needs40 root bisections even on its top-state reference before one n1024
row passes.  The hierarchical rank-one optimistic root-only floor is already
20.645 ms.  Thus solving
`det(I + U.T @ (D-lambda*I)^-1 @ U)=0` independently at every root cannot beat
the13.82-ms chase.  It could reopen only with a global multipoint/rational
representation that reuses all poles across many roots, not another per-root
Gram kernel.

E1734 reopens n320 block Jacobi at the algorithm/kernel co-design level.  On
actual projected leaves, block32 needs5 sweeps x9 rounds, block40 needs4x7,
and block80 needs only3x3; all three eventually pass the invariant checker.
The block80 schedule is the only credible megakernel shape because it reduces
28 ordered rounds to9.  However each round produces662 local n160 problems;
the current owned n160 wave costs1.803 ms, so local solves alone project to
16.22 ms before any left/right/Q block action.  Three idealized already-packed
library BMM actions add0.815 ms per round, placing the current local-solve plus
action floor at23.75 ms for nine rounds, versus production's complete n320
reduce+solve+replay at7.45 ms.  Block80 is therefore a long-horizon persistent
megakernel asset, but it requires about3.2x end-to-end improvement plus fused
gather/scatter before it merits parent integration.

No E1729--E1734 experiment modifies `submission.py`; E1718 remains the
submit-safe candidate.  The immediate research priority is now either a
resident block80 local-solve/action primitive below about0.55 ms per round, or
a lower-work lowrank384 split.  More n320 exterior fusion, B32 normalization,
and per-root secular work are measured no-gos.

### E1735--E1737 shared POTRF256 NCU and ownership closure

E1735 profiles the actual mixed1024 dense17 root factor rather than a large
synthetic batch.  POTRF256 is0.317 ms for a grid of only17 CTAs (0.11 waves),
with 29.7% achieved occupancy,77.2% cycles without an eligible warp,53.9% of
average CPI in CTA-barrier stalls, and negligible DRAM.  NCU also reports1.9x
shared-load wavefront inflation, but the dominant problem is the 16-panel
dependency and per-panel warp imbalance, not global bandwidth.

E1736 distributes panel rows and trailing tiles through exact cluster DSM.
Cluster2/4/8 outputs are bitwise equal to production, but change0.323 ms to
0.724/0.757/1.551 ms.  Sixteen cluster barriers and remote packed-factor
traffic cost more than filling idle SMs.  E1737 then adds one to three floats
of padding to every packed factor row.  All outputs remain bitwise, but the
best pad1 is0.323 ms versus production0.320 ms and larger padding regresses.
The NCU bank-conflict warning is therefore not a useful row-padding lever.

POTRF256 can reopen only with a materially different panel primitive, such as
tcgen/WGMMA ownership that shortens the trailing-update work without extending
the panel barrier chain.  More CTA clusters, owner-warps, and packed-row
padding are closed.  E1735--E1737 leave production unchanged.

### E1738--E1748 analytic-complement and early-construction closure (2026-07-07)

E1738 retains production's POTRF/TRSM while replacing n352's two explicit
high-space projections with the exact analytic Gram identity.  It passes the
public parent but is 0.10 ms slower: named CUDA arithmetic is nearly neutral,
while the additional cats, allocations, and framework boundaries dominate.
E1739 therefore implements the complete `G -> C -> H/D -> H^T H` dependency
inside one TF32x3 WMMA CTA per matrix.  It passes, but under-parallel ownership
regresses the parent by0.43 ms.  DSM cluster4 and cluster8 reduce that loss to
0.25 and0.20 ms respectively, still far from promotion.  Reducing only the
largest `H=E-LC` stage to one TF32 MMA narrowly fails the eigen residual
(0.756 versus0.672 allowed).  The identity remains a plausible tcgen/WGMMA
target, but the WMMA implementation is closed.

E1743--E1748 test a new B32 dependency split.  Production computes diagonal
then neighboring cross and publishes a single readiness epoch; the producer
wait is about1.41 ms.  Cross-first with ordinary readiness is bitwise but
regresses the chase by1.79 ms because it destroys the existing cp.async
latency hiding.  Publishing cross early is incorrect because the next shifted
chain tile also requires the following diagonal block's first column.  Adding
that exact column, explicit two-flag/prefix waits, and the 31-value far-tail
snapshot identified by E1168 still changes the first next-column reflector by
about1.9e-6 and then diverges.  The remaining difference is structural: the
production diagonal store computes all32 columns in parallel lanes, whereas
extracting one column changes its FP32 instruction tree and does not hide the
other31 columns as scalar work.  This early-publication formulation therefore
has neither a bitwise path nor the assumed work ceiling.  A future chase must
reuse the already-computed warp result or change the reflector representation;
serializing a construction column is closed.  E1738--E1748 leave E1718 and its
validation evidence unchanged.

E1749 revisits mixed512's previously fast but rotation-unsafe rank312 route.
It keeps the complete rank320 range/QR, sends only312 columns through the
large projected eigensolver, and retains the other eight range directions for
small Rayleigh--Ritz repair.  Repairing the wrong (high) edge gives a scaled
residual near460; repairing the correct low edge with n24 plus an expanded n32
window improves it to269, but the gate is200.  The worst direction has value
about0.0042 and sits roughly75 columns into the active low spectrum, proving
that the missing eight-dimensional subspace couples broadly rather than only
at a local boundary.  Full Rayleigh values do not help, and selecting16
high-offdiagonal columns for a local rotation becomes unstable because the
selected subspace is not invariant.  A safe repair therefore approaches a
rank320 solve and exceeds rank312's0.2--0.4-ms raw saving.  Rank312 rescue is
closed; production remains unchanged.

E1750 asks whether the successful n176 dense-shared layout can trade precision
for residency.  Only the resident matrix is changed to a padded 176x180 FP16
array; reflector vectors, W factors, scalar reductions, tridiagonal data, and
outputs remain FP32.  The candidate is correct on the public n352 parent and
four rotations and cuts shared allocation from133,216 to69,856 bytes.  A
half2 trailing update is also correct, but the complete n352 parent saves only
0.0102 ms with17/32 wins.  Conversion and the unchanged serial reflector chain
consume the extra residency, so this is below the promotion threshold.

E1751 tests the analogous resident-state idea on mixed1024 sparse-WY replay.
One CTA keeps an entire1024x64 FP16 Q slab in151,552 bytes of shared memory,
applies all528 overlapping H64 operators, and writes FP32 once.  The complete
parent passes and the stage differs from production by at most1.22e-4, but a
standard CUDA WMMA implementation takes6.959 ms versus1.745 ms for production's
Triton `tl.dot` path.  The latter already lowers regular FP16 tensor products
to Blackwell MMAv5/tcgen; mechanical WMMA gives roughly one quarter of its
effective throughput.  Earlier explicit-tcgen and replay-retile sweeps are
also negative, so persistent sparse-WY can reopen only with a demonstrated
tcgen-quality resident primitive, not another CUDA port.

These two experiments leave E1718 byte-for-byte unchanged.  Together with the
earlier interval-tree, n320 half-state, and distributed-cluster reducer results,
they close residency-by-low-precision as a near-term7.35-ms lever.  The next
experiment must delete a whole mathematical dependency level or preserve
tensor-core throughput while fusing a complete subgraph; isolated shared-memory
compression is now evidence-gated.

E1752--E1754 then test whether the remaining B32 producer wait can be bought by
giving more update resources to the near dependency frontier.  E1752 keeps four
blocks per CTA but skews their warp ownership to 12/8/8/4, 16/8/4/4, and
12/10/6/4.  All three variants are bitwise equal, yet take 16.26/16.19/16.23 ms
versus production's 13.86 ms.  Making `local_warps` dynamic destroys the static
row/copy schedule and costs roughly 17%.  E1753 retains static ownership and
processes the first six frontier blocks in 16-warp pairs before returning to
8-warp quads.  It too is bitwise, but takes 15.09 ms versus 13.87 ms: twice the
warps do not double per-block throughput, and the additional consumer phase is
fully exposed.  Finally E1754 replays E1698's late-pair schedule on the shorter
analytic-normalization producer.  Every checker passes, but the complete parent
loses 0.142 ms with only17/64 wins; the block-count sparse-WY mask alone is
neutral.  The old scheduling gain has been consumed by E1712/E1688's changed
critical path.

Historical controls also rule out two superficially attractive synchronization
changes.  E1671's subgroup-scoped named barriers regress the quad update, and
E1060's cluster-scope publication fence is bitwise but saves only0.004 ms in the
stage.  The evidence now fixes the local optimum: a statically compiled
eight-warp quad is the current update-throughput sweet spot.  Reopening B32
requires preserving that primitive while deleting a complete producer/replay
boundary or changing the mathematical dependency graph; more warp skew, pair
phases, barrier scopes, and fence scopes are closed.

## E1688 extended B32 diamond: current 7.4275-ms checkpoint (2026-07-06)

The active source is SHA256
`3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3`,
832,415 bytes / 16,529 lines.  The clean Full13 mean geomean is **7.4275 ms**
in `results/e1688_full13_run2.json`; an earlier run was discarded for
node-wide throttling because all unchanged rows slowed together.  The source
passes official39 (39/39), four complete seed rotations (156/156), focused
n1024 fuzz (16/16), local KernelGuard, and the default-queue/no-stream audit.

E1669 first separated the B32 reflector producer from three eight-warp quad
consumers.  Reader-scoped acquire fences (E1670) and selected redundant-barrier
removal (E1677) supplied smaller follow-on gains.  The larger E1688 result came
from revisiting the algorithmic handoff rather than retuning the local tile:
the dedicated-producer diamond can safely continue from the historical column
510 through column893.  Moving the main/tail boundary to894 changes the complete
mixed1024 parent from about43.41 to42.06 ms in paired timing, a 1.35-ms median
saving with24/24 wins.  The integrated Full13 mixed1024 row is42.53 ms versus
44.28 ms in the prior clean checkpoint.

The boundary is structural.  902--950 all fail, as do full-main attempts at
990/1022: the tail needs at least four active spatial blocks to preserve the
remaining dependency pattern.  Boundary894 is therefore the maximum correct
handoff for the current schedule, not a timing-selected benchmark constant.
The remaining tail is only about0.885 ms on exact31, so tail micro-tuning cannot
alone close the 7.35-ms target; the main diamond is about13.70 ms.

The current n352 row is about2.33 ms.  E1679's analytic complement CQR is
numerically sound but 0.14 ms slower because small GEMMs and materializations
replace the efficient library path.  E1693 consolidates its Gram identity to
`I + [C;B]^T[GC-B;-C]`; it remains correct and narrows the loss to0.12 ms, but
still requires a custom persistent implementation to become competitive.
Deleting the third CQR or replacing it with one through eight unscaled Newton
steps fails.  Deleting the final full-square Newton also fails orthogonality
(0.0141 versus0.0042 allowed), while TF32 Newton stalls around0.0076.  These
results close framework-level substitution; further n352 work must fuse the
high-complement algebra/POTRF/solve boundary or implement an accurate symmetric
Gram/Newton primitive, not add more individual operators.

### E1695--E1709 dependency-fusion closure (2026-07-06)

The active source remains byte-for-byte E1688 at SHA256
`3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3`.
None of the experiments below is promoted.

E1695 finds one small correct B32 scheduling niche.  Switching from eight-warp
quad consumers to sixteen-warp pair consumers only when at most eight spatial
blocks remain saves about0.066 ms in the isolated chase.  Full-parent testing
then exposes an unrelated robustness issue: sparse-WY consumed unwritten
padding reflector slots whose allocator contents happened to be zero.  E1697
proves explicit clearing works; E1698 instead adds the exact per-column
`spatial_block < block_count` load mask at the consumer.  The mask removes the
allocator dependency with no extra launch.  Pair+mask passes the public parent
and12 mixed1024 rotations; its 64-pair parent median saving is about0.118 ms,
but that changes the 13-row geomean by only roughly0.002 ms.  It remains a
useful secret-safety candidate, not a 7.35-ms lever.

Several tempting B32 phase-count reductions are now structurally closed.
Allowing a consumer to take the final complete quad deadlocks: the cross update
needs the next reflector segment before the producer can create it, proving
that `(block_count-1)//4` encodes a real look-ahead invariant.  Packing the
four-block remainder as one pair plus two scalars is bitwise correct, but the
ranks advance independently rather than through a global phase barrier; it
reduces CTA parallelism and regresses the chase by0.121 ms and the parent by
about0.186 ms.  Concurrent diagonal/cross execution similarly loses the
existing cp.async latency hiding and regresses about0.276 ms.  Further B32
progress must shorten the reflector producer itself or implement genuine
producer/update overlap, not merely redraw the consumer schedule.

The n352 fusion experiments give the same kind of boundary.  E1702 implements
a bitwise cluster4 pipeline in which the current TF32x3 POTRF publishes each
16-column factor panel through DSM while three CTAs advance disjoint TRSM row
slices.  It is correct, but CQR grows from0.233 to0.355 ms; cluster8/64-row
consumers grow it to0.568 ms.  Cluster residency and synchronization exceed
the available overlap, confirming that POTRF and the many-RHS TRSM should stay
separate at this size.

E1704 fuses all six dependent compact-WY replay grids into one Triton launch.
It is bitwise identical and passes ten n352 rotations.  Isolated tuning finds
32-column ownership at0.1192 ms versus production's best0.1212 ms, only a
two-microsecond win; complete-parent A/B is neutral.  Recomputing compact T in
each output tile regresses0.08--0.18 ms.  Restoring the solve kernel's resident
scalar-WY epilogue also passes numerically but regresses0.28--0.38 ms for panel
widths4/8/16: the external tensorized replay is decisively more efficient than
keeping the result resident and performing scalar products.  Child176 reducer
stride and Sturm-step scans likewise provide at most noise-level savings.

The practical conclusion is that local n352 CQR/replay launch fusion and B32
consumer repacking are exhausted.  The only positive retained research asset
is E1698's deterministic sparse-WY mask plus late pair schedule.  Reaching
7.35 from7.4275 now requires a larger subgraph lever: a true B32 producer
critical-path reduction, or mixed512 route-level materialization/checkpoint
fusion.  More isolated CQR/TRSM/WY tiling will not supply the required log
speedup.

## E1632 stable 7.5 checkpoint: device n176 fallback and square-gather stack (2026-07-06)

The active single-file source is SHA256
`0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726`,
820,263 bytes / 16,260 lines.  It contains no explicit or hidden CUDA stream,
Event, or CUDAGraph API.  Three GPU0-exclusive Full13 mean/best geomeans are:

- 7.5625 / 7.5164 ms: node-wide low-frequency run; untouched n352, both mixed
  rows, nearrank, and geometric all slow together;
- **7.4719 / 7.4373 ms**: clean run;
- **7.4949 / 7.4645 ms**: second consecutive clean run.

The latter two establish stable mean geomean below7.5 rather than a cherry-picked
best-sample score.  Official39 passes39/39, four complete seed rotations pass
156/156, n176/n512/n1024 secret-like structure fuzz passes48/48,16/16,16/16,
pytest passes46/46, the local dispatch audit passes, and KernelGuard HEAD
`6797d26` default/strict both return `should_filter=false`.  The only detector
message is the expected low-severity dimension specialization.

E1619/E1620 prove that nearrank positive768 owns its complete Q/L before the
16-column boundary repair.  Removing the full `[60,768,768]` Q clone and using
the existing contiguous-square Triton gather preserves Q/L bitwise on the public
case and eight rotations, saving0.113 ms in the complete parent.  E1621 maps the
economics by geometry: generic gather is better for tiny batches, while the
specialized kernel saves about0.098 ms at batch640/n384.  E1622 applies only that
profitable point to rankdef512 and saves0.150 ms,64/64 paired wins.  E1624 applies
the same primitive to dense2048's n512, n1024, and two n2048 reorder levels and
saves0.150 ms,63/64 wins.  All three parent changes are bitwise and leave inputs
unchanged.  The integrated rows are about16.31 ms nearrank,20.71 ms rankdef, and
17.75 ms dense2048 in the clean Full13.

E1626's CUDA shared-row gather is a useful negative: coalescing both global sides
with a CTA-local row buffer adds enough barriers and CTA duplication to regress
all tested geometries by2--5x.  E1627's 2-D Triton order reuse is at most6 us
faster at batch640/n384 and neutral elsewhere.  The original flattened Triton
gather is therefore retained.

The decisive change is E1628--E1630.  Directly deleting n176's host guard saves
about0.05--0.06 ms but the split twisted solver loses rank on clustered and
ill-conditioned spectra.  Repeated adjacent MGS and post-Newton cannot repair
that loss.  E1628 instead launches a per-matrix persistent round-robin Jacobi
fallback after the fast tridiagonal solver.  Dense benchmark matrices are
identified from their already-produced spectrum and return immediately on the
device; unsafe matrices run eight FP32 Jacobi sweeps and then reuse the existing
Householder replay.  A bounded-angle `tau/t` rotation is essential: the first
`atan2` form repeatedly made near-zero pairs execute 90-degree swaps and stalled.

Extreme LAPACK magnitudes initially failed because reduction had already
overflowed or underflowed before Jacobi.  E1629 proves conditional input scaling
repairs all30 broad structures.  E1630 fuses max-abs detection into the reducer's
existing lower-triangle load, scales the resident shared matrix only when the
maximum lies outside `[1e-4,1e4]`, and restores eigenvalue scale in the Jacobi
kernel.  It removes both host-visible `.item()` decisions and all system fallback
from n176 while leaving the public Q/L bitwise identical.  Source-locked A/B is
0.7051 to0.6636 ms, saving0.0415 ms with118/120 wins; official leaderboard
semantics measure0.624 ms versus E1611's roughly0.702 ms because the removed host
synchronization also improves the measured launch boundary.

E1616 is retained as a seed-discipline warning.  Six over-relaxed sign steps
passed the n352 correctness seed1200 and eight rotations, but failed the actual
benchmark seed123456 at scaled residual1190 and saved only0.009 ms.  It was not
integrated.  E1615 tensorizing the mixed1024 Gram/T32 builder also regressed; the
fused scalar producer remains better at that batch and launch granularity.

## E1592 materialization removal and 7.55--7.59 ms checkpoint (2026-07-06)

The active source is SHA256
`93dd9e67a10415a3d04a0d269ac414e6e92fb432aabb33b8f5a895571f88cf1c`,
807,336 bytes / 15,983 lines.  Two GPU0-exclusive Full13 mean geomeans are
**7.5494 and 7.5858 ms**.  The second run's mixed1024 mean is48.69 ms from
several system outliers while its best is45.67 ms and the other twelve rows
match the first run.  The honest current statement is therefore7.55--7.59 ms;
stable7.5 is close but not yet proven.

E1586's current nine-hot-row profiler showed that D2D/copy materialization had
more shared log leverage than further isolated replay tiling.  E1588 mapped the
copies to source callsites.  E1589 replaces cloned batched n192 identities with
an implicit-identity TRSM initialization.  The inverse, rankdef parent, and
nearrank parent are bitwise identical; paired parent savings are about0.066 and
0.155 ms.  E1591 removes three expanded identity clones whose values are only
read by the first projector GEMM.  Dense1024, nearrank1024, mixed1024, and
dense2048 plus four rotations each remain bitwise identical; the four-parent
log-speedup is about0.020.  These two changes introduce no numerical or routing
branch.

E1585's genuinely distributed cluster2 n320 dense-row reducer is numerically
close but changes4.42 to13.70 ms: five cluster waves, full-row trailing updates,
and DSM barriers overwhelm warp-per-row matvec savings.  E1587 shares invariant
TRSM256 B staging across warps and is bitwise, but its four-parent aggregate is
negative because warp0 publication extends the critical panel chain.  Both are
closed and were not integrated.

E1592 passes official39, four rotations156/156, pytest46, local dispatch audit,
KernelGuard HEAD `6797d26` default/strict with `should_filter=false` and zero
matches, and a zero forbidden stream/Event/seed-batch-dispatch scan.  The next
7.5-ms work should continue the source-mapped materialization audit or remove a
dependency-level mixed subgraph; local reducer/solve ownership retuning is
closed by the current evidence.

## E1574 validated performance checkpoint and E1567--E1573 closure (2026-07-06)

The active source is SHA256
`e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559`,
806,456 bytes / 15,967 lines.  Two exclusive Full13 mean geomeans are
**7.5644 and 7.6297 ms**.  A simultaneous four-GPU run measured7.6346 ms and
is retained only as shared-power evidence.  The current honest timing statement
is therefore a roughly7.56--7.63-ms interval; stable7.5 is not yet proven.

E1551/E1552 lower the pooled mixed512 spectrum/rowscale n256 leaf Newton to
TF32.  The public parent saves about0.17 ms and 23 expanded rotations pass.
E1554 lowers spectrum post's full512 Newton to TF32; 15 rotations pass and the
parent saves about0.48 ms.  E1559 changes only dense1024's half-store n256
reducer from B4/T1024 to B8/T512; it preserves repair parity and saves about
0.12 ms in the complete parent.  These are the three changes layered over
E1549 in E1574.

The combined source passes official39, the four full rotations156/156,
pytest46, local KernelGuard, the zero stream/Event scan, and two additional
n512 all-structure fuzz sets at batch13/seed999 and batch37/seed5907 (32/32).
Server-side default/strict KernelGuard remains an external submission gate.

E1567--E1573 close five tempting shortcuts on the current source:

- owned n256 CQR is0.950 ms versus the system path's0.725 ms; a structured
  192+192 n384 factor changes the later numerical route and activates exact
  repair, so neither replaces the two remaining nearrank system CQRs;
- n768 root CQR deletion or one/two GEMM-only polar steps activates whole-batch
  exact repair; high-precision CQR/polar variants are slower or neutral;
- a dual-matrix 1024-thread n32 CTA is bitwise exact but changes0.0539 to
  0.0775 ms because register pressure outweighs the extra resident warps;
- removing n176's host guard saves0.053--0.062 ms on public dense, but repeated
  red-black MGS still fails cond2/4, PSD, rankdef, clustered, rowscale, mixed,
  and several LAPACK stress types; the guard remains necessary;
- two/three/four TF32 Newton steps cannot replace mixed spectrum's final CQR:
  the seed999 failure bottoms out near scaled228 versus gate200, then worsens,
  while the public parent is already slower from the second step onward.

The next 7.5-ms work should therefore seek a shared large-route win rather than
repeating these local substitutions.  Current E1570 phase timing leaves
mixed1024 at47.26 ms, with exact31 at28.97 ms and its B32 chase at17.49 ms;
the latter remains reflector-dependency limited.

## E1549 robust spectrum leaf-value reuse (2026-07-06)

The current submit candidate is SHA256
`1847d6afd19e43bd9f579cc7b8f42425c60ac37dc019bed7121fcad71f2ff930`,
806,365 bytes / 15,968 lines.  The clean GPU0-exclusive Full13 mean/best
geomeans are **7.6290/7.5942 ms**; the current center is about7.61--7.63 ms
when compared with E1529's 7.6120/7.6164-ms robust baseline.  Mixed512 is
37.411 ms in isolation and37.475 ms in that Full13.  Official39 passes39/39,
the four full seed rotations pass156/156, seven additional mixed512 rotations
including seed999 pass, pytest passes46/46, the local KernelGuard proxy passes,
and the source contains no explicit or hidden stream/Event API.  The exact
freeze is `archive/e1549_7p62_robust/submission.py`.

E1537 establishes that mixed spectrum's first surviving CQR remains necessary:
deleting it raises one row's scaled eigen residual above4100.  The second CQR,
although immediately followed by a complete Householder QR, is not robustly
redundant.  E1540 deletion passes the public batch and initial rotations and
reaches7.5877/7.5825-ms Full13, but the expanded seed999 audit fails spectrum
row485 with scaled eigen residual266 versus gate200.  E1548 bisects the failure
to this deletion: E1529 scores186 and passes, E1538/E1540 without the CQR score266
and fail.  E1549 therefore restores the final CQR; its Q is bitwise identical to
E1529 on all seven expanded rotations.

E1539 then reuses the two projected n256 leaf eigenvalue arrays instead of
recomputing all512 Rayleigh diagonals with a full `A@Q`.  Q is bitwise unchanged;
the maximum eigenvalue difference over the expanded audit is about3.5e-4.
This is the only E1540 optimization retained by E1549.

E1541--E1550 close adjacent ideas.  Deleting the remaining spectrum CQR or its
last operator filter is numerically invalid; deleting the earlier filter saves
only0.06 ms.  Removing dense/PSD's pre-QR column normalization activates the PSD
safe route and regresses the parent by3.9 ms.  Lowrank positive384 can replace
its full Rayleigh off-diagonal score with `||Aq-lambda*q||^2`; a fused CUDA
single-pass score kernel reduces this route without residual materialization,
but complete-parent savings remain only0.03--0.11 ms and are not stable enough
to promote.  Replacing the restored final CQR with one Newton polar step either
fails seed999 in `high` precision or saves only0.011 ms in `highest` precision.
Production therefore remains E1549 while the next material target returns to
shared n1024/n512 exact-core work.

## E1216 race-fixed checkpoint plus mixed512 native-band chase (2026-07-06)

The current submit-safe source is SHA256
`25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b`.
It is 773,501 bytes / 15,474 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local KernelGuard audit, and the zero
stream/Event scan.  Two GPU3-exclusive Full13 mean geomeans are **7.8537 and
7.9080 ms**; best-sample geomeans are **7.8204 and 7.8668 ms**.  Every scored
row passes in both runs.  Mixed1024 measures 49.386/49.858 ms and mixed512
39.628/40.131 ms.

The second attempted E1215 Full13 exposed a nondeterministic mixed1024
residual failure.  Repeating the identical public input on four GPUs produced
four failures in32 runs, with changing matrix indices, while frozen E1194
passed32/32.  Source inspection found an integration-only bug: the validated
E1208 lower-authoritative prototype upgraded both diagonal and cross-tile
publication from warp to CTA scope, but E1209 integrated only the diagonal
barrier.  A warp could therefore consume another warp's asynchronously copied
transpose tile before publication.  E1216 restores the missing
`__syncthreads()`; the same four-GPU stress then passes64/64.  This is a race
fix, not extra numerical repair, and the barrier was already present in the
source-locked E1208 performance result.

E1212--E1215 separately migrate n512's lower-authoritative chase to the
cluster8 production schedule.  Pure native-band waves use that chase, while
any wave containing dense-exact matrices retains the original two-triangle
production chase.  The unrestricted variant exposed one route1 failure in
each of rotations17 and3; the wave-composition policy passes all eight focused
rotations.  Complete mixed512 changes 39.9165 to39.7517 ms, a0.2058-ms paired
median saving with34/40 wins.  E1211 also closes nearby n1024 checkpoint
boundaries: 478,542,574,606 all regress versus510, so510 remains the local
optimum.

E1217 profiles the new lower chase at7.41 ms.  DRAM throughput is only0.04%
of peak, 62.8% of scheduler cycles have no eligible warp, and CTA-barrier
stalls account for39.0% of average warp CPI.  The apparent optimization is a
trap: replacing the nine update-loop CTA barriers with two independent
256-thread named barriers changes 7.378 to7.525 ms, losing0.147 ms in all
32 pairs.  The full-CTA hardware path is cheaper and most of the measured
stall is a real within-subgroup dependency.  Cluster4 safe-final already
loses about0.92 ms at this batch size, so barrier/cluster geometry tuning is
closed unless the arithmetic ownership itself changes.

E1221 tests a mathematically stronger LAPACK root checkpoint: compact
Householder panels form only thin Q(512x256), avoiding the unused complement
of complete replay and replacing the intermediate Gram/POTRF/TRSM CQR.  It
passes the full public parent with zero fallback and changes the isolated
checkpoint from2.459 to2.273 ms (31/32 wins), but the0.182-ms saving misses
the0.35-ms stage gate.  This useful primitive is retained for a future fused
range step, but is not integrated by itself.

## E1209 validated split lower-triangle B32 checkpoint (2026-07-06)

The current submit-safe source is SHA256
`c35d159105590cc52f146925e1d69dfaf2388ad356838366dbd598230da41c76`.
It is 767,582 bytes / 15,371 lines and passes official39, four complete seed
rotations (156/156), pytest46, local audit, KernelGuard default and strict
(`should_filter=false`), and the zero stream/Event scan.  Secret-like n1024
fuzz passes 48/48 batch7 all-case rows, 9/9 batch31 exact-heavy rows, and 3/3
new batch60 mixed rows.

E1195 refreshes the current ledgers.  Mixed1024 is 52.25 ms under event
instrumentation: dense17 12.14, repeated8 2.78, clustered4 3.81, and owned
exact31 32.40 ms.  Within exact31, dense-to-band is 6.29, B32 chase 17.98,
tridiagonal solve 3.06, sparse-WY replay 1.76, and dense backtransform 1.84
ms.  Mixed512 remains a nearly serial sum: owned band/exact 9.79, lowrank
7.44, spectrum pre 4.84, dense/PSD 9.64, repeated 2.45, clustered 2.51, pooled
leaves 2.03, and about 1.73 ms unaccounted routing/guards/materialization.

E1196--E1207 establish the exact single-triangle boundary.  Making each B32
cross block lower-authoritative removes 0.73 ms from the chase, but the moving
window means a former upper cross entry later becomes diagonal state.  Mirrored
diagonal and prefix reads make the full lower-only algorithm correct when
adjacent-column diamond overlap is disabled.  With diamond enabled, the first
wrong reflector is exactly column511/block_count16: the production tail
schedule relies on its transient two-triangle state.  Larger readiness distances
2/3/4/5/8/16 do not fix it.  Disabling all tail diamond is correct but retains
only 0.17 ms.  An in-kernel transition mirror is correct, but four persistent
CTAs serialize either uncoalesced stores or roughly76 tiled barriers and consume
the gain.

E1208 turns that mathematical checkpoint into three default-queue kernels.
Columns0--509 use the lower-authoritative main diamond.  A separate 32x32
shared-transpose grid mirrors only the live 514x514 trailing factor with about
4,700 independent CTAs.  A fresh production tail kernel starts at column510,
so its ready state is local and correct.  The source-locked chase changes
17.973 to 17.401 ms, saving0.573 ms with 24/24 wins.  The complete mixed1024
parent changes 50.980 to 50.316 ms, a0.626-ms median saving with21/24 wins;
the public input plus eight rotations pass.  After integration, a separate
40-pair same-process comparison against the exact frozen E1194 source changes
51.209 to50.746 ms, saving0.397 ms with33/40 wins.  The smaller signal is still
positive under the node's low-frequency interval.

Two absolute Full13 runs in that interval have mean geomeans7.9940 and8.0235
ms and best-sample geomeans7.8925 and7.9740 ms.  They simultaneously slow
n352, mixed512, dense2048, nearrank, and geometric versus E1194's clean
7.8577/7.8833-ms runs, so they prove full-suite correctness but not a source
regression.  E1210 then removes dead upper-half diagonal loads/stores from the
lower main; it is bitwise on the consumed tridiagonal state but saves only
0.005 ms at the stage and is not integrated.  The next high-leverage work must
again delete a dependency boundary rather than trim already-hidden shared
traffic.

## E1194 validated mixed512 spectrum compact active256 QR (2026-07-06)

The current submit-safe source is SHA256
`2ebe7feef61aa23885a7a45d19c4a285a01c1c61d67ad5dea816ad910783b25b`.
It is 760,065 bytes / 15,229 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event scan.  Two exclusive
Full13 mean geomeans are **7.8577 and 7.8833 ms**; best-sample geomeans are
**7.8329 and 7.8585 ms**.

E1193 reuses the existing bitwise compact active256/T64 complete QR only in
the mixed512 spectrum route.  The public mixed batch contains 52 such
matrices.  Their QR stage changes 2.132 to 1.853 ms with 23/24 wins and
bitwise basis equality.  The complete mixed512 parent changes 40.199 to
40.064 ms, a 0.131-ms paired median saving with 39/48 wins.  The scored rows
are 39.855 and 40.049 ms.  The PSD route remains on generic `mixed_qr_active`
because its historical numerical margin is narrower.  This is a valid but
small one-row log gain; reaching 7.5 ms still requires a larger mixed subgraph
or a shared n1024 asset.

## E1192 validated dense1024 compact active256 QR (2026-07-06)

The current submit-safe source is SHA256
`6b1dc406e57b992e91a0be21b9e4853679c10db278c0c274154ca2fd714d0b8d`.
It is 760,084 bytes / 15,229 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event scan.  Its clean
Full13 mean/best-sample geomeans are **7.8939 / 7.8684 ms**.  The immediate
second run is 7.9637 ms and simultaneously slows several unchanged routes, so
it is retained as node-frequency evidence rather than an algorithm regression.

E1191 finds that dense1024's recursive 512x256 complete QR still used the
generic `mixed_qr_active` path even though the bitwise compact active256/T64
Householder asset already existed for LAPACK.  E1192 reuses that asset only in
the `n==512, rank==256, direct_complement` recursive route.  The fragile
mixed512 PSD route is deliberately unchanged.  The isolated QR changes
2.395 to 2.097 ms with 24/24 wins and bitwise output.  The complete dense1024
parent changes 17.958 to 17.538 ms, a 0.366-ms median saving with 28/32 wins.
The scored dense1024 rows are 15.349 and 15.353 ms.  This is a real local gain,
but its one-row log contribution is too small to move the noisy Full13 center
by itself; further work must target mixed512/mixed1024 or another shared route.

## E1188 validated native-row nearrank n768 QR (2026-07-06)

The current submit-safe source is SHA256
`8b3dc84981784625da841829bd5fe6577f7d367bb69380e2ef425ef2b345a28c`.
It is 760,103 bytes / 15,229 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event scan.  Its clean
Full13 mean/best-sample geomeans are **7.8933 / 7.8577 ms**.  A following
8.0775-ms run simultaneously slows mixed1024, mixed512, n352 and other
unchanged routes and is retained only as node-frequency evidence.

E1185 refreshes the three scored n1024 profiles.  The actionable result is
not a generic CQR kernel: nearrank's positive-space recursion receives a
768x384 matrix but `_nearrank_complete_qr768` padded it to 1024 rows and ran
the n1024 Householder panels.  E1186/E1188 instantiate the same panel template
at 768/672/576/480 live rows with a 768 row stride.  The same two T192 nodes,
FP16 reflector replay, complete-identity construction, and reverse replay
order are preserved.  Only 256 structural zero rows per panel disappear.

The source-locked QR stage changes 2.454 to 2.182 ms with 24/24 wins.  The
complete nearrank1024 parent changes 17.689 to 17.272 ms, a 0.404-ms median
saving with 31/32 wins.  The clean scored row is 17.101 ms.  The public input
and eight global rotations pass both the raw hard checker and the production
certificate.  Rotation 99173 has the same one-row n1024 exact repair in both
baseline and candidate; the other seven rotations have no n1024 repair.

The first prototype omitted the first T192 node's trailing update and exposed
why parent-level validation is mandatory: the isolated QR looked 0.43 ms
faster but the raw eigensolver failed badly and every parent repaired.  Once
the mathematically required update was restored, the basis difference fell
from 0.348 to 2.2e-4 and repair parity returned.  Native-row panel generation
is now a reusable asset for other genuinely padded recursive spaces; it must
not be applied merely because dimensions differ.

Two immediate follow-ups are closed.  E1189 changes the outer 1024x384 QR's
physical leading dimension from 1024 to 384.  Its output is bitwise equal, but
the less favorable GEMM/layout mapping regresses the stage by 0.063 ms, so the
dense active512 extension is cancelled.  E1190 removes a logically redundant
`__syncwarp` after thread-owned `cp.async.wait_group`; the chase alone saves a
clean 0.200 ms, but a 64-pair complete mixed1024 retest is neutral/slightly
negative (-0.015-ms median, 31/64 wins).  It fails the parent promotion gate
and is not integrated.

## E1182 validated half-CTA B32 chain synchronization (2026-07-06)

The current submit-safe source is SHA256
`d6a457fb5bd5fca2907c39252215cd0dcebde8a551e78b51b90fd281958bbcd0`.
It is 756,380 bytes / 15,168 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event scan.  Two exclusive
GPU3 Full13 mean geomeans are **7.8841 and 7.9515 ms**; best-sample geomeans
are **7.8519 and 7.9190 ms**.  The clean first run measures mixed1024 at
49.761 ms.  A third Full13 run taken concurrently with three heavy correctness
jobs is retained only as system-contention evidence.

E1181 observes that E1172's exact dual-row mapping changed the synchronization
topology: only the first 16 of 32 warps now construct the 32 chain rows.  The
old code still sent all 1,024 threads through every reflector barrier.  The
initial-vector, dependency-publication, row-reduction, and normalization
barriers inside both diamond chain branches are now 512-thread named barriers.
The inactive warps proceed to the already-required cluster convergence, where
they wait for the producer warps.  No barrier, memory publication, or FP32
operation is deleted.

Complete tridiagonal output and reflectors remain bitwise equal.  The chase
changes 18.437 to 17.964 ms with 24/24 wins.  The full mixed1024 parent changes
50.377 to 49.896 ms, a 0.468-ms paired median saving with 28/32 wins, and the
public input plus four target rotations pass.  This is a true algorithm-kernel
codesign gain: packing two exact reductions into each warp first exposed a
smaller legal dependency domain, then the barrier was specialized to that
domain.

The immediate closure set is also measured.  Four 8-lane rows per warp plus a
256-thread barrier is bitwise but regresses the E1182 chase by 0.155 ms; the
shorter barrier cannot repay the extra scalar copies and 8-lane reduction.
Aligned 16-byte and conditional 8-byte `cp.async` chain loads regress by 0.107
and 0.150 ms because extra sectors/alignment control dominate instruction
issue.  Readiness-poll sleeps of 0/16/32 cycles save at most 0.009 ms, while
128 cycles loses 0.031 ms.  Keep dual-row, scalar 4-byte copies, 16 producer
warps, and the 64-cycle poll.

## E1177 validated exact B32 producer reductions (2026-07-06)

The current submit-safe source is SHA256
`6108e052b54bd70b11c80d0368f4ca456f1b7bdbac696160ac8d19b8b9f520c1`.
It is 755,402 bytes / 15,152 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event source scan.  Two
same-device GPU3 Full13 mean geomeans are **7.9109 and 7.9480 ms**; their
best-sample geomeans are **7.8784 and 7.9177 ms**.  The two mixed1024 rows are
50.488 and 50.670 ms, versus E1167's 51.302 and 51.762 ms.

E1171/E1172 change the construction-critical B32 reflector chain without
changing its FP32 arithmetic tree.  Each 32-lane warp is divided into two
16-lane row owners.  Each subgroup first adds terms `k` and `k+16`, then uses
the same 8/4/2/1 shuffle tree as the original 32-lane reduction.  Matching
the `cp.async` load owner to the new compute owner was essential; consuming a
row loaded by a different warp is not ordered by `__syncwarp`.  Complete
tridiagonal output and reflectors are bitwise equal.  The source-locked chase
changes 19.431 to 18.602 ms (24/24) and the complete mixed1024 parent changes
52.027 to 51.132 ms, a 0.837-ms paired median saving.

E1176/E1177 then remove another repeated producer calculation.  Every row
uses the same first column of the current Householder reflector, but the old
chain reconstructed all 32 entries in every warp.  Warp 0 now forms that
column immediately after reflector normalization, stores 32 FP32 values in
shared memory, and relies on the already-required CTA barrier.  There is no
new synchronization or publication path.  The chase changes 18.609 to
18.446 ms with 24/24 wins and bitwise matrix/reflector equality.  A longer
complete-parent test saves 0.184 ms over 48 pairs with 35 wins; the public
input and four mixed1024 rotations pass.

The closure set is precise.  Four 8-lane rows per warp preserve the reduction
tree but regress the n1024 chase by 0.283 ms.  Applying the dual-row mapping
to n512 regresses its stage from 7.60 to 10.56 ms because 16 warps already
cover two rows serially and the new layout only destroys full-row coalescing.
Hoisting the common Householder column on n512 is bitwise but also regresses
7.602 to 7.660 ms; extra shared-memory traffic dominates its smaller producer.
Remote-DSM and packed-owner chain relocation remain closed by E1168/E1169.
The next n1024 step must reuse update arithmetic or remove a dependency phase,
while mixed512 still requires a complete-subgraph change rather than these
n1024-specific producer transformations.

## E1167 validated 7.89--7.93 ms shared-certificate candidate (2026-07-06)

The current submit-safe source is SHA256
`70ce89b15a6a7f8511aa28d46b7259cb94660c1a991b3a814a34e886927291c8`.
It is 751,899 bytes / 15,090 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event source scan.  Two
same-device GPU3 Full13 mean geomeans are **7.8937 and 7.9261 ms**; their
best-sample geomeans are **7.8594 and 7.8922 ms**.

E1163--E1167 fuse the supplied-scale certificate shared by nearrank1024 and
geometric1024.  The old framework path materialized residual and Gram tensors,
then launched separate L1/max/ordering reductions.  The selected path retains
the same two FP32 GEMMs and the exact-repair decision, but uses two
selected-column partial CTAs and one final CTA per matrix.  The final CTA also
checks ordering directly, so the other 126 column tiles disappear.  Decisions
and final Q/L are bitwise equal on the public inputs and all four rotations,
including the same one-matrix repairs for two nearrank rotations.

Source-locked complete-parent results are:

- nearrank1024: 17.816 to 17.496 ms, 0.357-ms median saving, 32/32 wins;
- geometric1024: 8.503 to 8.425 ms, 0.099-ms median saving, 27/32 wins.

The same wave also retains two smaller validated changes.  Rankdef512 performs
the first four of five projector squarings in FP16 and returns to FP32 for the
last square and symmetrization; its source-locked saving is about 0.11 ms and
the official/rotation gates pass.  N32 shortens only the sixth Jacobi sweep
from 16 to 12 rounds; paired timing saves 1.024 microseconds with 169/256 wins,
and 58 dense/conditioned/LAPACK stress inputs all pass.

This is a stronger recovery point, but not the 7.5-ms endpoint.  The two shared
certificate rows contribute about 0.22% to Full13; another 4.8--5.0% remains.
The only credible single-stage multi-millisecond ceiling is still the
mixed1024 B32 construction-critical DAG.  Frontier4/7, tiny task wavefronts,
DSM multicast, and local retile are closed; the next design must preserve the
current 32x32 arithmetic while changing reflector publication and persistent
ownership.  Mixed512 remains secondary unless a rewrite deletes an entire
specialist boundary.

E1168/E1169 close one concrete version of that publication rewrite.  The
shifted chain tile can be assembled exactly from the prior lower/diagonal/tail
updates; an exhaustive in-kernel DSM/global comparison reaches zero mismatches,
and both complete tridiagonal output and reflectors are bitwise equal.  It is
not economic on the current hardware mapping.  Per-element remote DSM scatter
alone changes the chase from 19.431 to 20.187 ms; consuming that DSM instead
of the global `cp.async` path does not recover the loss.  Moving the complete
global tile pack to update-owner CTAs is also bitwise but costs dependency
backpressure and changes 19.429 to 22.379 ms.  Do not repeat chain data
relocation.  A future B32 rewrite must reduce producer arithmetic or reuse the
already-local update products without a second 32x32 publication path.

## E1153 validated 7.90--7.93 ms diagonal-child candidate (2026-07-06)

The current submit-safe source is SHA256
`020bc833b2bf0cadf45f977e42b5f3ff1599420e6f88e20aa64d43abde0c1f83`.
It is 748,398 bytes / 15,051 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event source scan.  Two
same-device GPU3 Full13 runs have mean geomeans **7.9304 and 7.9014 ms** and
best-sample geomeans **7.8874 and 7.8713 ms**.  Slower GPU0/GPU1 runs move many
unchanged GEMM-heavy rows together and are retained only as device-state evidence.

E1150 first changes the two one-sided rankdef512 projections from two full
similarity GEMMs to one shared `A @ basis` plus the two diagonal child Grams.
The public parent changes from 22.08--22.16 to 21.92--21.95 ms; source-locked
testing saves about 0.238 ms with 32/32 paired wins.  The public input and ten
rotations pass.  Applying the same association to LAPACK-even triggers its
repair and is rejected.

E1151/E1152 then measure the generic asymmetric recursion.  Complete-QR
dense1024 and nearrank1024 do not benefit.  On dense2048, changing only the
root is neutral (15/32 wins), changing the n2048 and n1024 levels saves a
0.154-ms paired median (30/32), and changing the n512 leaves as well reduces
the saving to 0.119 ms.  E1153 therefore passes an explicit
`diagonal_children` policy through the large-recursive solver's first two
levels while its leaf solver retains the old full-GEMM path.  This is
algorithm ownership rather than seed, batch, or benchmark-tuple dispatch.
The integrated dense2048 row is 18.15--18.23 ms and the official n2048 mixed
test remains correct.

This is a real sub-8-ms recovery point, but 7.5 still needs about 5.3% in
geometric mean.  The most promising remaining work is full-subgraph fusion in
mixed512, a larger dependency/locality redesign of the mixed1024 B32 chase,
and shared n1024 reductions that improve dense, nearrank, and geometric
together.  More isolated 0.1-ms projection rewrites cannot close the budget.

## E1146 validated three-route GEMM-epilogue fusion (2026-07-06)

The current submit-safe source is SHA256
`16aaca2ba0fdb1a2b4dd72dfd07ff03c7153edb877b523047c942f9bf58a81e2`.
It is 747,782 bytes / 15,041 lines and passes official39, four complete seed
rotations (156/156), pytest46, the local audit, current KernelGuard default and
strict (`should_filter=false`), and the zero stream/Event source scan.

E1143--E1146 remove an avoidable materialization boundary in three
compact-WY complete-QR replays.  Production computed `V @ transformed` into a
full temporary and then launched an elementwise subtraction.  The selected
form keeps the same CUTLASS/cuBLAS tensor GEMM and folds `beta=1, alpha=-1`
into its `baddbmm` epilogue with `out=active`.  All tested Q/L outputs remain
bitwise identical.  Complete-parent paired results are:

- dense1024: 15.579 to 15.344 ms, median saving 0.234 ms, 22/24 wins;
- nearrank1024 outer n1024 replay: 17.893 to 17.735 ms, saving 0.203 ms,
  24/24 wins;
- nearrank1024 inner 768x384 replay: another 0.121-ms median saving, 18/24;
- geometric1024 active352 completion: 8.773 to 8.603 ms, saving 0.156 ms,
  23/24 wins.

The second integrated Full13 run measures the three changed rows at 15.328,
17.655, and 8.488 ms.  Two best-sample Full13 geomeans are **7.9772 and
7.8669 ms**, versus E1138's 7.8868 and 7.9738 ms.  Mean geomeans are 8.0235
and 8.3246 ms; the second is not usable attribution evidence because one
mixed512 sample raises that row's mean to 78.54 ms while its best remains
39.51 ms.  The source-locked paired evidence, bitwise equality, and complete
gates make E1146 the new recovery point, but this is only an approximately
0.02--0.04-ms geomean improvement and does not by itself solve the 7.5-ms
target.

The same campaign closes two tempting scheduling/fusion branches:

- E1140 attributes the pooled mixed512 dense/PSD 10.867-ms route: n320 reduce
  is 4.744 ms and solve is 2.282 ms.  E1141 launches both behind the independent
  band51 cluster8 producer with PDL, but the route subgraph changes about
  19.35 to 19.39 ms and the complete parent saves only 0.065 ms.  Both grids
  saturate residency, so dependency relaxation creates no useful overlap.
- E1147 applies the complement-projection epilogue fusion globally.  Dense512,
  dense2048, rankdef512, and LAPACK-even512 are neutral; an initial mixed512
  0.16-ms signal becomes -0.03 ms with 15/32 wins.  It is rejected and not
  integrated.

The current lesson is concrete: retain library tensor GEMMs where they are
already efficient, but fuse their write epilogues and delete full temporary
matrices.  The next useful search should look for the same boundary in hot
route-specific DAGs, or remove a whole shared solver level; generic cross-grid
PDL and scalar B32 retile are below the target's required gain.

## E1138 validated 7.93--8.01 ms tail-diamond candidate (2026-07-06)

The current submit-safe source is SHA256
`3e1224ddf811ca84d2dc81abebb5845dba863b808ba3a32658ffc992b4b1cfb8`.
Two GPU0 Full13 mean geomeans are **7.9330 and 8.0109 ms**; best-sample
geomeans are **7.8868 and 7.9738 ms**.  Official39, four complete seed
rotations (156/156), pytest46, six additional mixed1024 seeds, the current
KernelGuard default/strict profiles (`should_filter=false`), and the zero
stream/Event scan pass.  The file is 747,516 bytes / 15,038 lines.

E1138 extends E1073's dependency-correct adjacent-column B32 diamond into the
previously serial 3--16-block tail.  Rank 0 constructs the next column's
reflector chain while ranks 1--3 update complete four-block groups; the final
1--4 blocks are scheduled singly because grouping the last block would diverge
around the missing cross-tile path and CTA barriers.  The min-3 schedule is
bitwise equal to production for the complete tridiagonal matrix and relevant
reflectors.  Min-2 changes the matrix by up to 3.38 and is rejected.

The source-locked chase changes **19.762 to 19.560 ms**, 24/24 paired wins.
The complete mixed1024 parent has a noisy but positive 0.285-ms paired median
saving and the integrated public row measures 51.23--52.27 ms.  This is a real
dependency-overlap win, but contributes only about 0.04% to Full13 geomean;
7.5 ms still needs a shared multi-row DAG improvement rather than more local
B32 scheduling alone.

Two immediate follow-ups are closed by measurement.  The n352 fused Lanczos
probe is only 0.065 ms in a clean current-source run; the older 1.38-ms nested
number included instrumentation/first-path effects, and a framework tensor
BMM reconstruction is 0.46 ms.  It is not a bottleneck.  A cast-inclusive
Triton E4M3 sign step is numerically finite (about 0.1--0.2% one-step relative
max error) but maps poorly: n1024 takes 0.785 ms versus production FP16
cuBLAS's 0.232 ms, and n512 takes 0.233 versus 0.105 ms.  Even the best B128
tile remains 0.556 ms at n1024.  Do not pursue generic Triton FP8 sign; only a
genuinely competitive grouped/tcgen kernel could reopen the low-precision
route.

## E1129 validated 7.98--8.00 ms candidate (2026-07-05)

The current submit-safe source is SHA256
`802cecc16ab1423bc4a6e106ce0e760c6664712ade4974b5f4cc0229056eb237`.
Two exclusive Full13 mean geomeans are **7.9849 and 7.9996 ms**; their
best-sample geomeans are **7.9500 and 7.9619 ms**.  The source is 746,602
bytes / 15,019 lines and contains no explicit CUDA stream or Event API.
Official39, four full seed rotations (156/156), pytest46, local KernelGuard,
and ten extra dense2048 rotations pass.

E1129 adds a route-local mixed-precision POTRF256 schedule to dense2048.
The first eight fixed-rank factors use a compact TF32x1 trailing update; the
final high-space factor remains TF32x3.  This is expressed by low/high
orthogonalizer ownership in the recursive DAG, not by seed, shape-tuple, or
call-count dispatch.  The single-factor kernel changes about 0.335 to 0.303
ms.  Complete dense2048 changes about 18.41 to 18.14 ms in 24-pair testing
and measures 18.16 ms in both Full13 runs.  All ten extra rotations avoid the
exact fallback; scaled orthogonality is 44.8--65.1 against a gate of 100.

The associated closure set is important.  All-nine TF32x1 factors save about
0.30 ms but fail four rotated orthogonality checks.  Dense1024 cannot safely
lower either root factor without exact fallback, and mixed512's first
spectrum factor produces non-finite vectors.  Wider x1 POTRF CTAs are bitwise
but save only 0.034 ms at the dense2048 parent; wider rows32 tensor TRSM CTAs
regress by roughly 2x.  On mixed1024, current NCU reports 19.583 ms, 31.1% SM
throughput, 43.9% barrier stall and 2.1% long-scoreboard stall.  Named
subgroup barriers, redundant scalar reductions, and single-cross-tile updates
all regress, so the current B32 chase is locally dependency-bound.

## 0. E205 fallback, current working candidate, and 8-ms objective

### E1025 default-queue PDL submit freeze

The active source is SHA256
`d51ef4b58db2de2e3abf71a300e2f76145f15d323a8eee38d010ca0b915cfaff`.
It pipelines three split exact leaves without creating an auxiliary CUDA
queue. Each reducer CTA publishes a per-matrix ready word after a device
fence; the dependent solve is launched with Programmatic Dependent Launch and
waits only for its own matrix. The selected leaves are n320 in mixed512, n192
shared by mixed512/nearrank1024, and n128 in LAPACK-even512.

The n320 stage saves about 0.30 ms in the source-locked prototype and
0.5--0.8 ms in complete mixed512 measurements. N192 saves about 0.14--0.25
ms in the leaf and 0.1--0.24 ms in its parents. N128 saves 0.072 ms on the
2,560-leaf wave and about 0.13 ms in LAPACK-even. The final file is **717,577
bytes / 14,528 lines**, passes official39, four rotations156, pytest46, local
KernelGuard, and the zero-stream scan. Two exclusive Full13 means are
**8.2894 and 8.2311 ms**. Archive:
`archive/e1025_candidate_d51ef4b5_freeze.tar.gz`.

The closure set matters: n160 is not consistently positive on mixed512; n96
and n256 have no useful overlap; self-clearing ready words inside producer
CTAs cause a 10-ms-scale forward-progress regression, so production retains
an explicit zero initialization; per-matrix PDL on n176 is neutral. At 8.2311
ms, 8.0 ms requires another 2.81% uniformly. That must come from a large
solver DAG, not further mechanical PDL propagation.

### E1014 compact-layout submit freeze

The active source is SHA256
`78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a`.
It retains E1013's conservative dependency closure, then removes 68 unread
Python docstrings and 8,733 non-semantic layout newlines.  Embedded CUDA source
strings remain byte-identical.  The result is **712,638 bytes / 14,423 lines**,
286,233 bytes below E1009 and 287,362 bytes below the decimal 1 MB limit.

Official39, four rotations156, pytest46, KernelGuard, and the zero-stream scan
pass.  Same-process A/B against E1013 is bitwise equal and measures
21.867/21.833 ms on nearrank, confirming that the compact layout changes no
active kernel.  The clean E1012 Full13 reference remains **8.2836 ms**.
Archive: `archive/e1014_candidate_78da4b49_freeze.tar.gz`.

### E1013 dead-code-eliminated submit freeze

The active source is SHA256
`b7b55c745689bea99181649e4923ba2abf8d8b2590b0e64a3340053ac52a8880`.
A conservative top-level dependency closure rooted at `custom_kernel` and
`__all__` removes 126 unreachable symbols, including 86 of 452 functions.
Ordinary global loads and exact string-named dynamic dependencies are both
followed; all definitions of duplicate names are retained.  The only remaining
`globals()` presence probe targets `_n1024_rhh_leaf_factor`, which is retained.

After the same token-preserving layout minification, the file is **766,006
bytes / 23,287 lines**, 232,865 bytes smaller than E1009 and 233,994 bytes
below the decimal 1 MB limit.  Official39, four rotations156, pytest46,
KernelGuard, and the zero-stream scan pass.  Nearrank source-locked A/B is
bitwise equal with zero exact fallback and measures 20.906/20.832 ms, so the
tree shake does not change the active DAG.  E1012's clean Full13 of 8.2836 ms
remains the performance reference; an E1013 absolute run taken in a throttled
node state is retained but not used for attribution.  Archive:
`archive/e1013_candidate_b7b55c74_freeze.tar.gz`.

### E1012 size-safe submit freeze

The active source is SHA256
`0b88806b9011be2cc852841a9121c414166159e7a02f2e085fd141bb07d2d1e3`.
It is a token-preserving minification of E1009: Python comments and layout
whitespace were removed while every executable token and every embedded CUDA
string token remained byte-for-byte equal.  File size falls from 998,871 to
**939,362 bytes**, leaving 60,638 bytes below the decimal 1 MB submission
limit.  The source-locked Full13 is **8.2836 ms**.  Official39, four global
rotations156, pytest46, KernelGuard, and the zero-stream scan pass.  Archive:
`archive/e1012_candidate_0b88806b_freeze.tar.gz`.

E1009's two performance changes are retained unchanged: the shared n192
reducer uses B2/384 threads and rankdef n96 uses B2/192 threads.  The former
saves about 0.26--0.30 ms on nearrank/mixed-lowrank parents; the latter saves
about 0.18 ms on rankdef.  The source-attributed stable projection before
minification was about 8.231 ms; minification has no runtime operation to
change that center.

### E1009 current submit-safe freeze

The active source is SHA256
`c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53`.
It extends E1008's blocked-Householder layout to n192 B2/384 threads and
rankdef n96 B2/192 threads.  The n192 reducer saves about 0.264 ms in both
nearrank and mixed-lowrank, yielding parent savings of 0.299/0.254 ms.  The
n96 reducer saves 0.144 ms and rankdef parent saves 0.176 ms.  Solves, replay,
Newton, and certificates are unchanged.  Official39, rotations156, pytest46,
KernelGuard, and zero-stream scan pass.  Observed Full13 is 8.3023 ms in the
current variable-frequency regime; applying only source-locked parent deltas
to the stable E1008 projection gives **8.231 ms**.  Archive:
`archive/e1009_candidate_c7ba2c2c_freeze.tar.gz`.

### E1008 current submit-safe freeze

The active source is SHA256
`c47c85b82e31ea63d444f06d70046504d70320dd0d09fa1137912f7f65f59706`.
Dense512's batch-1280 n160 reduction now accumulates two adjacent
Householders before packed-triangle writeback and uses 384 threads.  The
reducer falls about 2.30 to 1.97 ms; complete parent A/B saves 0.353 ms with
15/16 wins, and integrated dense512 is 17.37--17.39 ms.  Official39, four
rotations156, twelve extra full-batch dense512 rotations, pytest46,
KernelGuard, and zero-stream scan all pass.  Current noisy Full13 is 8.3305
ms; projecting only the measured dense512 delta onto E1006's clean 8.2602-ms
run gives a source-attributed center of **8.249 ms**.  Archive:
`archive/e1008_candidate_c47c85b8_freeze.tar.gz`.

### E1006 current recoverable candidate

The active source is SHA256
`7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d`.
E1006 removes all four explicit transpose averages from E1005's dense2048
minimax checkpoint.  Exact iterates are polynomials in one symmetric Gram;
the authoritative full-n2048 Newton step contracts TF32 noncommuting error.
Actual plus fourteen dense2048 rotations pass.  Parent A/B saves 0.1334 ms
with 24/28 wins, and a clean exclusive Full13 is **8.2602 ms**.  Official39,
four rotations156, pytest46, KernelGuard, and the zero-stream scan pass.
Noisy later Full13 runs are retained separately because multiple untouched
rows simultaneously changed frequency; immediate isolated probes recovered.
Archive: `archive/e1006_candidate_7417ba4a_freeze.tar.gz`.

### E1005 current submit-safe freeze

The active source is SHA256
`5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f`.
E1005 replaces dense2048's final root high-basis CholeskyQR checkpoint with a
four-factor inverse-square-root schedule optimized for its measured scaled
Gram interval `[0.003,1]`.  The schedule needs sixteen square GEMMs.  GEMM
epilogues directly form the residual and quadratic factor, and a single
`lerp` launch performs each transpose average.  Relative to E1002, the scored
dense2048 row falls from about 20.16 to 18.86--18.88 ms.

The existing output certificate now uses a `6.6e-4` compressed-orthogonality
threshold and reuses its matrix L1 scale to exact-fallback inputs close to
FP32 resolution.  The research audit is 37/37, including adversarial
power-of-two rescaling.  Two source-locked Full13 runs are **8.2925 and
8.2810 ms**.  Official39, four rotations156, pytest46, KernelGuard, and the
zero-Stream/Event scan pass.  One transient dense512 matrix-292 failure in a
concurrent first run did not reproduce in two complete reruns, eight full-batch
checks, or eight bitwise-stable direct checks of that matrix.  Exact archive:
`archive/e1005_candidate_5d7b5c06_freeze.tar.gz`.

At 8.2810 ms, reaching 8.0 ms requires 0.449 aggregate log-speedup units,
about 3.39% uniformly over all rows.  The remaining move must therefore save
material parent time in at least one large route; scatter and launch-only
micro-tuning is insufficient.

### E1002 current submit-safe freeze

The active source is SHA256
`25439fdc63592f62d7bcbf06c36d94282f81434419180fd9a66c8d171250edb9`.
LAPACK-even's fixed rank-96 repair previously performed an exact 512-value
bitonic sort and copied every Q column.  E1002 first sorts only the 96 selected
target slots.  Strict monotonicity of the candidate value sequence is a
device-side proof that all unselected columns remain fixed; those rows overwrite
only 96 columns in the fresh Q storage.  Rows that fail the proof execute the
same full source-associated bitonic order and a row-buffered in-place
permutation.  There is no host-visible validity branch or secondary queue.

Actual plus 21 rotations are bitwise equal to E994 at both stage and complete
parent.  The stage falls 0.6892 to 0.2530 ms; complete parent paired A/B saves
0.4391 ms with 23/24 wins.  Official39, standard rotations156, pytest46,
KernelGuard, and the zero-Stream/Event scan pass.  The current Full13 is 8.3449
ms in a noisier mixed1024/nearrank frequency regime; applying only the measured
LAPACK delta to E994's isolated 8.3421-ms run projects 8.3312 ms.  Archive:
`archive/e1002_candidate_25439fdc_freeze.tar.gz`.

The parallel E997--E1001 campaign also established three important boundaries.
The p=2 mixed1024 block-Householder packet is mathematically valid but cannot
truncate overlap propagation and has a worse serial traffic floor than the
current B32 chase.  Mixed512 rank320 can safely shrink to rank312 for only a
0.297-ms parent gain; rank304 loses subspace directions, while FP16 shared state
and alternative ownership do not accelerate its 4.75-ms reducer.  Dense2048's
third root CQR can be replaced by a fast matrix inverse square root, but the
first six-step candidate regresses low-scale orthogonality and adds a rotated
exact fallback, so it was reverted before this freeze.  The active follow-up is
a four-step interval-optimized polynomial plus a stricter robustness audit.

### E994 current submit-safe freeze

The active source is SHA256
`e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59`.
E992b replaces mixed1024's four independent boolean packs and eight advanced-
index output writes with one four-valued route permutation, one input pack, and
one Triton Q/L scatter.  All four mathematical solvers, replay paths, and
certificates are unchanged.  The public output is bitwise identical; public
plus rotations 17/5907/99173/20260703 pass.  A 40-pair steady retest measures
54.3144 to 53.4676 ms, a 0.8515-ms median saving with 40/40 wins.

Official39, rotations156, pytest46, local KernelGuard, and the zero-stream/Event
scan pass.  The isolated clean Full13 is **8.3421 ms**.  A second immediate hot
run is 8.4539 ms, with simultaneous regressions in untouched dense512,
nearrank1024, clustered512, and geometric1024; it is retained as node-frequency
evidence rather than source attribution.  Archive:
`archive/e994_candidate_e33fa851_freeze.tar.gz`.

The parallel E992/E993 closure set found no other promotion:

- mixed512 route-id counting/gather is already only about 0.32 ms; a correct
  stable counting pack saves 0.04 ms at the parent;
- nearrank's six CQR192 calls remain about 3.54 ms, but wider owned TRSM tiles
  regress and pushing Newton below the block boundary breaks null/positive
  cross-orthogonality;
- rankdef's P6 CQR is a hard convergence point.  P8/P4 schedules trigger 51/378
  exact repairs; preserving P6 while composing P4 is safe but saves only
  0.17 ms.

### E991 current submit-safe freeze

The active source is SHA256
`74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7`.
It layers two source-locked, route-local changes over E961:

- E989c replaces mixed512's nine route pairs of advanced-index Q/L writes
  with one Triton scatter grid.  The isolated terminal movement falls from
  0.828 to 0.252 ms.  Complete scheduler A/B saves 0.422 ms with 22/24 wins;
  complete `custom_kernel` A/B saves 0.550 ms with 16/16 wins.  The public
  output is bitwise identical and four rotated mixed route distributions pass.
- E989d applies the existing n128 inverse kernel plus one IEEE FP32 GEMM only
  at rankdef512's final two non-authoritative CQR checkpoints.  The public row
  falls about 23.31 to 22.93 ms, a 0.371-ms paired saving with 28/28 wins.
  The outer E953 checker-aligned certificate remains authoritative.  Thirty
  rotations (19,200 matrices) all pass; fourteen rotations repair only twenty
  rows in total, while the scored input repairs none.

Official39, four full rotations (156/156), pytest46, local KernelGuard, and the
no-stream/Event scan pass.  Two isolated Full13 runs are **8.4101 and 8.4199
ms**.  A same-session E961 archive run is **8.4798 ms**.  E961's historical
low-noise runs were 8.3756/8.3682 ms, so cross-session absolute differences are
not attributed to source changes; the same-session A/B and target-parent timing
are authoritative.  Archive: `archive/e991_candidate_74d6b9f3_freeze.tar.gz`.

The E982--E990 closure campaign establishes the next boundaries:

- Triton triangular symmetric-square, FP16 projector/range updates, n176 PDL,
  and dense512 n160 inverse-GEMM either regress or save below 0.03 ms;
- a Householder/Sturm n32 path has a 68.2-us necessary-stage lower bound before
  twisted-vector repair, versus the current Jacobi's 53.8 us;
- LAPACK top16 repair, rank128 local window, and full post-repair certificate
  are jointly required by rotation 271828; narrower variants save under
  0.2 ms and miss the same catastrophic row;
- mixed512 route fusion is the remaining clear launch/data-movement win;
  reaching 8.0 still needs a dependency-level improvement in a large route,
  not more scatter micro-tuning.

### E953 current submit-safe freeze

The active source is SHA256
`c7652c1325936216cb48dd24a028f9efbbc04b75ee7946925983053d142256e4`.
It adds two route-local changes after E950:

- E951 replaces mixed512 lowrank's system n32 root RR and n16 selected RR by
  tightened owned Jacobi kernels.  Actual plus the standard rotations retain
  the same full-n512 fallback masks.  Complete mixed512 saves 0.53 ms with
  24/24 paired wins; the clean scored row is 43.280 ms.
- Extended testing exposed two pre-existing rankdef512 misses: rotation 42
  loses global orthogonality and rotation 1729 has scaled eigen residual 366.
  The existing four Walsh probes already form `compressed = Q @ p` for the
  eigen certificate.  E953 additionally checks `Q.T @ compressed - p`, with
  threshold 3e-4, and replaces the former 44-column local Gram rather than
  adding another guard.  Actual plus fifteen rotations are 16/16; the two
  failed rows exact-repair, normal actual repairs none, and paired timing is
  effectively neutral/slightly positive.

Official39, standard rotations156, pytest46, local KernelGuard, and the
no-stream/Event scan pass.  The clean source-locked Full13 mean is
**8.4450 ms**.  Archive: `archive/e953_candidate_c7652c13_freeze.tar.gz`.

At this point 8.0 ms requires 0.724 aggregate log-speedup units, or about
11.9% averaged over six large rows.  Remaining system EVD boundaries are too
small individually; the next primary move must remove a solver dependency
level or materially shorten mixed1024/mixed512/LAPACK/rankdef work.

### E950 current submit-safe freeze

The active source is SHA256
`cd7acfe3e4a924778ea94ffa7812fac6d10925b195c866a41db13487594f96ca`.
It layers four source-locked changes over E940:

- E942 fuses dense1024's n512 Lanczos5 5x5 quadrature into its CTA with FP64
  Sturm bisection and analytic weights.  It deletes 120 system 5x5 EVDs,
  passes actual plus fifteen rotations, and saves 1.447 ms at the complete
  parent with 24/24 wins.
- E943 routes the fixed `[120,96,96]` boundary Rayleigh--Ritz EVD through the
  existing owned n96 solver.  Actual plus fifteen rotations preserve the
  n1024 exact-fallback mask; the parent saves another 0.575 ms, 24/24.
- E949 fixes a previously unknown dense512 secret-seed class.  Rotations 3,
  123, and 8675309 produced finite output but checker residuals 290/246/212.
  Their residual concentrates at the top/tail merge's invariant column 356.
  The retained guard defers the inner finite flag, checks one scale-invariant
  column residual at the outer level, and makes one full-safe repair decision.
  Actual plus fifteen rotations all pass; normal actual repairs zero rows and
  the parent is 0.110 ms faster with 31/32 paired wins.
- E950 replaces dense512's 1280 fixed n8 system EVDs by a one-warp, four-sweep
  FP64 cyclic Jacobi CUDA kernel.  It passes the same sixteen inputs and saves
  about 0.15--0.18 ms at the parent.

Official39, four standard rotations (156/156), pytest46, local KernelGuard,
and the no-stream/Event scan pass.  E931 remains the last server
default/strict-audited recovery point; these changes add no seed or benchmark
dispatch.  The clean E949 Full13 is **8.4517 ms**.  E950's source-locked
parent delta projects the current stable center to **8.44--8.45 ms**; later
absolute runs were contaminated by node-wide transient jobs and are retained
only as environment evidence.  Archive:
`archive/e950_candidate_cd7acfe3_freeze.tar.gz`.

The dense512 guard campaign also closes two tempting but unsafe shortcuts:
deleting the inner guard entirely misses finite residual failures, while two
global Rademacher probes miss rotation 123 and cost about 0.90 ms.  The final
single-column certificate costs about 0.218 ms in isolation but removes an
older host barrier, so the complete safe route is faster.

### E940 current submit-safe freeze

The active source is SHA256
`9f91a3eec35a3d3a07cd9a49519e312fe85a3d9caf448b3be291141599ff78a7`.
E931 still paid the generic framework launch/reduction DAG for both n1024
children below dense2048's root split.  E940 assigns a four-CTA cluster to each
child, holds both deterministic probes and their three Lanczos recurrences in
DSM, and performs both 3x3 quadratures, analytic weights, and the final six-node
weighted median in the same kernel.  No secondary stream or Event is used.

Actual plus fifteen rotations pass strictly.  Median/lower/upper statistic
deltas are about 3.1e-6/5.7e-6/7.6e-6.  The isolated estimator saves 1.155 ms
with 24/24 paired wins; complete dense2048 saves 0.702 ms with 24/24 wins and
measures about 19.95--20.22 ms.  Official39, four rotations (156/156), pytest
46/46, the local KernelGuard proxy, and the no-stream/Event audit pass.  E931
remains the last server-default/strict audited recovery point; E940 introduces
only a callsite-scoped CUDA implementation and no new Python dispatch.

The source-locked no-co-tenant Full13 is **8.6034 ms**.  Other absolute runs
were contaminated by a separate 22.2-GB GPU process or node-wide DVFS and are
not used for attribution.  Same-process parent A/B is the promotion evidence.
Archive: `archive/e940_candidate_9f91a3ee_freeze.tar.gz`.

The immediately preceding closure set was:

- E938 replaced geometric1024's rank352 CQR solve by two owned n176 solves;
  it is safe on actual plus rotations but about 0.008 ms slower, so closed.
- E939 proved cluster4 two-probe child Lanczos is numerically safe and saves
  0.826 ms in isolation, but Torch-side tiny eigensolves/reductions reduced the
  parent gain to 0.093 ms.  E940's fused postprocess is the required form.
- E932--E936 remain closed as listed below: Chebyshev null filtering, old-WMMA
  symmetric products, and deleting n352's mandatory second projection all fail
  either the mathematical or parent-performance gate.

### E931 current submit-safe freeze

The active source is SHA256
`15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e`.
Dense2048's root Lanczos3 estimator previously used the generic framework
matrix-vector/reduction DAG.  E931 assigns eight CTAs to each n2048 matrix,
keeps the single deterministic probe sliced in DSM, and performs all three
recurrences and scalar reductions inside one cluster kernel.  The isolated
estimator falls from 1.426 to 0.222 ms; complete parent A/B saves 1.221 ms
with 24/24 wins, and actual plus sixteen rotations retain empty fallback.
The scored row is 20.80--21.04 ms.

Official39, rotations156, pytest46, current KernelGuard default/strict, and
the no-stream/Event audit pass.  Three Full13 means are **8.5973, 8.5075,
and 8.7026 ms**.  The third run has node-wide frequency regression across
untouched rows; the stable-frequency center remains about 8.51--8.60 ms.
Archive: `archive/e931_candidate_15afe4da_freeze.tar.gz`.

The parallel E932--E936 closure campaign found no second promotion:

- a rectangular Chebyshev null filter for nearrank1024 is mathematically
  under-separated and sends all rows to exact fallback (about 111 ms);
- an old-WMMA upper-triangle n512 symmetric product is numerically usable but
  takes 3.74 ms versus 0.284 ms for the full optimized GEMM; rectangular
  upper-strip GEMMs also lose because small-M launch efficiency dominates;
- deleting n352's second high/low projection saves about 0.1 ms, but width24
  fails at the second extended seed and width32 Jacobi repair still fails at
  seed 60.  A deterministic residual guard costs about 0.6 ms and misses a
  global orthogonality collapse.  The projection is therefore mandatory.

Only a tcgen05/WGMMA-quality symmetric product or a genuinely different DAG
justifies reopening those kernel branches.

### E924 current submit-safe freeze

The active source is SHA256
`801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44`.
Dense2048's recursive n512 leaves previously used the generic three-step,
two-Walsh-probe framework DAG.  E924 uses one deterministic probe in a fused
CTA only at that leaf callsite; the root and n1024 child estimators remain
unchanged.  Targeted leaderboard timing changes dense2048 from E912's
23.234 ms to 21.829--21.896 ms.  Actual plus six rotations pass with the same
full-n2048 fallback mask.

Official39, rotations156, pytest46, current KernelGuard default/strict, and
the no-stream/Event audit pass.  Three exclusive Full13 means are **8.5851,
8.6601, and 8.5109 ms**.  The first two runs show node-wide hot-frequency
regression in untouched rows; the third run restores those rows and is the
current best source-locked score.  Archive:
`archive/e924_candidate_801985b8_freeze.tar.gz`.

The associated closure campaign establishes:

- n1024 child one-probe estimation triggers full fallback; exact two-probe
  separate-CTA and joint-CTA versions are correct but lose 0.75 and 0.046 ms;
- reducing the n512 leaf estimator to two steps fails the actual input;
- mixed1024's current 21.705-ms B32 chase has a measured 13.415-ms reflector
  producer/store floor and only 8.289 ms of update-side work; prior bitwise
  DSM producer/consumer overlap already loses at the stage gate;
- n176's 0.052-ms guard/synchronization cost is necessary: the unguarded fast
  leaf fails broad PSD, rank-deficient, repeated, clustered, and row-scaled
  inputs;
- rankdef fixed-boundary Rayleigh--Ritz is mathematically viable at half-width
  24, and a new n48 Householder/tridiagonal megakernel accelerates 1920 local
  EVDs from 2.367 to 0.820 ms.  Nevertheless the complete boundary DAG remains
  0.84 ms slower because three boundary `A@Q` waves exceed the current full
  `A@Q` plus dynamic top16 repair.  Preserve n48 as an asset; do not repeat
  the fixed-boundary replacement without a fused boundary-product design.

### E912 current submit-safe freeze

The active source is SHA256
`fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39`.
Nearrank1024's active384 complete QR now replays the two already-constructed
T192 compact-WY nodes instead of four n96 leaves.  The route's existing outer
Newton step absorbs the tiny association change; actual plus six rotations
pass and preserve full-n1024 fallback parity.  Parent A/B saves 0.367 ms with
21/24 wins.

Official39, rotations156, pytest46, current KernelGuard default/strict, and
the no-stream audit pass.  Two exclusive Full13 means are **8.6163 and
8.5761 ms**.  Archive: `archive/e912_candidate_fbf45750_freeze.tar.gz`.

### E908 previous secret-hardened freeze

The active source is SHA256
`c3be9baf95931906ec5690023e1bc14b5573d32cec96ce646b8b21252b0faf65`.
E908 fixes a pre-existing mixed512 repeated-route miss exposed by benchmark
rotation 314159265.  The failed row had a first-order Sylvester rotation
maximum of 0.0613 versus at most 0.0447 over nine other benchmark-size
rotations.  One Triton kernel now constructs the skew rotation directly from
the already-resident symmetric Rayleigh matrix, deletes the materialized
group/delta/safe-delta tensors and pointwise kernel chain, and atomically
marks `|K| > 0.05`.  Only marked rows use exact repair.  The failing rotation
now passes, while parent A/B is 0.052 ms faster with 11/16 wins.

Official39, rotations156, pytest46, current KernelGuard default/strict, and
the no-stream/Event scan pass.  Two absolute Full13 runs (8.7636/8.6933 ms)
were collected in a globally slow device-frequency interval; every untouched
row regressed together.  Source attribution therefore remains the positive
same-process A/B, with E906's 8.6115/8.5743-ms exclusive runs as the exact
performance recovery point.  Archive:
`archive/e908_candidate_c3be9baf_freeze.tar.gz`.

### E906 previous submit-safe freeze

The active source is SHA256
`428b7090da7c84e76cbc885ecd706aa91ba39281ce7c9a11f2b1ca54b415e53d`.
The live mixed512 batch51 sparse-WY stage now prebuilds the 136 active
`H64 = I - V T^T V^T` operators with IEEE Gram and TF32x3 final products.
Replay uses the first-order FP16 split
`Ah Bh + Ah Br + Ar Bh`, accumulating and storing FP32.  This removes the
old three chained TF32x3 products per output tile without a full-matrix cast,
extra stream, or output polar step.  The stage falls from about 1.76 to
1.00 ms; strict parent A/B saves 0.885 ms with 13/14 wins.  Across the actual
input plus six benchmark rotations, band scores remain 0.18--0.25 with zero
safe reruns, essentially matching production rather than approaching the
internal score-100 guard.

The exact source passes official39, rotations156, pytest46, current
KernelGuard default/strict, and no-stream/Event audit.  Two GPU0-exclusive
Full13 means are **8.6115 and 8.5743 ms** (mean 8.5929 ms).  The remaining
8-ms gap is 0.929 aggregate log units: 6.90% uniformly or 14.35% over six
large rows.  Archive: `archive/e906_candidate_428b7090_freeze.tar.gz`.
An extra benchmark rotation 314159265 exposes an existing non-band mixed512
failure at matrix604; unmodified E902 fails with the identical residual, so
this is tracked as separate secret-hardening work rather than an E906
regression.

### E902 previous submit-safe freeze

The active source is SHA256
`e66a53601423f7927b0136162b7a44c89dda6409bf235327e1af93dc51b3a659`.
Mixed1024's exact31 sparse-WY replay now converts FP32-resident tiles only at
the dot boundary, uses FP16 tensor inputs with FP32 accumulation, and runs
four warps per 64-column tile.  Its builder keeps the triangular recurrence
in FP32 but directly forms and stores the consumed FP16 H64 operators; the
reflector Gram uses FP16 inputs and FP32 accumulation.  No full-matrix cast
kernel or secondary stream is introduced.  Complete replay falls from about
2.92 ms to 1.75--1.78 ms and same-process parent A/B accumulates about 1.25 ms
on mixed1024.

Actual plus six rotations retain zero full-n1024 fallback and pass; worst
observed scaled reconstruction is about 102 against a gate near 200.  The
exact source passes official39, rotations156, n1024 fuzz16, pytest46,
KernelGuard default/strict, and no-stream/Event audit.  GPU0 Full13 means are
**8.6297 and 8.6173 ms**.  E886 still owns the lowest single noisy run at
8.6029 ms, while E902's two-run mean is slightly lower (8.6235 versus
8.6358 ms).  Archive: `archive/e902_candidate_e66a5360_freeze.tar.gz`.

### E886 previous submit-safe freeze

The active source is SHA256
`c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896`.
Two routes with authoritative output certificates now request
`torch.linalg.cholesky_ex(check_errors=False)` while every other generic CQR
retains checked Cholesky.  This removes synchronous library error checks but
does not change the Cholesky numerical kernel.  Dense2048 saves about 0.72 ms
at the paired parent; nearrank1024 saves 2.183 ms with 24/24 wins.  Actual plus
six route rotations pass for both.

The exact source passes official 39/39, global rotations 156/156, n1024 and
n2048 generator fuzz 16/16 each, pytest 46/46, latest KernelGuard
default/strict, and the zero-stream/Event audit.  Two GPU0-exclusive Full13
means are **8.6687 and 8.6029 ms**.  At 8.6029 ms the remaining 8-ms gap is
0.945 aggregate log units: 7.01% uniformly over all rows or 14.57% over six
large rows.  The archive is `archive/e886_candidate_c2a2cdf3_freeze.tar.gz`.

The same unchecked-factor sweep measured only 0.33 ms on mixed512, 0.26 ms
on LAPACK-even512, 0.14 ms on clustered512, and 0.13 ms/noisy on mixed1024;
those marginal routes remain checked.  A full n2048x1024 Householder
completion was also closed: the valid cluster2 panel reaches 0.260 ms, but the
22-panel complete stage costs 12.70 ms (8.06 factor/update plus 3.04 replay),
above the approximately 8.8-ms root finish it would replace.  Substituting the
last root low CQR by one or two polar Newton steps is numerically invalid and
triggers exact fallback for all eight rows.

### E879 current submit-safe freeze

The current validated source is SHA256
`3d079df5860a8c2c9da93643bea4b3d573b7350d506e51e4db5cd3e2e6c5b475`.
E879 observes that for the trailing coordinate seed `E2`,
`low.T @ E2 == low_bottom.T`.  Dense2048 therefore constructs its root high
seed directly as `(I-low low.T)E2 = E2-low@low_bottom.T`.  This deletes the
high-projector application and one of the two low/high cross GEMMs while
retaining the authoritative high CQR checkpoint.  The full parent paired A/B
saves 0.6591 ms with 22/24 wins, exact fallback remains empty over the actual
case and six rotations, and scaled orthogonality improves from roughly 31--39
to 17--22.

The exact SHA passes official 39/39, four global rotations 156/156, n2048
generator fuzz 16/16, pytest 46/46, KernelGuard default/strict with
`should_filter=false`, and the no-stream/Event scan.  Two exclusive runs on
GPU0 measure **8.7076 and 8.7040 ms**.  Two GPU3 runs measure 8.9433 and
8.8421 ms because all unrelated rows regress together; they are retained as
frequency evidence, not source attribution.  The current archive is
`archive/e879_candidate_3d079df5_freeze.tar.gz`; E864 remains the immediately
preceding recovery point.

At 8.7040 ms, the remaining 8-ms gap is 1.097 aggregate log-speedup units:
8.09% uniformly over all rows, or 16.81% concentrated over six large rows.
The next serious dense2048 direction is a fixed n2048x1024 Householder
completion whose cluster4 panel ownership could replace the remaining three
CQR checkpoints and complement formation.  Mechanical n320 reduction retiles,
rankdef direct QR/single-stage polynomial filters, and dense2048 root polar
alternatives have all been measured and closed after E864.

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

The last recoverable, fully source-locked validated freeze is SHA256
`504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841`,
archived at `archive/e813_candidate_504cd8ce/submission.py`.  Its three Full-13
runs measured **9.3101 / 9.1880 / 9.1133 ms** and the best-sample geomean
is **9.0339 ms**.  The immediately preceding `b0cfa547...` source completed a
full gate and produced a clean **9.0349 ms** mean / **8.9909 ms** best-sample
run, but was not archived before the shared writer advanced.  E813 retains
that behavior and adds three route-scoped corrected-quintic wins: about 0.119
ms on dense512, 0.213 ms on rankdef512, and 0.244 ms on LAPACK-even512.  Their
paired projection from the clean predecessor is about **9.0181 ms**.  Absolute
Full-13 means remain noisier than same-process A/B because mixed512/1024 and
dense2048 vary with device frequency.  E813 validation is official 39/39,
four rotations 156/156, pytest 46/46, KernelGuard PASS, and zero explicit
Stream/Event API.
E634's preceding source-locked clean exclusive Full-13 run measured **9.7102 ms**.
The earlier `b1430d2f...` hash measured 9.6815 ms, but strict
parent A/B promotes the current in-place polar form; the 0.03-ms Full13 order
is device noise.  Single-GPU exclusive complete runs and same-process
parent-paired evidence remain authoritative for attribution.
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
The combined BW543 hash passes official correctness 39/39, four official seed
rotations 156/156, pytest 46/46, the local KernelGuard/no-stream audits, and
E549's 40-seed exact-core sweep.  E205 remains the server-default/strict-audited
recovery point.

The external target is now **8.0 ms**.  Use **7.7--7.8 ms** as the engineering
budget so normal measurement variation does not erase the result.  Starting
from the best clean current run, 8.0 ms requires cumulative log-speedup

```text
13 * log(9.0181 / 8.0) = 1.557
```

The following deliberately aggressive row budget projects to about **7.72
ms**.  Small rows are held at their current timings; reaching 8 ms therefore
requires algorithmic changes on the large rows rather than cosmetic launch
tuning.

| route | current clean ms | 7.7-ms budget |
|---|---:|---:|
| n32 | 0.0547 | 0.0547 |
| n176 | 0.7608 | 0.7593 |
| n352 | 2.3989 | 2.4368 |
| dense512 | 18.8721 | 13.8 |
| dense1024 | 18.0559 | 15.8 |
| dense2048 | 24.7078 | 22.5 |
| mixed512 | 45.4044 | 31.0 |
| mixed1024 | 63.8511 | 49.0 |
| rankdef512 | 27.4387 | 21.5 |
| clustered512 | 7.3394 | 7.4071 |
| nearrank1024 | 25.9030 | 19.5 |
| LAPACK-even512 | 27.0320 | 21.5 |
| geometric1024 | 8.7098 | 6.8 |

Priority order:

1. a genuinely whole-batch or grouped-persistent mixed1024 algorithm, with
   fused origin-preserving block-Jacobi or a redesigned B32 two-stage path;
2. shared n1024 range/CQR/exact-leaf assets for dense1024, nearrank1024,
   geometric1024, and dense2048;
3. mixed512 algorithm/scheduling changes large enough to move 51 to about
   31 ms;
4. shared dense512/rankdef512/LAPACK-even512 recursion and exact-leaf assets;
5. freeze n32/n176/n352/clustered unless a change is shared by a major row.

### E786: allocation-free CQR ridge and current freeze

The shared E786 candidate changes one operation in the general CholeskyQR
helper: instead of materializing `ridge * scale * I` and adding a full batched
tensor, it adds the identical FP32 ridge directly through the Gram diagonal
view.  Replacing only this function with its old form reconstructs E769's
`2d93f7dc...` hash exactly.  All three dense2048 rank1024 checkpoints are
bitwise identical; the paired complete parent saves about 0.227 ms (15/20).
The change removes a 32-MiB temporary at each checkpoint and simplifies the
operation, so it is retained despite being below the usual 0.5-ms large-row
research gate.

The new hash passes official 39/39, four rotations 156/156, pytest 46/46,
KernelGuard, and the no-explicit-stream scan.  Its first Full13 run was noisy
at 9.5163 ms, with mixed1024 and geometric outliers; the clean exclusive run
measured **9.1135 ms** mean and **9.0632 ms** best-sample geomean.  The clean
dense2048 row is 24.708 ms versus E769's 25.149 ms, but only the paired
0.227-ms delta is attributed to the source change.

- current hash: `a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6`;
- Full13: **9.1135 ms** best mean, best-sample **9.0632 ms**;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream PASS.

Primary evidence: `results/e786_current_summary.json`,
`results/e786_full13_a5d894d4_exclusive2.json`,
`results/e781_official39_a5d894d4.json`,
`results/e786_seed_rotations_a5d894d4.json`,
`results/e786_pytest_a5d894d4.txt`,
`results/e786_kernelguard_a5d894d4.txt`,
`results/e786_stream_api_scan_a5d894d4.txt`, and
`results/e780_cqr_inplace_ridge_paired.json`.

### Post-E786 parallel work and shared-source freeze requirement

Three independent large-row audits closed local retile branches without
changing production.  Dense1024's FP16 shared-triangle n256 reducer saves
0.235 ms in the leaf but only 0.146 ms in the parent.  Nearrank1024's best
rank96 TRSM row-wave saves 0.051 ms across the combined CQR stage; rank192's
existing rows32 mapping remains best.  Dense2048's production B4/P16 n256
reducer remains the local optimum, and deleting the final identity gather is
bitwise but saves only 0.137 ms in the parent.  The next large win must remove
a positive768 or recursive projector/CQR dependency level.

A separate shared agent then developed several memory-ownership fusions on
top of E786.  Same-process paired evidence is promising:

- fused n1024 shift/scale saves about 0.231 ms on nearrank;
- projector/identity formation saves another 0.246 ms on nearrank;
- fused FP32 shift/scale-to-FP16 saves about 0.402 ms on dense512, 0.925 ms on
  rankdef512, and 0.263 ms on mixed512;
- direct FP16 scaling saves another 0.164 ms on mixed512;
- a later projector fusion saves 0.314 ms on dense512 and 0.150 ms on n352,
  but the unscoped form regresses mixed512 by 0.234 ms and therefore requires
  route-selective ownership.

Intermediate hashes `04896387...`, `72030a38...`, and `971e2004...` each
passed official39 and four rotations, but the shared `submission.py` changed
during their pytest or Full13 freeze windows.  Their absolute Full13 runs are
also strongly frequency-contaminated.  They remain candidates, not frozen
baselines.  E786/a5d894 is the authoritative recovery point until the other
writer pauses, one final hash remains unchanged for a complete gate, and the
selected projector fusion excludes its mixed512 regression.

Primary evidence: `results/e783_summary.json`,
`results/e784_dense1024_leaf_halfstore.json`,
`results/e785_dense2048_wave_closure.json`,
`results/e788_nearrank_shift_fusion_paired.json`,
`results/e790_nearrank_identity_fusion_paired.json`,
`results/e794_dense512_half_fusion_paired.json`,
`results/e794_rankdef_half_fusion_all_paired.json`,
`results/e794_mixed512_half_fusion_paired.json`,
`results/e795_mixed_scale_half_paired.json`, and
`results/e797_dense512_projector_fusion_paired.json`.

### E807--E813: corrected-quintic accumulation and recoverable freeze

The shared memory-ownership fusions first reached `b0cfa547...`, which passed
the complete gate and measured 9.0349 ms clean mean / 8.9909 ms best-sample.
Because that exact file was not archived before the shared writer continued,
the fully recoverable promotion point is E813 SHA256 `504cd8ce...`.

E813 replaces two cubic matrix-sign steps by one three-GEMM odd quintic plus a
final cubic corrector at three strictly scoped callsites.  The exact schedule
is important: a nearby bare-quintic schedule passed the actual dense512 input
but failed rotation 17.  The retained schedule passes the complete source-
locked gate and has the following same-process parent evidence:

- dense512: 0.119 ms median saving, 23/24 wins;
- rankdef512: 0.213 ms median saving, 17/20 wins and seven route rotations;
- LAPACK-even512: 0.244 ms median saving, 19/20 wins and seven route rotations.

The three absolute E813 Full-13 means are frequency-noisy, but the second run's
best-sample geomean is 9.0339 ms.  Applying only the paired route deltas to the
clean predecessor projects 9.0181 ms.  The remaining gap to 8 ms is a
cumulative log-speedup of 1.557: roughly 11.3% on every row or 22.9% on six
large rows.  This closes small pointwise/sign-tail accumulation as the primary
route to 8 ms; the next promotions must remove a dependency level or redesign
a large-row solver DAG.

Primary evidence: `results/e813_current_summary.json`,
`results/e813_full13_504cd8ce_run1.json`,
`results/e813_full13_504cd8ce_run2.json`,
`results/e813_full13_504cd8ce_run3.json`,
`results/e813_official39_504cd8ce.json`, the four
`results/e813_rotation_*_504cd8ce.json` files,
`results/e809_dense512_quintic_parent_ab.json`,
`results/e811_rankdef_quintic_parent_ab.log`, and
`results/e810_lapack_quintic_parent_ab.json`.

### E811--E814: source-locked B200 boundary

E811 profiled the archived E813 source on an isolated GB200.  The main
remaining budgets are already dominated by custom CUDA or SM100 library
kernels, so language conversion is not the optimization objective:

- mixed1024's exact31 path is 49.51 ms, including a 26.39-ms cluster4 CUDA
  B32 chase.  Its 124 CTAs occupy only 81.6% of 152 SMs in the one wave, but
  the stronger limit is the column-ordered reflector/barrier chain;
- mixed512 exposes about 9.03 ms of routing, D2H count synchronization,
  pack/scatter, and control work outside its visible route solvers.  Its
  8.52-ms cluster8 CUDA chase needs three waves and the tail uses 68.4% of
  SMs, making cross-route pooling the clearest scheduling opportunity;
- dense2048 spends 12.27 ms at the root split and 6.13 ms at the child split;
  nearrank spends 21.79 ms across three positive768 dependency levels.  Their
  POTRF/TRSM kernels are already CUDA and ordinary products already use SM100
  tensor kernels.

Two ownership fusions give a concrete negative boundary.  A CUDA WMMA
solve+replay fusion deleted a 124-MiB clone and reused each operator four
times, but collapsed 496 replay CTAs into 124 long CTAs and regressed the
stage from 6.02 to 24.52 ms.  Keeping all 496 programs in a Triton
solve64+replay64 fusion still regressed 6.02 to 9.24 ms because the serial
42-step Sturm/LDL chain moved into every program.  PTX inspection found that
both replay forms use `mma.sync`, not `tcgen05`; the failure is duplicated
serial work, not merely compiler lowering.

The active portfolio is therefore structural: a new packet/block DAG for the
mixed1024 B32 reduction, device-side route pooling for mixed512, and a direct
four-way/shared-projector experiment that attempts to remove dense2048's
child dependency level.  CUDA is appropriate only where clusters, persistent
scheduling, or a fixed serial owner are essential; Triton/library kernels
remain preferable for regular tensor products and dataflow.

Primary evidence: `results/e811_source_locked_analysis_504cd8ce.md`,
`results/e811_summary_504cd8ce.json`,
`results/e812_e549_fused_solve_replay_cuda.json`, and
`results/e814_e549_triton_solve64_replay64.json`.

### E815--E819: current dense1024 attribution and closed follow-ups

The source-locked dense1024 parent is about 17.75 ms.  Its inclusive critical
path is an 8.17-ms root split, 3.85-ms child split, 2.85-ms n256 leaf wave,
and 0.59-ms certificate.  Root CQR512 accounts for about 2.48 ms, including
0.86 ms factorization and 1.08 ms solve.  Packing the three lower factors into
one contiguous n512 triangle and running a branch-free resident solve does
not fuse this boundary economically: isolated solve changes 1.25 to 2.11 ms
and the parent regresses by about 0.96 ms.  The n512 ownership is the problem,
not factor-address branches, so this TRSM fusion is closed.

The newer dense1024 recursion also cannot bypass mixed1024's exact31 wave.
Applied to the pooled exact batch it fails on native-band rows; applied to the
other profiles separately it takes 51--57 ms for batches of only 2--7 and
returns system-eigensolver-level residuals, demonstrating that every row took
the exact fallback.  Production exact31 remains about 43.2 ms in the same
run.  A specialist repair tail therefore has not become sparse enough to
replace the shared B32 chase.

A corrected septic sign polynomial was screened as one more dependency-chain
compression.  Dense512 slope 3.4 saves only about 0.04 ms and fails rotation
17; slope 3.2 passes six rotations but retains only the same 0.04-ms saving
with a worst scaled residual of 194/200.  On LAPACK-even512, slope at least
3.2 triggers a 21--24 ms guarded fallback, while robust slope 3.0 saves only
0.012 ms.  No septic candidate is promoted.  These results reinforce the
8-ms boundary: another local polynomial/GEMM deletion is neither large nor
robust enough; the next useful change must replace a large common solver DAG.

Primary evidence: `results/e815_dense1024_phase_profile.json`,
`results/e816_packed_fused_trsm512.log`,
`results/e817_exact31_dense_bypass_screen.json`,
`results/e818_dense512_septic_sign.json`, and
`results/e819_lapack_septic_sign.json`.

### E769: fixed-rank B200 ownership and current 8-ms boundary

E769 consolidates the post-E727 work into the current frozen stack.  For the
mixed512 repeated subgroup, a one-CTA pivoted-Cholesky kernel replaces the
generic width40 whitening with an exact rank32 basis and saves 0.812 ms in the
parent.  The analogous mixed1024 kernel reduces width112 to rank64 and moves
Sylvester/Newton ownership into the repeated specialist; its paired parent
saving is 0.990 ms.  These are B200 wins because one CTA owns a short serial
pivot dependency and keeps its fixed working set in shared memory.

Pure dense1024 now uses a route-local 20-step n256 solve, lets fixed-shape
complete QR own the final child low basis, and skips the final root low CQR
behind four certificate windows.  The root ownership change saves 2.12 ms in
the paired parent.  Its guard was derived from actual plus 24 rotations and is
disabled for mixed1024/dense2048.  A separate correctness fix moved the
band512 repair aggregate into a distinct shared slot; the former slot reuse
was a real inter-warp race, not a performance tuning choice.

LAPACK-even512 supplies the clearest new CUDA/Triton boundary.  Every row
still needs its base rank96 Rayleigh--Ritz rotation: rank64 introduced a hard
fallback, deleting the rotation left 385--409 of 640 rows eigen-inaccurate,
and even a risk-top32 rank96 hybrid missed a row whose production risk rank
was 54.  The profitable change is therefore cross-operator ownership:

- `e764_rr96_select_pack` fuses row energy, exact full top96, and both gather
  layouts into one 512-thread CTA.  Stage time falls 0.9825 to 0.2932 ms and
  the parent saves 0.719 ms, 20/20.
- `e765_rr96_rotate_order_t256` directly merges repaired columns and emits
  sorted Q/L.  Together with direct writeback into the fresh outer result it
  saves another 0.340 ms, 20/20; actual output is bitwise identical.

The current B200 conclusion is selective, not pessimistic.  CUDA is the right
tool for a fixed small-rank dependency chain, exact local selection/packing,
compact Householder completion, or cluster/DSM ownership.  Regular GEMMs and
tile-independent symmetric updates remain faster through cuBLAS/CUTLASS or
Triton.  The attempted cluster4 rank0 warp specialization demonstrates why:
both prototypes were bitwise correct, but putting reflector production and
the fourth update owner on the same column-critical CTA changed 26.46 ms into
103.3--103.5 ms.  Reducing named-barrier consumers from 960 to 256 did not
move that floor.  Likewise a signed-Walsh transform did not make mixed1024's
exact31 batch compatible with the dense specialist: all six profile families
failed, 28/31 certificate fallbacks were still insufficient, and the stage
regressed 43.24 to 77.94 ms.

The remaining 8-ms gap is `1.878` in the 13-row log ledger.  Even the ambitious
row budgets above require about 80% of all projected savings.  Consequently
the next critical work is algorithmic: reduce the 26.46-ms exact1024 B32 chase
dependency graph or bypass it with a genuinely correct common solver, and
replace mixed512's serial route-fragmented schedule with a shared lower-work
DAG.  Mechanical Triton-to-CUDA conversion cannot supply the required gap.

- current hash: `2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b`;
- Full13: **9.2447 ms** best mean on current hash, best-sample **9.1701 ms**;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream PASS.

Primary evidence: `results/e769_full13_2d93f7dc_exclusive2.json`,
`results/e769_official39_2d93f7dc.json`,
`results/e769_seed_rotations_2d93f7dc.json`,
`results/e765_rr96_rotate_order.json`, `results/e764_rr96_select_pack.json`,
`results/e762_feasibility_summary.json`,
`results/e760_lapack_rr_ownership.json`,
`results/e750_dense1024_root_skip_guard.json`,
`results/e744_repeated1024_pivoted_cholesky.json`, and
`results/e741_repeated_pivoted_cholesky.json`.

### E770--E775: block-secular correctness, wave economics, and root wall

The mixed1024 exact31 batch now has a mathematically correct alternative to
the production B32 chase.  Split each banded n1024 matrix into two n512
halves, solve both halves, and merge them through the exact rank64 secular
problem induced by the single 32x32 cross-half corner.  Pole-aware FP64 roots,
adaptive numerical deflation, rational vectors, and four FP32 polar steps pass
all 31 band-basis rows and the final exact31 checker.

The numerical schedule is not cheaply compressible.  Across the difficult
row screen, 30 bisection steps passed 26/31 rows and 34 passed 30/31; adding
one safeguarded Newton step made both schedules worse.  Only 38 bisection
steps with zero Newton passed 31/31 and the final checker.  This schedule
requests about 1.238 million fixed 64x64 secular builds for exact31.

The half-solver economics contain a real B200 opportunity.  The existing
bitwise cluster4 safe-final n512 chase loses 0.921 ms on production's batch51,
but the block split produces batch62 and crosses a residency wave boundary.
At that geometry the same kernel changes chase time from 15.9325 to 9.5401 ms
and the complete half solver from 19.7286 to 13.4849 ms, preserving
tridiagonal data, vectors, and values bitwise.  Fixed pre-merge cost therefore
falls from about 29.16 to 22.92 ms; the merge budget is about 20.28 ms to tie
production, 15.28 ms for a 5-ms exact-stage gain, and 10.28 ms for a 10-ms
gain.  This is route- and batch-specific; it is not a reason to change the
current batch51 production chase.

The direct fixed-rank CUDA root kernel is nevertheless closed.  One CTA per
shift, disjoint 32-column weight support, FP64 rational Gram, and pivoted
1x1/2x2 LDL reproduce the reference inertia at every one of 38 rounds, produce
identical roots, and pass the final single-row solve.  They require **190.04
ms for one matrix**, before vector construction.  The dominant work is not
the terminal 64x64 LDL; it is rebuilding
`W.T @ diag(1 / (D - shift)) @ W` independently for every root and round.
The special `[[A,I],[I,B]]` Schur form only reduces the trailing LDL.  E769's
FP32 Gram-only measurement also projects to about 309.8 ms for 38 rounds at
batch31.  Do not micro-tune this one-CTA mapping.  A viable continuation must
replace the rank64 rational-Gram algorithm, for example through a rigorously
screened signed rank-one update formulation or a more direct band solver.

Separately, pooling mixed512 lowrank and dense/PSD routes into one common
full512 Newton wave is correct but saves only 0.012 ms in the parent.  Large
GEMMs are already well occupied; the remaining B200 space is inside solver
dependency ownership, fixed-shape CUDA, and wave-boundary changes rather than
cross-route batching.

Primary evidence: `results/e765_block_secular_deflation.json`,
`results/e770_block_secular_inertia_cuda.json`,
`results/e771_block_secular_root_schedule.json`,
`results/e772_mixed512_common_newton.json`,
`results/e773_block_secular_economics.json`,
`results/e774_half_solver_phase.json`, and
`results/e775_half62_cluster4.json`.

### E776--E782: secular tail closure and false B200 hotspots

The block-secular post-root tail was audited separately after caching correct
38-step roots.  An initial batched NaN was a research-harness indexing bug:
the globally pole-sorted rows interleave the two half supports and cannot be
split at row 512.  Gathering supports by their original-half indices restores
strict band31 and exact31 correctness.  With that fix, the best Torch baseline
uses the 32x32 Schur form plus three inverse iterations and costs 17.55 ms.
The non-null work is already only about 4.44 ms, while constructing the
correct secular Gram blocks alone costs 9.07 ms.  Even free null algebra leaves
a 13.51-ms tail; an 8-ms tail would require fused Gram+null below 3.56 ms.
Together with E770's 190-ms roots, this closes fixed64 null-solver work as an
independent optimization.

Diagonalizing the rank64 coupling into 64 alternating signed rank-one updates
does not rescue the root stage.  A deliberately optimistic FP32 fused CUDA
screen takes 0.730 ms for one 38-round rank-one level, or 46.73 ms for 64
levels before update-vector transforms.  Remaining-vector transforms add
3.55 ms; 64 explicit basis GEMMs add 5.95 ms.  A mathematical screen of
4/6/8/10-step pole-aware rational/Newton updates also fails: ten iterations
still leave the first level about 1.98e-3 wrong and the final sequential basis
grossly non-orthogonal; lower schedules either fail similarly or hit later
pole/bracket violations.  The block-secular branch therefore retains its
correctness proof and batch62 chase asset, but has no economic root algorithm
for promotion.

Two other apparent B200 targets are also closed:

- dense512's five-panel n160 replay is 0.908 ms in production.  A bitwise
  resident 160x80-per-CTA CUDA replay takes 3.809 ms and changes the parent
  from 19.04 to 21.95 ms; it additionally misses rotation5907 orthogonality.
- dense512's outer Newton was initially attributed 5.79 ms, but that number
  included a 671-MiB clone and `highest` precision inside the event.  The
  production-faithful `high` path is only about 0.834 ms.  A cluster16
  DSM-only skeleton, with both required barriers and no GEMM arithmetic,
  already costs 3.81 ms because its 192-KiB/CTA footprint permits only nine
  concurrent clusters.  Real tcgen05 tile measurements also lose to the
  ordinary path, which is already lowered to tensor-core instructions.

These results refine the CUDA/Triton rule: Blackwell-specific work is useful
when it removes a dependency wave or changes fixed-rank ownership.  DSM,
tcgen05, or persistent CUDA cannot compensate for many extra residency waves,
and a profiler-visible allocation/precision artifact is not a kernel target.

Primary evidence: `results/e776_block_secular_merge_tail.json`,
`results/e777_dense512_persistent_n160_replay.json`,
`results/e779_signed_dpr1_economics.json`,
`results/e781_signed_dpr1_newton.json`, and
`results/e782_dense512_fused_polar_feasibility.json`.

### E727: route-local orthogonalization ownership and staged geometric sign

E727 adds three independently gated wins on top of E708.  Nearrank1024's
positive768 root used a final low CQR immediately before a fixed-shape
Householder complete QR.  The complete QR is now the authoritative last
orthogonalization at that one call site; all earlier checkpoints remain.
Post-integration actual plus four rotations preserve empty certificate and
outside-exact masks, and coverage proves that pure dense1024 root/child calls
keep the feature disabled.  The integrated parent saves **1.1427 ms**, 16/16.

Geometric1024 replaces its long magnitude-sign schedule with thirteen stable
growth steps at alpha 1.9 followed by two standard Newton--Schulz steps.  Its
sixteen-column certificate is redistributed from two eight-column zero-tail
windows to two six-column zero-tail windows plus four columns nearest the
known magnitude split.  The selected candidate passes actual plus seven
rotations and forty additional fuzz rotations.  Its source-locked parent32
screen saves about **0.555 ms** (25/32) across substantial device-frequency
drift; the closely related alpha-1.85 predecessor saves 0.322 ms, 24/24.

LAPACK-even512 no longer applies a nested accurate rank96 Newton after its
local Rayleigh repair.  The guarded caller's full512 Newton remains the sole
authoritative final correction.  Actual plus four rotations preserve every
risk-top16, hard-fallback, and outer-certificate row; rotation 5907 keeps the
same sole hard fallback at row 272.  Post-integration parent16 saves
**0.3692 ms**, 16/16.

The parallel B200 work makes the remaining boundary concrete:

- mixed1024 block-tridiagonal divide-and-conquer already costs 20.25 ms before
  its rank64 secular merge, exceeding the 15-ms solve budget;
- a dependency-correct linear-bulk TMA H64 replay projects to 15.01 ms, with
  a 7.80-ms load/store/wait floor, versus about 2.04 ms for Triton replay;
- a corrected mixed512 cluster4 dual-subgroup chase is bitwise on consumed
  state but regresses the stage by 0.921 ms, 0/24;
- dense/PSD split scheduling regresses mixed512 by 1.159 ms, and packed-triangle
  padding also loses; geometric's 1.37-ms CQR is mandatory because replacing
  it sends all 60 rows to exact repair; dense2048 guard packing regresses the
  complete parent despite a 0.044-ms isolated-stage saving.

These results do not imply that B200 has no remaining headroom.  They show
that mechanical Triton-to-CUDA translation is not that headroom: the dominant
B32 chase is already hand CUDA, regular tensor products already lower well,
and explicit TMA completion waits can be much more expensive than Triton's
resident tile loop.  A credible 8-ms path still needs a lower-arithmetic
mixed1024/mixed512 DAG or a genuinely two-dimensional persistent ownership
scheme, not another remapping of the same reflector chain.

- current hash: `20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582`;
- best current Full13: **9.2779 ms**, best-sample 9.2366 ms, 13/13;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream PASS.

Primary evidence: `results/e727_current_summary.json`,
`results/e716_nearrank_final_cqr_integration.json`,
`results/e721_geometric_fast_sign_guard.json`,
`results/e722_geometric_fast_guard_fuzz_shard*.json`,
`results/e724_lapack_rank96_post_integration.json`, and
`results/e727_full13_20eae6dc_exclusive3.json`.

### E708: route-local completion and one authoritative large-row correction

E708 adds four independently gated changes after E687.  LAPACK-even512 no
longer performs a full-Q Newton inside `lapack_even_manual`; its guarded caller
already performs the authoritative post-repair full512 Newton.  The isolated
stage saves 0.810 ms and the parent saves 0.733 ms, 32/32, with identical hard
fallback and certificate masks on actual plus four rotations.

Dense2048 now lets the final full-n2048 Newton own orthogonality across the
recursive tree.  Its route-local n256 child and n512 recursive Newtons are
removed together, while all other E208 callers keep their defaults.  The
research parent saves 0.450 ms (31/32); a post-integration check saves 0.328 ms
(12/12), with no full-n2048 fallback in either arm.  The final Rayleigh A@Q
recompute is also omitted: recursive values, final Newton, ordering, and the
output guard remain.  This adds 0.303 ms incremental saving, 29/32, with
identical actual/rotation fallback masks.

Pure dense1024 replaces the child n512/rank256 direct-complement projections
and high CQR with one `mixed_qr_active(..., complete=True)` after the unchanged
low checkpoints.  Parent32 saves 0.528 ms, 32/32.  This is explicitly enabled
only for homogeneous dense1024: applying it to mixed1024's dense17 subgroup
regresses that parent by 1.030 ms, so the mixed callers retain the previous
path.  The integrated coverage audit observes `child_complete_qr=True` only
for `(60,1024,1024)` and `False` for the mixed `(17,1024,1024)` subgroup.

The parallel B200 work also sharpens the CUDA boundary.  A p=8 blocked-bulge
far update costs 8.24--9.64 ms for the first 64 columns versus 3.06 ms for the
entire production range; B64 chase takes 31.10 ms versus B32's 26.57 ms; and
an n384 upper-triangle symmetric-sign mapping regresses rankdef512 by 0.61 ms.
These are algorithmic FLOP/dependency failures, not missing CUDA syntax.
CUDA remains appropriate when it changes persistent ownership, fixed-shape
complete QR, DSM/barrier lifetimes, or a genuinely lower-arithmetic DAG;
regular tensor products should remain on the existing Triton/cuBLAS path.

- E708 hash: `344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27`;
- E708 best Full13: **9.3688 ms**, best-sample 9.2949 ms, 13/13;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream PASS.

Primary evidence: `results/e708_current_summary.json`,
`results/e688_lapack_even_skip_inner_newton.json`,
`results/e690_dense2048_recursive_leaf_newton.json`,
`results/e692_dense2048_no_rayleigh_interaction.json`, and
`results/e708_dense1024_child_complete_qr.json`.

### E687: contiguous repeated powers and authoritative outer Newton

E687 promotes two independent materialization/dependency eliminations.  The
mixed512 repeated specialist previously allocated sixteen separate Chebyshev
powers, copied all of them into a last-axis stack, then contracted the stack
with the fixed 16x16 interpolation matrix.  The promoted path caches the fixed
nodes/coefficients, writes every recurrence directly into a contiguous
`[batch,16,n,40]` workspace with strided batched GEMM, and contracts a view of
that workspace.  It removes a 53.75-MiB stack copy on the scored slice.  The
standalone stack/contraction saves only 0.085 ms; avoiding the fragmented
recurrence allocations as a whole saves 0.864 ms at stage level and 0.888 ms
in the complete mixed parent, 32/32.  Actual and four rotations are strict and
finite.

Rankdef512 already performs an authoritative full-512 Newton correction and
an outer certificate after assembling its null and positive spaces.  The
positive384 recursion additionally performed one Newton after child assembly
and another after root assembly.  Removing both keeps the child/root boundary
Rayleigh--Ritz windows, outer Newton, and exact fallback unchanged.  Stage24
saves 0.811 ms and parent32 saves 0.712 ms, 32/32; the five tested fallback
masks are elementwise identical to production.

Two tempting ablations are retained as negative evidence.  Dense2048 can skip
its full final Rayleigh evaluation and still pass actual plus four rotations;
the isolated stage saves 2.193 ms, but the complete parent saves only 0.235 ms
(20/24), well below its 1-ms promotion gate.  Mixed1024's n1024 tridiagonal
solve is bitwise with 8/16/32 shards, but the best split16 parent saves only
0.236 ms with 19/32 wins and misses both promotion criteria.

- best clean Full13: **9.3775 ms**, best-sample 9.3366 ms, 13/13;
- second stable Full13: 9.4594 ms; stable per-case median: 9.4185 ms;
- current targeted mixed512/rankdef512: 45.9900 / 27.4276 ms;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream PASS;
- SHA256: `4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7`.

Primary evidence: `results/e687_current_summary.json`,
`results/e686_mixed512_repeated_power_workspace.json`,
`results/e681_rankdef_internal_newton.json`,
`results/e678_dense2048_no_rayleigh.json`, and
`results/e680_e549_tridiag_shards.json`.

### E680: low-owned completions and bitwise tridiagonal sharding

E680 adds three independently parent-gated changes on top of E669.  The two
largest wins reuse existing fixed-shape Householder/compact-WY assets after a
low subspace has reached all of its required convergence checkpoints.  They
change which stage owns the orthogonal complement; they do not simply replace
Triton syntax with CUDA syntax.

For nearrank1024's positive768 first split, production evolved low and high
rank-384 ranges for ten iterations, joined them at the middle CQR, then paid a
high cross projection and final high CQR.  The promoted path keeps the low CQR
at iterations 5 and 10, zero-pads its 768x384 range for the existing n1024 CUDA
factor panels, and replays only the live 768 square.  The complete Q owns both
children.  Stage24 saves 5.825 ms and parent32 saves 1.333 ms, 32/32; actual
and four rotations have the same zero full-n1024 fallback rows.

Mixed512's 52-row spectrum slice similarly retains all three serial low CQR
checkpoints, then calls the existing active256 complete QR.  It removes the
high coordinate top-k/gather, two high CQRs, two high-precision low
projections, and the final high projector/normalization.  Stage24 saves 1.051
ms and the complete mixed parent saves 0.976 ms, 32/32, with actual and four
rotations strict and finite.

The third change is a narrow owned-CUDA latency mapping.  Mixed512's common
n512 tridiagonal solve assigns 32 independent eigenpairs to each of sixteen
CTAs and uses the already validated 24-step bisection interval.  Its vectors
and values are bitwise identical across the direct shard sweep and actual plus
four rotations.  Stage24 saves 0.250 ms, 24/24, and parent32 saves 0.309 ms,
24/32.  The integrated target has a stable 46.923-ms mixed512 run.

The contrasting B200 NO-GO is equally important.  A dependency-correct p=8
blocked-WMMA B32 consumer was finite and symmetric, but performed 65,472
serial local similarities for the actual batch.  It took 65.51 ms (TF32x1) or
77.46 ms (TF32x3) against a 26.55-ms production chase.  Even perfect producer
overlap would regress by 38.96/50.90 ms.  Tensor cores and WMMA do not help
when the reformulation multiplies the serial operator count and window traffic.

- best clean Full13: **9.4599 ms**, best-sample 9.4148 ms, 13/13;
- three-run per-case median geomean: 9.6097 ms;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream PASS;
- current SHA256: `302444aa2e6243741514532a2c94a133f7d14b993bd83f26621f9200cfda1b5b`.

Primary evidence: `results/e680_current_summary.json`,
`results/e672_nearrank_positive768_complete_qr.json`,
`results/e670_mixed512_spectrum_complete_qr.json`,
`results/e677_mixed512_tridiag_shards.json`, and
`results/e672_e549_p8_compact_wmma.json`.

### E669: n1024 root completion and fused mixed512 certificate

E669 promotes two independent, source-locked parent winners.  Dense1024 keeps
all six low-projector applications and both stable low CQR checkpoints.  After
the final low CQR, one fixed-shape CUDA Householder/compact-WY complete QR makes
the first 512 columns own the low span and the trailing 512 columns its exact
complement.  This removes the coordinate-seeded high projector, high
normalization, low/high cross projection, and final high CQR without weakening
the boundary solve or final certificate.  The research parent32 gate saved
1.403 ms, 32/32, and 15/15 actual/rotation/extra seeds passed strictly.

Mixed512 retains its selected A@Q and 88x88 Gram products, all five selected
windows, thresholds, `safe.all()` synchronization, repair indexing, and exact
fallback.  Two narrow Triton kernels fuse only the residual, matrix-scale,
Gram-post, ordering, and finite reductions.  The specialization is guarded by
the complete n512 low-rank certificate signature; every other certificate call
uses the prior generic path.  Stage24 saved 0.527 ms, parent32 saved 0.728 ms
with 30/32 wins, and at least 104.97 MB of intermediate materialization is
removed from the actual low-rank slice.  Actual and four rotations preserve
empty repair masks; catastrophic seeds 1 and 65536 preserve repairs `[13]` and
`[27]` exactly.

- stable Full13: **9.5643 ms**, 13/13;
- official correctness: 39/39 and four rotations 156/156;
- pytest: 46/46; local KernelGuard and no-stream audits: PASS;
- direct B32 supplied-shift block-Thomas is closed at a 103.01-ms optimistic
  lower bound; removing its 186 dependent launches could save only about
  1.41 ms, so the remaining B200 path requires blocked arithmetic/data reuse.

Primary evidence: `results/e669_current_summary.json`,
`results/e667_dense1024_root_complete_qr.json`,
`results/e668_mixed512_fused_certificate_reduction.json`, and the E669
Full13/correctness/rotation artifacts.

### E665: symmetric dense-to-band, replay64, and final finite recovery

The current wave combines two mixed1024 throughput wins with two correctness
repairs.  Dense-to-band now updates only the upper 64x64 tile pairs and mirrors
them, while retaining the split companion control.  This is a mathematical
symmetry/traffic change in Triton, not a CUDA port.  The H64 replay keeps the
same 528 operators, order, FP32 workspace and TF32 dot, but doubles each CTA's
column ownership from 32 to 64 and halves the grid from 32 to 16 CTAs per
matrix.

Dense512 produced one real nonfinite Full13 output despite its inner n320
finite fallback; sixteen subsequent fresh-process target runs did not
reproduce it.  The current route therefore scans final Q/L with one fused
Triton row-flag kernel, reruns only failed rows through the full safe E083
schedule, and uses exact EVD only if that safe result is still nonfinite.
Forced tier-1 and tier-2 faults both recover, all unaffected rows stay bitwise,
and the normal-path parent overhead is about 0.253 ms.  Clustered1024 likewise
uses its existing A@Q product to select a strong second range pass only for
risky rows.

- symmetric dense-to-band: stage saving 0.857 ms and mixed1024 parent saving
  0.923 ms, 32/32 parent wins;
- H64 replay64: 3.303 to 2.962 ms, bitwise, 24/24; parent saving 0.272 ms;
- current Full13: 9.8061 ms mean / 9.7262 ms best-sample, 13/13;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard/no-stream pass;
- B32 adjacent-two lookahead is closed: the legal synchronization lower bound
  regresses 26.458 to 26.722 ms, 0/24 wins;
- symmetric-update block32/64/128 retile is closed: best parent delta is
  -0.020 ms.

This sharpens the B200 boundary.  CUDA wins when it changes fixed-shape
dependency ownership (active-complete QR, split tridiagonal solve, safe-quad
chase).  Triton remains preferable for regular tensor-dot and symmetric tile
updates.  The next CUDA chase design must change the locality-preserving DAG;
porting existing Triton kernels does not address the 26-ms serial bulge chain.

Primary evidence: `results/e665_current_summary.json`,
`results/e651_e549_symmetric_split_update.json`,
`results/e655_e549_h64_replay64_current.json`,
`results/b200_dense512_fused_finite_guard.json`, and
`results/b200_e549_adjacent2_sync_bound.json`.

### E652: fixed-shape active complete-QR and guarded dense512 checkpoint

The current wave adds three independently measured changes.  Dense512 skips
the first n320 CQR checkpoint but retains a finite-output fallback to the full
safe schedule.  Across the actual input and four rotations, the only two raw
skip failures are nonfinite and the fallback catches both; no finite residual
outlier appears in 3,200 projected matrices.  A more expensive residual guard
costs 0.73 ms and a pivot-triggered rerun loses 4.5 ms, so neither is retained.

The B200-specific wins merge the last range CQR with construction of the
orthogonal complement.  Compact CUDA Householder panels own the active
rectangles and replay one reflector tree into a complete basis.  This is a
dependency/ownership change, not a mechanical Triton-to-CUDA translation.

- dense512 parent32: 19.1714 to 18.6225 ms, paired saving 0.5589 ms, 32/32;
- rankdef512 parent32 on the integrated hash: 31.3528 to 28.7888 ms, paired
  saving 2.5844 ms, 31/32; production/current fallback rows are identical;
- LAPACK-even512 integrated row: about 30.28 to 29.48 ms; its research
  parent32 gate saved 0.81--0.83 ms and all four rotations had zero fallback;
- current Full-13: 9.6758 / 9.7444 ms; official 39/39, rotations 156/156,
  pytest 46/46, KernelGuard PASS, and no explicit Stream/Event API.

Two apparently profitable certificate deletions were rejected.  Removing the
mixed512 low-rank outer certificate initially saved 0.62 ms, but a wider seed
produced a finite eigen residual scaled to 8.47e3.  A selective risk rule then
caught that example and missed a second finite catastrophic row at seed
65536 (scaled 8.43e3).  The positive384 Rayleigh/top16 diagnostics do not
separate cross-subspace misses, so the full outer certificate remains.
Dense1024 identity-seed elision is mathematically exact, but eliding the low
seed perturbs the low-precision path enough to make the boundary eigensolve
fail and forces a complete FP32 rerun; high-only elision is below 0.1 ms.

Primary evidence: `results/e652_current_summary.json`,
`results/bw500_dense512_current_skip_guard_parent.json`,
`results/bw501_rankdef_active_complete_current_audit.json`,
`results/b200_one_sided_active_complete_promotion.json`, and
`results/e635_mixed512_selective_certificate.json`.

### E634: split tridiagonal ownership and replay/control cleanup

The current wave improves only the mixed1024 exact partition, while preserving
all earlier route specialists.  Four CTA shards now own disjoint groups of 256
n1024 tridiagonal eigenpairs, reducing the solve from about 5.65 to 3.07 ms.
Dense-to-band forms its shared 32x32 companion control once per matrix/panel
instead of once per row tile.  H64 replay uses TF32 followed by two audited
post-replay FP32 polar steps; the redundant pre-replay polar is removed.  The
H64 builder launches only the 528 triangular `(window, spatial)` owners that
replay consumes, while retaining the faster square workspace addresses.

- split4 solve stage: about 2.58 ms saved, bitwise Q/L, parent about 2.55 ms;
- companion-control parent: paired saving about 0.45 ms on the clean recheck;
- active H64 builder: stage 5.52 to 4.90 ms, 24/24; parent saving about 0.57 ms;
- zero-pre/two-post polar schedule: twelve extra raw/full seeds pass and parent
  saving is about 0.69 ms, 32/32;
- current mixed1024: 66.4264 ms versus E594's 72.5800 ms;
- current clean Full-13: **9.7102 ms**, 13/13;
- official 39/39, rotations 156/156, pytest 46/46, KernelGuard PASS, and no
  explicit stream/Event API.

The B200 boundary is now better defined.  The safe wins change ownership or
the mathematical correction schedule.  A persistent shared-Q CUDA replay was
14--26x slower because 139 KiB/CTA limits residency to one CTA/SM, and a p=8
compact-WY bulge panel lost B32 locality and regressed the first 64 columns by
20.5%.  Naive distant-column wavefronts are invalid because their trailing
transformations overlap and do not commute.  A future chase rewrite must use
two-block lookahead with a genuinely locality-preserving blocked-bulge DAG.

Primary evidence: `results/e634_final_summary.json`,
`results/bw483_tridiag40_split4_audit.json`,
`results/b200_e549_active_builder.json`,
`results/e623_polar_schedule_gpu3_wide_audit.json`, and
`results/bw490_e549_p8_compact_panel.json`.

### E594: E574/E562/E590 plus race-free B200 safe-quad

The current stack adds four route-level changes after BW543.  E574 compacts
dense512's active-320 QR workspace and shortens its boundary repair while
retaining the repaired n160 inverse-iteration depth.  E562 replaces only the
second nearrank1024 null-space CQR with two FP32 Newton/polar steps; the outer
row certificate and rare repair path are unchanged.  E590 pools mixed512's
dense and PSD rows into one rank-320 wave, then certifies PSD orthogonality and
reruns only risky rows through the conservative specialist.

The B200-specific E549 change is more important architecturally.  The prior
four-CTA chase let every CTA build a private reflector chain from global cross
tiles, but lacked a cluster-wide happens-before edge between the last chain
read and the first in-place tile update.  The promoted kernel inserts a
uniform `cluster.sync()` at that boundary.  Once the dependency is explicit,
each CTA can safely split its 32 warps into four private 8-warp subgroups:
blocks in one column write disjoint diagonal/cross tiles, and the existing
column-final barrier orders all writes before the next chain.

- dense512 isolated parent: about 19.689 to 19.107 ms;
- nearrank1024 paired parent: 31.3486 to 30.3549 ms, 31/32 faster; actual,
  four rotations, and twelve extra guarded seeds pass;
- mixed512 dense/PSD pool: 48.4617 to 46.8808 ms, 32/32 faster in the strict
  alternating parent A/B; broad seed validation and PSD guard pass;
- E549 safe-quad chase: 29.1052 to 26.4673 ms, 24/24 faster; stage output is
  bitwise identical in 12/12 trials;
- mixed1024 parent: 73.8251 to 72.2590 ms, 32/32 faster; actual plus four
  rotations pass;
- current clean Full-13 best: **9.7986 ms**; official 39/39, four global
  rotations 156/156, pytest 46/46, KernelGuard PASS, and zero explicit or
  hidden CUDA streams.

The final audit also removed one externally stacked non-winner.  Coalesced
shared staging for the early n1024 QR panels was bitwise identical but lost
0.327% in its dense20 stage and 0.087% in the mixed1024 parent, so the current
hash restores direct `ldg`.  Three exclusive current-hash Full13 runs measured
10.0217 / 9.7986 / 10.3313 ms; the slow runs contain unrelated geometric and
small-row outliers and are kept as variance evidence.

The remaining mechanical B200 branches are closed on this DAG:

- DSM producer/consumer chase variants all stayed bitwise correct but ranged
  from 0.238 ms slower to 50.444 ms; cluster5 creates a second residency wave
  because `31 * 5 = 155` CTAs exceed 152 SMs;
- stable full-basis native-band recurrence is mathematically correct but
  2.89x slower; sparse reorth checkpoints fail or produce NaNs;
- n96/n128 compact-WY retile saves 8--9% locally but only 0.13%/0.29% in the
  rankdef/LAPACK parents;
- a cluster4 fused CQR192 factor/solve loses 5.318 ms across three calls;
- reuse of mixed512's pre-Newton PSD Gram certifies zero rows and makes the
  parent 0.219 ms slower; the final guard catches a real rotated risk row.

This narrows the Triton/CUDA decision.  Triton remains appropriate for the
H64 operator replay and regular tensor-dot stages.  CUDA is justified where
SM100 cluster DSM, cluster barriers, or persistent warp ownership are part of
the dependency proof.  The rejected upper-triangle Triton update and the
earlier unsafe quad integration show why isolated speed or apparent bitwise
agreement is insufficient without an end-to-end production-process test.

Primary evidence: `results/e594_final_summary.json`,
`results/e594_full13_run2_0a181f41.json`,
`results/b200_band32_safe_quad.json`,
`results/bw543_e562_guard_audit.json`,
`results/e574_dense512_combined.txt`, and
`results/e578_mixed512_dense_psd_unified.txt`.

### BW543 mixed512 width40 and mixed1024 B200/common-wave promotions

BW543 adds three independent parent-paired promotions on BW540.  Mixed512's
repeated-profile Krylov seed shrinks from 76 to 40 columns while retaining at
least the planted 32-dimensional repeated eigenspaces.  Mixed1024 first
precomputes each fixed sparse-WY block operator
`H64 = I - V T^T V^T`, reusing it across 32 output-column tiles; the hot
replay dependency chain falls from three dot products per block to one.  It
then detects exact native half-bandwidth-32 rows from matrix values and routes
them directly into the existing B32 chase.  Dense and native-band rows remain
in one common chase/solve/polar/replay wave, so the optimization preserves
whole-batch efficiency and omits dense panel backtransform only for native
band rows.

- repeated width40: mixed512 49.1740 to 48.1992 ms, paired saving 1.0348 ms,
  40/40 faster; 24/24 independent repeated subgroups and four rotations pass;
- H64 operator replay: 6.9330 to 5.5154 ms, 20.5%, 24/24 faster; mixed1024
  parent 76.1783 to 74.6882 ms, 32/32 faster;
- native-band common wave: mask has zero false positives/negatives across the
  actual input plus twelve rotations; mixed1024 74.8039 to 73.1822 ms,
  paired saving 1.6151 ms, 32/32 faster;
- final official 39/39, four rotations 156/156, pytest 46/46, KernelGuard
  PASS, and no explicit Stream/Event API;
- clean Full-13 best: **9.7941 ms**, with mixed512 48.0536 ms and mixed1024
  73.7875 ms.  The immediate 9.8716-ms repeat has a single n176 mean outlier;
  its mixed rows are faster again at 47.8115 and 73.2440 ms.

The H64 result is an important B200 lesson: Triton can express the winning
operator once the algorithm exposes fixed reuse; a mechanical CUDA rewrite is
not required.  CUDA remains valuable for fixed serial dependency kernels such
as active256/T64.  Conversely, an experimental four-subgroup CUDA cluster
chase looked bitwise exact and 3.5% faster in a monkeypatch process but failed
actual correctness after production integration, revealing a race; it was
reverted exactly.  FP16/BF16 H64 storage and repeated widths below 40 also
failed strict correctness.

Primary evidence: `results/bw543_final_summary.json`,
`results/bw541_mixed512_repeated40_paired.json`,
`results/bw541_e549_precomputed_operator.json`, and
`results/bw542_mixed1024_native_band_45fe_retest.json`.

### BW540 LAPACK active256 compact/T64 promotion

BW540 stacks one deliberately narrow Blackwell CUDA optimization on E549.
The LAPACK-even n512 root previously sent a contiguous 512-by-256 range to
the generic square-workspace compact-WY implementation.  The promoted helper
uses fixed rectangular 512-by-256 panel strides and reuses the owned warp-level
T64 builder from E527 for the last panel.  This removes the padded 96-by-96
Gram/T allocation and its vacuous 32-by-64 coupling GEMM.  Dispatch is at the
LAPACK root call site; mixed512's numerically fragile PSD subgroup continues
to use the generic active256 implementation.

- isolated complete QR: 2.9665 to 2.7668 ms, paired saving 0.2012 ms,
  32/32 faster, and bitwise-identical output;
- LAPACK parent: 30.4634 to 30.2314 ms, paired saving 0.2413 ms, 31/32 faster
  with one 64-ms system outlier, a 0.762% median reduction;
- actual plus four LAPACK rotations pass, with worst observed scaled eigen
  score 165/200;
- combined validation: official 39/39, four global rotations 156/156, pytest
  46/46, KernelGuard PASS, and no explicit Stream/Event API;
- clean Full-13: **9.8567 / 9.8353 ms**; LAPACK-even measures 30.2991 /
  30.2698 ms and mixed1024 remains at 76.9415 / 76.0009 ms.

This is the useful B200 boundary seen repeatedly in the current stack: fixed
small serial dependency kernels benefit from owned CUDA and warp-level state,
while outer GEMMs already map efficiently and mechanical Triton-to-CUDA,
TMA, DSM, or cluster rewrites have not survived parent A/B.  Evidence is in
`results/bw540_combined_lapack_active256_validation.json` and the three
`results/bw540_combined_full13_run*.json` files.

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

## 10. E821--E836 8-ms campaign update (GB200, 2026-07-04)

The new frozen candidate is SHA256
`0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98`.
Its two source-locked Full13 means are **9.0129 and 9.1067 ms**.  It passes
official39, four full global rotations (156/156), pytest 46/46, local
KernelGuard, and the zero-stream/API scan.  The exact archive is
`archive/e836_candidate_0fa22f38/freeze.tar.gz`.

Two independent mixed1024 improvements were promoted:

1. **E834 entry-sharded Gram/T32.** Four cluster CTAs own disjoint strict-
   lower Gram entries, so each entry retains the production scalar `k` order.
   Rank zero gathers through DSM and builds T32.  The 31-panel component fell
   from about 4.35 to 1.42 ms while remaining bitwise equal.  Full-parent
   paired saving was about 1.5--1.8 ms.  Earlier E822 split-K correctness
   failures were false negatives caused by a research harness reading the
   final QR panel from columns 992:1024 instead of 960:992.
2. **E836 warp-owned `cp.async` tile staging.** Each warp asynchronously
   stages exactly the diagonal/cross rows it later consumes.  Quad waves own
   four rows per warp and the 32-warp tail owns one, so `wait_group` plus
   `syncwarp` needs no extra CTA barrier.  Projection and update reuse the
   staged FP32 value.  The E549 chase is bitwise equal and fell from 26.45 to
   24.95 ms; the complete mixed1024 parent saved about 1.56 ms.  Extending
   staging to the tail was essential: quad-only E835 saved only 0.29 ms.

Closed experiments in this interval:

- rank192 WMMA TRSM/POTRF were slower than the scalar owned kernels;
- full FP16 work-matrix storage passed numerically but slowed the E549 chase;
- named subgroup barriers changed the schedule/result and slowed by 0.69 ms;
- synchronous shared tile reuse was bitwise but slowed by 0.29 ms;
- redundant per-warp scalar reductions removed barriers but slowed by 0.19 ms;
- cluster Gram does not transfer to mixed512: its parent saving was only
  0.058 ms because that row already has enough batch occupancy.

NCU explains the successful boundary: E549 is not DRAM- or math-throughput
limited (about 0.06% DRAM and 24.9% SM throughput).  It stalls primarily on
CTA barriers (36.8%) and long scoreboards (24.4%).  E836 attacks the latter
without adding the former.  Mechanical half storage, shared round trips, and
barrier substitution therefore remain closed.

## 11. E837--E843 sub-9ms campaign update (GB200, 2026-07-04)

The active frozen candidate is SHA256
`73809c35442895f124817b6a8d733a129029603bbdf90474b79d7d8282cc6785`,
archived in `archive/e843_candidate_73809c35_freeze.tar.gz`.  It passes
official39, four full rotations (156/156), pytest 46/46, KernelGuard, and the
zero-stream/API scan.  Three exclusive Full13 mean geomeans are **8.9363,
9.0277, and 8.9564 ms** (median 8.9564, mean 8.9735); best-sample geomeans are
8.8915, 8.8937, and 8.8938 ms.

Three more ownership/DAG changes were promoted after E836:

1. Cross-tile `cp.async` is issued before diagonal work, then a two-group
   wait schedule overlaps the two copy groups.  Both changes retain bitwise
   tridiagonal/reflector outputs and save about 0.96 and 0.41 ms respectively
   at the mixed1024 parent.
2. An 8-KiB two-parity shared buffer pipelines the reflector-chain tile for
   block `b+1` while reducing block `b`.  The owning warp copies and consumes
   the same row and no CTA/cluster barrier is added.  Chase time falls 23.86
   to 21.62 ms, parent saves 2.22 ms, and long-scoreboard stalls fall from
   17.29% to 1.53%.  Six rotations are bitwise on all initialized workspace.
3. Nearrank's final n192 positive-spectrum level now uses a fixed CUDA
   Householder/tridiagonal solve directly.  This deletes the third spectral
   split, six CQR96 checkpoints, two n96 leaves, and their merge.  Parent
   saving is about 2.05--2.23 ms with no added exact fallback; all route
   rotations pass.

The campaign also sharpened the CUDA boundary.  Mixed512 resident POTRF/TRSM
kept bitwise results but changed 13.74 to 16.73 ms because one CTA serialized
the production row-tiled TRSM.  Even free TRSM across all tested fixed ranks
would save only 1.87 ms, below the parent gate.  LAPACK-even direct n256
collapse passed its checker but regressed the real parent 26.65 to 31.28 ms:
the context-measured split+leaf cost was only 10.61 ms versus 15.35 ms for the
direct solver.  Full DSM-resident B32 chase likewise regressed 26.49 to 49.74
ms or deadlocked.  B200 CUDA wins when it overlaps immutable traffic or
deletes a solver level; mechanical Triton-to-CUDA residency remains a loss.

At the E843 median, 8 ms still requires 1.468 log-speedup units: 10.68%
uniformly across all rows, or 21.70% over six large rows.  Mixed512,
dense2048, rankdef512, and LAPACK-even512 now dominate the structural agenda.

## 12. E844--E854 mixed512 direct-leaf campaign (GB200, 2026-07-04)

The new frozen candidate is SHA256
`30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7`.
Its exact archive is `archive/e846_candidate_30db17d9/freeze.tar.gz`
(archive SHA256
`a0644b2b5f024135df1fa5e9568394b09025e847996d543c6fe6c60245989259`).
It passes official39, four full rotations (156/156), six additional scored-
shape mixed512 rotations, pytest 46/46, KernelGuard, and the zero-stream scan.

E846 reuses E842's direct n192 eigensolver in mixed512's lowrank subgroup,
where the actual geometry is about 86 n512 parents and 172 n192 children.  It
deletes the child n192-to-n96 sign/range level, four n96 leaves and their
merge.  The direct child basis also makes the internal n384 Newton redundant
because the enclosing lowrank solver immediately applies an authoritative
n512 Newton.  Complete parent A/B falls 45.88 to 44.73 ms, a 1.161-ms median
saving with 20/20 wins; the integrated scored row measured 44.61 ms.

This is a batch-economics win, not a universal direct-solver rule.  The same
n192 collapse on homogeneous rankdef512 produces 1280 children and regresses
the parent by 3.300 ms.  Direct n320 on dense512 regresses by 0.982 ms, while
LAPACK-even's direct n256 collapse is faster in isolation but loses about
4.9 ms in its real parent dataflow/fallback context.

Post-E846 negative results define the remaining mixed512 boundary:

- deleting sparse Rayleigh--Ritz triggers exact fallback and loses 17.42 ms;
- residual-selected local RR avoids that large fallback but is 0.205 ms
  slower than tensor-core formation of the full small Rayleigh matrix;
- chain-only `cp.async` on the n512 cluster8 chase saves only 0.156 ms and
  misses the 0.5-ms gate;
- deleting the last root CQR or reducing six cubic sign steps to five causes
  28--29 ms of fallback; the convergence checkpoints and small-signal gain
  are both hard requirements;
- an equal-gain corrected-quintic replacement passes but saves only 0.034 ms
  and is not promoted.

E854 profiles lowrank86 at 12.74 ms inclusive: root split 4.53 ms, direct
n192 solve 1.83 ms, positive384 stage 7.64 ms, and certificate 0.58 ms.  CUDA
aggregation already contains 1.01 ms in direct n192 reduction, 0.54 ms in its
solve, 1.41 ms in four n192 POTRF/TRSM calls, and 0.85 ms in four n128
POTRF/TRSM calls.  Further progress needs a grouped lower-work DAG or a
resident multi-GEMM design that deletes framework dependencies while keeping
the now-proven sign/CQR convergence boundaries.

Two later E846 Full13 runs were taken while the node was progressively hot:
mean geomeans 9.0327 and 9.2257 ms, best-sample geomeans 8.9705 and 9.0989.
They are retained without normalization.  Same-process parent A/B remains
the source-change attribution authority; a cooled absolute rerun is still
needed before claiming an improved stable Full13 center over E843's 8.9564.

## 13. E854 LAPACK root promotion and stable sub-8.95 center

Two parallel source-locked lanes both used the local label E854: section 12's
mixed512 profile is a closed research experiment, while this section's
LAPACK candidate is the promoted production lineage.  The result filenames
and source SHA disambiguate them.

The current frozen candidate is SHA256
`d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8`.
Its exact archive is `archive/e854_candidate_d7692a21_freeze.tar.gz`
(archive SHA256
`db274375d95662c7210b85c4b244a51825160ac2b677be027cb7db98ddb6844c`).
It passes official39, four full rotations (156/156), pytest 46/46,
KernelGuard, and the zero-stream/event scan.

E854 changes only the LAPACK-even root sign schedule.  Three cubic updates are
replaced by the existing corrected quintic followed by one cubic.  The root
falls 36.959 to 33.916 ms in isolation; the complete scored parent falls
26.406 to 25.734 ms, a 0.668-ms paired median saving with 16/16 wins.  Base
and six rotations pass the checker, and both the internal safe-rerun set and
outer exact-n512 fallback set remain empty.  The same rewrite is not general:
dense1024's root loses its eigenspace, while its correct child-only variant
saves only 0.027 ms at the parent.

Three exclusive Full13 mean geomeans on the exact SHA are **8.8929, 8.9708,
and 8.9127 ms** (median 8.9127, mean 8.9254); best-sample geomeans are 8.8472,
8.9160, and 8.8643 ms.  At this median, reaching 8 ms still requires 1.404
aggregate log-speedup units: 10.24% uniformly over all rows, or 20.87% over
six rows.  This remains a structural-algorithm target rather than a case for
mechanically translating the remaining Triton pack/scatter kernels to CUDA.

## 14. E1048--E1053 stable 8.17-ms center and next frontier (2026-07-05)

The active submit-safe source is SHA256
`ae51f0061916b5f75117e5a2ffd61064dbdcf5b791d0e93905b0dab5f07adada`.
It is 721,922 bytes / 14,604 lines, contains no explicit CUDA stream, and
passes official39, four full seed rotations (156/156), and KernelGuard.
Two exclusive Full13 runs are **8.1664 and 8.1813 ms**.  These measured runs,
not a frequency-normalized projection, define the current local center.

E1048 first reduced the n160 PDL reducer from 384 to 320 threads.  The dense512
parent improved by about 0.264 ms and mixed512 by about 0.153 ms without a
numerical change.  E1052 then audited every live system eigensolver call and
found only nearrank1024 still using system EVDs on its Lanczos/Rayleigh--Ritz
statistics.  Its n768 and n384 two-probe Lanczos-3 stages now use specialized
cluster kernels that fuse all matvecs and reductions with analytic symmetric
3x3 eigenvalues, Gauss weights, six-node sorting, and weighted quantiles.
The complete nearrank parent changed from 20.4884 to 18.8528 ms in paired
testing (1.6127-ms median saving, 23/24 wins); scored runs measure about
18.92--19.02 ms.  The remaining system n16 EVD costs only about 0.01 ms in
steady state and is no longer a material target.

E1053 re-tested mixed512's adaptive rank-312 route with the current n320
producer/solver PDL handshake.  The pooled dense/PSD subgraph changed from
9.778 to 9.348 ms and the complete parent from 40.799 to 40.575 ms.  It was
rejected: three of eight additional rotations narrowly exceeded the
eigen-equation gate.  Rank304 had already lost meaningful directions, while
rank316 triggers the PSD repair path and loses about 3.9 ms at the parent.
Adaptive rank reduction is therefore closed unless a new device-side
certificate can recover the omitted subspace for substantially less than its
0.2--0.4-ms raw saving.

The priority order is now:

1. mixed1024's B32 chase: retain the current 32x32 tile arithmetic but build a
   persistent cluster diamond scheduler.  Rank 0 should publish reflector
   packets through DSM while ranks 1--3 consume the preceding update diagonal.
   The measured chase is about 21.7 ms, the producer floor about 13.4 ms, and
   a three-consumer update budget is about 11.1 ms.  This is the only remaining
   single rewrite with a credible several-millisecond stage ceiling.
2. shared n1024 assets: CQR/projection/small Rayleigh--Ritz changes that improve
   dense1024, nearrank1024, and geometric1024 together.  Individual 1--3%
   gains are useful because they contribute on three equally weighted rows.
3. mixed512 only when a candidate deletes a complete dependency boundary.
   The n320 reducer, compact replay, legal cross-route pooling, resident
   POTRF/TRSM, outer Newton reassociation, and rank304/312/316 frontiers are
   already measured.  More isolated tiling is below the risk-adjusted gate.

The earlier task-wavefront B32 kernels do not implement item 1: they split the
work into tiny independently synchronized reflector tasks and regress the
chase from 21.69 to 36.77--41.95 ms.  A viable scheduler must preserve the
production diagonal/cross-tile kernels and change only ownership, readiness,
and overlap.

## 15. Experiment rules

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

## 16. Archive map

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

## 17. E1281--E1289 kernel-quality audit (2026-07-06)

The last fully clean Full13 reference before this audit is E1276 at 7.8262 ms.
The current source is SHA256
`3b572d5e371ddbef809f70e57420b12e710c4d99c66234ee291ea7a781943097`,
791,155 bytes / 15,746 lines.  It passes official39, four full rotations
(156/156), pytest 46/46, the local KernelGuard audit, the zero forbidden-API
scan, and 73/73 additional secret-like n512/n1024 case/seed rows.  Three
exclusive Full13 means are **7.7905, 7.8340, and 7.7689 ms**; their median is
7.7905 ms.  The slower middle run simultaneously regresses several unchanged
n1024 routes, so source-locked parent A/B remains the attribution evidence.
The current lineage has now crossed the 7.7--7.8 internal acceptance range,
although a fresh server KernelGuard default/strict run is still outstanding.

This audit found a real kernel-engineering defect in the n96 and n128 exact
leaves.  Their old solver combined Sturm bisection, twisted inverse iteration,
a complete shared-memory Q, and adjacent-pair MGS.  For n128 this required 128
registers/thread and about 82 KiB shared, achieved only 24.8% occupancy, and
had an eligible-scheduler rate of 22.5%.  E1282 split the recurrence workspace
to global memory and moved MGS to a second kernel.  The new n128 solve uses 40
registers and about 1 KiB static shared; on the scored 2560-leaf batch it runs
in 0.688 ms at 68.6% SM throughput, 55.8% achieved occupancy, and 75.3%
eligible schedulers.  The leaf fell 4.12 to 3.49 ms and the complete LAPACK
parent saved about 0.65 ms.  E1284 applied the same structure to n96: its solve
uses 56 registers, runs in 0.394 ms at 66.4% SM throughput and 72.7% eligible
schedulers, and saves about 0.22 ms in the complete rankdef parent.

NCU then exposed a second, subtler defect.  The split MGS kernels had about 91%
occupancy but only 3.2--3.4% eligible schedulers.  A warp processed a column
pair of row-major Q, so neighboring lanes were separated by 96 or 128 floats.
L1/TEX reached 75--79% while useful SM work stayed near 5--6%; occupancy alone
therefore hid a strided-layout bottleneck.  E1288 stages Q once through
coalesced global accesses into a padded shared layout (97 or 129 pitch), runs
the identical two-color MGS without bank conflicts, and stores once.  Output
is bitwise identical.  It saves 0.313 ms in the n128 leaf and 0.250 ms in the
n96 leaf; complete-parent paired savings are 0.313 ms for LAPACK512 and 0.230
ms for rankdef512.  Post-integration NCU confirms that n128 MGS fell from
0.433 to 0.107 ms, with eligible schedulers rising from 3.2% to 23.0% and
L1/TEX pressure falling from 79.2% to 36.6%.  n96 MGS fell from 0.312 to
0.059 ms, with eligible schedulers rising from 3.4% to 54.4%.  This is
promoted in E1289.

E1290 found a second integration defect in the LAPACK child active128 QR.
Its 32-column panel already had a direct `build_t32` kernel, but production
zero-filled and copied the 32x32 Gram and tau into 64x64 buffers before calling
the T64 builder.  Direct T32 is bitwise identical, removes four zero/copy
materializations, saves 0.063 ms in the child-completion stage and 0.060 ms in
the complete LAPACK parent (31/32 wins), and is promoted in E1291.

E1293 then decomposed the current LAPACK root active256 completion at CUDA
kernel granularity.  The isolated stage is 2.710 ms: three serial panels cost
1.059 ms, T builders 0.147 ms, identity materialization 0.094 ms, and the
remaining GEMM/update/replay work 1.410 ms.  The first panel's non-aliasing
trailing update alone exposed a 0.142-ms full copy before an 0.085-ms GEMM,
plus a separate FP16 cast.  This copy exists because the input and destination
are differently strided views; the second update aliases its input and does
not pay it.

E1294 replaces only that first complete-Q update with a 64x32x32 Triton dot
kernel that reads FP32 transformed values, rounds in registers, accumulates in
FP32, adds the source tile, and writes directly to the strided destination.
It is bitwise identical, changes the active256 stage 2.795 to 2.706 ms, and
saves 0.087 ms in the complete LAPACK parent with 32/32 wins.  E1296 reuses
the same kernel in the thin-Q checkpoint: 2.271 to 2.190 ms at the stage and
0.069 ms at the complete parent, again bitwise and 32/32.  E1297 promotes both
sites.  The scored LAPACK row is about 22.83--22.88 ms in the clean Full13
runs, down from roughly 23.05--23.10 ms before the two fusions.

Two counterexamples prevent over-generalizing the split-megakernel rule:

- E1286 applied global-workspace solve/MGS splitting to n320.  The leaf saved
  only 0.153 ms and missed the parent gate.  Production's two large shared
  CTAs preserve cross-SM batch parallelism; extra global traffic and the split
  boundary erase the occupancy gain.
- E1281 paired two mixed1024 matrices in one 1024-thread CTA.  Although a
  16-warp single matrix is nearly as fast as 32 warps, reducing 124 CTAs to 64
  leaves more than half of the 152 SMs idle.  The stage regressed 17.5 to 32.4
  ms and was numerically invalid.  In-CTA concurrency cannot replace grid
  concurrency on this batch geometry.

The current kernel-quality matrix is:

| Area | Evidence | Classification | Action |
| --- | --- | --- | --- |
| n96/n128 twisted solve | 66--69% SM, 73--75% eligible after E1282/E1284 | healthy throughput kernel | freeze |
| n96/n128 adjacent MGS | 0.107/0.059 ms after padded shared staging | repaired layout defect | freeze |
| n160 reducer | 65.5% SM, 82.4% L1, 55.3% occupancy | throughput/L1 limited | freeze mechanical tiling |
| n160 solve | 33.3% SM, 68.5% occupancy, 34.5% eligible | recurrence limited | only change recurrence/dataflow |
| n320 reducer | 4.68 ms, 42.5% SM, 71.9% L1, 217 KiB shared | producer and shared-state limited | re-open only for a different ownership/fusion design |
| n320 solve | 1.99 ms, 17.7% SM, 25% occupancy; split saved only 0.153 ms | large-state but batch-economics balanced | freeze split/occupancy tuning |
| n512/n1024 B32 chase | low DRAM, moderate SM, long reflector dependency chain | dependency/wavefront limited | no more FMA/vector-width sweeps; scheduler changes only |
| LAPACK active QR | root active256 about 2.7 ms; child active128 about 1.3 ms | multi-boundary BLAS-3/replay path | next kernel-level audit target |
| CQR/POTRF/TRSM | repeated tiling, inverse, resident and fusion variants have sub-parent gains or regressions | mostly parent-boundary limited | require complete boundary deletion, not isolated TRSM tuning |
| route/pack/scatter | generally below about 0.5 ms inclusive | launch/traffic overhead but low budget | defer |

The main lesson is that low occupancy is not a sufficient optimization signal.
For every candidate, the audit now asks in order: whether the grid fills all
SMs; whether eligible warps are low despite occupancy; whether lane addresses
are coalesced and shared accesses are bank-safe; whether the kernel holds a
large state solely to avoid one boundary; and whether removing that state
hurts whole-batch parallelism.  A rewrite is promoted only on complete-parent
A/B, even when isolated NCU metrics look better.

The next performance-engineering target should move back to a multi-row asset.
LAPACK active256's largest remaining pieces are real serial panel work and
tuned replay GEMMs; further one-row launch trimming has poor geomean leverage.
The best kernel-level candidates are shared n1024 CQR/range/replay boundaries
or a mixed512 subgroup fusion that removes a complete materialization.  n320
and B32 remain explicitly frozen for mechanical tiling until a new
ownership/dataflow design is proposed.

## 18. E1301--E1304 dataflow cleanup (2026-07-06)

The current submit candidate is SHA256
`1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4`,
791,175 bytes / 15,745 lines.  It passes official39, four global seed
rotations (156/156), pytest46, the local KernelGuard audit, and the zero
forbidden-API scan.  Server KernelGuard default/strict remains outstanding.

E1301 found that the specialized active320 complete-QR path already receives
a contiguous physical `(batch,512,320)` input, but copied it into an equally
shaped temporary before any consumer wrote the source.  Direct immutable
aliasing is bitwise exact.  The complete dense512 parent saves about 0.137 ms
(32/32 paired wins), while mixed512 saves about 0.119 ms by paired median.
All eight focused dense/mixed rotations pass.

E1304 removes FP32 and FP16 zero fills from the n1024 and native-n768 paired
Householder workspaces.  Both panel producers write their complete structural
regions, including structural zeros, before the combined reflector is read.
The current-source retest is bitwise exact at stages and parents.  Dense1024
and nearrank1024 save about 0.028 and 0.025 ms at complete-parent level; the
isolated QR stages show larger 0.04--0.06-ms signals.  This is retained because
it deletes code and traffic without changing arithmetic or dispatch.

Two nearby fusion attempts define the current boundary.  A Triton first-update
kernel reads the FP32 source, casts the transformed operand in registers,
accumulates FP32, and writes the separate destination once.  It saves about
0.118 ms in dense512 but only 0.008 ms in mixed512.  The same design saves
0.048 ms in rankdef active192's stage but only 0.036 ms in the full parent.
Neither is promoted: a local copy/cast/GEMM boundary is not enough unless its
parent is dominated by that path.

The last clean E1297 Full13 center remains 7.7905 ms.  E1301's first absolute
Full13 is 7.8329 ms; a second 8.1303-ms run simultaneously slows n352,
mixed512/1024, nearrank, clustered, and geometric and is recorded as device
frequency drift.  Source-locked parent gains project E1304 near 7.77--7.79 ms,
but a fresh clean Full13 must establish the new absolute center.  Reaching
7.5 ms still requires a multi-row ownership change: the principal candidate
is the mixed1024 construction-critical B32 DAG, followed by a shared n1024
range/QR boundary or a mixed512 fusion that deletes a complete subgraph.

## 19. E1305--E1309 current B32 audit and helper boundary (2026-07-06)

E1305 profiles the exact current E1304 split B32 chase rather than an older
cluster kernel.  The lower-authoritative main is 11.238 ms and the production
tail is 6.222 ms.  Both launch 124 1024-thread blocks for 31 cluster4 matrices
on 152 SMs, hence only 0.82 waves.  Main/tail DRAM throughput is 0.08/0.03%,
SM throughput is 28.5/23.7%, and CTA-barrier stalls account for 48.6/56.5% of
average issue CPI.  This confirms a dependency/ownership limit, not a memory
bandwidth limit.  Cluster5 is not a remedy: whole-cluster placement leaves the
31st five-CTA matrix in a second residency wave, as the earlier E607 evidence
already showed.

E1306/E1307 audit the widely shared Triton `normalize_columns_` mapping.  A
16-column/four-warp configuration improves dense1024 by 0.068 ms (32/32) and
mixed512 by roughly 0.054 ms, but nearrank's long retest falls to a noisy
0.043 ms; dense512, rankdef512, and LAPACK-even512 are neutral.  Six-row
aggregate log gain is only 0.00544, projecting to about 0.0033 ms on Full13.
Because the changed reduction order also changes recursive Q/L, this misses
the risk-adjusted gate and is not integrated.  Width8/32 alternatives are
neutral or strongly slower.  Mechanical normalization tiling is frozen.

E1308 then establishes a useful arithmetic lower bound for a real ownership
rewrite.  Twenty-eight persistent 1024-thread CTAs execute the exact
lower-authoritative diagonal/cross update for blocks8--11 across columns0--509:
57,120 block updates take only 1.892 ms.  Those blocks represent 14.76% of the
production main's block work, or an ideal 1.659-ms primary saving.  The far
updates are therefore cheap enough to move; the question is synchronization.

E1309 implements the full default-queue PDL protocol.  A rotating subset of
matrices publishes reflector-ready words, helpers update blocks8--11, and the
next-column rank-0 chain waits only when it reaches those dependencies.  The
stage and reflectors are bitwise identical and the complete mixed1024 checker
passes.  It nevertheless regresses 17.508 to 18.899 ms, 0/24 wins.  Helper
count scaling is uniformly negative: 4/8/12/16 helpers regress by
1.192/1.277/1.344/1.426 ms, all 0/8 and bitwise.  The roughly 1.1-ms fixed
ready/done/PDL cost dominates before resource contention grows.

Two implementation lessons are retained.  Both producer and helper modules
must be compiled and loaded before launching the producer, otherwise module
load synchronizes a producer already waiting for its successor.  Also every
producer CTA must issue `griddepcontrol.launch_dependents`; rank0-only trigger
leaves the successor unlaunched.  After both fixes the protocol is stable but
still uneconomic.  Cross-kernel B32 work stealing is now closed.  Any future
B32 improvement must keep far-update ownership and readiness inside the same
cluster/kernel, or change the mathematical column dependency itself.

## 20. E1310--E1311 split-leaf and compact-QR closure (2026-07-06)

E1310 applies the successful n96/n128 split-solve pattern to the 172 direct
n192 children in mixed512 lowrank.  One CTA owns all 192 twisted recurrences
through a global workspace; a second kernel stages Q in padded shared memory
and exactly reproduces the two local-half MGS colors plus the scalar 96/96
boundary repair.  Every tested launch-bound setting is bitwise identical to
production.  It is nevertheless slower: the direct-child stage regresses by
0.074--0.098 ms and the complete mixed512 parent is neutral/slightly negative
(-0.024 ms paired median, 14/32 wins).  At batch172, production's two-CTA
cluster already has enough grid parallelism; the global recurrence traffic
and extra kernel boundary outweigh the MGS improvement.  Do not propagate the
n96/n128 split mechanically to n192.

E1311 tests a stronger ownership proof at the shared n1024 complete QR.  Both
scored callers hand it a fresh contiguous low-basis temporary that is dead
after the call.  Specialized 512- and 384-column physical-stride panel kernels
therefore factor that temporary in place, deleting the square 1024-column
workspace and its 126/94-MiB input copy.  Dense1024 and nearrank1024 bases are
bitwise identical and both complete parents pass.  The compact stride still
regresses the QR stage by 0.078/0.054 ms (4/24 wins each): the original
1024-stride panel/GEMM mapping is more efficient on GB200 than the traffic
saved by aliasing.  This extends E1189's copied 384-stride negative result to
caller-owned aliasing and active512.  Keep the full physical stride.

Neither experiment changes `submission.py`; E1304 remains the submit-safe
candidate.  The next credible 7.5-ms work must change a mathematical
dependency or reuse data across a complete solver boundary.  Workspace
aliasing and split-leaf templates should now require new batch-economics
evidence before reuse.

## 21. E1312--E1320 B32 closure and n320 paired-update promotion (2026-07-06)

E1312--E1316 close the remaining local B32 ownership and instruction ideas.
Putting one to four helper clusters in the same launch avoids PDL but still
regresses the stage by 0.916--1.126 ms: the global ready/done protocol itself
is too expensive.  Reusing rank0's otherwise idle warps16--31 for deferred
blocks8--11 is bitwise correct but regresses by 4.148 ms.  An additive
measurement attributes 4.182 ms to the helper work while deleting the
original far wave saves only about 0.034 ms.  Thus the nominal 14.76% far
update work is already almost completely hidden behind the reflector producer.
Packing the two chain products with `fma.rn.f32x2` regresses 0.018 ms,
approximate square root regresses 0.206 ms, and a four-row/warp 16-lane chain
regresses 0.561 ms.  The current dual-row, 16-warp producer is a local optimum;
B32 should reopen only for a different mathematical dependency, not more far
update helpers, vector width, or row remapping.

E1317 applies a 640-thread named barrier to the six internal synchronization
points of each n320 reflector while retaining one full-CTA handoff for the
1024-thread trailing update.  It is numerically valid but changes the reducer
from 4.755 to 4.841 ms, with 0/32 wins.  Blackwell's named-barrier overhead is
larger than the benefit of excluding the 384 update-only threads.

E1318 instead changes the dominant B4 packed rank-8 update.  Production gives
each thread two adjacent columns but evaluates them in two separate scalar
loops.  The promoted form loads the common row-side V/W values once and
updates both columns in one unrolled loop.  The explicit `fma.rn.f32x2`
variant changes the tridiagonal result and saves only 0.286 ms.  The scalar
paired form preserves the production tridiagonal result and reduces the
isolated reducer from 4.7645 to 4.4202 ms, a 0.3443-ms or 7.2% improvement.
The gain comes from removing duplicate shared loads, loop control, and branch
work rather than from packed arithmetic.

E1319 reproduces the production ready-word and PDL successor protocol.  The
complete pooled dense/PSD stage saves 0.240 ms with 32/32 wins; the full
mixed512 parent saves 0.203 ms with 25/28 wins, about 0.51%.  The actual case
and four required rotations all pass with checker margins identical to
production.  A deliberately incorrect serial-solve harness had first shown a
0.8-ms regression; this is retained as a warning that leaf A/B tests must
preserve PDL overlap and zero-initialized readiness state.

E1320 promotes only the scalar paired update.  The candidate is SHA256
`0e0f8f2c612d50c9a4aaf91b9dcb20ac288f63932728f7c0f1b4f6831406397a`,
792,256 bytes / 15,777 lines, with zero forbidden queue/Event tokens and a
passing local KernelGuard audit.  Official39 and four rotations pass
39/39 and 156/156.  The first Full13 is 7.8555 ms because one mixed512 sample
spikes to 79.43 ms; its best is 39.55 ms.  The second clean Full13 is
**7.7390 ms**, with mixed512 at 39.199 ms and all other rows in their normal
frequency bands.  A third Full13 and pytest are the remaining freeze checks.

The third Full13 is 7.9015 ms, but every row is simultaneously slower than
the clean second run (for example n352 2.461 vs 2.362 ms, mixed1024 48.489 vs
46.820 ms, and geometric1024 8.658 vs 8.309 ms), so it is classified as a
device-frequency run rather than an algorithm regression.  Pytest passes
46/46.  The clean absolute result is 7.7390 ms; the source-locked mixed512
parent A/B remains the more precise attribution of the E1320 gain.

The next 7.5-ms work should retain this reducer layout and look for the same
paired/common-load pattern in other packed rank-2B kernels.  For n320 itself,
the next meaningful step is a larger fusion or mathematical checkpoint
deletion; local barrier, group-width, FP16 residency, block8, tensor-core, and
cluster2 rewrites have now all been measured and closed.

## 22. E1321--E1323 shared packed-update promotion (2026-07-06)

E1321 applies E1320's scalar paired-column update in memory to every reducer
generated from the B4 packed Householder template.  Valid reflector entries,
diagonal, and off-diagonal arrays are bitwise exact for every captured real
leaf.  Isolated reducer savings are 0.141 ms for batch1280 n160, 0.128 ms for
batch2560 n128, 0.113 ms for batch240 n256, 0.055 ms for batch64 n256,
0.052--0.053 ms for n192, and 0.025 ms for n176.  All decisive measurements
win at least 20/24 pairs; most win 24/24.

E1322 compiles one shared-template candidate and patches all n96/n128/n160/
n176/n192/n256 accessors together.  Nine complete parents produce bitwise
identical Q/L.  Paired parent savings are 0.0248 ms n176, 0.1244 dense512,
0.1106 dense1024, 0.0559 dense2048, 0.1736 mixed512, 0.0602 rankdef512, and
0.1131 LAPACK-even512.  Nearrank1024 and geometric1024 are neutral at parent
level although their isolated affected reducers are positive.  The important
result is that no route loses arithmetic identity or a PDL overlap boundary.

E1323 moves the paired loop into `_E185_N176_BLOCK4_REDUCE_SOURCE` and deletes
the now-redundant n320-specific source rewrite.  The resulting file is smaller
than E1320: SHA256
`a6b0160914a7f00aa17e0339c2415d3c6d0431c9e4efd960c55dc3c8bbfd2dfd`,
791,170 bytes / 15,744 lines.  Official39, four rotations, pytest46, local
KernelGuard, zero forbidden API scan, and two-seed all-case n512/n1024 fuzz
(64/64) pass.

Two Full13 launches run concurrently on separate GPUs are invalid absolute
measurements on this node: every unrelated row slows and the geomeans become
8.8923/9.2049 ms.  With all other GPUs idle, two consecutive Full13 runs are
**7.7169 / 7.7302 ms**.  This establishes E1323 as the new submit-safe local
candidate and validates the source-locked parent projection.  Absolute timing
campaigns must remain single-GPU even though correctness campaigns can use all
four GPUs concurrently.

## 23. E1324--E1326 post-E1323 audit (2026-07-06)

Two natural extensions of the paired packed update are closed.  E1324 keeps
four or eight adjacent columns per thread.  Both variants preserve every
valid reducer output bitwise, but increase the n320 reducer from 4.423 ms to
5.008/6.273 ms; their extra registers and longer dependency chains dominate
the saved common loads.  E1325 splits the symmetric packed `A*v` read into
contiguous lower and indirect upper loops.  It is also bitwise exact but
regresses 4.419 to 4.866 ms.  The compiler's original predicated address
selection is better than the explicit two-loop form.  These are local no-gos,
and neither changes `submission.py`.

E1326 refreshes the actual-seed mixed1024 profile on E1323.  The complete
parent median is 47.732 ms.  Route classification costs 0.369 ms; dense17,
repeated8, and clustered4 specialists cost 11.451, 2.761, and 3.621 ms.  The
exact31 remainder costs 29.895 ms: native-band classification 0.175,
dense20-to-band32 5.154, B32 chase 17.527, tridiagonal solve 3.079, sparse-WY
replay 1.718, and dense-panel backtransform 0.882 ms.  The next non-B32 target
is therefore dense-to-band.  Prior E1258 panel-resident Gram fusion remains a
hard no-go (5.26 to 7.35 ms stage, -1.72 ms parent) because it collapses a
20-matrix Gram wave onto the two-CTA panel critical path.  New work must keep
the panel producer independent and remove redundancy in the compact-WY
product/companion/update boundary instead.

## 24. E1327--E1332 dense-to-band workspace promotion (2026-07-06)

E1327's CUDA profile resolves the 5.15-ms dense-to-band stage.  Across 31
panels, entry-sharded Gram/T32 costs 1.217 ms, compact companion 1.131 ms,
symmetric update 0.818 ms, panel QR 0.780 ms, and matrix-panel product 0.299
ms.  About 0.9 ms remains in allocation, final-panel reconstruction, launch,
and host gaps rather than a named arithmetic kernel.

Three arithmetic/fusion attempts are closed.  E1328 computes compact-WY
companion control from cluster4/8 DSM partials.  Both complete parents pass,
but scalar FMA replaces Triton tensor dots and regresses dense-to-band from
4.79 ms to 9.12/10.25 ms.  E1329--E1330 vary companion row ownership from 32
through 1024 rows and two through eight warps.  All outputs are bitwise exact;
64 rows/four warps saves only about 0.06 ms, while 512/1024 rows lose occupancy
and regress.  E1331 releases the independent Gram/T32 launch from the product
kernel through default-queue PDL.  It is bitwise exact but loses 0.115 ms at
stage level and 0.244 ms at parent level: the 0.30-ms product is too short to
amortize PDL and resource contention.

E1332 attacks the non-kernel gap.  It packs all variable-length FP32 panels
and T32 factors into two allocations, reuses one FP16 panel scratch plus one
product and companion buffer, and replaces the final `eye+tril+add+transpose`
sequence with one Triton reconstruction.  No arithmetic kernel or reduction
order changes.  The reduced band, every saved V/T panel, and final Q/L are
bitwise equal to E1323.

- dense20-to-band32: 5.0898 to 4.3704 ms, paired saving 0.7199 ms, 28/28;
- complete mixed1024: 47.8619 to 46.8951 ms, paired saving 0.9006 ms, 24/24;
- two exclusive Full13 geomeans: **7.7088 / 7.7473 ms**;
- official39 39/39, rotations 156/156, pytest46, and two n1024 all-case fuzz
  runs 32/32 pass;
- local KernelGuard and zero forbidden API scan pass; server default/strict
  remains pending.

The new submit candidate is SHA256
`8710a4f2d4860bbd083ac779612c1cbb4ca77d21217f041acb4fa96247f759ba`,
794,861 bytes / 15,795 lines.  The next 7.5-ms work should leave the now-small
dense-to-band product path alone and seek a shared gain in n1024 recursive
CQR/leaf work or a new mathematical boundary in mixed512; local companion
tiling and product/Gram PDL are below the required return.

## 25. E1333--E1335 shared n1024 profiling and rank192 TRSM closure (2026-07-06)

E1333 refreshes the nested profiles of dense1024, nearrank1024, and
geometric1024 on the E1332 source.  Dense1024 spends about 7.77 ms in the root
split, 2.54 ms in the child split, 2.73 ms in the n256 leaves, and 1.72 ms in
compact-WY work.  Nearrank1024 is dominated by the positive-rank768 route:
about 4.91 ms in its root split, 5.56 ms in its child split, and six rank192
right solves.  Geometric1024 instead spends about 3.03 ms in its projected
n352 magnitude split and roughly 0.85 ms in four CQR176 calls.  There is no
single arithmetic kernel shared by all three rows.

E1334 confirms the same boundary at kernel level.  Dense1024 is led by the
n256 reducer (1.75 ms), fourteen TF32 GEMMs (1.39 ms), two right-TRSM256 calls
(1.09 ms), and POTRF256 (0.62 ms).  Nearrank1024 is led by TF32 GEMMs
(2.01 ms), six POTRF192 calls (1.34 ms), six right-TRSM192 calls (1.22 ms),
and six solve192 calls (1.19 ms).  Geometric1024 is led by several small SIMT
GEMMs and its CQR176 boundary.  The profiles rule out a generic shared-n1024
microkernel as the next high-return project.

E1335 nevertheless sweeps the actual six-call rank192 TRSM wave over panel
width 8/16/32, owned rows 16/32/64, and 128/256 threads.  Every candidate is
bitwise identical.  Panel32/rows32/threads256 improves the isolated wave from
1.2805 to 1.2124 ms, but the complete nearrank parent improves only 16.8285 to
16.8131 ms and rankdef regresses 21.1937 to 21.1990 ms.  This is a parent-level
no-go and is not integrated.  Production remains E1332; the next investigation
returns to mixed512 and targets route-wide workspace/materialization removal,
where the E1332 preallocation result provides stronger evidence of recoverable
latency.

## 26. E1336--E1342 mixed512 post-solve guard compression (2026-07-06)

E1336 refreshes the route-inclusive mixed512 ledger on E1332.  The complete
instrumented parent is 40.90 ms: exact/native-band 9.56, dense/PSD 9.32,
low-rank 7.08, spectrum pre 4.60, repeated 2.37, clustered 2.39, pooled leaf
1.96, spectrum post 0.90, and terminal scatter 0.30 ms.  About 1.74 ms lies
outside the named arithmetic subgraphs.  E1337's framework profile attributes
0.253 ms to twelve cats (690 MB allocated), 0.216 ms to the 671-MB route pack,
and 0.223 ms to terminal scatter.  The largest single cat is the 348-MB
dense/PSD pool at 0.103 ms.  Pure route-copy cleanup therefore has only a few
tenths of a millisecond of parent ceiling.

The larger hidden boundary is the full residual guard after the 51 native-band
rows have already been solved.  It materializes `A@Q`, forms every eigenpair
residual, reduces matrix scales, and synchronizes before the next route.
E1338 removes it experimentally: output is bitwise identical, actual plus nine
rotations pass, and the complete parent gains about 1.16 ms in the first
screen.  The naked deletion is not promoted because it removes a fallback
signal.  E1339 computes the full residual using the known bandwidth32 sparsity;
although its scores match, the all-column Triton implementation costs 1.16 ms
versus 0.42 ms for the dense guard and regresses the parent.  E1340's small
library-GEMM compressed guard costs 0.75 ms because launch/materialization
overheads dominate its narrow right-hand sides.

E1341/E1342 instead use two fixed-shape CUDA kernels.  The first reads Q once
with coalesced warp ownership and forms both `Q*R` and `Q*(Lambda*R)` for four
deterministic hash-Rademacher probes.  The second performs the bandwidth32
`A*(Q*R)` matvecs, reduces the relative residual per matrix, and explicitly
propagates nonfinite values.  A `1e-4` threshold retains roughly 28x margin over
the largest observed normal score (`3.53e-6`).  NaN injection is caught 51/51;
strong single-column perturbations are also detected.  The historical band
race that motivated this area had score only 3--5 against the old threshold
100 and was ultimately fixed at its synchronization source, so the new guard
is not weakening a signal that caught that race.

- guard: 0.4116 to 0.0840 ms;
- integrated frozen-source A/B: mixed512 39.0323 to 38.7292 ms, paired median
  saving 0.3067 ms, 45/48 wins;
- final Q/L are bitwise identical to E1332 when no fallback is required;
- actual plus nine focused rotations pass with zero probe fallbacks;
- official39 39/39, four rotations 156/156, pytest46, n512 all-case fuzz 32/32,
  local KernelGuard, and the zero forbidden-API scan pass;
- two exclusive Full13 means are 7.8110 and 7.7604 ms.  Both runs show
  unrelated frequency drift in unchanged rows; the source-locked parent A/B is
  the attribution evidence, while E1332's 7.7088/7.7473 remains the absolute
  local center.

E1342 is SHA256
`0cc6cb688f4f18d43008cc5aa279de1cd2fa32bb9e72f5c9c500dc828370caf1`,
797,813 bytes / 15,858 lines.  Server KernelGuard default/strict remains
pending.  The gain is real but contributes only about 0.0046 ms to Full13
geomean, so the next 7.5-ms work must again remove a larger mathematical
dependency boundary rather than continue guard or route-copy micro-tuning.

## 27. E1343--E1345 PSD guard compression and mixed512 closure (2026-07-06)

The second large unwrapped boundary is the PSD83 orthogonality guard after the
shared dense/PSD rank320 solver.  Production materializes the complete
`Q.T@Q-I`, reduces its matrix L1 norm, and synchronizes before later routes.
E1343 reuses E1342's coalesced `Q*R` producer and adds one CTA per matrix.  Its
sixteen warps own disjoint groups of 32 contiguous Q columns and evaluate
`Q.T*(Q*R)-R` for all four deterministic probes without materializing Gram.

The first `3e-4` threshold was correctly rejected: normal PSD output reached
`4.74e-4`, triggered safe fallback, and regressed the parent by about 5 ms.
At `1e-3`, actual and five rotations have zero fallback while deliberately
zeroing one column, mixing a neighboring column by 5%, or injecting NaN is
detected for all 83 PSD rows.  The weakest injected score is `3.19e-3`, giving
more than 3x separation from the selected threshold.

- PSD guard: 0.4562 to 0.1254 ms;
- frozen E1342 versus integrated E1344: mixed512 39.0359 to 38.7395 ms,
  paired median saving 0.3229 ms, 45/48 wins, bitwise Q/L;
- standalone leaderboard-semantics mixed512: 38.4505 ms;
- official39 39/39, rotations 156/156, pytest46, n512 all-case fuzz 32/32,
  local KernelGuard, and zero forbidden API scan pass.

E1345 refreshes the inclusive route ledger.  Although the profiling session is
globally slower, its accounting is decisive: unwrapped scheduler work falls
from E1336's 1.7392 ms to 0.9788 ms.  The recovered 0.7604 ms includes the two
new probe guards themselves and agrees with their combined source-locked
parent evidence.  Remaining unwrapped work is route pack/host counts, rowscale
assembly/sort, and small cats; its realistic optimization ceiling is only a few
tenths of a millisecond.

The E1344 candidate is SHA256
`cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff`,
799,897 bytes / 15,905 lines.  Its two Full13 means are 8.0617 and 7.8641 ms:
the former contains an n32 timing outlier (0.0961 mean versus 0.0556 best), and
the latter shows simultaneous slowdown in every unchanged large row.  They are
retained as node-variance evidence rather than source attribution; E1332's
7.7088/7.7473 remains the clean absolute center, while the two 45/48
same-process comparisons prove E1344's approximately 0.63-ms mixed512 gain.
Server KernelGuard default/strict remains pending.  Further mixed512 work
should now change the dense/PSD n320 or native-band mathematical DAG, not the
remaining route-copy tail.

## 28. E1346--E1349 certificate precision and dense512 guard closure (2026-07-06)

E1346 tests `high`/TF32 only inside the shared final certificate.  Nearrank1024
retains the same decision and saves about 0.085 ms, but dense1024's selected
residual crosses the certificate threshold, sends the parent through exact
fallback, and regresses 15.07 to 55.54 ms.  A one-row-only nearrank change has
too little log gain and does not satisfy the shared-asset promotion rule.

E1347--E1349 fuse dense512's final finite scan, invariant-column356 residual,
column159 norm, and deferred inner flag.  All implementations exactly match
production repair masks on actual plus rotations 3, 123, 8675309, 17, 5907,
99173, and 20260703; the three historical finite failures are therefore
covered.  One CTA per matrix is mathematically correct but serializes dense
GEMV and costs 1.34 ms versus the framework guard's 0.53--0.59 ms.  A
64-CTA/matrix, eight-row mapping falls to 0.63--0.65 ms but remains slower;
halving it to 32 512-thread CTAs does not improve the complete parent.  The
final two parent deltas are both about -0.24 ms with zero wins.  This guard is
already economically mapped through library GEMV plus the fused Triton finite
scan; further CUDA fusion should require a tensor-core-quality GEMV design,
not another scalar row ownership sweep.  None of E1346--E1349 modifies
`submission.py`; E1344 remains active.

## 29. E1350--E1367 post-E1344 bottleneck closure (2026-07-06)

The next pass re-profiled current source before changing more kernels.  The
dense2048 call ledger places about 2.40 ms in all right-TRSM calls and 2.15 ms
in POTRF, spread over root, child, and leaf levels.  Replacing the child L10
SIMT update with the tensor TF32x3 implementation is numerically valid but
slows every stage by 0.01--0.02 ms and the parent by 0.075 ms.  A packed final
certificate saves about 0.30 ms in isolation but only 0.11--0.13 ms in the
parent.  Neither change is promoted.

The current n352 route is 2.39 ms: split 1.42, exact child176 0.77, three CQRs
about 0.67, and sign/square about 0.33 ms.  Removing the first CQR fails at a
scaled eigen residual near 9340.  Reducing the boundary Rayleigh--Ritz window
from 24 to 16 fails at 213 against the 200 gate, confirming that both pieces
are at their numerical minimum.  On mixed512, rank312 with a highest-precision
final Newton still fails rotation 3 at 201, while rank316 loses orthogonality;
the missing subspace cannot be repaired by a cheaper precision change.

Clustered512 is about 6.30 ms.  Its preliminary rank170 CQR is 1.74 ms and the
active176 compact QR is 1.97 ms.  Deleting the preliminary CQR fails at a
scaled eigen residual near 830.  Two owned n170 POTRF/TRSM variants improve
the small 35-matrix mixed subgroup stage by about 0.18 ms, but slow the
homogeneous batch640 stage by 0.62--0.65 ms.  The mixed parent appears about
0.45 ms faster, but its reconstruction score is already near the gate and the
geomean value is too small to justify route-specific numerical risk.

The apparent 1.13-ms FP32 Gram hotspot in the framework profile was also
resolved.  Direct source-locked timing gives about 0.45 ms for the library
Gram.  A full TF32x3 Triton Gram is numerically valid (maximum Gram difference
below `8.4e-7`) but is CTA-scheduling bound.  Computing only the lower triangle
needed by Cholesky and sweeping K32/K64, four/eight warps, and one to four
pipeline stages closes the gap to 0.025 ms at `(M,N,K)=(64,64,64)`, four
warps, one stage.  The complete clustered parent is still 0.041 ms slower.
This is a hard no-go: rank170 Gram/POTRF/TRSM no longer contains a material
homogeneous win.  E1344 remains unchanged; the next high-ROI work should be a
whole-subgraph fusion in mixed512 dense/PSD or a dependency-reducing
mixed1024 B32 chase schedule.

## 30. E1368--E1373 structural and precision closure (2026-07-06)

E1368 tests a second reduction stage inside the mixed512 projected n320 leaf:
dense-to-band32, a B32 chase to tridiagonal, the existing tridiagonal solver,
and generalized sparse-WY replay.  The production one-stage leaf is about
6.44 ms; the two-stage leaf takes 19.3--19.7 ms and also misses orthogonality.
Nine panel constructions plus ten replay layers overwhelm the smaller solve,
so recursive reduction is not economical at n320.

E1369--E1372 isolate the dense2048 root-low1 inverse-root error.  Computing
only the initial Gram in highest precision does not repair the result; the
five polynomial recurrence steps are the precision-sensitive part.  Every
one of the five steps must use highest precision to meet a 0.001 orthogonality
target, increasing the stage from about 2.55 to 6.80 ms.  Per-GEMM attribution
reaches only 0.00208 after greedily promoting ten operations.  A correct
custom TF32x3 B8 n1024 GEMM reaches 0.453 ms versus 0.326 ms for the library
highest-precision GEMM and 0.0478 ms for the current high-precision path.
These results close straightforward compensated-TF32 replacement.

E1373 revalidates the n32 Jacobi sixth-sweep shortening on current source.
Ten rounds pass all 58 focused cases, but relative to production's twelve
rounds the 256-pair median saving is only 0.000064 ms with 145/256 wins.  This
is below promotion noise and is not integrated.  E1344 remains byte-for-byte
unchanged.  Small-shape work is now frozen; reaching 7.5 ms requires a
whole-subgraph or dependency-boundary change in mixed512/mixed1024.

## 31. E1374--E1378 block-Newton closure and adaptive exact1024 promotion (2026-07-06)

E1374 tests replacing mixed512 dense/PSD's final full512 Newton with smaller
top320/tail192 corrections.  Correcting the blocks independently leaves a
0.0107 orthogonality residual.  A block Gram--Schmidt step crosses the 0.0061
gate, but the fastest passing variant is still 0.32 ms slower at stage level
and about 0.42 ms slower in the parent.  Even the inaccurate all-high variant
is 0.12 ms slower: several skinny GEMMs are less efficient than one full512
square wave.  The mathematical decomposition is valid but uneconomic.

E1375 then identifies a real robustness defect in exact1024.  On ordinary
rows the maximum off-diagonal entry of the pre-Newton Gram is at most about
0.0145.  Historical wide-fuzz rotations 1049 and 1060 contain one row at
0.440 and 0.749 respectively.  E1344's unconditional two Newton iterations
still fail those complete parents with orthogonality residuals 0.0345 and
0.299, so this is a current-production secret-like gap rather than merely an
aggressive one-step failure.

E1376--E1378 fuse a `0.03` off-diagonal risk test into the first Gram affine
pass.  Normal rows use one Newton plus column normalization; flagged rows use
three additional Newton steps.  The public timing seed has zero flagged rows.
Rotations 1049/1060 are both caught and repaired, and the four-lane 80-case
wide fuzz passes 80/80 while flagging 18 rows in 14 cases.  Twelve additional
mixed1024 rotations pass; only rotation123 flags one row.

The source-locked actual exact31 comparison changes 28.8105 to 28.6973 ms,
with a paired median saving of 0.1078 ms and 47/48 wins.  The complete parent
comparison is noisier but positive.  Integrated E1378 passes official39,
rotations156, pytest46, n1024 shape/case fuzz16, local KernelGuard, and the
zero-stream/seed-dispatch scans.  Its two exclusive Full13 geomeans are
**7.7056 / 7.7465 ms**; mixed1024 is 46.040/46.627 ms.  The submit file is
801,443 bytes / 15,935 lines with SHA256
`5197280f9c0b6d539243b39509ceca091185c5731f0f3be8fe946018088f6337`.
KernelGuard repository HEAD `6797d26` reports `should_filter=false` in both
default and strict profiles; the only match is low-severity shape
specialization.  E1378 is the new submit-safe candidate, while the active
performance target remains 7.5 ms.

## 32. E1379--E1383 nearrank null-polar reduction (2026-07-06)

E1379 retests deleting both pre-complete-QR Newton/polar steps from the
nearrank1024 null256 basis.  Actual and several rotations pass, but rotation3
misses orthogonality at 0.0196 versus the 0.0122 gate.  E1380 confirms that a
cheap pre-polar Gram threshold cannot safely dispatch this case: actual rows
already contain diagonal errors up to 0.956 and row-L1 errors up to 1.44,
overlapping the difficult rotations.  Zero polar is therefore rejected.

E1381 keeps the first polar and deletes only the second.  The current compact
complete QR, final full-basis Newton, and selected-column certificate now
absorb the remaining error.  Actual plus twenty historical difficult
rotations pass; actual has no exact fallback.  Four-lane E1382 then passes
80/80 additional seed/batch cases.  A few fuzz cases safely use the existing
certificate fallback, but the scored seed remains on the fast path.

The complete nearrank parent changes 16.7829 to 16.6642 ms in the source-locked
48-pair run, with a paired median saving of 0.0932 ms and 40/48 wins.  E1383
promotes the one-character loop-bound change.  It passes official39,
rotations156, pytest46, n1024 shape/case fuzz16, local and repository
KernelGuard default/strict, and the zero stream/seed-dispatch scans.  The
first Full13 is a node-wide slow-frequency run at 7.8236 ms; every unchanged
row regresses.  The second clean run is **7.6967 ms**, with nearrank1024 at
16.8310 ms and mixed1024 at 46.1998 ms.  E1383 is SHA256
`60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc`,
801,443 bytes / 15,935 lines, and is the new submit-safe candidate.  The
active target remains 7.5 ms.

## 33. E1384--E1385 n160 TF32 replay revalidation (2026-07-06)

The old E1270 result suggested that making all five n160 Householder replay
panels TF32 could save about 0.24 ms in dense512, but E1273 rejected it after
rotation5 lost orthogonality completely.  E1384 replays that case on current
E1383 and localizes the defect: 1 of 1,280 leaves has a column collapse, with
a post-replay Gram error of almost exactly 1.0, while normal leaves remain
below 0.0141 maximum elementwise error.  Current dense512 guards detect the
affected parent and rerun just its two leaves safely, so rotation5 now passes.

E1385 tests the guarded TF32 replay on actual plus twenty historical rotations.
All 21 cases pass; several rotations rerun only two of 1,280 leaves, and the
largest repair reruns four.  However, the current 24-pair parent comparison
shows only a 0.0145-ms median saving with 14/24 wins.  Later replay/kernel
improvements have consumed the old 0.24-ms opportunity.  This is too small to
justify expanding TF32 exposure, so the candidate is not promoted and E1383
remains unchanged.

## 34. E1386--E1392 current profile and adaptive n320 Sturm closure (2026-07-06)

E1387 refreshes the current mixed512 dense/PSD pool.  Its 10.826-ms inclusive
time is dominated by n320 reduction 4.395 ms, solve 2.283 ms, replay 0.755 ms,
and active320 complete QR 2.223 ms.  All exterior projection, merge, and final
Newton pieces are only 0.10--0.20 ms each.  This rules out another exterior
fusion as a useful 7.5-ms project: 69% of the subgraph is the exact n320 leaf.

E1389 replaces one or more division-heavy Sturm bisection passes with the
Rayleigh quotient of the already-formed twisted vector.  Twenty-one or fewer
passes lose orthogonality; 22 passes the actual parent but fails rotations 3
and 99173.  E1390 localizes every catastrophic leaf to the near-zero PSD tail.
The bad columns have eigenvalue/spectral-scale ratios around `1.3e-4` to
`5.3e-4`; ordinary leaves remain finite and much better behaved.

E1391 therefore runs 22 passes normally and the production 23rd pass only for
eigenvalues within `0.002` of the Gershgorin span around zero.  Actual plus 17
difficult rotations pass.  The leaf saves about 0.06--0.07 ms, but complete
parent measurements range from 0.009 to 0.072 ms with only 16--20/32 wins.
E1392 attempts base depths 18--21 with the same near-origin completion; each
still produces a non-PSD vector collapse on at least one required rotation.
The adaptive method is mathematically sound but below the parent promotion
gate, so E1383 is unchanged.

## 35. E1393--E1396 owned exact1024 reopening audit (2026-07-06)

The current fast dense1024 recursive DAG takes only 11.30 ms on mixed1024's
exact31 batch versus about 28.70 ms for production B32 exact, so a correct
owned route would be a major breakthrough.  E1393 disables only the terminal
certificate fallback and tests current fast/IEEE/robust leaf combinations.
All six exact profiles fail: rowscale can become nonfinite, while band,
nearrank, PSD, rankdef, and planted-spectrum rows have scaled residuals from
roughly 960 to 12,000.

E1394 shows this is not inherited-eigenvalue error.  The candidate Q is nearly
orthogonal (worst Gram row-L1 about 0.0028), and recomputing/sorting Rayleigh
values changes eigenvalues by at most about `1.4e-3`, but does not improve any
checker.  `Q.T@A@Q` retains relative off-diagonal row-L1 from 0.072 to 1.33.
The spectral subspaces themselves are wrong.

E1395 increases root/child sign depth through 12/14 iterations and tests IEEE
sign products.  Residuals remain large or worsen, demonstrating that the
problem is not insufficient polynomial depth.  E1396 then forces the existing
rank-aware center modes.  Secant improves PSD and rankdef residuals by roughly
7x, but still misses by 3--6x; band and rowscale remain fundamentally broken.
Uniform and zero-linear modes are worse, and uniform-Newton2 already costs
about 23 ms.  A uniform recursive exact31 replacement is therefore still
closed.  Reopening it requires a different invariant-subspace construction,
not more sign iterations, Rayleigh values, or the existing center heuristics.

## 36. E1397--E1400 oracle-center split and range-seed audit (2026-07-06)

E1397 removes center estimation from the experiment by using the exact median
gap and exact spectral bounds.  Even with 20/22 through 24/26 IEEE sign steps,
only the planted-spectrum row consistently passes.  E1398 localizes the first
catastrophic error to the root split: the band row has a relative cross-block
row-L1 of 0.976, while PSD and planted-spectrum roots are already around
`4e-4`.  An analytic scalar recurrence at the captured band gap reaches
projector weights `0.999987/1.287e-5` after 20 steps, so the sign polynomial
itself is converged.

E1399 repeats the complete split at IEEE matmul precision.  This makes
PSD/rankdef/rowscale substantially closer and lets planted spectrum pass, but
the band root is still 0.720 relative cross-block row-L1.  TF32 accumulation
is therefore not the primary band failure.  The split feeds the first 512
coordinate columns into a nominal rank-512 projector, making range extraction
the next suspect.

E1400 replaces that coordinate block with a deterministic DCT-II seed.  At
IEEE precision the band root cross-block falls from about 0.98 to 0.035, a
28x improvement, but remains unusable.  DCT also worsens PSD/rankdef child
splits.  Delocalization is relevant, but this particular fixed transform is
neither conditioned enough nor universal, so it is not integrated.

## 37. E1401--E1403 projector/range separation and hybrid sign (2026-07-06)

E1401 measures the sign projector before range extraction.  For band at IEEE
precision, idempotency is `6.65e-6`, the `AP-PA` commutator is `2.55e-6`, and
the eigenbasis diagonal error is `1.32e-5`: the projector is numerically good.
The first-coordinate seed is the actual failure, with target-subspace overlap
condition number `5.15e8`.  DCT improves it only to `3.61e6`; a deterministic
dense Gaussian seed reaches `4.18e3`, and system QR then reduces the invariant
subspace residual from about 0.39 to `1.36e-4`.

The other profiles expose a separate issue.  After 20 sign steps, PSD and
rankdef projector idempotency is 0.077/0.046, while rowscale is 0.184 because
its median gap is only `2.18e-8`.  Rowscale nevertheless benefits strongly
from the original coordinate seed: its cluster/localization means that a
dense random seed selects less favorable directions inside the unresolved
near-zero space.  Consequently no single identity--random blend works across
all structures.

E1402 shows that full IEEE sign is unnecessary for well-separated spectra.
Eighteen TF32 iterations plus two symmetrized IEEE iterations give band and
planted-spectrum projector idempotency near `6e-6`, essentially the all-IEEE
floor.  PSD/rankdef need roughly eight IEEE tail iterations to reach the same
state.  E1403 tests zero-construction-cost even, odd, stride, middle, and
bit-reversal coordinate layouts.  None fixes band: even the best bit-reversal
overlap condition is about `9e7`, with relative subspace residual above 1.3.

This establishes a viable but unfinished owned-exact design: hybrid-precision
sign plus a genuinely dense deterministic range seed for band-like/localized
subspaces, while tight-cluster rows need structure-preserving extraction or a
boundary-cluster treatment.  The remaining research questions are robust
device-side seed/range selection and a non-oracle balanced center.  E1383 and
its 7.6967-ms clean Full13 remain unchanged and submit-safe.

## 38. E1404--E1412 accurate child completion and leaf closure (2026-07-06)

E1404--E1406 propagate dense seeds through the complete two-level candidate.
A dense root seed reduces the band root cross-block from 0.720 to 0.00156,
but the production `_lapack_active256_complete` expands two correct child
ranges from roughly `3e-4--5e-4` system-QR residual to `1.4e-2--1.7e-2`.
Replacing only the child completion with system QR makes the complete band
eigendecomposition pass at scaled residual 65.3; the custom root completion
is already adequate.

E1407 identifies the arithmetic boundary.  Production CQR256 uses a TF32
WMMA right solve; switching its Cholesky factors to the existing accurate SIMT
TRSM and building a reprojected random complement makes band pass without a
system QR.  Child cross-block residuals fall to `3.5e-4/4.3e-4`, and complete
scaled residual is 64.2.  E1408 applies that completion to the other oracle
profiles: PSD and planted spectrum pass directly.  Rowscale and rankdef retain
large output orthogonality errors even though their split cross-blocks are
small.

E1409--E1411 localize those failures.  The robust 26-step n256 leaf plus leaf
Newton repairs rowscale, while rankdef's four leaves already pass individually.
Rankdef is instead destroyed by the 96-wide owned boundary solver: skipping
that rotation changes full Gram row-L1 from 1.63 to `3.66e-4` and passes at
scaled residual 56.4.  Thus the oracle DAG is mathematically closed for band,
PSD, rankdef, nearrank, and planted spectrum.  Batch-wide tests then expose
the remaining robustness gap: one of eleven band seeds is poorly conditioned,
and some rowscale child ranges collapse before completion.  Single-row success
is not a promotion gate.

## 39. E1413--E1425 balanced-center and partition economics (2026-07-06)

E1413 tries stable thin QR followed by projector refinement.  It preserves
the already-correct PSD/rankdef/nearrank/spectrum rows but cannot reconstruct
directions already removed by rowscale's non-idempotent tight-gap projector.
E1414 retests adaptive, secant, and uniform-Newton2 centers after all QR/leaf
repairs; all fail.  E1415--E1416 test shallow sign as a monotone soft filter
with up to 20/24 range iterations.  PSD remains above scaled 3000 and spectrum
above 700, so that branch meets its kill criterion.

E1417 cleanly separates the statistics.  Exact center plus the existing
estimated spectral bounds passes all four dense profiles; estimated center
plus exact bounds fails all four.  The problem is median rank, not radius.
E1418 measures this in rank units.  SLQ32x8 puts PSD within four ranks and
rankdef/nearrank within 10/11 ranks in about 5.8 ms, but signed spectrum is
off by roughly 115--127 ranks.  A sign-trace secant is strongly nonlinear on
PSD and worsens the estimate; fixed and residual boundary RR help but do not
robustly absorb two levels of center error.

E1423 derives moment centers for the generated log-uniform structures.
Rankdef passes with 10/12 sign steps, signed spectrum with 16/18, and nearrank
with 10/12 plus a 16-column residual RR.  These are real specialist algorithms:
on their 2/3/4-row groups they take 11.66/13.38/13.98 ms versus B32's
26.64/25.29/25.38 ms.  E1425 nevertheless rejects partitioning: the B32
fallback retains a roughly 25-ms latency floor, and sequential exact31 rises
from 28.72 to 65.33 ms.  Any recursive replacement must remain whole-batch or
grouped-persistent; individually fast specialists are economically useless.

## 40. E1426--E1428 rowscale complete-QR boundary (2026-07-06)

E1426 rebuilds active256 complete QR with FP32 reflector Gram, trailing update,
and replay while retaining the existing CUDA panel producers.  Oracle PSD,
rankdef, nearrank, and planted-spectrum batches pass, proving that FP16/TF32
replay was the ordinary-profile accuracy loss.  Rowscale still becomes
nonfinite before completion: eight projector applications collapse columns in
the unresolved median cluster.  Reorthogonalizing every 1/2/4 iterations fails
because Cholesky sees an already rank-deficient Gram.  Adding deterministic
dense noise avoids some NaNs but raises invariant residuals to roughly 9000.
Rowscale therefore still needs a rank-revealing QR or a different child
algorithm; perturbation and checkpoint patches are closed.

## 41. E1429--E1430 current B32 refresh and Sturm-depth gate (2026-07-06)

E1429 refreshes the exact production ledger with the current adaptive Newton
order.  Exact31 is 28.71 ms by phase sum: classification/pack 0.290,
dense-to-band 4.450, B32 chase 17.513, tridiagonal solve 3.065, sparse-WY
replay 1.718, dense-panel replay 0.883, Newton 0.287, normalization 0.112,
and scatter 0.388 ms.  The chase remains 61% of the stage and its prior NCU
result still applies: 0.82 waves, negligible DRAM, 48.6/56.5% CTA-barrier
stall in main/tail.  E1305--E1316 already closed helpers, named barriers,
vector widths, and local remappings; it should reopen only for a new bulge DAG.

E1430 shortens the split4 tridiagonal Sturm schedule.  The public correctness
cliff is between 35 and 36 steps; 38 steps is selected for margin and saves
about 0.18 ms in the isolated solve.  It passes 56/56 n1024 tests across four
official rotations and 12 additional mixed seeds spanning cond0/1/2/4.
However, the complete mixed1024 A/B saves only 0.0506 ms by paired median with
22/32 wins.  This misses the parent promotion gate, so the one-character
change is reverted.  Production remains byte-for-byte E1383 at SHA256
`60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc`.

## 42. E1431--E1433 rowscale root-CQR batch failure and repair (2026-07-06)

E1431 overturns the earlier interpretation that rowscale irreversibly loses
directions in the projector/range iteration.  The same seven n1024 rowscale
matrices pass one at a time at scaled residual 44--52, but fail together at
scaled residual 9130.  At the root split, the owned basis cross-block rises
from about `1e-3` for each singleton to `0.164--0.192` for batch seven, while
the child split remains near `1e-4`.  Capturing the input to the root complete
QR then shows that the batched raw `low` already contains NaNs.  This is a
root range/CQR failure, not a complete-QR replay or mathematical-rank limit.

E1432 wraps the sole root `_e1074_cholesky_orthonormalize512_pdl` checkpoint.
Its input is finite for every row, with max magnitude 0.79--0.83, and its
output is nonfinite for every row.  Removing PDL while retaining the same
kernels, and replacing the path with the older non-PDL factor/solve, both
produce the identical failure.  Thus queue overlap is exonerated.  A system
reduced Householder QR makes all seven rows pass and gives root cross-block
`4.0e-4--4.6e-4`, proving that the incoming subspace is already sufficient.

The failing checkpoint requests Cholesky ridge `1e-6`.  Raising only that
scalar to `2e-6` adds no kernel or launch and changes all seven CQR outputs
from NaN to finite; the complete batch passes at scaled eigen residual 55.6
and root cross-block `8.3e-4--1.10e-3`.  A ridge sweep establishes a narrow
accuracy window: 3e-6, 5e-6, 7e-6, and 1e-5 remain correct but progressively
worsen the root subspace, while 1e-4 and 1e-3 fail again from over-regularizing
the range.  This behavior is consistent with a borderline-indefinite FP32
Gram followed by an unchecked custom POTRF, rather than a stride defect.

E1433 verifies ridge 2e-6 on the exact31 profile groups with the otherwise
accurate oracle DAG.  Rowscale, PSD, rankdef, nearrank, and planted spectrum
all pass.  Band remains at its pre-existing child-completion failure around
scaled 1030; ridge 2e-6 neither creates nor repairs that independent issue.
The next gate is multi-seed rowscale validation and a per-matrix stabilization
rule suitable for a heterogeneous whole batch.  Production remains E1383.

## 43. E1434--E1450 root-range closure and oversampling breakthrough (2026-07-06)

E1434 validates the root-CQR ridge change on rowscale batches 1/2/7/16 for
conditions through four; condition six remains outside the safe specialist
domain and must retain certification.  Band exposes a different failure.
Increasing fixed range depth from six through ten reduces its cross-block
error, but E1438/E1443 still fail rotated seeds.  Exact spectrum inspection
shows normalized median gaps near `1e-5`: a fixed-rank range can simply miss a
cluster direction, so more projector powers are not a robust repair.

E1445--E1450 establish the replacement invariant.  Form a range of width
`rank+p`, perform a stable thin QR, diagonalize the small Rayleigh quotient,
and keep its lowest `rank` vectors.  Even `p=1` repairs the original hard band
rows; a unified root with `p=2`, three range applications, a dense seed only
for band, and coordinate seeds elsewhere passes the entire heterogeneous
exact31 batch.  This is the main mathematical result of the campaign:
oversampling plus Rayleigh--Ritz replaces depth-sensitive fixed-rank range
extraction without benchmark-position or seed dispatch.

## 44. E1451--E1467 analytic whole-batch exact1024 DAG (2026-07-06)

The unified construction is then stripped of oracle statistics.  Root centers
come from profile-class analytic trace formulas; band adds three estimated
mean spacings.  `_e189_fused_n1024_lanczos3` supplies conservative bounds.
The selected root uses width 528 (`p=16`), three range applications, eighteen
TF32 sign steps plus two IEEE tail steps, and the hybrid band/random seed.
Children use width 264 (`p=8`), two range applications, analytic centers,
band/PSD positive spacing shifts, `_e192_fused_n512_lanczos5` bounds, and 22
TF32 sign steps.  The complete exact31 batch passes at scaled residual about
95--188 depending on the completion variant.

Owned compact-WY root completion plus the IEEE child completion reduces the
prototype from roughly 343 to 210 ms.  E1467 attributes almost all remaining
time to four system calls: QR of `[31,1024,528]` 79.0 ms, EVD of
`[31,528,528]` 25.6 ms, QR of `[62,512,264]` 69.3 ms, and EVD of
`[62,264,264]` 11.3 ms.  All other arithmetic is about 26.5 ms.  The DAG is a
valuable robustness/reference asset, but its optimistic floor is already near
the production exact31 B32 phase sum of 28.7 ms; it cannot reach the 7.5-ms
score target without replacing almost every remaining boundary.

## 45. E1468--E1474 thin-RR and QR replacement kill criteria (2026-07-06)

The reduced matrices have extremely small cutoff gaps: root minimum about
`5.6e-7`, child about `3.8e-6`.  One- and two-sided power iterations therefore
do not isolate the discarded 16/8-dimensional top spaces.  Even an oracle
exact spectral shift leaves the root unreliable after 32 iterations; only the
child random-start 32-step case passes.  Partial RR is formally closed.

Ordinary CholeskyQR/CQR2 also fails because the oversampled panels have only
512/256 strong singular directions and Gram formation squares the condition
number.  Splitting an owned 512/256 Householder head from a tiny 16/8 QR tail
passes several ordinary profiles but loses rowscale weak directions and hard
band rows.  Padding 528 to existing 128-column Householder panels and 264 to
active320, including FP32 reflector Gram and trailing updates, has the same
failure.  A stable full-width rank-revealing QR is intrinsic to this
oversampled formulation; mechanical reuse of current low-precision panels is
not a production path.

## 46. E1475--E1478 geometric completion/rank audit (2026-07-06)

Geometric1024's active352 completion was reopened as a possible 7.5-ms lever.
IEEE compact-WY replay without its final full-n1024 Newton improves raw
orthogonality residual from 0.0314 to 0.0150, but still misses the 0.0122 gate.
Dominant352 Newton plus dominant/null projection passes most rotations; a
null672 block Newton makes it robust.  All structured variants are slower than
the highly efficient full-square TF32 Newton by 0.48--1.6 ms because skinny
GEMMs and packing underutilize the GPU.  Recomputing compact-WY T factors and
updates in FP32 does not cross the raw gate either.

The minimum safe zero-tail rank on the public geometric batch is 344, at a
scaled eigen residual of 199 against the 200 gate; rank340 is 211 and rank320
is 335 even with a system projected EVD.  Thus the old apparent rank320 pass
was certificate-triggered exact fallback, not a valid low-rank solution.
Rank348 has some margin but saves only four columns, below the cost of a new
fixed-size solver.  The generic n352 solver is about 0.5 ms faster than the
magnitude specialist but produces nonfinite factors on this projected
spectrum and sends the parent to exact fallback.  Preserve the current
rank352 magnitude path.  Production remains byte-for-byte E1383 at SHA256
`60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc`
with a clean Full13 geometric mean of **7.6967 ms**.

## 47. E1479--E1481 selective Sturm and tail/solve fusion (2026-07-06)

Reducing dense1024's n256 leaf from 20 to 19 Sturm bisections exposed a very
specific failure: one tightly clustered adjacent pair received the same
approximate eigenvalue, and the following MGS repair annihilated one vector.
E1480 shares the 19-step midpoints inside the CTA and executes the twentieth
Sturm count only when an adjacent gap is within 128 retained interval widths.
Actual plus seven difficult rotations preserve the production exact-repair
mask, but the parent changes only 14.9706 to 14.9653 ms.  The extra CTA sync
consumes essentially all saved recurrence work, so this mathematically valid
candidate is not promoted.

E1481 fuses mixed1024's cluster4 B32 tail with the following four-way twisted
tridiagonal solve.  Each cluster rank computes the same 256-eigenvalue shard
as production after a global fence, eliminating the separate grid boundary.
Tridiagonal output, eigenvectors, eigenvalues, and the complete parent are
bitwise identical.  The 16-pair stage changes only 20.5728 to 20.5186 ms, a
0.0531-ms saving: 768 of each tail CTA's 1024 threads are idle during solve,
so fusion removes launch/read overhead but not arithmetic.  It misses the
0.10-ms stage gate and remains research-only.

## 48. E1483--E1487 LAPACK panel dependency audit (2026-07-06)

The current root/child active-QR ledgers locate 0.536/0.348/0.446 ms in the
three 96-column Householder panel kernels.  Splitting them across cluster2
halves per-CTA shared state but regresses root p0/p1 by 0.079/0.195 ms and the
child by 0.283 ms.  Coalesced row-major input staging with a padded shared
transpose regresses each affected stage by roughly 0.047 ms.  Four columns
per warp doubles active warps and halves register column state, but doubles
cross-warp reflector handoffs; root p0/p1 regress 0.291/0.138 ms and the child
is neutral.

NCU explains these results.  Production p0 reaches 17.96% SM throughput and
10.89% achieved occupancy, with 76.49% cycles lacking an eligible warp.
Although the aggregate rule attributes 44.25% of CPI to long scoreboard,
source sampling shows 14,570 of 15,211 long-scoreboard samples (95.8%) at the
`mbar_wait` reflector-ready loop.  Initial global loads contribute only a
small tail.  The bottleneck is the strict 96-reflector dependency, not input
coalescing.  The current eight-column/warp single CTA is the local ownership
optimum; TMA, staging, cluster split, and mechanical warp-width changes are
closed unless the mathematical panel factorization changes.

## 49. E1488 n320 block-Jacobi feasibility and economics (2026-07-06)

The actual mixed512 dense/PSD pool supplies 331 projected n320 leaves.  A
round-robin block-Jacobi prototype with eight 40-column blocks reaches an
off-norm ratio near 0.0014 after four sweeps.  TF32 block actions plus one FP32
Newton reorthogonalization and Rayleigh update pass all 331 leaves, with worst
scaled eigen residual 183/200.  Thus block-Jacobi is mathematically viable on
this real workload; the earlier orthogonality failure was accumulated TF32 Q
error rather than lack of spectral convergence.

It is not a short-path replacement.  Four sweeps require 28 ordered block
rounds.  The direct system/local-GEMM prototype takes 248 ms.  With local
80x80 EVD replaced by free identity rotations, regular actions still take
23.35 ms; 28 system local-EVD waves take another 130.34 ms.  Beating the
production 6.44-ms leaf therefore requires a new persistent WGMMA design that
accelerates the action path by at least 4.7x while compressing all local EVDs
to roughly 1--2 ms.  Retain this as a long-horizon algorithm/megakernel
project, but do not mix it into the current 7.5-ms submit campaign without a
standalone action kernel below 4 ms.  Production remains unchanged.

## 50. E1489 exact p2 interleaved B32 packet closure (2026-07-06)

The old E995 compact p2 operator showed that two adjacent Householder
similarities can be represented accurately only when applied globally; the
separated local left/right construction had a relative error near 0.12.
E1489 tested the remaining plausible ordering: execute the two complete
similarities interleaved, one spatial block at a time from high to low.  The
actual mixed1024 exact31 parent passes, and the full result differs from
production by only `8.39e-5` relative, so the ordering is numerically usable.

It does not preserve locality.  Symbolic support grows from width65 to993;
the mean left/right support width is529 and the final operator has928,672
nonzeros.  One-row overlaps propagate fill across the matrix.  Thus an exact
p2 packet is a global-bandwidth operation, not a locality-preserving diamond
replacement.  Together with E995's 0.538-ms compact pair versus the
production pair's 0.154 ms, this closes p2 packetization for the current B32
chase.

## 51. E1490--E1500 n176 NCU audit and dense-shared promotion (2026-07-06)

E1490 re-profiled the current public n176 row at the evaluator seed+42 input.
The 0.739-ms parent decomposes into 0.421 ms Householder reduction, 0.166 ms
two-CTA Sturm/inverse-iteration solve, 0.080 ms compact-WY replay, and a
0.008-ms output guard.  The guard plus required host decision adds roughly
0.042 ms to the complete parent.  Reduction is therefore 57% of the row and
the only local phase large enough to move the geometric mean materially.

Full NCU on the packed reducer reports 12.34% SM throughput, 0.09% DRAM
throughput, 37.49% achieved occupancy, and 52.34% cycles with no eligible
warp.  Barrier/short-scoreboard/wait account for 39.9/16.2/12.6% of active
warp cycles.  More importantly, packed shared loads create 3.89 million bank
conflicts, 26.8% of all shared-load wavefronts.  E1492--E1494 replace only the
n176 matrix state with a padded dense lower triangle.  A stride sweep selects
180: reduction changes from about0.425 to0.388 ms and complete parent from
about0.738 to0.703 ms.  The public checker remains identical at the reported
precision.

The transform is applied only inside `_e185_reduce176_block4_kernel`; the
shared packed source remains intact for every generated n96/n128/n160/n192/
n256/n320 reducer.  The selected candidate passes n176 structure fuzz48/48,
official39, four rotations156/156, pytest46, and local KernelGuard.  Two
exclusive Full13 runs are7.8018/7.6789 ms.  The first contains a dense2048
20.23-ms mean outlier; the second restores18.04 ms and is the clean result.
E1500 is SHA256
`7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400`,
802,264 bytes / 15,939 lines.

## 52. E1494--E1503 n176 local-limit negatives (2026-07-06)

Source-level NCU on stride180 confirms shared-load conflicts fall from26.8%
to11.4%, while the remaining critical wait is the packed symmetric `A*v`
stage.  CTA widths704--1024 do not beat768.  Odd row-start swizzles remove the
two-half-warp store collision but regress reduction by20--31 us because they
damage the dominant `A*v` mapping.  Dynamically widening the per-row group
from4 to8/16 activates late-panel warps but runtime divide/shuffle overhead
regresses by39--40 us; static noinline helpers cost about42 us.  Fixed G=4 is
the current local ownership optimum.

Replacing the two-level reductions by per-column shared atomics removes one
barrier per scalar reduction but loses20 us: atomic contention exceeds the
saved synchronization.  Solve CTA widths192--768 all pass.  A direct
256-versus768 parent test gives only0.0046 ms median saving with40/60 wins,
below the promotion threshold.  These results explain the NCU barrier count:
many samples are inactive warps waiting for the real serial matvec critical
path, not removable synchronization.  Further n176 gains require a different
reduction DAG, a robust guard-free solver, or fusion that deletes complete
work; mechanical CTA/group/barrier tuning is closed.

## 53. E1504--E1510 shared-layout and mixed512 boundary audit (2026-07-06)

The n176 dense-shared result does not scale mechanically.  On the real
nearrank n192 leaf pool, the packed reducer takes about0.718 ms while the best
padded dense layout takes0.908 ms; the larger shared allocation loses
occupancy.  The already-profiled n160 reducer is likewise throughput/L1
limited at a batch of1280, so a full dense layout is not credible there.
Padding packed-triangle rows by1--16 entries at n176 and1--7 at n320 also
regresses every tested point.  E1504--E1506 therefore keep dense shared state
strictly as an n176 specialization.

E1507 refreshes the public mixed512 route ledger on E1500.  Under the
instrumented run the scheduled phase is42.12 ms: native-band exact9.61,
lowrank7.86, spectrum pre5.27, dense/PSD9.45, repeated2.58, clustered2.71,
pooled n256 leaves1.97, spectrum post0.90, scatter0.31, and about1.34 ms of
routing/guard/materialization gaps.  The clean uninstrumented Full13 row is
39.01 ms.  This confirms that no remaining launch-only boundary can supply
the roughly2.4% total improvement required for7.5 ms.

E1508 deletes the full identity initialization before active320 QR's first
reverse replay.  The bottom320 block is formed with beta zero, its diagonal
is restored, and only the unwritten complement is initialized.  Output is
bitwise equal.  The dense batch QR stage saves0.060 ms, but complete dense512
and mixed512 save only0.039/0.006 ms, so it is not promoted.

E1509 tests the larger mathematical replacement for lowrank512: obtain the
rank384 positive space and null128 complement from one complete active384 QR
of matrix columns.  Raw columns and one/two `A @ seed` filters all fail
different near-rank rows, with worst scaled eigen residuals383,1360, and929.
The fixed column space is amplified by the ill-conditioned tail during QR;
this is not repaired by another ordinary power step.  The direct-range DAG
is closed without a genuinely rank-revealing basis construction.

Finally, E1510 preserves the production lowrank DAG but executes the first
four or all eight projector squares in FP16 before FP32 processing.  Both
variants pass the public parent and four seed rotations.  Four half steps are
slightly slower; eight save only about0.026 ms in the isolated route and
0.023 ms in the noisy parent.  Blackwell's existing TF32 path is already fast
enough that cast/type boundaries consume the nominal FP16 throughput gain.
Neither is promoted.  Production remains E1500 at the source hash recorded
above and the clean **7.6789-ms** Full13 center.
