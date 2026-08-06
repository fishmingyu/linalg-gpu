# `eigh_py` optimization evolution: 20 ms to 7.48 ms

Date: 2026-07-06  
Target: NVIDIA GB200 / SM100  
Metric: geometric mean of the 13 official benchmark rows  
Current robust checkpoint: E1632, SHA256
`0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726`

## Summary

From E074's stable result of roughly 19.49 ms to E1632's stable result of
roughly 7.48 ms, the complete Full13 geomean improved by 2.61x. Relative to the
initial 48.17 ms PyTorch baseline, the total improvement was about 6.44x. No
single megakernel was decisive. Instead, the optimization target evolved in
three stages: reduce mathematical work according to matrix structure; replace
system and framework subgraphs with fixed-shape owned solvers; then optimize
dependency ownership, data residency, default-queue scheduling, and
intermediate materialization for Blackwell.

The most durable lesson was to optimize complete parent DAGs and batch waves
before isolated kernels. Remove unnecessary mathematical work and boundaries
before tuning tiling or vectorization. Use reduced precision only for tensor
work followed by FP32 correction and protected by a certificate. Any shortcut
that appears to work on public seeds must still pass the actual `seed + 42`
inputs, rotations, secret-like fuzzing, and KernelGuard. The final artifact
remained a single file below 1 MB, used only the default CUDA queue, and passed
the complete promotion gate.

## 1. Executive summary

The stable E074 checkpoint measured 19.4732/19.5092 ms.  The current E1632
checkpoint measures 7.4719/7.4949 ms in two consecutive clean exclusive runs.
This is a **2.61x speedup** and a **61.6% runtime reduction** from the 20-ms
checkpoint.  Including the original measured PyTorch baseline of 48.1703 ms,
the complete research program delivered about **6.44x**.

The gain did not come from one eigensolver or one megakernel.  It came from a
sequence of changes in the optimization unit:

1. Replace one universal dense algorithm with structure-aware mathematical
   routes.
2. Replace library and framework subgraphs with owned fixed-shape solvers.
3. Optimize the complete parent DAG, preserving batch throughput instead of
   celebrating isolated subgroup speedups.
4. Co-design numerical checkpoints and low-precision tensor work so that the
   final FP32 invariants remain authoritative.
5. On Blackwell, change dependency ownership and data lifetime before tuning
   instructions.
6. At the final frontier, remove host decisions, copies, gathers, guards, and
   launch boundaries that were previously negligible.

The most important lesson is therefore:

> The fastest kernel was usually the kernel made unnecessary by a mathematical
> or dataflow change.  When a kernel remained necessary, the winning rewrite
> changed ownership, residency, or synchronization depth—not merely tile size.

## 2. Measurement discipline

All performance claims in this report use the official 13-row geometric mean:

```text
geomean = exp(sum(log(row_time_i)) / 13)
```

Every row has equal log weight.  A 10% improvement to n32 is worth the same
geometric-mean ratio as a 10% improvement to mixed1024, even though their
absolute times differ by three orders of magnitude.  This shaped the campaign:
large rows were attacked first because they had more feasible percentage
headroom; small rows became important near 8 ms.

The evidence hierarchy was:

1. source-locked, same-process alternating parent A/B;
2. target-row official harness timing with leaderboard prewarm;
3. two or more exclusive Full13 runs;
4. official 39-case correctness;
5. complete seed rotations and structure fuzz;
6. KernelGuard, default-queue, source-size, and forbidden-API audits.

The evaluator adds 42 to declared benchmark seeds.  Several early experiments
looked valid against the literal seed and failed the actual timed input.  From
that point onward, the evaluator-produced input—not a hand-recreated nominal
case—became the promotion source of truth.

Absolute GB200 frequency varies with node power and co-tenancy.  A run in which
multiple untouched rows slow together is retained as environment evidence but
is not attributed to the source.  This is why the final claim is the pair of
clean 7.4719/7.4949-ms means rather than the 7.4373-ms best sample.

## 3. Milestone timeline

The table intentionally reports robust or representative checkpoints rather
than every experimental E-number.

| Checkpoint | Full13 geomean | What changed qualitatively |
| --- | ---: | --- |
| PyTorch baseline | 48.1703 ms | System eigensolver and framework orchestration |
| First routed spectral-divide stack | 36.5921 ms | Structure scan, tensor-core range/split, guarded fallback |
| First robust sub-25 stack | 24.8654 ms | Owned small solvers and structure specialists |
| E074 | 19.4732 / 19.5092 ms | Packed/tiled small CUDA, exact leaves, robust routing |
| E098 | 17.3927 / 17.3759 ms | Complete owned n512 exact core and occupancy repair |
| E163 | 14.9516 ms | Algorithm/kernel co-design across n176/n352/n512 routes |
| E205 | 11.8975 / 11.8494 ms | Symmetric work removal, blocked leaves, TF32 correction |
| E394/E429 | 10.3529 / 10.3551 ms | Faster route-local DAGs plus mixed-spectrum hardening |
| E549 | 9.8612 / 9.8615 ms | Owned mixed1024 B32 exact remainder |
| E634 | 9.7102 ms | Split tridiagonal ownership and replay/control cleanup |
| E813 era | about 9.0--9.1 ms | Route-local completion, correction scheduling, leaf ownership |
| E906 | 8.6115 / 8.5743 ms | Cast-free low-precision sparse-WY replay |
| E1025 | 8.2894 / 8.2311 ms | Legal default-queue PDL on three split leaves |
| E1129 | 7.9849 / 7.9996 ms | Precision-scheduled dense2048 root and shared DAG cleanup |
| E1216 | 7.8537 / 7.9080 ms | Lower-authoritative B32 checkpoint, race fixed |
| E1383 | 7.6967 ms clean | Adaptive correction, compressed guards, fewer redundant polars |
| E1549 | about 7.61--7.63 ms | Reuse projected leaf values; reject unsafe CQR deletion |
| E1592 | 7.5494 / 7.5858 ms | Remove identity and projection materializations |
| E1632 | **7.4719 / 7.4949 ms clean** | Device-only n176 fallback and profitable square gathers |

![Full13 optimization evolution from the PyTorch baseline to E1632](assets/eigh_evolution_20ms_to_7p48.png)

The chart uses a logarithmic runtime axis, so equal vertical distances represent
comparable multiplicative speedups.  Its editable SVG and seaborn source are
[`eigh_evolution_20ms_to_7p48.svg`](assets/eigh_evolution_20ms_to_7p48.svg) and
[`scripts/plot_evolution_report.py`](../scripts/plot_evolution_report.py).

From the 20-ms checkpoint onward, each successive 1 ms became harder.  The
first half of the speedup came from changing mathematical work; the last few
tenths came from eliminating data movement and synchronization that had become
visible only after the large algorithms were fixed.

## 4. Algorithm architecture that emerged

The final solver is a portfolio with shared leaves and authoritative
certificates, not a single implementation of textbook `syevd`.

```mermaid
flowchart TD
    A[FP32 symmetric batch] --> R[Device statistics and shape route]
    R --> D[Diagonal / identity / zero direct solve]
    R --> S[Repeated / clustered projector routes]
    R --> L[PSD / rankdef / nearrank low-rank routes]
    R --> B[Native band routes]
    R --> G[General dense recursive spectral divide]
    R --> X[Owned exact dense-to-band32 route]

    G --> C[Owned CQR / completion / projected leaves]
    L --> C
    S --> C
    B --> T[Band or tridiagonal solve and replay]
    X --> T

    C --> O[FP32 Newton / Rayleigh / order]
    T --> O
    D --> V[Invariant certificate]
    O --> V
    V -->|safe| OUT[Q, ascending L]
    V -->|risky rows only| F[More accurate repair or exact fallback]
    F --> OUT
```

The portfolio is still uniform with respect to the competition rules.  Routes
are selected from continuous matrix structure and dimension, never from seed,
batch position, or the exact benchmark tuple.

### 4.1 Where mathematical complexity was genuinely reduced

- Diagonal, identity, zero, and narrow-band matrices avoid dense cubic work.
- PSD/rank-deficient/near-rank-deficient inputs solve a smaller positive range
  and complete the null space.
- Repeated and clustered spectra operate on invariant projectors, avoiding the
  need to reproduce a particular basis inside an eigenspace.
- Dense recursive spectral divide converts weak BLAS-2-style work into blocked
  tensor products and smaller leaves.
- Known zero tails and fixed-rank repairs use streaming merge or selected
  Rayleigh--Ritz work rather than full sort/gather/recompute.

For arbitrary dense full-eigenvector output, the asymptotic work remains cubic.
The progress there came from constants, tensor mapping, and eliminating work
whose result was never consumed.

## 5. Evolution by phase

### Phase A: framework baseline to the robust 20-ms checkpoint

The first breakthrough was abandoning the idea that every matrix should take
the same dense path.  A cheap structure scan split the workload into dense,
low-rank, repeated, clustered, diagonal, and banded profiles.  The route had to
remain robust on heterogeneous mixed batches, so every specialist kept an
output certificate and a safe fallback.

The small fixed shapes established the owned-kernel pattern:

- n32 used resident round-robin Jacobi, where A and Q fit in shared memory.
- n176 used packed lower-triangle Householder reduction, an owned tridiagonal
  solve, and compact-WY backtransform.
- n352 used a guarded spectral split into two n176 leaves plus a mandatory
  boundary Rayleigh--Ritz correction.
- n512/n1024 routes recursively reused fixed-rank CQR, POTRF/TRSM, and exact
  small leaves.

Three details mattered more than nominal FLOP counts:

1. Packing only the authoritative triangle halved symmetric-update traffic.
2. Compact-WY amortized hundreds of reflector barriers into tensor work.
3. Shared-memory footprint determined how many batch matrices fit in one GPU
   wave; reducing footprint could beat a lower-latency isolated kernel.

By E074 this stack was robust at about 19.49 ms.  The algorithmic portfolio—not
a single aggressive approximate route—was the foundation for everything that
followed.

### Phase B: 19.5 ms to 14.95 ms—own the exact leaves

At 20 ms, the dominant cost was no longer top-level Python.  It was the exact
leaf work left inside dense, rank-deficient, and mixed routes.

E095--E098 built the first complete owned n512 exact core:

- dense-to-band32 with compact-WY similarity updates;
- band32-to-tridiagonal reduction;
- Sturm bisection and twisted eigenvectors;
- a hash-Rademacher complement for the ill-conditioned near-zero eigenspace;
- owned n128 CQR passes and reflector replay.

The numerical repair is important.  Keeping the accurate 384-vector block and
constructing only the missing 128-vector complement was both cheaper and more
stable than trying to rescue all twisted vectors independently.

The next gain was resource-aware occupancy rather than new mathematics:

- n128 was constrained to two resident CTAs;
- n96 used its exact 44-KiB footprint to reach five resident CTAs;
- n160 compacted shared state and reduced register pressure to reach four CTA
  residency;
- scalar replay became generic compact-WY tensor replay.

E098 reached about 17.38 ms.  Continued route co-design—split n320 ownership,
fused n352 bounds, optimized n176 leaves, active-rank clustered routes, and
streaming merge for known zero modes—brought E163 to 14.95 ms.

This phase established a recurring rule: **occupancy must be evaluated at the
parent batch wave**.  A kernel with lower single-matrix latency can lose badly
if it creates another scheduling wave.

### Phase C: 14.95 ms to 11.85 ms—precision schedules and less symmetric work

The remaining routes now consisted mostly of tensor products, CQR checkpoints,
and correction passes.  Removing complete passes was usually unsafe, but
changing the precision of a pass followed by a stronger FP32 correction was
profitable.

The dense512 inner n320 Newton correction is the clearest example.  It is
followed by a full n512 FP32 Newton step, so using TF32 for the inner Gram and
update reduced the complete parent by about 5--6% while retaining the final
invariants.  Deleting the pass, deleting a CQR, or reducing sign iterations
failed.

Other E201--E205 changes removed only mathematically redundant or symmetric
work:

- n352 sign updates wrote one authoritative triangle and mirrored it;
- rankdef n96 leaves became blocked and reused projector data;
- rankdef certification packed only the information needed by the guard;
- fixed-shape paths used owned leaf solvers instead of generic framework
  boundaries.

E205 reached 11.8975/11.8494 ms and became the long-lived secret-safe recovery
point.  This checkpoint matters historically because it combined speed with
39/39 official tests, 156/156 rotations, KernelGuard default/strict, and zero
secondary streams.

### Phase D: 11.85 ms to 9.7 ms—solve mixed-batch economics, not subgroups

The actual mixed1024 timed seed contains dense, banded, repeated, rowscale,
spectrum, PSD, clustered, nearrank, and rankdef matrices.  Profiling showed a
crucial nonlinearity: shrinking a system exact batch from 60 matrices to 32 did
not halve its time.  The smaller batch lost throughput, and sequential
specialists could cost more than the work they removed.

That killed repeated attempts to optimize a subgroup in isolation.  The
successful replacement was an owned **whole remainder** exact DAG:

- dense-to-band32 tensor reduction;
- a four-CTA-per-matrix B32 cluster chase;
- twisted inverse iteration;
- sparse compact-WY replay;
- two high-precision polar corrections in tridiagonal coordinates;
- common waves for dense and native-band rows.

E549 alone reduced the mixed1024 parent by roughly 5.7 ms and established a
9.86-ms Full13 checkpoint.  The next changes attacked the same DAG rather than
inventing more routes:

- precompute each H64 sparse-WY operator once and reuse it across Q tiles;
- split tridiagonal eigenpair ownership across four CTA shards;
- build companion controls once per panel, not once per row tile;
- launch only the triangular H64 operators replay actually consumes;
- move correction from redundant pre-replay work to two audited post-replay
  polar steps;
- use active complete-QR to avoid unused complement/cross-block formation.

E634 reached 9.71 ms.  These wins are the canonical examples of algorithm and
kernel co-design: the tensor operation was already fast; changing reuse and
ownership made the operation count and launch graph smaller.

### Phase E: 9.7 ms to 8.6 ms—remove library and control boundaries

At this point, many remaining system calls were mathematically small but
operationally expensive.  They were replaced only where the fixed-size
semantics could be reproduced exactly or protected by an existing certificate.

Examples include:

- fused FP64 Sturm/analytic quadrature instead of thousands of 3x3/5x5 system
  EVD calls;
- one-warp FP64 Jacobi for fixed n8/n16/n32 Rayleigh--Ritz problems;
- cluster DSM Lanczos estimators for n2048 roots and children;
- direct construction of the high complement from the trailing coordinate
  identity, deleting projector and cross GEMMs;
- one packed route permutation and one Triton scatter instead of repeated
  advanced indexing;
- route-local inverse-plus-GEMM where a later global certificate remained
  authoritative.

Mixed sparse-WY replay also adopted a cast-free low-precision schedule.  H64
operators were built once, and replay used FP16 split inputs with FP32
accumulation without materializing a full casted matrix.  This is why low
precision worked here: the expensive products used tensor inputs, while
orthogonality-critical state, accumulation, and final correction stayed FP32.

The stack moved through the E813-era 9.0-ms region and reached E906 at
8.6115/8.5743 ms.

### Phase F: 8.6 ms to below 8 ms—Blackwell dependency ownership

Late Blackwell-specific gains came from features that changed a dependency
edge, not from using a feature because it existed.

- Programmatic Dependent Launch connected reducer and solver kernels for n320,
  n192, and n128 leaves on the **default queue**.  Each solver waited on its
  own matrix-ready word; no auxiliary stream was created.
- Compact-WY replay used GEMM epilogues such as in-place `baddbmm`, deleting a
  full temporary and subtraction launch.
- Dense2048 scheduled POTRF precision by mathematical checkpoint: early range
  factors used compact TF32, while the final high-space factor retained the
  more accurate schedule.
- B32 reflector production used two-row warp ownership, hoisted common
  reflector construction, and reduced participating barriers only after the
  producer map proved that half the CTA was inactive.

E1025 reached 8.2311 ms, E1129 reached 7.9849/7.9996 ms, and the project crossed
the stable 8-ms boundary without streams, benchmark dispatch, or a system
library version dependency.

### Phase G: 8.0 ms to 7.48 ms—dependency checkpoints and materialization

Below 8 ms, no single route dominated the geometric mean.  Progress came from
small but shared improvements, plus one remaining dependency-level B32 change.

The mixed1024 B32 chase originally maintained both matrix triangles throughout
the reflector chain.  The winning lower-authoritative design used three
default-queue kernels:

1. process columns 0--509 from the lower triangle;
2. restore only the live 514x514 trailing symmetric block with a massively
   parallel shared-transpose grid;
3. restart the original tail schedule at column 510.

This preserved the tail's transient two-triangle dependency while deleting
half the main cross updates.  A missing CTA publication barrier in the first
integration produced a nondeterministic failure; the source-locked prototype's
`__syncthreads()` was restored.  This incident reinforced that a faster
barrier schedule is invalid unless the memory-publication proof survives the
production merge.

The remaining improvements were increasingly surgical:

- native-row compact QR avoided padding nearrank768 to 1024 rows;
- compressed residual and orthogonality probes replaced full `A@Q` or `Q.T@Q`
  guards while retaining adversarial-injection coverage;
- adaptive Newton applied expensive repair only to device-flagged risky rows;
- projected leaf eigenvalues were reused instead of recomputing full Rayleigh
  diagonals;
- identity seeds were generated in the consuming TRSM/GEMM rather than cloned;
- adjacent-column packed Householder updates reused row-side V/W state;
- profitable square gathers replaced generic advanced indexing at the exact
  batch/geometry crossover.

The final n176 step removed the last host-visible decision on that path.  The
Householder reducer fused max-absolute-value detection and conditional scaling
into its existing load.  After the fast tridiagonal solver, a device kernel
checks the produced spectrum: ordinary dense matrices return immediately;
risky matrices run eight persistent FP32 round-robin Jacobi sweeps, reuse the
same Householder replay, and restore eigenvalue scale.  A bounded `tau/t`
rotation was essential; an `atan2` formulation made near-zero pairs perform
90-degree swaps and stall.

This sequence moved E1549 from about 7.62 ms to E1592's 7.55--7.59 ms and then
to E1632's stable 7.47--7.49 ms.

## 6. What the E205-to-E1632 interval changed per row

This interval is useful because both endpoints are fully gated and use the
same official 13 rows.

| Row | E205 | E1632 clean | Speedup |
| --- | ---: | ---: | ---: |
| n32 | 0.0543 | 0.0559 | 0.97x |
| n176 | 0.7573 | 0.6243 | 1.21x |
| n352 | 2.4124 | 2.3233 | 1.04x |
| dense512 | 22.7253 | 16.4377 | 1.38x |
| dense1024 | 30.9392 | 14.5981 | 2.12x |
| dense2048 | 38.1947 | 17.7517 | 2.15x |
| mixed512 | 69.9160 | 36.8799 | 1.90x |
| mixed1024 | 87.7758 | 45.3880 | 1.93x |
| rankdef512 | 36.2816 | 20.7164 | 1.75x |
| clustered512 | 7.3756 | 6.2850 | 1.17x |
| nearrank1024 | 33.8135 | 16.3124 | 2.07x |
| LAPACK-even512 | 37.8014 | 22.4243 | 1.69x |
| geometric1024 | 16.2498 | 8.2217 | 1.98x |

The small rows were already near their local floor at E205.  Most of the later
geometric-mean gain came from shared n1024 assets, owned mixed exact work,
large-route completion, and rank-aware solvers.  n32's tiny regression is a
useful reminder that a final stack need not improve every row if the total
robust geomean is materially better.

## 7. Fusion boundaries that paid off

### 7.1 Mathematical fusion

- Form only diagonal child Rayleigh blocks; never materialize discarded cross
  blocks.
- Apply projectors as expressions such as `0.5 * (Y - sign(A) @ Y)` instead of
  forming a full projector matrix.
- Reuse `A@Q` among Rayleigh values, residual certification, and local repair.
- Build only the missing complement for a rank-deficient eigenspace.
- Move correction to the coordinate system where it is cheapest.

### 7.2 Kernel fusion

- Fuse cast, identity injection, scale, and projector epilogues.
- Fuse selected-column certificate reduction and sorting checks.
- Fuse identity generation into TRSM initialization.
- Use GEMM epilogues for `active -= V @ transformed`.
- Fuse route pack/scatter and final permutation rather than invoking advanced
  indexing per subgroup.

### 7.3 Lifetime fusion

The largest wins often came from retaining a value, not combining arithmetic:

- keep Q tiles resident across reflector blocks;
- build H64 once and reuse it across output-column tiles;
- reuse projected leaf eigenvalues;
- alias dead Gram/workspace allocations for later factors;
- omit zero-fill when the next producer fully overwrites the workspace.

## 8. Triton, CUDA, and library boundary

The final division of labor is empirical.

Use Triton for regular independently tiled work:

- projectors and polynomial epilogues;
- gather/scatter/pack/order kernels;
- selected-column reductions and compressed guards;
- regular Gram/update work where an epilogue removes an HBM round trip;
- sparse-WY replay once the algorithm exposes fixed operator reuse.

Use CUDA when execution control is part of the algorithm:

- persistent Householder or Jacobi loops;
- Sturm/twisted recurrences and tiny analytic eigensolvers;
- cluster DSM Lanczos and B32 chase ownership;
- exact shared-memory layout, warp recurrences, named barriers, and PDL;
- fixed-shape megakernels whose complete live state fits on chip.

Keep the optimized tensor backend for large regular GEMMs unless a custom
kernel can eliminate surrounding work.  Mechanical Triton-to-CUDA, WMMA, TMA,
or tcgen rewrites repeatedly lost because the backend GEMM was not the real
bottleneck.

## 9. Important negative results

Negative results were a major part of the speedup because they prevented
revisiting attractive but structurally wrong ideas.

| Direction | Why it lost |
| --- | --- |
| Block Jacobi at n176/n512/n1024 | Local EVD and extra sweeps outweighed parallelism; robust schedules did more total spectral work |
| Naive FP16/FP8 everywhere | Cast/materialization cost and accumulated loss of orthogonality; only guarded tensor products with FP32 accumulation survived |
| TMA reduce as dot product | The instruction is elementwise reduction, not a dot-product primitive; required staging/barriers erased gains |
| Fine-grained cluster reduction | DSM barriers and extra CTAs created more waves; useful only when each rank owns substantial independent work |
| Giant persistent Q megakernel | Shared footprint reduced residency to one CTA/SM and made replay 14--26x slower |
| Generic subgroup partition | Smaller exact batches lost throughput; specialist cost exceeded the saved remainder time |
| Secondary-stream overlap | Sometimes faster locally, but forbidden by the harness and unnecessary for the final default-queue design |
| Deleting CQR/Newton/sign steps | Frequently passed public data and failed rotated/secret-like structures; later repair cost more than the saved step |
| Mechanical CUDA port of Triton GEMM | No removed work, worse scheduling/staging, and often lower parent performance |
| Wider vectorization by instruction alone | Explicit `fma.rn.f32x2` and four/eight-wide variants increased pressure or changed reduction order |
| Universal PDL propagation | Positive only for three producer/consumer leaves; neutral or negative where no hidden dependency bubble existed |

The recurring failure mode was optimizing a kernel that was not on the parent
critical path, or making a subgroup faster while damaging the batch wave.

## 10. Correctness became part of the algorithm

The checker validates eigen-equation, reconstruction, and orthogonality, not
elementwise equality.  This enabled rotations inside repeated eigenspaces and
projector-based algorithms, but it did not make correctness easy.

The successful design used a hierarchy:

1. Numerically stable core path for the common structure.
2. Cheap device-side statistic or compressed invariant probe.
3. Local higher-precision repair for flagged rows or boundary columns.
4. Exact fallback only for the remaining unsafe rows.

Random projections alone were not trusted for single-column failures.  Guards
were matched to known failure geometry: boundary columns, tight gaps,
cross-subspace orthogonality, finite checks, and scale-invariant residuals.

Several of the best optimizations were enabled by this hierarchy.  TF32 replay,
unchecked Cholesky calls, reduced Newton schedules, and compressed guards were
safe only because a later invariant check was authoritative.  Conversely, a
guard that required a host `.item()` could cost enough to erase the optimized
kernel; final decisions therefore moved onto the device.

## 11. Competition and engineering constraints

The implementation had to remain one file below 1 MB.  E1012--E1014 separated
semantic optimization from packaging:

- token-preserving minification;
- conservative dependency-rooted dead-code elimination;
- removal of non-semantic layout and docstrings;
- byte preservation of embedded CUDA sources where required.

This work did not improve runtime, but it preserved the research stack as a
legal submission.  The current file is 820,263 bytes and 16,260 lines.

KernelGuard changed how routing was expressed.  Legal dimension specialization
remained, while seed, batch, benchmark-position, and exact tuple dispatch were
removed.  All final work uses the caller's default CUDA queue.  PDL is used only
as a legal producer/consumer dependency mechanism; no explicit or hidden CUDA
stream, Event, or CUDAGraph appears in E1632.

## 12. The research loop that worked

Every successful promotion followed approximately this loop:

1. Profile the exact timed seed and the complete parent route.
2. Classify the bottleneck as arithmetic, dependency, memory/materialization,
   launch latency, occupancy, or poor batch economics.
3. State which work or boundary the candidate removes.
4. Define a kill criterion before implementation.
5. Prototype outside `submission.py`.
6. Run same-process alternating parent A/B, not only a microbenchmark.
7. Audit output, input mutation, repair/fallback parity, and race stability.
8. Run official cases, seed rotations, and structure-specific wide fuzz.
9. Run exclusive Full13 at least twice.
10. Audit KernelGuard, streams, file size, and freeze the exact SHA with its
    evidence.

An isolated stage generally needed a clear margin—often 2--3% or several times
measurement error—to justify integration.  Near the final frontier, smaller
bitwise wins were accepted only when they affected several parents or removed a
known fixed overhead.

## 13. What remains near the current frontier

E1632 is not a mathematical lower bound, but the character of the remaining
work is different from the 20-ms era.

- mixed1024 still contains a reflector-dependency-limited B32 chase.  Another
  tile retune is unlikely to matter; progress requires sparse block-WY,
  block-tridiagonal divide-and-conquer, or another locality-preserving DAG.
- mixed512 is still a mostly serial sum of heterogeneous specialist subgraphs.
  The opportunity is grouped/persistent wave ownership and intermediate reuse,
  not more Python partitioning.
- dense1024, nearrank1024, geometric1024, and dense2048 still share CQR,
  completion, and projected-leaf assets.  A common improvement has more
  geometric leverage than another route-only microkernel.
- small-route megakernels remain useful only when state fits resident and the
  kernel removes launches or host decisions.  A larger megakernel that simply
  hoards Q usually loses occupancy.

The broad conclusion is that algorithm/kernel co-design was not one stage of
the project; it was the mechanism connecting every successful stage.  Math
selected the right work, dataflow made that work reusable, and Blackwell-aware
kernels executed the remaining dependency graph.  Any one of the three in
isolation plateaued much earlier.

## 14. Evidence map

Authoritative detailed research log:

- [`research/REPORT.md`](../research/REPORT.md)

Selected checkpoint evidence:

- [E098 evidence](../results/e098_evidence.json)
- [E205 Full13 run 2](../results/e205_full13_leaderboard_run2.json)
- [E205 official39](../results/e205_official39.json)
- [E394 Full13](../results/e394_full13_current_run1.json)
- [E634 summary](../results/e634_final_summary.json)
- [E813 summary](../results/e813_current_summary.json)
- [E906 Full13](../results/e906_full13_428b7090_exclusive_run2.json)
- [E1025 Full13 run 2](../results/e1025_full13_run2.json)
- [E1129 Full13 run 1](../results/e1129_full13_run1.json)
- [E1216 Full13 run 1](../results/e1216_full13_run1.json)
- [E1383 Full13 clean run](../results/e1383_full13_solo2.json)
- [E1549 clean Full13](../results/e1549_full13_exclusive_run2.json)
- [E1592 Full13 run 1](../results/e1592_full13_run1_gpu0.json)
- [E1632 clean Full13 run 2](../results/e1632_full13_exclusive_run2.json)
- [E1632 clean Full13 run 3](../results/e1632_full13_exclusive_run3.json)
- [E1632 official39](../results/e1632_official39.json)
- [E1632 seed rotations](../results/e1632_seed_rotations.json)

Current submit-safe freeze:

- [`submission.py`](../submission.py)
- [`archive/e1632_7p48_secret_safe.tar.gz`](../archive/e1632_7p48_secret_safe.tar.gz)
