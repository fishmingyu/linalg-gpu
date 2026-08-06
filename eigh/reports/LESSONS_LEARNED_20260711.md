# Eigh optimization lessons through E3156

## Stable result

E3156 is the promotion baseline, not merely the fastest local sample:

- online benchmark: 6960 us;
- local Full13 geomean: 6.710992, 6.673548, 6.636125 ms;
- local median: 6.673548 ms;
- generated artifact: 959,880 bytes, SHA256
  `2b995dc14f865d31be471f6e3f356402dbc0c45621d2b7ae2375210651e32090`;
- gates: AST build, KernelGuard, pytest 46/46, official 39/39, rotations
  156/156, historical failure corpus 23/23, and n2048 route equivalence
  304/304.

The archive and manifest are the recovery authority.  A faster-looking
worktree without a new manifest is an experiment, not a new baseline.

## What mattered most

### 1. Promote against the online distribution

Local timing is a filter, not the final judge.  E3158's conditional n128
compact-T geometry and E3162's restored exact1024 device repair both looked
positive locally.  E3162 saved about 0.318 ms on its mixed1024 target and
produced Full13 results around 6.64--6.65 ms while passing the local correctness
suite.  The integrated online result was nevertheless worse than E3156, so the
exact E3156 hashes were restored.

This is not measurement noise to explain away.  The online machine exercises
different seed mixtures, batch economics, compilation state, clocks, and
route/fallback frequencies.  A candidate is promoted only when both local and
online evidence improve.

### 2. Measure the parent DAG, not an isolated kernel

Several kernels improved in isolation but lost after integration because they
changed occupancy, cache residency, allocator pressure, launch order, or the
critical path.  Parent-level paired A/B is the minimum meaningful timing unit.
Full13 and online checks then measure cross-case interference.

Small wins below roughly 0.08--0.10 ms are usually too fragile to promote
alone.  They are useful assets only when they compose into a stage deletion or
a larger parent win.

### 3. Correctness is an algorithmic constraint

Residual and orthogonality certificates define the feasible algorithm, not a
cleanup step after optimization.  Directly deleting a CQR round repeatedly
failed rare rotations.  For n352, removing the second projection can raise a
scaled eigen-residual score into roughly the 220--240 range and trigger an
expensive outer fallback.

Consequently, a faster path must retain an exact certificate and a bounded
repair ladder.  Passing by silently increasing full-size
`torch.linalg.eigh` fallbacks is a performance regression.

### 4. Preserve source identity during refactors

The root `submission.py` is generated.  The canonical implementation is the
ordered set under `src/submission_parts/`.  Refactoring a large monolith can
silently lose an old optimization; conversely, restoring apparently lost code
can change the integrated online distribution and still regress.

Every refactor therefore needs:

1. frozen source and artifact hashes;
2. semantic AST comparison after generation;
3. the one-million-byte size gate;
4. the complete promotion gate on the generated artifact;
5. an archive before new experiments.

## Closed or conditional directions

| Direction | Observed outcome | Reopen only if |
|---|---|---|
| Delete one CQR/projection round | Rare residual or orthogonality failures; fallback cliffs | A new certificate plus local repair proves the omitted work unnecessary per matrix |
| n352 block22/factorized owner | Microbenchmark sometimes saved about 0.06--0.10 ms; integrated Full13 was unstable or slower | It deletes a materialization on the parent critical path and wins paired parent tests |
| n128 reducer owns compact-T | Roughly 1--4 ms slower | Ownership also removes enough downstream work to offset the reducer cost |
| n128 fused MGS plus replay | About 0.5 ms per leaf or roughly 2.5 ms at the parent | A different resident layout eliminates the extra shared/global traffic |
| n128 paired persistent replay | Bitwise-correct but dense512 about 0.384 ms slower and LAPACK about 0.183 ms slower | Occupancy and batch geometry change materially |
| Simple rank320 shrink | rank312 plus bridge8 was about 0.60 ms slower; rank316 failed orthogonality | A structurally different eigensolver supplies the missing subspace and certificate |
| Restore a locally faster historical path | E3162 passed local gates but lost online | Online A/B also improves |

These are closed implementations, not permanently forbidden ideas.  Repeating
the same mechanism with a new thread count or threshold is unlikely to help;
reopening requires a changed ownership, precision, or repair architecture.

## Promotion protocol

For every serious candidate:

1. restore and verify the E3156 source/artifact hashes;
2. record the exact code diff and the expected stage deletion or parent saving;
3. run source-locked, alternating parent A/B with fallback and certificate
   counters;
4. run official 39, rotations 156, pytest 46, historical failure corpus 23,
   KernelGuard, and the build/size checks;
5. run two or three clean Full13 repetitions with no competing GPU workload;
6. submit the exact tested SHA to the online benchmark;
7. promote only if online improves without a correctness or fallback regression;
8. otherwise restore E3156 by hash, not by manually reversing remembered edits.

Do not dispatch on seed, case name, or a benchmark tuple.  Do not add explicit
CUDA streams.  Route decisions must follow matrix-derived structure and remain
compatible with the default queue.

## Highest-value remaining space

The remaining headroom is structural rather than a collection of small launch
tweaks:

- dense512 rank320: a true factorized owner that lets POTRF/QR, TRSM, split,
  and the consumer share factors without materializing the intermediate
  orthogonal basis;
- mixed1024: remove a complete B32 transform or global handoff, rather than
  retuning one chase kernel;
- certificates and repairs: replace full-system fallbacks with deterministic
  16/32/64-column local Rayleigh--Ritz or subtree reruns;
- n352 and n128: persistent ownership is useful only when it removes a parent
  launch/materialization and preserves occupancy across every sharing route;
- new structured eigensolvers: generalized-pencil subtrees, different spectral
  splits, or block-secular methods are worth exploring when they replace the
  5--7 ms exact core and carry their own residual/orthogonality certificate.

The practical lesson is that 6.8 to 6.7 ms came from ownership and stage
elimination.  Moving materially below E3156 will probably require deleting a
whole synchronization, materialization, or factorization from a high-weight
parent rather than accumulating microsecond-scale kernel variants.
