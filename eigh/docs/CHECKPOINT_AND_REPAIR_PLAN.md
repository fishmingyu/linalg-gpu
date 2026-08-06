# Checkpoint and repair plan

## Decision

E3156 is the stable, recoverable source/artifact pair.  Its generated
`submission.py` measured 6960 us online and has a 6.673548 ms median over three
local Full13 runs.  New experiments must start from its hashes and remain
`candidate` until they pass the same gates and the online promotion check.

The operational source-of-truth order is:

1. `checkpoints/*.json`: exact identity and gate status.
2. `src/submission_parts/`: canonical readable implementation.
3. `submission.py`: generated upload artifact.
4. `research/REPORT.md`: consolidated algorithm evidence and closed lines.
5. `README.md`: short orientation only.

If two layers disagree, the higher layer wins and the lower one must be fixed.

## Repair sequence

### P0: freeze and audit (complete for E3156)

- Track canonical source, the build script, and the stable manifest in Git.
- Run `checkpoint_audit.py --manifest checkpoints/e3156-stable-online6960.json
  --stage regression` for the exact manifest hashes.
- Run the historical hidden-failure corpus and record certificate/fallback
  reason counts per benchmark row.
- Run cold-start profiling and two exclusive Full13 repeats without concurrent
  compilation or GPU workloads.
- Promote only if all evidence belongs to the same source and artifact hashes.

### P1: consolidate the safety plane (future candidate work)

Replace route-local, history-specific guards with one size-aware certificate
interface.  It should emit a device-resident risk bitmask and reason code from:

- finite, ordering, and column-norm checks;
- structurally selected split/CQR/eigengap boundary columns;
- deterministic hashed residual and orthogonality probes.

Route decisions should remain on device.  Consolidate host observation to at
most one synchronization near the final fallback boundary.  Historical
failure-column windows remain regression tests, not the primary production
certificate.

Use a repair ladder before full `torch.linalg.eigh`:

1. normalization or one Newton/polar step for norm-only failures;
2. small CholeskyQR for local orthogonality failures;
3. local 16/32/64-column Rayleigh--Ritz for split-boundary leakage;
4. high-precision rerun of only the failing subtree;
5. full system eigensolver only when local repair cannot certify the output.

Every certificate must report its maximum score, selected repair, and final
fallback count.  Passing the checker with a new full fallback is not a
performance promotion.

### P2: reopen structural performance work

Branch from E3156, then refresh route and critical-path ledgers.
Defer cache, launch-bounds, and few-microsecond variants unless they compose
with a larger parent change.  Prioritize candidates that remove a stage:

- fewer mixed1024 B32 transformations through multi-reflector compact-WY;
- a tcgen05/WGMMA consumer only when it removes a global handoff or
  materialization;
- mixed512 certificate, repair, and route-serialization compression.

A normal parent promotion should save at least 0.08--0.10 ms with a clear
paired majority and no fallback increase.  Smaller changes may be retained as
assets but do not enter the active checkpoint alone.

## Promotion gate

| Evidence | Candidate requirement |
|---|---|
| Identity | source hash, artifact hash, size, AST build match |
| Public correctness | official 39/39 |
| Rotations | four official rotations, 156/156 |
| Regression | historical hidden-failure corpus passes |
| Local quality | pytest and KernelGuard pass; default queue only |
| Safety | certificate/repair/fallback ledger attached |
| Cold start | no timeout and no concurrent-compile corruption |
| Performance | source-locked parent A/B plus two exclusive Full13 runs |
| Recovery | canonical source and manifest committed before `stable` |

Absolute Full13 numbers from a throttled node are diagnostic only.  Promotion
uses source-locked paired evidence and rejects runs whose clocks, concurrent
work, compilation, GC, or fallback ledger do not match the baseline.

## Active checklist

- [x] Create an identity manifest for the stable E3156 artifact.
- [x] Add pre/post-gate hash verification.
- [x] Complete quick public gates for the current hashes.
- [x] Complete four official rotations (156/156).
- [x] Consolidate known hidden failures into one versioned corpus and runner.
- [x] Run the historical failure corpus: 23/23 pass with 10 existing full-size
  fallback calls recorded in the stable manifest.
- [x] Add certificate reason codes with 16/16 historical fallback-row coverage:
  orthogonality 9, eigen residual 5, norm 2.
- [x] Record three exclusive Full13 runs (6.710992, 6.673548, 6.636125 ms).
- [x] Archive canonical source, generated artifact, manifest, and gate evidence.
- [ ] Begin unified device-certificate work only on a branch from E3156.
