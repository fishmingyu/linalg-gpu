# BW541 native-band1024 bypass: retained promotion plan

Frozen baseline: `f848cb077ce3d387fbc38e733e722272a95bc8cadb3573d6d568a32a3afa7867`.
Status: retain for rebase/retest after the current main-line promotion; do not
integrate from this research worktree.

## Exact structural route

The routing predicate uses matrix values only.  For each contiguous
`[1024,1024]` row, one Triton scan computes:

```text
outside = any(A[i,j] != 0 for abs(i-j) > 32)
ring32  = any(A[i,j] != 0 for abs(i-j) == 32)
native_band32 = (not outside) and ring32
```

It uses no seed, tuple, label, or batch position.  The ring condition avoids
claiming diagonal or narrower structured inputs merely because their outer
entries are also zero.  On the actual eleven band rows, every row has exactly
zero entries outside bandwidth 32 and all 1,984 symmetric ring-32 positions
are nonzero.  The matrices are bitwise symmetric.  Scanning all sixty n1024
rows costs a median 0.17965 ms; the production insertion point scans only the
exact subgroup.

## Minimal common-wave code change

Add the flag kernel and `_e549_native_band32_mask` beside the E549 helpers,
then refactor only `_e549_owned_exact1024`:

```python
band = _e549_native_band32_mask(matrix)
if not bool(band.any()):
    # Existing body, unchanged.
    ...

dense_input = matrix[~band].contiguous()
band_input = matrix[band].contiguous()
reduced, panels = dense_to_band32(
    dense_input, precision="tf32", save_panels=True
)
common_band = torch.cat((reduced, band_input), dim=0)
tri, reflectors = _e549_band32_to_tridiagonal_n1024(common_band)
q, l = _e549_tridiag_solve1024(tri)
# Keep the existing two high-precision-mode polar iterations unchanged.
q = existing_two_step_polar(q)
q = _e549_sparse_wy1024_replay(q, reflectors)
dense_q = dense_panel_backtransform(
    q[:dense_input.shape[0]].contiguous(), panels, precision="highest"
)
# Scatter dense_q/l prefix and native q/l suffix to the original exact order.
```

The important scheduling constraint is one batch-wide common B32 wave.
Solving the native-band and remaining exact subsets serially regressed the
parent from 76.93 to 110.53 ms despite making the band subgroup faster.  The
common wave keeps chase, solve, polar, and sparse replay batched exactly as in
E549; only dense-to-band and dense-panel replay omit native-band rows.

No fallback is added, no E549 iteration count or precision changes, and no
secondary CUDA stream/event dependency is introduced.

## Frozen-hash evidence

- Actual mask: 11/11 true positives, zero false positives/negatives.
- Twelve rotations: 47 total native-band rows, zero false positives and zero
  false negatives across 720 input matrices.
- Actual raw band checker: scaled eigen 13.3, reconstruction 8.79,
  orthogonality 4.48.
- Worst raw band result over twelve rotations: scaled eigen 15.3,
  reconstruction 10.0, orthogonality 7.52.
- Standalone band11 path: 45.4728 -> 36.5847 ms.
- Common-wave parent, 32 strict alternating pairs: 84.9691 -> 83.6412 ms;
  paired median saving 1.4414 ms, 32/32 wins, independent median improvement
  1.5628%.
- Actual full-parent checker passes.

One extra full-parent rotation (`global_seed=999983`, combined seed
`1566425105107`) fails at matrix 43.  That matrix is `clustered`, is not
claimed by the band mask, and has route statistics dynamic=1.000002384 and
trace/Frobenius ratio=10.687452.  Production and candidate reproduce the
identical failure: residual 8.92, allowed 0.624, scaled eigen residual
2.86e3.  The three native-band rows in that input all pass raw strict checks
(scaled eigen 12.0, reconstruction 8.56, orthogonality 4.4).  This is recorded
as baseline parity, not charged to the band bypass, but prevents calling the
frozen-hash experiment an unconditional promotion.

## Rebase validation sequence

1. Lock the new `submission.py` SHA and apply only the E549-local mask/common
   wave refactor above.
2. Re-run actual structural counts and the same twelve rotation masks; require
   zero false positives and false negatives.
3. Require raw band strict correctness on actual plus all twelve rotations,
   without fallback.
4. Require actual complete-parent correctness and 32 alternating pairs with
   at least 0.5% improvement and 24/32 wins.
5. Re-run the four established repository rotations, official 39 cases,
   pytest, KernelGuard, and a same-hash Full13 before integration.

Research implementation:
`research/bw541_mixed1024_native_band_bypass.py`.
Primary result:
`results/bw541_mixed1024_native_band_bypass.json`.

