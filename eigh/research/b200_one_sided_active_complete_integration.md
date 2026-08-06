# B200 one-sided active complete-QR integration anchors

Frozen research hash:
`35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831`.
The research campaign did not modify `submission.py` and used physical GPU2
UUID `98a64eff-8576-c204-4c2a-bd1ded23cc72` on the default CUDA stream.

## Shared lower layer

Copy the production-shaped logic from
`research/b200_one_sided_active_complete.py`:

- lines 66--103: exact anchor replacement and compact batch strides;
- lines 106--140: panel specializations;
- lines 143--191: arbitrary-size identity and existing T96/T64 reuse;
- lines 194--277: panel factorization, trailing update, and complete reflector
  replay.

When moved into `submission.py`, remove the research-only `sub.` prefixes and
the `ACTIVE_CAPTURE` hook.  A single helper can support all three keys:

| key | panel schedule | caller |
|---|---|---|
| `(384, 192)` | `96 + 96` | rankdef root |
| `(192, 96)` | `96` | rankdef child |
| `(256, 128)` | `96 + 32` | LAPACK-even child |

The panel source must retain compact pitches `384*192`, `192*96`, and
`256*128`, respectively; tau pitches are `192`, `96`, and `128`.  The last
32-column panel pads only its 32-square Gram/tau dependency into the existing
T64 builder and slices the 32-square result.  It does not pad the panel input,
reflectors, trailing update, or complete Q.

Recommended integration location: immediately after the existing
`_lapack_active256_panel_kernels` / before `_lapack_active256_complete`, where
the same CUDA panel source and T builders are already owned.  Suggested names:
`_b200_small_active_panel_kernels(rows, active)` and
`_b200_small_active_complete(matrix)`.  Fixed memoized accessors are also fine.

## Caller A: rankdef512

In `_rankdef_positive384_root_split_one_sided`, replace only the final CQR and
separate complement ownership:

```python
for iteration in range(3):
    low = operator @ low
    if iteration != 2:
        low = normalize_columns_(low)

split_basis = _b200_small_active_complete(low.contiguous())
```

All earlier CQR checkpoints remain unchanged.

In `_rankdef_positive192_child_split_one_sided`, keep the first CQR, make the
second operator application raw, and let complete QR own the final range plus
complement:

```python
low = _rankdef_cqr96(
    low_operator @ low,
    ridge=1.0e-6,
    gram_precision="high",
)
low = low_operator @ low
basis = _b200_small_active_complete(low.contiguous())
```

Do not call `_rankdef_householder_complement` after either helper.  The rest of
each similarity transform and child packing stays byte-for-byte unchanged.

Evidence:

- active384x192 stage24: `3.713568 -> 1.478656 ms`, paired saving
  `2.238960 ms`, `24/24` wins;
- active192x96 stage24: `1.153040 -> 0.812064 ms`, paired saving
  `0.342000 ms`, `24/24` wins;
- actual and four rotations all pass strict `check_implementation`;
- guard parity: actual/17/99173 have zero full-n512 fallbacks; rotations 5907
  and 20260703 each have exactly one fallback row in both production and
  candidate (`2` rows versus `2` rows across all five cases);
- parent32: `71.396736 -> 66.854977 ms`, median paired saving
  `4.646832 ms`, `32/32` wins.

This caller can be integrated and reverted independently of LAPACK-even.

## Caller B: LAPACK-even512

In `_lapack_even_child_one_sided256`, preserve the first two child CQR
checkpoints, leave the final operator application raw, and replace the final
CQR plus Householder complement with the active128 complete QR:

```python
for iteration in range(1, 4):
    low = low_operator @ low
    if iteration != 3:
        low = _lapack_child_cqr128(low)

basis = _b200_small_active_complete(low.contiguous())
```

Do not call `_rankdef_householder_complement(low)` or concatenate `low/high`.
The following similarity transform and child packing remain unchanged.

Evidence:

- active256x128 stage24: `2.396208 -> 1.667056 ms`, median paired saving
  `0.726560 ms`, `23/24` wins (one isolated scheduling outlier);
- actual and all four rotations pass strict `check_implementation` with zero
  full-n512 fallback rows;
- parent32: `30.705008 -> 29.837488 ms`, median paired saving
  `0.810448 ms`, `29/32` wins.

This caller can be integrated and reverted independently of rankdef.

## Post-integration gates

After the production hash changes, rerun actual plus the four established
global rotations for each integrated caller, then a paired parent32.  Also run
the shared official/wide suite because the helper is CUDA-source generated and
source-anchor drift is the main integration risk.  The expected rankdef guard
parity is `2 production rows == 2 candidate rows`; zero fallback is not an
appropriate rankdef gate for these fixed seeds.

Primary evidence:

- `results/b200_one_sided_active_complete_promotion.json`
- `results/b200_rankdef_active_complete_guard_audit.json`
- `research/b200_one_sided_active_complete.py`
