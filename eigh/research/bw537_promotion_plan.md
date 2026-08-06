# BW537 exact-prehash promotion plan

Precondition:

```text
sha256(submission.py) = 55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d
```

Do not apply if the hash differs.  Promotion is a three-part, route-local
`apply_patch`; no generic `mixed_qr_active` behavior changes.

## 1. Add fixed n512x256 panel accessors

Insert immediately before `_mixed_qr_accessors` (current source line 6013):

- Production-local names, for example
  `_LAPACK_ACTIVE256_P0_96`, `_LAPACK_ACTIVE256_P1_96`, and
  `_LAPACK_ACTIVE256_P2_64`.
- `_lapack_active256_compact_strides(source)`, identical to
  `research/e487_lapack_compact_qr256.py:22`, changing only batch strides to
  `512*256` and tau stride to `256`.
- Memoized `_lapack_active256_panel_kernels()`, identical to
  `research/e487_lapack_compact_qr256.py:31-70` after removing the `sub.`
  prefixes and renaming the three symbols.  Keep the exact-source count
  assertions so a changed CUDA template fails loudly rather than compiling a
  wrong stride.

This adds two fixed 96-column panel entry points and one fixed 64-column tail
entry point.  It does not replace any current kernel or affect active320/384.

## 2. Add the route-local completion helper

Insert `_lapack_active256_complete(matrix)` after the accessors and before
`mixed_qr_active`.  Its body is the tested implementation at
`research/bw537_lapack_active256_t64.py:42-151`, with these mechanical
production substitutions:

```text
compact_panel_kernels()       -> _lapack_active256_panel_kernels()
sub._n352_gau_t_kernels()     -> _n352_gau_t_kernels()
sub._active352_t64_kernel()   -> _active352_t64_kernel()
sub._e162_batched_identity512 -> _e162_batched_identity512
```

Use the strict signature below; there is intentionally no generic fallback:

```python
@torch.no_grad()
def _lapack_active256_complete(matrix: torch.Tensor) -> torch.Tensor:
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError("LAPACK active completion expects contiguous 512x256")
    # Tested body from BW537 lines 42-151 follows.
```

The 96-column panels keep the existing T96 path.  Only the final 64-column
panel calls `_active352_t64_kernel()`, so it allocates real 64x64 Gram/T
buffers and performs no padded 96x96 fill or 32x64 coupling GEMM.

## 3. Change the one LAPACK root call site

At current source lines 6976-6982, apply exactly:

```diff
     if root_range_iterations == 12:
         # One complete QR simultaneously stabilizes the final low range and
         # produces its exact orthogonal complement.  The former schedule did
         # a final low CQR followed by a separate projected-complement CQR.
-        basis = mixed_qr_active(
-            low.contiguous(), complete=True, module=None
-        )
+        basis = _lapack_active256_complete(low.contiguous())
```

No other call site changes.  In particular, rankdef512, mixed512,
clustered512, dense512, and alternate LAPACK root schedules continue to use
their existing functions.

## Reachability and risk

Covered route:

```text
custom_kernel
  -> _lapack_even_guarded_fast
  -> _lapack_even_fast_solver
  -> reuse_zero_root_split(root_range_iterations=12)
  -> _lapack_active256_complete
```

Correctness risk is low but not zero: the panel arithmetic is unchanged and
the stage output was bitwise identical on the actual input, while actual plus
four rotations all passed.  Main residual risks are NVRTC symbol/source drift,
standalone dependency extraction, and allocator/regime noise.  The exact
source assertions cover drift; explicit route-local dispatch prevents silent
fallback to unrelated active ranks.  After application, run standalone build,
actual + four rotations, official39 + 156 rotations, pytest/KernelGuard, and
two leaderboard-prewarmed Full13 runs before retaining the patch.

Expected effect is one Full13 row: 0.878% local parent reduction projects to
0.0679% Full13 geomean reduction.  Baselines 9.8850/9.9425 ms project to
9.8783/9.9358 ms before cross-run noise.
