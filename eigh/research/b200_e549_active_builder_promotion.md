# E549 active H64-builder promotion plan

Frozen evidence base: `submission.py` SHA256
`e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64`.
This document is research-only; it does not modify production source.

## Minimal production change

Keep the H64 mathematics, FP32 workspace shape, clone, and
`_e549_band32_sparse_wy1024_replay` exactly unchanged. Change only the
builder program ownership:

1. In `_e549_build_band32_sparse_wy1024`, replace the two program IDs
   `window_id = tl.program_id(1)` and `spatial_block = tl.program_id(2)`
   with one flattened active-pair ID:

   ```python
   packed_id = tl.program_id(1)
   root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
   window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
   spatial_block = packed_id - window_id * (window_id + 1) // 2
   ```

   IDs `[w(w+1)/2, (w+1)(w+2)/2)` map to window `w`, whose consumed
   spatial-block count is exactly `w+1`. The maximum ID is 527 and the
   mapping is exact in FP32.

2. Since every launched pair is consumed, simplify
   `active = (column >= 0) & (spatial_block < block_count)` to
   `active = column >= 0`. Leaving the old expression is also correct.

3. Preserve the original square-workspace store address verbatim:

   ```python
   operator_base = (
       (batch * 32 + window_id) * 32 + spatial_block
   ) * 64 * 64
   ```

   Do not compact the workspace. The compact layout saved address space but
   slowed the replay by about 0.087 ms.

4. Change the builder launch in `_e549_sparse_wy1024_replay` from
   `[(batch, 32, 32)]` to `[(batch, 528)]`. Keep `num_warps=2` and
   `num_stages=1`.

No CUDA stream/event, route, precision, replay, allocation, or checker change
is part of this promotion.

## Why this is safe

- Production launches 1,024 builder CTAs per matrix but consumes only
  `1+2+...+32 = 528`; the other 496 CTAs form all-zero operands and still
  execute the tensor-dot body.
- Each consumed `(batch,window,spatial)` operator has exactly one producer
  before and after the change.
- The store address and every consumer load address are unchanged.
- Formal E549 replay output is bitwise identical. The actual mixed1024 case
  and four seed rotations are strict-checking and final-output bitwise exact.

## Evidence

- Stage 24-pair: 5.517824 to 4.899136 ms, paired saving 0.622832 ms
  (11.29%), 24/24 faster.
- Builder component: 1.371264 to 0.750720 ms. Clone and replay are unchanged.
- Parent 32-pair after the stage/strict gate: 70.016399 to 69.274254 ms,
  paired saving 0.570465 ms (0.815%), 32/32 faster.
- Full JSON: `results/b200_e549_active_builder.json`.
- Phase/traffic audit:
  `results/b200_e549_replay_backtransform_audit.json`.

After integration, rerun actual plus four rotations and a clean Full13. A
CUDA persistent shared-Q dense-panel backtransform is a separate high-risk
B200 experiment and should not be mixed into this minimal promotion.
