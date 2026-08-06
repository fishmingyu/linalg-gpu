# E549 B200 safe-quad minimal promotion plan

## Preconditions and scope

- Required baseline `submission.py` SHA-256:
  `1e74590132214c65ea77f12877abc90bb7f82a85ea92b8a73833166b9b2f69a8`.
- Promote only the E549 n1024 band-32 chase CUDA source factory. Do not
  change routing, dense-to-band32, tridiagonal solve, polar correction,
  reflector replay, panel backtransform, scatter, launch geometry, or stream
  behavior.
- Research implementation and full evidence are in
  `research/b200_band32_safe_quad.py` and
  `results/b200_band32_safe_quad.json`.
- The shared working tree may already contain another agent's materialized
  version of this delta. This document itself does not modify `submission.py`.

## Exact source/factory target

On baseline hash `1e745901...`:

- Rename `_E549_BAND32_N1024_CLUSTER4_NAME` near baseline line 20508 from
  `e549_band32_n1024_cluster4` to the new, never-before-compiled CUDA symbol
  `e549_band32_n1024_cluster4_chainbarrier_quad`.
- Extend `_e549_band32_n1024_cluster4_kernel()` near baseline lines
  20512-20527, after its existing n/max-block/cluster/batch/stride source
  substitutions and before `CUDAKernel(...)` construction.
- Keep `_e549_band32_to_tridiagonal_n1024()` and its launch exactly unchanged:
  grid `(batch * 4, 1, 1)`, block `(1024, 1, 1)`, default CUDA stream.

In the currently materialized layout, the corresponding locations are
`submission.py:20508` for the symbol, `submission.py:20515` for the factory,
and `submission.py:20597` for the unchanged launch wrapper.

## Required chain-to-update barrier

The derived `_e184_n512_cluster2_source()` text has this unique boundary after
all CTAs finish their private reflector chain and before rank 0 transforms the
prefix row:

```python
marker = "        // Only rank 0 owns the prefix row/column.\n"
if source.count(marker) != 1:
    raise RuntimeError("E549 reflector-chain/update boundary changed")
source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)
```

This barrier must be before the prefix and block-update code, not inside a
rank-conditional branch. Every CTA in the four-CTA cluster executes the same
output-column and reflector-chain loops, so barrier participation is uniform.

The missing edge in the baseline is:

```text
CTA r: final read of old C_(b,b+1) while building local reflector chain
  happens-before
all CTAs: first in-place write to any D_b or C_(b,b+1)
```

The existing column-final `cluster.sync()` remains in place. It is the
already-used edge between the completed tile-update phase and the next output
column. No new per-wave cluster barrier is needed: within one output column,
block `b` writes only `D_b`, `C_upper_(b,b+1)`, and
`C_lower_(b+1,b)`, so distinct block IDs have disjoint write sets.

## Required four-way intra-CTA schedule

Expand only the update scratch state to four subgroup-private slices:

```python
source = source.replace(
    "__shared__ float left_projection[storage_band];",
    "__shared__ float left_projection[4][storage_band];",
).replace(
    "__shared__ float right_projection[storage_band];",
    "__shared__ float right_projection[4][storage_band];",
).replace(
    "__shared__ float scalar;",
    "__shared__ float scalar[4];",
)
```

Select only the owned-block update segment. Its baseline header is unique:

```python
header = "        for (int block = rank; block < block_count; block += 4) {"
if source.count(header) != 1:
    raise RuntimeError("E549 owned-block loop changed")
start = source.index(header)
end = source.rindex("        cluster.sync();")
segment = source[start:end]
```

Replace the header with:

```cpp
for (int block_wave = rank; block_wave < block_count;
     block_wave += (block_wave + 13 < block_count ? 16 : 4)) {
    const bool quad = block_wave + 13 < block_count;
    const int subgroup = quad ? (warp >> 3) : 0;
    const int local_warp = quad ? (warp & 7) : warp;
    const int local_warps = quad ? 8 : warps;
    const int block = block_wave + subgroup * 4;
```

Within that segment only, make these mechanical substitutions:

```text
for row=warp; row<length; row+=warps
  -> for row=local_warp; row<length; row+=local_warps
for row=warp; row<next_length; row+=warps
  -> for row=local_warp; row<next_length; row+=local_warps
if (warp == 0) -> if (local_warp == 0)
right_projection[x] -> right_projection[subgroup][x]
left_projection[x]  -> left_projection[subgroup][x]
scalar producer/consumer -> scalar[subgroup]
```

Then splice with `source = source[:start] + segment + source[end:]`.

The `block_wave + 13 < block_count` predicate is important: the highest
subgroup owns `block_wave + 12`, and its cross update reads reflector
`block + 1`; `+13` therefore proves every quad subgroup is in range. The
fallback advances by four and uses all 32 warps, keeping every CTA-wide
`__syncthreads()` converged for the short tail.

## CUDA symbol and cache requirements

- Pass `e549_band32_n1024_cluster4_chainbarrier_quad` both to
  `_fast_nvrtc_compile(source, name)` and `CUDAKernel(..., name)`.
- Do not reuse `e549_band32_n1024_cluster4` or the earlier research-only
  `bw476_e549_band32_n1024_cluster4_quad`. A unique production symbol/cache
  key prevents a process-local compiled module from being confused with the
  unsafe source during integration or rollback checks.
- Keep `@memo(maxsize=1)`; the renamed symbol plus changed source is sufficient
  cache separation. Validate integration in a fresh process as well as the
  current process.

## Required validation after materialization

The research gate on physical GPU0/default stream already established:

- 12/12 repeated runs: safe-quad tridiagonal and reflector tensors are bitwise
  equal to the barrier-safe base.
- Stage 24-pair A/B: 24/24 wins, `29.105152 -> 26.467327 ms`, median paired
  saving `2.636800 ms` (`9.06%`).
- Parent 32-pair A/B: 32/32 wins, `73.825134 -> 72.258976 ms`, median paired
  saving `1.531677 ms` (`2.07%`).
- Actual seed plus four global rotations: strict checker passes for candidate
  and production on all five inputs.
- No auxiliary stream or event; source hash remained `1e745901...` before and
  after the research run.

After actual promotion, rerun in a fresh process: source hash capture,
actual+four rotations, strict checker, parent 32-pair A/B, and the full13
suite. Reject/revert if the integrated source is not bitwise at the chase
boundary, any checker fails, or the parent paired saving is non-positive.
