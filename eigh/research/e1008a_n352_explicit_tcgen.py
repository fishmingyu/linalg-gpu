"""E1008a explicit Blackwell tcgen05 screen for one n352 sign step.

The production Triton kernels already lower to MMAv5/TMEM.  This candidate
uses Gluon's explicit tcgen05 interface, FP16 shared-memory operand tiles and
FP32 TMEM accumulators.  It preserves the production 21 upper-triangular
64x64 output tiles and mirrored FP16 stores.  Two launches implement X^2 and
1.5X-0.5X^3; DSM/persistence is gated on this single-step comparison.

Research only, source locked, default CUDA queue, no Stream/Event APIs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    get_tmem_reg_layout,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
)

import submission as sub
from research import e1008a_n352_single_step_baseline as baseline
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1008a_n352_explicit_tcgen_7417ba4a.json"
N = 352
BLOCK = 64
K_BLOCK = 64
TILES = 21
WARPS = 4


@gluon.jit
def _e1008a_tcgen_symmetric_product(
    left_ptr,
    right_ptr,
    output_ptr,
    UPDATE: gl.constexpr,
    N: gl.constexpr,
    BLOCK: gl.constexpr,
    K_BLOCK: gl.constexpr,
    TILES: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    a_smem_layout: gl.constexpr,
    b_smem_t_layout: gl.constexpr,
    tmem_layout: gl.constexpr,
    num_warps: gl.constexpr,
):
    program = gl.program_id(0)
    batch = program // TILES
    tile = program - batch * TILES
    tile_m = gl.where(
        tile < 6,
        0,
        gl.where(
            tile < 11,
            1,
            gl.where(tile < 15, 2, gl.where(tile < 18, 3, gl.where(tile < 20, 4, 5))),
        ),
    )
    base_tile = gl.where(
        tile_m == 0,
        0,
        gl.where(
            tile_m == 1,
            6,
            gl.where(tile_m == 2, 11, gl.where(tile_m == 3, 15, gl.where(tile_m == 4, 18, 20))),
        ),
    )
    tile_n = tile_m + tile - base_tile
    base = batch * N * N

    local_rows = gl.arange(
        0, BLOCK, layout=gl.SliceLayout(1, load_layout)
    )
    local_inner = gl.arange(
        0, K_BLOCK, layout=gl.SliceLayout(0, load_layout)
    )
    local_cols = gl.arange(
        0, BLOCK, layout=gl.SliceLayout(1, load_layout)
    )
    rows = tile_m * BLOCK + local_rows
    cols = tile_n * BLOCK + local_cols

    a_smem = gl.allocate_shared_memory(
        gl.float16, [BLOCK, K_BLOCK], a_smem_layout
    )
    b_smem_t = gl.allocate_shared_memory(
        gl.float16, [BLOCK, K_BLOCK], b_smem_t_layout
    )
    accumulator = allocate_tensor_memory(
        gl.float32, [BLOCK, BLOCK], tmem_layout
    )
    barrier = gl.allocate_shared_memory(
        gl.int64, [1], mbarrier.MBarrierLayout()
    )
    mbarrier.init(barrier, count=1)

    for start in gl.static_range(0, N, K_BLOCK):
        inner = start + local_inner
        a_offsets = base + rows[:, None] * N + inner[None, :]
        a = gl.load(
            left_ptr + a_offsets,
            mask=(rows[:, None] < N) & (inner[None, :] < N),
            other=0.0,
        )
        # Stage B transposed as [BLOCK_N, BLOCK_K], then present the
        # [BLOCK_K, BLOCK_N] shared descriptor to tcgen05.
        b_offsets = base + inner[None, :] * N + cols[:, None]
        b_t = gl.load(
            right_ptr + b_offsets,
            mask=(cols[:, None] < N) & (inner[None, :] < N),
            other=0.0,
        )
        a_smem.store(a)
        b_smem_t.store(b_t)
        tcgen05_mma(
            a_smem,
            b_smem_t.permute((1, 0)),
            accumulator,
            use_acc=start != 0,
        )
        tcgen05_commit(barrier)
        mbarrier.wait(barrier, phase=(start // K_BLOCK) & 1)
    mbarrier.invalidate(barrier)

    register_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (BLOCK, BLOCK), tmem_layout, num_warps
    )
    value = accumulator.load(register_layout)
    value = gl.convert_layout(value, store_layout)
    store_rows = tile_m * BLOCK + gl.arange(
        0, BLOCK, layout=gl.SliceLayout(1, store_layout)
    )
    store_cols = tile_n * BLOCK + gl.arange(
        0, BLOCK, layout=gl.SliceLayout(0, store_layout)
    )
    if UPDATE:
        old_offsets = base + store_rows[:, None] * N + store_cols[None, :]
        old = gl.load(
            left_ptr + old_offsets,
            mask=(store_rows[:, None] < N) & (store_cols[None, :] < N),
            other=0.0,
        ).to(gl.float32)
        value = 1.5 * old - 0.5 * value
    transposed = gl.convert_layout(value.permute((1, 0)), store_layout)
    value = gl.where(tile_n == tile_m, 0.5 * (value + transposed), value)
    transposed = gl.convert_layout(value.permute((1, 0)), store_layout)
    mask = (store_rows[:, None] < N) & (store_cols[None, :] < N)
    offsets = base + store_rows[:, None] * N + store_cols[None, :]
    gl.store(output_ptr + offsets, value, mask=mask)
    mirror_offsets = gl.convert_layout(offsets.permute((1, 0)), store_layout)
    mirror_mask = gl.convert_layout(mask.permute((1, 0)), store_layout)
    gl.store(output_ptr + mirror_offsets, transposed, mask=mirror_mask)


_LAYOUTS = None


def layouts():
    global _LAYOUTS
    if _LAYOUTS is None:
        load = gl.BlockedLayout([1, 1], [1, 32], [WARPS, 1], [1, 0])
        store = gl.BlockedLayout([1, 1], [1, 32], [WARPS, 1], [1, 0])
        a_smem = gl.NVMMASharedLayout.get_default_for(
            [BLOCK, K_BLOCK], gl.float16
        )
        b_smem_t = gl.NVMMASharedLayout.get_default_for(
            [BLOCK, K_BLOCK], gl.float16
        )
        tmem = TensorMemoryLayout((BLOCK, BLOCK), col_stride=1)
        _LAYOUTS = load, store, a_smem, b_smem_t, tmem
    return _LAYOUTS


def launch_product(left, right, output, *, update: bool):
    load, store, a_smem, b_smem_t, tmem = layouts()
    return _e1008a_tcgen_symmetric_product[(left.shape[0] * TILES,)](
        left,
        right,
        output,
        UPDATE=update,
        N=N,
        BLOCK=BLOCK,
        K_BLOCK=K_BLOCK,
        TILES=TILES,
        load_layout=load,
        store_layout=store,
        a_smem_layout=a_smem,
        b_smem_t_layout=b_smem_t,
        tmem_layout=tmem,
        num_warps=WARPS,
        maxnreg=168,
    )


def explicit_step(state, square, output):
    launch_product(state, state, square, update=False)
    launch_product(state, square, output, update=True)


def elapsed_ms(function, repetitions: int, cold: bool) -> float:
    if cold:
        clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    for _ in range(repetitions):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - begin) / 1.0e6 / repetitions


def timing(function, *, burst=100, samples=20):
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    latency = [elapsed_ms(function, 1, False) for _ in range(samples)]
    warm = [elapsed_ms(function, burst, False) for _ in range(samples)]
    cold = [elapsed_ms(function, burst, True) for _ in range(samples)]
    return {
        "latency_median_ms": statistics.median(latency),
        "warm_burst_per_step_median_ms": statistics.median(warm),
        "cold_burst_per_step_median_ms": statistics.median(cold),
        "latency_samples_ms": latency,
        "warm_burst_per_step_samples_ms": warm,
        "cold_burst_per_step_samples_ms": cold,
        "burst": burst,
    }


def compile_audit(state, square, output):
    load, store, a_smem, b_smem_t, tmem = layouts()
    compiled = _e1008a_tcgen_symmetric_product.warmup(
        state,
        state,
        output,
        UPDATE=False,
        N=N,
        BLOCK=BLOCK,
        K_BLOCK=K_BLOCK,
        TILES=TILES,
        load_layout=load,
        store_layout=store,
        a_smem_layout=a_smem,
        b_smem_t_layout=b_smem_t,
        tmem_layout=tmem,
        num_warps=WARPS,
        maxnreg=168,
        grid=(state.shape[0] * TILES,),
    )
    ptx = compiled.asm.get("ptx", "")
    metadata = compiled.metadata
    return {
        "tcgen05_mma": ptx.count("tcgen05.mma"),
        "tcgen05_alloc": ptx.count("tcgen05.alloc"),
        "tcgen05_commit": ptx.count("tcgen05.commit"),
        "tcgen05_ld": ptx.count("tcgen05.ld"),
        "mma_sync": ptx.count("mma.sync"),
        "ptx_bytes": len(ptx),
        "shared_bytes": getattr(metadata, "shared", None),
        "tmem_size": getattr(metadata, "tmem_size", None),
        "metadata": str(metadata),
    }


@torch.no_grad()
def run_case(batch: int, seed: int) -> dict:
    state = baseline.sign_input(batch, seed)
    prod_square = torch.empty_like(state)
    prod_output = torch.empty_like(state)
    candidate_square = torch.empty_like(state)
    candidate_output = torch.empty_like(state)
    baseline.step_launch(state, prod_square, prod_output)
    explicit_step(state, candidate_square, candidate_output)
    torch.cuda.synchronize()
    error = candidate_output.float() - prod_output.float()
    current_quality = baseline.quality(state, prod_output)
    candidate_quality = baseline.quality(state, candidate_output)
    production_timing = timing(
        lambda: baseline.step_launch(state, prod_square, prod_output)
    )
    candidate_timing = timing(
        lambda: explicit_step(state, candidate_square, candidate_output)
    )
    speedup = (
        production_timing["warm_burst_per_step_median_ms"]
        / candidate_timing["warm_burst_per_step_median_ms"]
    )
    return {
        "batch": batch,
        "production": production_timing,
        "explicit_tcgen": candidate_timing,
        "speedup_warm_burst": speedup,
        "quality": {
            "current": current_quality,
            "candidate": candidate_quality,
            "candidate_vs_current_max_abs": float(error.abs().max()),
            "candidate_vs_current_mean_abs": float(error.abs().mean()),
        },
        "passes_gate": bool(
            speedup >= 1.2
            and candidate_quality["finite"]
            and candidate_quality["rms_vs_fp32"]
            <= current_quality["rms_vs_fp32"]
        ),
        "compile": compile_audit(state, candidate_square, candidate_output),
    }


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    cases = {
        "batch40": run_case(40, 123456),
        "batch60": run_case(60, 780007),
    }
    decision = (
        "CONTINUE_DSM_PERSISTENT"
        if all(row["passes_gate"] for row in cases.values())
        else "NO_GO_SINGLE_STEP"
    )
    result = {
        "experiment": "E1008a explicit tcgen05 n352 single step",
        "source_sha256": EXPECTED,
        "default_queue_only": True,
        "candidate": {
            "tiles": "21 upper 64x64 tiles, mirrored stores",
            "state": "FP16",
            "accumulator": "FP32 TMEM",
            "k_staging": "six 64-column FP16 shared-memory slabs",
            "launches_per_step": 2,
            "dsm_gate": "not entered unless both batch cases pass >=1.2x",
        },
        "cases": cases,
        "decision": decision,
        "source_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
