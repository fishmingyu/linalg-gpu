"""Blackwell block-E2M1 pair throughput gate (research only).

This isolates the exact arithmetic trade needed by the n=8192 proposal:

* one independent 128x128x256 E4M3 Gram tile;
* two independent 128x128x256 E2M1 products, fused in one CTA.

The pair consumes four independently loaded packed-E2 tiles and four
independently loaded UE8M0 scale arrays.  Both orientations share one
completion mbarrier, with no software barrier between the two MMA issue
sites.  Outputs use separate TMEM accumulators so the second orientation
can later be transposed by the production epilogue.

The K=256 shape is intentional.  It is the canonical physical 128-byte
E2M1 A-side shape in Triton 3.7 and avoids the incorrect packed-A K=64
lowering found by ``microbench_blackwell_mixed_cross_gpu2.py``.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as s


gl = s.gl
gluon = s.gluon
TensorMemoryLayout = s.TensorMemoryLayout
TensorMemoryScalesLayout = s.TensorMemoryScalesLayout
allocate_tensor_memory = s.allocate_tensor_memory
mbarrier = s.mbarrier
from triton.experimental.gluon.language.nvidia.blackwell import (
    tcgen05_mma_barrier_count,
    tcgen05_mma,
    tcgen05_mma_scaled,
)
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
)


M = 128
N = 128
K = 256
FP16_K = 128
E4_BYTES = K
E2_BYTES = K // 2
SCALE_GROUPS = K // 32
M_G = gl.constexpr(M)
N_G = gl.constexpr(N)
E4_BYTES_G = gl.constexpr(E4_BYTES)
E2_BYTES_G = gl.constexpr(E2_BYTES)
SCALE_GROUPS_G = gl.constexpr(SCALE_GROUPS)
FP16_K_G = gl.constexpr(FP16_K)


@gluon.jit
def _load_tile(
    pointer,
    program,
    WIDTH: gl.constexpr,
    row_layout: gl.constexpr,
    shared_layout: gl.constexpr,
):
    rows = gl.arange(0, M_G, layout=gl.SliceLayout(1, row_layout))
    columns = gl.arange(
        0, WIDTH, layout=gl.SliceLayout(0, row_layout)
    )
    values = gl.load(
        pointer
        + program * M_G * WIDTH
        + rows[:, None] * WIDTH
        + columns[None, :]
    )
    return gl.allocate_shared_memory(
        gl.uint8, [M_G, WIDTH], shared_layout, values
    )


@gluon.jit
def _load_fp16_tile(
    pointer,
    program,
    row_layout: gl.constexpr,
    shared_layout: gl.constexpr,
):
    rows = gl.arange(0, M_G, layout=gl.SliceLayout(1, row_layout))
    columns = gl.arange(
        0, FP16_K_G, layout=gl.SliceLayout(0, row_layout)
    )
    values = gl.load(
        pointer
        + program * M_G * FP16_K_G
        + rows[:, None] * FP16_K_G
        + columns[None, :]
    )
    return gl.allocate_shared_memory(
        gl.float16, [M_G, FP16_K_G], shared_layout, values
    )


@gluon.jit
def _new_accumulator(
    register_layout: gl.constexpr,
    tensor_layout: gl.constexpr,
):
    initial = gl.zeros([M_G, N_G], gl.float32, layout=register_layout)
    return allocate_tensor_memory(
        gl.float32, [M_G, N_G], tensor_layout, initial
    )


@gluon.jit
def _load_scales(
    pointer,
    program,
    scale_layout: gl.constexpr,
    scale_register_layout: gl.constexpr,
):
    rows = gl.arange(
        0,
        M_G,
        layout=gl.SliceLayout(1, scale_register_layout),
    )
    columns = gl.arange(
        0,
        SCALE_GROUPS_G,
        layout=gl.SliceLayout(0, scale_register_layout),
    )
    values = gl.load(
        pointer
        + program * M_G * SCALE_GROUPS_G
        + rows[:, None] * SCALE_GROUPS_G
        + columns[None, :]
    )
    return allocate_tensor_memory(
        gl.uint8,
        [M_G, SCALE_GROUPS_G],
        scale_layout,
        values,
    )


@gluon.jit
def _store_column(
    accumulator,
    output,
    program,
    output_register_layout: gl.constexpr,
):
    values = accumulator.slice(0, 1).load(output_register_layout)
    values = gl.reshape(values, [M_G])
    rows = gl.arange(0, M_G, layout=values.type.layout)
    gl.store(output + program * M_G + rows, values)


@gluon.jit
def _e4_gram_k256_gpu2(
    left,
    right,
    left_scales,
    right_scales,
    output,
    REPEATS: gl.constexpr,
    row_layout: gl.constexpr,
    e4_shared_layout: gl.constexpr,
    tensor_layout: gl.constexpr,
    register_layout: gl.constexpr,
    output_register_layout: gl.constexpr,
    scale_layout: gl.constexpr,
    scale_register_layout: gl.constexpr,
):
    program = gl.program_id(0)
    left_shared = _load_tile(
        left,
        program,
        WIDTH=E4_BYTES_G,
        row_layout=row_layout,
        shared_layout=e4_shared_layout,
    )
    right_shared = _load_tile(
        right,
        program,
        WIDTH=E4_BYTES_G,
        row_layout=row_layout,
        shared_layout=e4_shared_layout,
    )
    a_scale = _load_scales(
        left_scales, program, scale_layout, scale_register_layout
    )
    b_scale = _load_scales(
        right_scales, program, scale_layout, scale_register_layout
    )
    accumulator = _new_accumulator(register_layout, tensor_layout)
    fence_async_shared()
    completion = mbarrier.allocate_mbarrier()
    one: gl.constexpr = tcgen05_mma_barrier_count(
        [left_shared, right_shared], multicast=False
    )
    mbarrier.init(completion, count=one * REPEATS)
    for _ in range(REPEATS):
        tcgen05_mma_scaled(
            left_shared,
            right_shared.permute((1, 0)),
            accumulator,
            a_scale,
            b_scale,
            "e4m3",
            "e4m3",
            use_acc=True,
            mbarriers=[completion],
        )
    mbarrier.wait(
        completion, phase=0, deps=[left_shared, right_shared]
    )
    mbarrier.invalidate(completion)
    _store_column(
        accumulator, output, program, output_register_layout
    )


@gluon.jit
def _fp16_gram_k128_gpu2(
    left,
    right,
    output,
    REPEATS: gl.constexpr,
    row_layout: gl.constexpr,
    fp16_shared_layout: gl.constexpr,
    tensor_layout: gl.constexpr,
    register_layout: gl.constexpr,
    output_register_layout: gl.constexpr,
):
    """Current-wave arithmetic comparator: one logical FP16 K128 product."""
    program = gl.program_id(0)
    left_shared = _load_fp16_tile(
        left, program, row_layout, fp16_shared_layout
    )
    right_shared = _load_fp16_tile(
        right, program, row_layout, fp16_shared_layout
    )
    accumulator = _new_accumulator(register_layout, tensor_layout)
    fence_async_shared()
    completion = mbarrier.allocate_mbarrier()
    one: gl.constexpr = tcgen05_mma_barrier_count(
        [left_shared, right_shared], multicast=False
    )
    mbarrier.init(completion, count=one * REPEATS)
    for _ in range(REPEATS):
        tcgen05_mma(
            left_shared,
            right_shared.permute((1, 0)),
            accumulator,
            use_acc=True,
            mbarriers=[completion],
        )
    mbarrier.wait(
        completion, phase=0, deps=[left_shared, right_shared]
    )
    mbarrier.invalidate(completion)
    _store_column(
        accumulator, output, program, output_register_layout
    )


@gluon.jit
def _e2_single_k256_gpu2(
    left,
    right,
    left_scales,
    right_scales,
    output,
    REPEATS: gl.constexpr,
    row_layout: gl.constexpr,
    e2_shared_layout: gl.constexpr,
    tensor_layout: gl.constexpr,
    register_layout: gl.constexpr,
    output_register_layout: gl.constexpr,
    scale_layout: gl.constexpr,
    scale_register_layout: gl.constexpr,
):
    """One interleaved logical-K256 E2M1 product.

    This matches [L4, delta] @ [delta, L3].T: each half contributes K128.
    """
    program = gl.program_id(0)
    left_shared = _load_tile(
        left,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    right_shared = _load_tile(
        right,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    a_scale = _load_scales(
        left_scales, program, scale_layout, scale_register_layout
    )
    b_scale = _load_scales(
        right_scales, program, scale_layout, scale_register_layout
    )
    accumulator = _new_accumulator(register_layout, tensor_layout)
    fence_async_shared()
    completion = mbarrier.allocate_mbarrier()
    one: gl.constexpr = tcgen05_mma_barrier_count(
        [left_shared, right_shared], multicast=False
    )
    mbarrier.init(completion, count=one * REPEATS)
    for _ in range(REPEATS):
        tcgen05_mma_scaled(
            left_shared,
            right_shared.permute((1, 0)),
            accumulator,
            a_scale,
            b_scale,
            "e2m1",
            "e2m1",
            use_acc=True,
            mbarriers=[completion],
        )
    mbarrier.wait(
        completion, phase=0, deps=[left_shared, right_shared]
    )
    mbarrier.invalidate(completion)
    _store_column(
        accumulator, output, program, output_register_layout
    )


@gluon.jit
def _e2_pair_k256_gpu2(
    a0,
    b0,
    a1,
    b1,
    a0_scales,
    b0_scales,
    a1_scales,
    b1_scales,
    output0,
    output1,
    REPEATS: gl.constexpr,
    row_layout: gl.constexpr,
    e2_shared_layout: gl.constexpr,
    tensor_layout: gl.constexpr,
    register_layout: gl.constexpr,
    output_register_layout: gl.constexpr,
    scale_layout: gl.constexpr,
    scale_register_layout: gl.constexpr,
):
    program = gl.program_id(0)
    a0_shared = _load_tile(
        a0,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    b0_shared = _load_tile(
        b0,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    a1_shared = _load_tile(
        a1,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    b1_shared = _load_tile(
        b1,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    a0_scale = _load_scales(
        a0_scales, program, scale_layout, scale_register_layout
    )
    b0_scale = _load_scales(
        b0_scales, program, scale_layout, scale_register_layout
    )
    a1_scale = _load_scales(
        a1_scales, program, scale_layout, scale_register_layout
    )
    b1_scale = _load_scales(
        b1_scales, program, scale_layout, scale_register_layout
    )
    accumulator0 = _new_accumulator(register_layout, tensor_layout)
    accumulator1 = _new_accumulator(register_layout, tensor_layout)
    fence_async_shared()
    completion = mbarrier.allocate_mbarrier()
    one: gl.constexpr = tcgen05_mma_barrier_count(
        [a0_shared, b0_shared], multicast=False
    )
    # Both products report to this one completion object.  No bar.sync,
    # mbarrier wait, or shared-memory round trip separates their issue.
    mbarrier.init(completion, count=one * 2 * REPEATS)
    for _ in range(REPEATS):
        tcgen05_mma_scaled(
            a0_shared,
            b0_shared.permute((1, 0)),
            accumulator0,
            a0_scale,
            b0_scale,
            "e2m1",
            "e2m1",
            use_acc=True,
            mbarriers=[completion],
        )
        tcgen05_mma_scaled(
            a1_shared,
            b1_shared.permute((1, 0)),
            accumulator1,
            a1_scale,
            b1_scale,
            "e2m1",
            "e2m1",
            use_acc=True,
            mbarriers=[completion],
        )
    mbarrier.wait(
        completion,
        phase=0,
        deps=[a0_shared, b0_shared, a1_shared, b1_shared],
    )
    mbarrier.invalidate(completion)
    _store_column(
        accumulator0, output0, program, output_register_layout
    )
    _store_column(
        accumulator1, output1, program, output_register_layout
    )


@gluon.jit
def _e2_pair_sum_k256_gpu2(
    a0,
    b0,
    a1,
    b1,
    a0_scales,
    b0_scales,
    a1_scales,
    b1_scales,
    output,
    REPEATS: gl.constexpr,
    row_layout: gl.constexpr,
    e2_shared_layout: gl.constexpr,
    tensor_layout: gl.constexpr,
    register_layout: gl.constexpr,
    output_register_layout: gl.constexpr,
    scale_layout: gl.constexpr,
    scale_register_layout: gl.constexpr,
):
    """Accumulate both E2 cross terms into the same output orientation.

    Unlike the mixed E4/E2 route, both A operands are legal packed E2M1.
    The caller can therefore present both products in output orientation
    and avoid a second 256-column TMEM accumulator.
    """
    program = gl.program_id(0)
    a0_shared = _load_tile(
        a0,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    b0_shared = _load_tile(
        b0,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    a1_shared = _load_tile(
        a1,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    b1_shared = _load_tile(
        b1,
        program,
        WIDTH=E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    a0_scale = _load_scales(
        a0_scales, program, scale_layout, scale_register_layout
    )
    b0_scale = _load_scales(
        b0_scales, program, scale_layout, scale_register_layout
    )
    a1_scale = _load_scales(
        a1_scales, program, scale_layout, scale_register_layout
    )
    b1_scale = _load_scales(
        b1_scales, program, scale_layout, scale_register_layout
    )
    accumulator = _new_accumulator(register_layout, tensor_layout)
    fence_async_shared()
    completion = mbarrier.allocate_mbarrier()
    one: gl.constexpr = tcgen05_mma_barrier_count(
        [a0_shared, b0_shared], multicast=False
    )
    mbarrier.init(completion, count=one * 2 * REPEATS)
    for _ in range(REPEATS):
        tcgen05_mma_scaled(
            a0_shared,
            b0_shared.permute((1, 0)),
            accumulator,
            a0_scale,
            b0_scale,
            "e2m1",
            "e2m1",
            use_acc=True,
            mbarriers=[completion],
        )
        tcgen05_mma_scaled(
            a1_shared,
            b1_shared.permute((1, 0)),
            accumulator,
            a1_scale,
            b1_scale,
            "e2m1",
            "e2m1",
            use_acc=True,
            mbarriers=[completion],
        )
    mbarrier.wait(
        completion,
        phase=0,
        deps=[a0_shared, b0_shared, a1_shared, b1_shared],
    )
    mbarrier.invalidate(completion)
    _store_column(
        accumulator, output, program, output_register_layout
    )


def layouts(num_warps: int):
    if num_warps == 4:
        row_layout = gl.BlockedLayout(
            [1, 1], [1, 32], [4, 1], [1, 0]
        )
    elif num_warps == 8:
        row_layout = gl.BlockedLayout(
            [1, 2], [1, 32], [8, 1], [1, 0]
        )
    else:
        raise ValueError(num_warps)
    e4_shared_layout = gl.NVMMASharedLayout.get_default_for(
        [M, E4_BYTES], gl.uint8, transposed=False
    )
    e2_shared_layout = gl.NVMMASharedLayout.get_default_for(
        [M, E2_BYTES], gl.uint8, transposed=False
    )
    fp16_shared_layout = gl.NVMMASharedLayout.get_default_for(
        [M, FP16_K], gl.float16, transposed=False
    )
    tensor_layout = TensorMemoryLayout((M, N), col_stride=1)
    register_layout = s.get_tmem_reg_layout(
        gl.float32,
        (M, N),
        tensor_layout,
        num_warps,
        alloc_shape=(M, N),
    )
    output_tensor_layout = TensorMemoryLayout((M, 1), col_stride=1)
    output_register_layout = s.get_tmem_reg_layout(
        gl.float32,
        (M, 1),
        output_tensor_layout,
        num_warps,
        alloc_shape=(M, 1),
    )
    scale_layout = TensorMemoryScalesLayout()
    scale_register_layout = s.get_tmem_reg_layout(
        gl.uint8,
        (M, SCALE_GROUPS),
        scale_layout,
        num_warps,
        alloc_shape=(M, SCALE_GROUPS),
    )
    return {
        "row_layout": row_layout,
        "e4_shared_layout": e4_shared_layout,
        "e2_shared_layout": e2_shared_layout,
        "fp16_shared_layout": fp16_shared_layout,
        "tensor_layout": tensor_layout,
        "register_layout": register_layout,
        "output_register_layout": output_register_layout,
        "scale_layout": scale_layout,
        "scale_register_layout": scale_register_layout,
    }


def compiled_kernel(kernel):
    cache = kernel.device_caches[0][0]
    return next(reversed(cache.values()))


def resources(kernel):
    compiled = compiled_kernel(kernel)
    metadata = compiled.metadata
    return {
        "shared": int(metadata.shared),
        "warps": int(metadata.num_warps),
        "regs": int(compiled.n_regs),
        "spills": int(compiled.n_spills),
        "maxnreg": int(metadata.maxnreg or 0),
        "tmem": int(getattr(metadata, "tmem_size", 0) or 0),
    }


def mma_lines(kernel):
    return [
        line.strip()
        for line in str(compiled_kernel(kernel).asm["ptx"]).splitlines()
        if "tcgen05.mma" in line
    ]


def capture(callable_):
    callable_()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        callable_()
    torch.cuda.synchronize()
    return graph


def time_graph(graph, warmup: int, samples: int):
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(begin.elapsed_time(end) * 1000.0)
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "stdev": statistics.pstdev(values),
    }


def fit(rows, key):
    xs = [float(row["repeats"]) for row in rows]
    ys = [float(row[key]["median"]) for row in rows]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(xs, ys, strict=True)
    ) / denominator
    return y_mean - slope * x_mean, slope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--programs", type=int, default=152)
    parser.add_argument("--warps", type=int, choices=(4, 8), default=8)
    parser.add_argument(
        "--repeats", type=int, nargs="+", default=(1, 4, 16, 64)
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=50)
    args = parser.parse_args()

    if any(value <= 0 for value in args.repeats):
        raise ValueError(args.repeats)
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    print(
        "ENV",
        {
            "torch": torch.__version__,
            "triton": s.triton.__version__,
            "device": torch.cuda.get_device_name(device),
            "sms": properties.multi_processor_count,
            "programs": args.programs,
            "warps": args.warps,
        },
        flush=True,
    )
    config = layouts(args.warps)

    e4_left = torch.full(
        (args.programs, M, E4_BYTES),
        0x38,
        dtype=torch.uint8,
        device=device,
    )
    e4_right = torch.full_like(e4_left, 0x38)
    fp16_left = torch.ones(
        (args.programs, M, FP16_K),
        dtype=torch.float16,
        device=device,
    )
    fp16_right = torch.ones_like(fp16_left)
    e2_a0 = torch.full(
        (args.programs, M, E2_BYTES),
        0x22,
        dtype=torch.uint8,
        device=device,
    )
    e2_b0 = torch.full_like(e2_a0, 0x22)
    e2_a1 = torch.full_like(e2_a0, 0x22)
    e2_b1 = torch.full_like(e2_a0, 0x22)
    scale_shape = (args.programs, M, SCALE_GROUPS)
    e4_scale0 = torch.full(
        scale_shape, 127, dtype=torch.uint8, device=device
    )
    e4_scale1 = torch.full_like(e4_scale0, 127)
    e2_scale0 = torch.full_like(e4_scale0, 127)
    e2_scale1 = torch.full_like(e4_scale0, 127)
    e2_scale2 = torch.full_like(e4_scale0, 127)
    e2_scale3 = torch.full_like(e4_scale0, 127)
    gram_output = torch.empty(
        (args.programs, M), dtype=torch.float32, device=device
    )
    fp16_output = torch.empty_like(gram_output)
    single_output = torch.empty_like(gram_output)
    pair_output0 = torch.empty_like(gram_output)
    pair_output1 = torch.empty_like(gram_output)
    pair_sum_output = torch.empty_like(gram_output)

    rows = []
    for repeats in args.repeats:
        common = {
            "REPEATS": repeats,
            "row_layout": config["row_layout"],
            "tensor_layout": config["tensor_layout"],
            "register_layout": config["register_layout"],
            "output_register_layout": config[
                "output_register_layout"
            ],
            "scale_layout": config["scale_layout"],
            "scale_register_layout": config[
                "scale_register_layout"
            ],
            "num_warps": args.warps,
            "maxnreg": 128,
        }

        def gram_call():
            _e4_gram_k256_gpu2[(args.programs,)](
                e4_left,
                e4_right,
                e4_scale0,
                e4_scale1,
                gram_output,
                e4_shared_layout=config["e4_shared_layout"],
                **common,
            )

        def fp16_call():
            _fp16_gram_k128_gpu2[(args.programs,)](
                fp16_left,
                fp16_right,
                fp16_output,
                REPEATS=repeats,
                row_layout=config["row_layout"],
                fp16_shared_layout=config["fp16_shared_layout"],
                tensor_layout=config["tensor_layout"],
                register_layout=config["register_layout"],
                output_register_layout=config[
                    "output_register_layout"
                ],
                num_warps=args.warps,
                maxnreg=128,
            )

        def single_call():
            _e2_single_k256_gpu2[(args.programs,)](
                e2_a0,
                e2_b0,
                e2_scale0,
                e2_scale1,
                single_output,
                e2_shared_layout=config["e2_shared_layout"],
                **common,
            )

        def pair_call():
            _e2_pair_k256_gpu2[(args.programs,)](
                e2_a0,
                e2_b0,
                e2_a1,
                e2_b1,
                e2_scale0,
                e2_scale1,
                e2_scale2,
                e2_scale3,
                pair_output0,
                pair_output1,
                e2_shared_layout=config["e2_shared_layout"],
                **common,
            )

        def pair_sum_call():
            _e2_pair_sum_k256_gpu2[(args.programs,)](
                e2_a0,
                e2_b0,
                e2_a1,
                e2_b1,
                e2_scale0,
                e2_scale1,
                e2_scale2,
                e2_scale3,
                pair_sum_output,
                e2_shared_layout=config["e2_shared_layout"],
                **common,
            )

        gram_graph = capture(gram_call)
        fp16_graph = capture(fp16_call)
        single_graph = capture(single_call)
        pair_graph = capture(pair_call)
        pair_sum_graph = capture(pair_sum_call)
        expected = float(K * repeats)
        checks = {
            "gram": float((gram_output - expected).abs().max()),
            "fp16": float(
                (fp16_output - float(FP16_K * repeats)).abs().max()
            ),
            "single": float((single_output - expected).abs().max()),
            "pair0": float((pair_output0 - expected).abs().max()),
            "pair1": float((pair_output1 - expected).abs().max()),
            "pair_sum": float(
                (pair_sum_output - 2.0 * expected).abs().max()
            ),
        }
        print(
            "CHECK",
            repeats,
            {
                "expected": expected,
                "errors": checks,
                "gram_range": (
                    float(gram_output.amin()),
                    float(gram_output.amax()),
                ),
                "fp16_range": (
                    float(fp16_output.amin()),
                    float(fp16_output.amax()),
                ),
                "single_range": (
                    float(single_output.amin()),
                    float(single_output.amax()),
                ),
                "pair0_range": (
                    float(pair_output0.amin()),
                    float(pair_output0.amax()),
                ),
                "pair1_range": (
                    float(pair_output1.amin()),
                    float(pair_output1.amax()),
                ),
                "pair_sum_range": (
                    float(pair_sum_output.amin()),
                    float(pair_sum_output.amax()),
                ),
            },
            flush=True,
        )
        if not all(
            math.isfinite(value) and value == 0.0
            for value in checks.values()
        ):
            raise RuntimeError(("correctness", repeats, checks))
        row = {
            "repeats": repeats,
            "gram": time_graph(
                gram_graph, args.warmup, args.samples
            ),
            "fp16": time_graph(
                fp16_graph, args.warmup, args.samples
            ),
            "single": time_graph(
                single_graph, args.warmup, args.samples
            ),
            "pair": time_graph(
                pair_graph, args.warmup, args.samples
            ),
            "pair_sum": time_graph(
                pair_sum_graph, args.warmup, args.samples
            ),
        }
        rows.append(row)
        print("ROW", row, flush=True)

    gram_intercept, gram_slope = fit(rows, "gram")
    fp16_intercept, fp16_slope = fit(rows, "fp16")
    single_intercept, single_slope = fit(rows, "single")
    pair_intercept, pair_slope = fit(rows, "pair")
    pair_sum_intercept, pair_sum_slope = fit(rows, "pair_sum")
    print(
        "RESOURCES",
        {
            "gram": resources(_e4_gram_k256_gpu2),
            "fp16": resources(_fp16_gram_k128_gpu2),
            "single": resources(_e2_single_k256_gpu2),
            "pair": resources(_e2_pair_k256_gpu2),
            "pair_sum": resources(_e2_pair_sum_k256_gpu2),
        },
        flush=True,
    )
    print(
        "PTX",
        {
            "gram": mma_lines(_e4_gram_k256_gpu2),
            "fp16": mma_lines(_fp16_gram_k128_gpu2),
            "single": mma_lines(_e2_single_k256_gpu2),
            "pair": mma_lines(_e2_pair_k256_gpu2),
            "pair_sum": mma_lines(_e2_pair_sum_k256_gpu2),
        },
        flush=True,
    )
    print(
        "FIT",
        {
            "gram": {
                "intercept_us": gram_intercept,
                "slope_us_per_k256": gram_slope,
                "slope_us_per_k32": gram_slope / 8,
            },
            "fp16": {
                "intercept_us": fp16_intercept,
                "slope_us_per_k128": fp16_slope,
            },
            "single": {
                "intercept_us": single_intercept,
                "slope_us_per_k256": single_slope,
                "slope_us_per_k64_instruction": single_slope / 4,
            },
            "pair": {
                "intercept_us": pair_intercept,
                "slope_us_per_two_k256": pair_slope,
                # Each E2 MMA instruction consumes logical K64.  The
                # fused pair therefore emits eight instructions/repeat.
                "slope_us_per_k64_instruction": pair_slope / 8,
            },
            "pair_sum": {
                "intercept_us": pair_sum_intercept,
                "slope_us_per_two_k256": pair_sum_slope,
                "slope_us_per_k64_instruction": (
                    pair_sum_slope / 8
                ),
            },
            "pair_over_gram": pair_slope / gram_slope,
            "pair_sum_over_gram": pair_sum_slope / gram_slope,
            "single_over_gram": single_slope / gram_slope,
            "single_over_fp16": single_slope / fp16_slope,
            "global_operand_bytes": {
                "gram_tiles": 2 * M * E4_BYTES,
                "gram_scales": 2 * M * SCALE_GROUPS,
                "fp16_tiles": 2 * M * FP16_K * 2,
                "single_tiles": 2 * M * E2_BYTES,
                "single_scales": 2 * M * SCALE_GROUPS,
                "pair_tiles": 4 * M * E2_BYTES,
                "pair_scales": 4 * M * SCALE_GROUPS,
            },
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
