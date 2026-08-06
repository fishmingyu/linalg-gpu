"""Cost gate for per-K256 UE8M0 scale refresh on Blackwell.

The n=4096 differential-tail proposal uses one logical E2M1 K256 product
for [L4, delta] @ [delta, L3].T.  Each reduction tile has eight A and eight
B block-32 exponents shared by a 128-row group.  This benchmark compares:

* the static-scale E2M1 K256 component; and
* the same component with compact scale loads and triple-buffered TMEM
  scale refreshes before every K256 MMA.

Operands remain resident in shared memory so the fitted slope isolates the
MMA plus scale-refresh floor.  A later gate adds real operand streaming.
"""

from __future__ import annotations

import argparse
import math
import statistics

import torch

import microbench_blackwell_nvfp4_pair_gpu2 as base


gl = base.gl
gluon = base.gluon
allocate_tensor_memory = base.allocate_tensor_memory
mbarrier = base.mbarrier
tcgen05_mma_barrier_count = base.tcgen05_mma_barrier_count
tcgen05_mma_scaled = base.tcgen05_mma_scaled
fence_async_shared = base.fence_async_shared


@gluon.jit
def _compact_scales(
    pointer,
    program,
    iteration: gl.constexpr,
    REPEATS: gl.constexpr,
    scale_register_layout: gl.constexpr,
):
    rows = gl.arange(
        0,
        base.M_G,
        layout=gl.SliceLayout(1, scale_register_layout),
    )
    columns = gl.arange(
        0,
        base.SCALE_GROUPS_G,
        layout=gl.SliceLayout(0, scale_register_layout),
    )
    # The rows deliberately have zero address stride: one eight-byte scale
    # vector is broadcast to all 128 rows before the TMEM store.
    return gl.load(
        pointer
        + (program * REPEATS + iteration) * base.SCALE_GROUPS_G
        + columns[None, :]
        + rows[:, None] * 0
    )


@gluon.jit
def _e2_dynamic_scale_k256_root(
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
    program = gl.program_id(0)
    left_shared = base._load_tile(
        left,
        program,
        WIDTH=base.E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    right_shared = base._load_tile(
        right,
        program,
        WIDTH=base.E2_BYTES_G,
        row_layout=row_layout,
        shared_layout=e2_shared_layout,
    )
    accumulator = base._new_accumulator(
        register_layout, tensor_layout
    )

    # Three scale slots allow the next two MMA issues to overlap before a
    # slot is refreshed.  Total TMEM usage stays below one CTA's 512-column
    # limit: 256 accumulator columns plus 3 * 2 * 8 scale columns.
    a_scale0 = allocate_tensor_memory(
        gl.uint8, [base.M_G, base.SCALE_GROUPS_G], scale_layout
    )
    b_scale0 = allocate_tensor_memory(
        gl.uint8, [base.M_G, base.SCALE_GROUPS_G], scale_layout
    )
    a_scale1 = allocate_tensor_memory(
        gl.uint8, [base.M_G, base.SCALE_GROUPS_G], scale_layout
    )
    b_scale1 = allocate_tensor_memory(
        gl.uint8, [base.M_G, base.SCALE_GROUPS_G], scale_layout
    )
    a_scale2 = allocate_tensor_memory(
        gl.uint8, [base.M_G, base.SCALE_GROUPS_G], scale_layout
    )
    b_scale2 = allocate_tensor_memory(
        gl.uint8, [base.M_G, base.SCALE_GROUPS_G], scale_layout
    )
    completion0 = mbarrier.allocate_mbarrier()
    completion1 = mbarrier.allocate_mbarrier()
    completion2 = mbarrier.allocate_mbarrier()
    one: gl.constexpr = tcgen05_mma_barrier_count(
        [left_shared, right_shared], multicast=False
    )
    mbarrier.init(completion0, count=one)
    mbarrier.init(completion1, count=one)
    mbarrier.init(completion2, count=one)
    fence_async_shared()

    for iteration in gl.static_range(0, REPEATS):
        a_values = _compact_scales(
            left_scales,
            program,
            iteration,
            REPEATS,
            scale_register_layout,
        )
        b_values = _compact_scales(
            right_scales,
            program,
            iteration,
            REPEATS,
            scale_register_layout,
        )
        if iteration % 3 == 0:
            if iteration >= 3:
                mbarrier.wait(
                    completion0,
                    phase=(iteration // 3 - 1) & 1,
                    deps=[left_shared, right_shared],
                )
            a_scale0.store(a_values)
            b_scale0.store(b_values)
            tcgen05_mma_scaled(
                left_shared,
                right_shared.permute((1, 0)),
                accumulator,
                a_scale0,
                b_scale0,
                "e2m1",
                "e2m1",
                use_acc=True,
                mbarriers=[completion0],
            )
        elif iteration % 3 == 1:
            if iteration >= 3:
                mbarrier.wait(
                    completion1,
                    phase=(iteration // 3 - 1) & 1,
                    deps=[left_shared, right_shared],
                )
            a_scale1.store(a_values)
            b_scale1.store(b_values)
            tcgen05_mma_scaled(
                left_shared,
                right_shared.permute((1, 0)),
                accumulator,
                a_scale1,
                b_scale1,
                "e2m1",
                "e2m1",
                use_acc=True,
                mbarriers=[completion1],
            )
        else:
            if iteration >= 3:
                mbarrier.wait(
                    completion2,
                    phase=(iteration // 3 - 1) & 1,
                    deps=[left_shared, right_shared],
                )
            a_scale2.store(a_values)
            b_scale2.store(b_values)
            tcgen05_mma_scaled(
                left_shared,
                right_shared.permute((1, 0)),
                accumulator,
                a_scale2,
                b_scale2,
                "e2m1",
                "e2m1",
                use_acc=True,
                mbarriers=[completion2],
            )

    uses0: gl.constexpr = (REPEATS + 2) // 3
    uses1: gl.constexpr = (REPEATS + 1) // 3
    uses2: gl.constexpr = REPEATS // 3
    if uses0:
        mbarrier.wait(
            completion0,
            phase=(uses0 - 1) & 1,
            deps=[left_shared, right_shared],
        )
    if uses1:
        mbarrier.wait(
            completion1,
            phase=(uses1 - 1) & 1,
            deps=[left_shared, right_shared],
        )
    if uses2:
        mbarrier.wait(
            completion2,
            phase=(uses2 - 1) & 1,
            deps=[left_shared, right_shared],
        )
    mbarrier.invalidate(completion0)
    mbarrier.invalidate(completion1)
    mbarrier.invalidate(completion2)
    base._store_column(
        accumulator, output, program, output_register_layout
    )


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


def ptx_counts(kernel):
    ptx = str(base.compiled_kernel(kernel).asm["ptx"])
    return {
        "mma": ptx.count("tcgen05.mma."),
        "tmem_store": ptx.count("tcgen05.st."),
        "tmem_store_wait": ptx.count("tcgen05.wait::st"),
        "global_u8_load": ptx.count("ld.global.u8"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--programs", type=int, default=144)
    parser.add_argument(
        "--repeats", type=int, nargs="+", default=(1, 4, 16, 32)
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=60)
    args = parser.parse_args()
    if any(value <= 0 for value in args.repeats):
        raise ValueError(args.repeats)

    device = torch.device("cuda")
    config = base.layouts(8)
    packed_shape = (args.programs, base.M, base.E2_BYTES)
    left = torch.full(
        packed_shape, 0x22, dtype=torch.uint8, device=device
    )
    right = torch.full_like(left, 0x22)
    full_scale_shape = (args.programs, base.M, base.SCALE_GROUPS)
    static_left_scales = torch.full(
        full_scale_shape, 127, dtype=torch.uint8, device=device
    )
    static_right_scales = torch.full_like(static_left_scales, 127)
    static_output = torch.empty(
        (args.programs, base.M), dtype=torch.float32, device=device
    )
    dynamic_output = torch.empty_like(static_output)

    print(
        "ENV",
        {
            "torch": torch.__version__,
            "triton": base.s.triton.__version__,
            "device": torch.cuda.get_device_name(device),
            "sms": torch.cuda.get_device_properties(
                device
            ).multi_processor_count,
            "programs": args.programs,
        },
        flush=True,
    )

    rows = []
    for repeats in args.repeats:
        compact_shape = (
            args.programs,
            repeats,
            base.SCALE_GROUPS,
        )
        compact_left = torch.full(
            compact_shape, 127, dtype=torch.uint8, device=device
        )
        compact_right = torch.full_like(compact_left, 127)
        common = {
            "REPEATS": repeats,
            "row_layout": config["row_layout"],
            "e2_shared_layout": config["e2_shared_layout"],
            "tensor_layout": config["tensor_layout"],
            "register_layout": config["register_layout"],
            "output_register_layout": config[
                "output_register_layout"
            ],
            "scale_layout": config["scale_layout"],
            "scale_register_layout": config[
                "scale_register_layout"
            ],
            "num_warps": 8,
            "maxnreg": 128,
        }

        def static_call():
            base._e2_single_k256_gpu2[(args.programs,)](
                left,
                right,
                static_left_scales,
                static_right_scales,
                static_output,
                **common,
            )

        def dynamic_call():
            _e2_dynamic_scale_k256_root[(args.programs,)](
                left,
                right,
                compact_left,
                compact_right,
                dynamic_output,
                **common,
            )

        static_graph = base.capture(static_call)
        dynamic_graph = base.capture(dynamic_call)
        expected = float(base.K * repeats)
        errors = {
            "static": float((static_output - expected).abs().max()),
            "dynamic": float((dynamic_output - expected).abs().max()),
        }
        if not all(
            math.isfinite(value) and value == 0.0
            for value in errors.values()
        ):
            raise RuntimeError((repeats, errors))
        row = {
            "repeats": repeats,
            "static": base.time_graph(
                static_graph, args.warmup, args.samples
            ),
            "dynamic": base.time_graph(
                dynamic_graph, args.warmup, args.samples
            ),
        }
        rows.append(row)
        print("ROW", row, "ERRORS", errors, flush=True)

    static_intercept, static_slope = fit(rows, "static")
    dynamic_intercept, dynamic_slope = fit(rows, "dynamic")
    print(
        "RESOURCES",
        {
            "static": base.resources(base._e2_single_k256_gpu2),
            "dynamic": base.resources(_e2_dynamic_scale_k256_root),
        },
        flush=True,
    )
    print(
        "PTX_COUNTS",
        {
            "static": ptx_counts(base._e2_single_k256_gpu2),
            "dynamic": ptx_counts(_e2_dynamic_scale_k256_root),
        },
        flush=True,
    )
    print(
        "FIT",
        {
            "static": {
                "intercept_us": static_intercept,
                "slope_us_per_k256": static_slope,
            },
            "dynamic": {
                "intercept_us": dynamic_intercept,
                "slope_us_per_k256": dynamic_slope,
            },
            "dynamic_over_static": dynamic_slope / static_slope,
            "refresh_delta_us_per_k256": (
                dynamic_slope - static_slope
            ),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
