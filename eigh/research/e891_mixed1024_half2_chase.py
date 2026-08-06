"""E891: vectorized half2 update screen for mixed1024's B32 chase.

E890 established that quantizing the evolving B32 state to FP16 still passes
the complete checker, but scalar half<->float conversions regress latency.
This follow-up keeps reductions and reflector construction in FP32 while
vectorizing the dominant 32x32 diagonal/cross updates with half2 FMA.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e890_mixed1024_half_chase as base
from utils import clear_l2_cache


NAME = "e891_band32_n1024_cluster4_half2_state"
OUTPUT = ROOT / "results/e891_mixed1024_half2_chase_c2a2cdf3.json"


def candidate_source() -> str:
    source = base.candidate_source().replace(base.NAME, NAME)
    struct_end = "static_assert(sizeof(half_state) == 2, \"half state layout\");"
    helpers = r'''

static __device__ __forceinline__ __half2 load_half_pair(
    const half_state* pointer, bool second_valid
) {
    return __halves2half2(
        pointer[0].value,
        second_valid ? pointer[1].value : __float2half_rn(0.0f));
}

static __device__ __forceinline__ void store_half_pair(
    half_state* pointer, __half2 value, bool second_valid
) {
    pointer[0].value = __low2half(value);
    if (second_valid) pointer[1].value = __high2half(value);
}
'''
    if source.count(struct_end) != 1:
        raise RuntimeError("half-state declaration changed")
    source = source.replace(struct_end, struct_end + helpers, 1)

    diagonal_begin = "            // Diagonal tile H_k A_kk H_k.\n"
    diagonal_end = "\n            if (block + 1 >= block_count) {"
    begin = source.index(diagonal_begin)
    end = source.index(diagonal_end, begin)
    diagonal = r'''            // Diagonal tile H_k A_kk H_k.  Sixteen lanes
            // each consume two adjacent FP16 entries and accumulate in FP32.
            for (int row = local_warp; row < length; row += local_warps) {
                float dot = 0.0f;
                const int j = lane * 2;
                if (j < length) {
                    const bool second = j + 1 < length;
                    const half_state* address = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j;
                    const __half2 a = load_half_pair(address, second);
                    const __half2 v = __floats2half2_rn(
                        vectors[block][j],
                        second ? vectors[block][j + 1] : 0.0f);
                    const float2 product = __half22float2(__hmul2(a, v));
                    dot = product.x + product.y;
                }
                dot = warp_sum(dot);
                if (lane == 0) right_projection[subgroup][row] = dot;
            }
            __syncthreads();
            if (local_warp == 0) {
                float projection = 0.0f;
                if (lane < length) {
                    projection += vectors[block][lane]
                        * right_projection[subgroup][lane];
                }
                projection = warp_sum(projection);
                if (lane == 0) scalar[subgroup] = projection;
            }
            __syncthreads();
            const float diagonal_scalar = scalar[subgroup];
            for (int row = local_warp; row < length; row += local_warps) {
                const int j = lane * 2;
                if (j < length) {
                    const bool second = j + 1 < length;
                    half_state* address = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j;
                    const __half2 old = load_half_pair(address, second);
                    const float u_row = vectors[block][row];
                    const float w_row = 2.0f
                        * (right_projection[subgroup][row]
                           - u_row * diagonal_scalar);
                    const float w0 = 2.0f
                        * (right_projection[subgroup][j]
                           - vectors[block][j] * diagonal_scalar);
                    const float w1 = second ? 2.0f
                        * (right_projection[subgroup][j + 1]
                           - vectors[block][j + 1] * diagonal_scalar) : 0.0f;
                    const __half2 v = __floats2half2_rn(
                        vectors[block][j],
                        second ? vectors[block][j + 1] : 0.0f);
                    const __half2 w = __floats2half2_rn(w0, w1);
                    const __half2 term = __hfma2(
                        __float2half2_rn(w_row), v,
                        __hmul2(__float2half2_rn(u_row), w));
                    store_half_pair(address, __hsub2(old, term), second);
                }
            }
            __syncthreads();
'''
    source = source[:begin] + diagonal + source[end:]

    cross_begin = (
        "            // Both projections of the neighboring off-diagonal tile."
    )
    cross_end = "            __syncthreads();\n        }\n        cluster.sync();"
    begin = source.index(cross_begin)
    end = source.index(cross_end, begin)
    cross = r'''            // Both projections of the neighboring off-diagonal
            // tile.  Pair adjacent columns in FP16, accumulate each dot FP32.
            for (int row = local_warp; row < length; row += local_warps) {
                float dot = 0.0f;
                const int j = lane * 2;
                if (j < next_length) {
                    const bool second = j + 1 < next_length;
                    const half_state* address = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j;
                    const __half2 a = load_half_pair(address, second);
                    const __half2 v = __floats2half2_rn(
                        vectors[block + 1][j],
                        second ? vectors[block + 1][j + 1] : 0.0f);
                    const float2 product = __half22float2(__hmul2(a, v));
                    dot = product.x + product.y;
                }
                dot = warp_sum(dot);
                if (lane == 0) right_projection[subgroup][row] = dot;
            }
            for (int row = local_warp; row < next_length; row += local_warps) {
                float dot = 0.0f;
                const int j = lane * 2;
                if (j < length) {
                    const bool second = j + 1 < length;
                    const half_state* address = matrices + matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j;
                    const __half2 a = load_half_pair(address, second);
                    const __half2 v = __floats2half2_rn(
                        vectors[block][j],
                        second ? vectors[block][j + 1] : 0.0f);
                    const float2 product = __half22float2(__hmul2(a, v));
                    dot = product.x + product.y;
                }
                dot = warp_sum(dot);
                if (lane == 0) left_projection[subgroup][row] = dot;
            }
            __syncthreads();
            if (local_warp == 0) {
                float cross_value = 0.0f;
                if (lane < length) {
                    cross_value += vectors[block][lane]
                        * right_projection[subgroup][lane];
                }
                cross_value = warp_sum(cross_value);
                if (lane == 0) scalar[subgroup] = cross_value;
            }
            __syncthreads();
            const float cross_scalar = scalar[subgroup];

            for (int row = local_warp; row < length; row += local_warps) {
                const int j = lane * 2;
                if (j < next_length) {
                    const bool second = j + 1 < next_length;
                    half_state* address = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j;
                    const __half2 old = load_half_pair(address, second);
                    const __half2 left = __floats2half2_rn(
                        left_projection[subgroup][j],
                        second ? left_projection[subgroup][j + 1] : 0.0f);
                    const __half2 next_v = __floats2half2_rn(
                        vectors[block + 1][j],
                        second ? vectors[block + 1][j + 1] : 0.0f);
                    const float u = vectors[block][row];
                    const float alpha = -2.0f * u;
                    const float beta = -2.0f * right_projection[subgroup][row]
                        + 4.0f * u * cross_scalar;
                    __half2 updated = __hfma2(
                        __float2half2_rn(alpha), left, old);
                    updated = __hfma2(
                        __float2half2_rn(beta), next_v, updated);
                    store_half_pair(address, updated, second);
                }
            }
            for (int row = local_warp; row < next_length; row += local_warps) {
                const int j = lane * 2;
                if (j < length) {
                    const bool second = j + 1 < length;
                    half_state* address = matrices + matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j;
                    const __half2 old = load_half_pair(address, second);
                    const __half2 v = __floats2half2_rn(
                        vectors[block][j],
                        second ? vectors[block][j + 1] : 0.0f);
                    const __half2 right = __floats2half2_rn(
                        right_projection[subgroup][j],
                        second ? right_projection[subgroup][j + 1] : 0.0f);
                    const float next_u = vectors[block + 1][row];
                    const float alpha = -2.0f * left_projection[subgroup][row]
                        + 4.0f * next_u * cross_scalar;
                    const float beta = -2.0f * next_u;
                    __half2 updated = __hfma2(
                        __float2half2_rn(alpha), v, old);
                    updated = __hfma2(
                        __float2half2_rn(beta), right, updated);
                    store_half_pair(address, updated, second);
                }
            }
'''
    source = source[:begin] + cross + source[end:]
    return source


KERNEL = None


def candidate_chase(matrix: torch.Tensor):
    global KERNEL
    if KERNEL is None:
        image = sub._fast_nvrtc_compile(candidate_source(), NAME)
        KERNEL = sub.CUDAKernel(image, NAME)
    output = matrix.to(torch.float16)
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    KERNEL.launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output.float(), reflectors


@contextmanager
def patched_chase(enabled: bool):
    original = sub._e549_band32_to_tridiagonal_n1024
    if enabled:
        sub._e549_band32_to_tridiagonal_n1024 = candidate_chase
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = original


def parent(data: torch.Tensor, candidate: bool):
    with patched_chase(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs: int) -> dict:
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    names = tuple(functions)
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "samples_ms": samples,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
    }


@torch.no_grad()
def main() -> None:
    if base.source_hash() != base.EXPECTED_HASH:
        raise RuntimeError(f"source drift: {base.source_hash()}")
    torch.cuda.set_device(0)
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(base.DECLARED_SEED), "mixed"
    )
    flags, dense, repeated, clustered, exact = base.route_masks(data)
    exact_data = data[exact].contiguous()
    native = sub._e549_native_band32_mask(exact_data)
    dense_input = exact_data[~native].contiguous()
    native_input = exact_data[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense_input,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
        cluster_gram=True,
    )
    band = torch.cat((reduced, native_input), dim=0)
    candidate_chase(band)
    torch.cuda.synchronize()
    result = {
        "experiment": "E891 vector half2 B32 chase screen",
        "submission_sha256": base.source_hash(),
        "route_counts": {
            "flags": int(flags),
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "clustered": int(clustered.sum()),
            "exact": int(exact.sum()),
            "native_band": int(native.sum()),
        },
        "stage": paired(
            {
                "production": lambda: sub._e549_band32_to_tridiagonal_n1024(band),
                "candidate": lambda: candidate_chase(band),
            },
            12,
        ),
    }
    production = parent(data, False)
    candidate = parent(data, True)
    result["production_checker"] = list(check_implementation(data, production))
    result["candidate_checker"] = list(check_implementation(data, candidate))
    result["finite"] = bool(
        torch.isfinite(candidate[0]).all() and torch.isfinite(candidate[1]).all()
    )
    result["parent"] = None
    if (
        result["candidate_checker"][0]
        and result["stage"]["median_paired_saving_ms"] >= 3.0
    ):
        result["parent"] = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            12,
        )
    result["decision"] = "CONTINUE" if result["parent"] else "CLOSE"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
