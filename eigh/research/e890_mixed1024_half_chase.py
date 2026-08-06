"""E890: FP16-state, FP32-reflector screen for mixed1024's B32 chase.

This is deliberately research-only.  It preserves the production cluster4
ownership and subgroup schedule, but stores the evolving band matrix in FP16.
All reductions, Householder construction, reflectors, the tridiagonal solve,
replay, and polar cleanup remain FP32.  The first screen uses the official
mixed1024 input whose exact-route rows are safely inside FP16 range.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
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
from utils import clear_l2_cache


EXPECTED_HASH = "c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896"
DECLARED_SEED = 770002
NAME = "e890_band32_n1024_cluster4_half_state"
OUTPUT = ROOT / "results/e890_mixed1024_half_chase_c2a2cdf3.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = (
        sub._e184_n512_cluster2_source()
        .replace("#include <cuda_runtime.h>",
                 "#include <cuda_runtime.h>\n"
                 "#define __CUDA_NO_HALF_OPERATORS__\n"
                 "#include <cuda_fp16.h>\n"
                 "struct half_state {\n"
                 "    __half value;\n"
                 "    __device__ operator float() const {\n"
                 "        return __half2float(value);\n"
                 "    }\n"
                 "    __device__ half_state& operator=(float input) {\n"
                 "        value = __float2half_rn(input);\n"
                 "        return *this;\n"
                 "    }\n"
                 "    __device__ half_state& operator-=(float input) {\n"
                 "        value = __float2half_rn(__half2float(value) - input);\n"
                 "        return *this;\n"
                 "    }\n"
                 "};\n"
                 "static_assert(sizeof(half_state) == 2, \"half state layout\");")
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;",
                 "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )

    # Every rank reads the reflector-chain tiles before disjoint ranks update
    # them.  Match the production n1024 ordering boundary.
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("reflector/update boundary changed")
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)

    # Match production's four independent 8-warp subgroups for full waves.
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
    header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(header) != 1:
        raise RuntimeError("owned-block loop changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n"
        "            const bool quad = block_wave + 13 < block_count;\n"
        "            const int subgroup = quad ? (warp >> 3) : 0;\n"
        "            const int local_warp = quad ? (warp & 7) : warp;\n"
        "            const int local_warps = quad ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 4;",
    )
    segment = segment.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = local_warp; row < length; row += local_warps)",
    ).replace(
        "for (int row = warp; row < next_length; row += warps)",
        "for (int row = local_warp; row < next_length; row += local_warps)",
    ).replace(
        "if (warp == 0)", "if (local_warp == 0)"
    ).replace(
        "right_projection[", "right_projection[subgroup]["
    ).replace(
        "left_projection[", "left_projection[subgroup]["
    ).replace(
        "if (lane == 0) scalar = projection;",
        "if (lane == 0) scalar[subgroup] = projection;",
    ).replace(
        "const float diagonal_scalar = scalar;",
        "const float diagonal_scalar = scalar[subgroup];",
    ).replace(
        "if (lane == 0) scalar = cross;",
        "if (lane == 0) scalar[subgroup] = cross;",
    ).replace(
        "const float cross_scalar = scalar;",
        "const float cross_scalar = scalar[subgroup];",
    )
    source = source[:start] + segment + source[end:]

    # Loads convert to FP32 through CUDA's half conversion; every similarity
    # update is rounded only when committed back to the evolving state.
    source = source.replace(
        "    float* __restrict__ matrices,",
        "    half_state* __restrict__ matrices,",
        1,
    )
    return source


def build_kernel():
    image = sub._fast_nvrtc_compile(candidate_source(), NAME)
    return sub.CUDAKernel(image, NAME)


KERNEL = None


def candidate_chase(matrix: torch.Tensor):
    global KERNEL
    if KERNEL is None:
        KERNEL = build_kernel()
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


def route_masks(data: torch.Tensor):
    flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return flags, dense, repeated, clustered, exact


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


def paired(functions: dict[str, object], pairs: int) -> dict:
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
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    torch.cuda.set_device(0)
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )
    flags, dense, repeated, clustered, exact = route_masks(data)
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

    # Compile before any measurement.
    candidate_chase(band)
    torch.cuda.synchronize()
    result = {
        "experiment": "E890 FP16-state B32 chase screen",
        "submission_sha256": source_hash(),
        "route_counts": {
            "flags": int(flags),
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "clustered": int(clustered.sum()),
            "exact": int(exact.sum()),
            "native_band": int(native.sum()),
        },
        "band_abs_max": float(band.abs().max()),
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
    stage_saving = result["stage"]["median_paired_saving_ms"]
    if result["candidate_checker"][0] and stage_saving >= 3.0:
        result["parent"] = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            12,
        )
    result["decision"] = (
        "CONTINUE" if result["parent"] is not None else "CLOSE"
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
