"""E924: current-source cost gate for packetizing the n1024 B32 chase.

The production kernel constructs the complete reflector chain for one output
column and then updates all diagonal/cross tiles before advancing to the next
column.  This experiment compiles the exact generated production source and a
diagnostic variant that preserves reflector construction/stores but elides
all matrix updates.  The latter is not a solver; it is a lower-bound ledger
for the part a compact-WY packet must actually shorten.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
BASE_NAME = "e924_exact_generated_base"
CHAIN_NAME = "e924_chain_only"
PACKET4_CHAIN_NAME = "e928_packet4_chain_ideal"
OUTPUT = ROOT / "results/e927_mixed1024_packet_budget_801985b8.json"


class _CapturedSource(Exception):
    pass


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def generated_source() -> str:
    """Capture the source after every production E549 rewrite."""
    original = sub._fast_nvrtc_compile

    def capture(source: str, name: str):
        raise _CapturedSource(source, name)

    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except _CapturedSource as captured:
        source, name = captured.args
    else:
        raise RuntimeError("production source capture did not intercept compilation")
    finally:
        sub._fast_nvrtc_compile = original
    if name != sub._E549_BAND32_N1024_CLUSTER4_NAME:
        raise RuntimeError(f"unexpected generated kernel {name}")
    return source


def chain_only_source(source: str) -> str:
    """Keep v-chain construction and reflector stores, remove tile updates."""
    start_marker = "        // Only rank 0 owns the prefix row/column.\n"
    tail_marker = "        cluster.sync();\n    }\n}\n"
    if source.count(start_marker) != 1 or not source.endswith(tail_marker):
        raise RuntimeError("production chase anchors changed")
    start = source.index(start_marker)
    tail = len(source) - len(tail_marker)
    replacement = (
        "        // E924 diagnostic: the preceding reflector chain and all\n"
        "        // mathematically active global reflector stores are retained.\n"
        "        // Matrix prefix/diagonal/cross updates are intentionally elided.\n"
    )
    return source[:start] + replacement + source[tail:]


def packet4_chain_source(source: str) -> str:
    """Ideal four-sweep chain throughput model.

    This deliberately runs on the unmodified input matrix, so it is not a
    solver candidate.  Four 8-warp subgroups construct the exact chain that
    the chain-only kernel would construct for four adjacent columns.  It
    measures whether amortizing CTA barriers across four sweeps has enough
    hardware budget to justify implementing the true dependency wavefront.
    """
    source = chain_only_source(source)
    old_loop = (
        "    for (int output_column = 0; output_column < n - 2; "
        "++output_column) {\n"
    )
    new_loop = '''    for (int packet_column = 0; packet_column < n - 2;
         packet_column += 4) {
        const int subgroup = warp >> 3;
        const int local_warp = warp & 7;
        const int candidate_column = packet_column + subgroup;
        const bool active = candidate_column < n - 2;
        const int packet_block_count =
            (n - packet_column - 2 + bandwidth - 1) / bandwidth;
        const int candidate_block_count = active
            ? (n - candidate_column - 2 + bandwidth - 1) / bandwidth : 0;
        // At a 32-column boundary the last subgroup would execute one fewer
        // CTA barrier.  Reuse the packet head only for this diagnostic edge
        // so every warp follows one convergent loop count.
        const int output_column = candidate_block_count == packet_block_count
            ? candidate_column : packet_column;
'''
    if source.count(old_loop) != 1:
        raise RuntimeError("outer output-column loop changed")
    source = source.replace(old_loop, new_loop, 1)
    block_count = (
        "        const int block_count = "
        "(remaining + bandwidth - 1) / bandwidth;\n"
    )
    if source.count(block_count) != 1:
        raise RuntimeError("block-count anchor changed")
    source = source.replace(
        block_count,
        "        const int block_count = packet_block_count;\n",
        1,
    )

    old_vectors = "    __shared__ float vectors[max_blocks][storage_band];\n"
    new_vectors = (
        "    __shared__ float packet_vectors[4][max_blocks][storage_band];\n"
    )
    if source.count(old_vectors) != 1:
        raise RuntimeError("vector declaration changed")
    source = source.replace(old_vectors, new_vectors, 1)
    source = source.replace("vectors[", "packet_vectors[subgroup][")
    source = source.replace(
        "packet_packet_vectors[subgroup][4][max_blocks][storage_band]",
        "packet_vectors[4][max_blocks][storage_band]",
        1,
    )

    old_chain = "    __shared__ float chain_tile[2][32][32];\n"
    new_chain = "    __shared__ float packet_chain_tile[4][2][32][32];\n"
    if source.count(old_chain) != 1:
        raise RuntimeError("chain-tile declaration changed")
    source = source.replace(old_chain, new_chain, 1)
    source = source.replace("chain_tile[", "packet_chain_tile[subgroup][")
    source = source.replace(
        "packet_packet_chain_tile[subgroup][4][2][32][32]",
        "packet_chain_tile[4][2][32][32]",
        1,
    )

    # The update-only shared arrays are dead after chain_only_source.  Remove
    # their declarations explicitly so the ideal packet's footprint reflects
    # only vectors and two parity chain tiles.
    for declaration in (
        "    __shared__ float left_projection[4][storage_band];\n",
        "    __shared__ float right_projection[4][storage_band];\n",
        "    __shared__ float scalar[4];\n",
        "    __shared__ float diagonal_tile[4][32][32];\n",
        "    __shared__ float upper_tile[4][32][32];\n",
        "    __shared__ float lower_tile[4][32][32];\n",
    ):
        if source.count(declaration) != 1:
            raise RuntimeError(f"dead shared declaration changed: {declaration!r}")
        source = source.replace(declaration, "", 1)

    # Each subgroup's warp zero constructs/normalizes the local reflector.
    source = source.replace("if (warp == 0)", "if (local_warp == 0)")

    # Four rows per subgroup warp replace one row per full-CTA warp.
    source = source.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = local_warp; row < length; row += 8)",
    )

    first_prefetch = '''            if (warp < length && lane < bandwidth) {
                const int dst = __cvta_generic_to_shared(
                    &packet_chain_tile[subgroup][1][warp][lane]);
                const float* src = matrices + matrix_base
                    + (long long)(support_start + warp) * n
                    + first_support + lane;
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 4;"
                    :: "r"(dst), "l"(src));
            }'''
    first_packet = '''            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = local_warp + 8 * q;
                if (row < length && lane < bandwidth) {
                    const int dst = __cvta_generic_to_shared(
                        &packet_chain_tile[subgroup][1][row][lane]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + first_support + lane;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst), "l"(src));
                }
            }'''
    if source.count(first_prefetch) != 1:
        raise RuntimeError("first chain prefetch changed")
    source = source.replace(first_prefetch, first_packet, 1)

    next_prefetch = '''                if (warp < next_length && lane < bandwidth) {
                    const int dst = __cvta_generic_to_shared(
                        &packet_chain_tile[subgroup][(block + 1) & 1][warp][lane]);
                    const float* src = matrices + matrix_base
                        + (long long)(next_support + warp) * n
                        + next_previous + lane;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst), "l"(src));
                }'''
    next_packet = '''                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = local_warp + 8 * q;
                    if (row < next_length && lane < bandwidth) {
                        const int dst = __cvta_generic_to_shared(
                            &packet_chain_tile[subgroup][(block + 1) & 1][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + row) * n
                            + next_previous + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }'''
    if source.count(next_prefetch) != 1:
        raise RuntimeError("next chain prefetch changed")
    source = source.replace(next_prefetch, next_packet, 1)

    # Inactive lanes in the two-column tail execute the same convergent work
    # but must not race the last active reflector's global stores.
    source = source.replace(
        "reflectors[destination + i0] = x0;",
        "if (active) reflectors[destination + i0] = x0;",
    ).replace(
        "reflectors[destination + i1] = x1;",
        "if (active) reflectors[destination + i1] = x1;",
    )
    return source


def compile_kernel(source: str, old_name: str, new_name: str):
    if source.count(old_name) != 1:
        raise RuntimeError(f"kernel-name anchor count={source.count(old_name)}")
    source = source.replace(old_name, new_name, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, new_name), new_name)


@torch.no_grad()
def exact_band() -> torch.Tensor:
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = data[~(dense | repeated | clustered)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0)


@torch.no_grad()
def launch(matrix: torch.Tensor, kernel):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel.launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def active_reflectors(workspace: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros((1024, 32, 64), device=workspace.device, dtype=torch.bool)
    for column in range(1022):
        count = (1024 - column - 2 + 31) // 32
        mask[column, :count, :32] = True
    return workspace[:, mask]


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


def paired(base, candidate, pairs: int = 20):
    base()
    candidate()
    candidate()
    base()
    torch.cuda.synchronize()
    base_samples = []
    candidate_samples = []
    for index in range(pairs):
        order = ((base_samples, base), (candidate_samples, candidate))
        if index & 1:
            order = tuple(reversed(order))
        for samples, function in order:
            samples.append(elapsed(function))
    return {
        "base_median_ms": statistics.median(base_samples),
        "candidate_median_ms": statistics.median(candidate_samples),
        "base_samples_ms": base_samples,
        "candidate_samples_ms": candidate_samples,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    source = generated_source()
    old_name = sub._E549_BAND32_N1024_CLUSTER4_NAME
    base_kernel = compile_kernel(source, old_name, BASE_NAME)
    chain_kernel = compile_kernel(chain_only_source(source), old_name, CHAIN_NAME)
    packet4_kernel = compile_kernel(
        packet4_chain_source(source), old_name, PACKET4_CHAIN_NAME
    )
    band = exact_band()
    if band.shape[0] != 31:
        raise RuntimeError(f"expected exact31, got {band.shape[0]}")

    production = sub._e549_band32_to_tridiagonal_n1024(band)
    generated = launch(band, base_kernel)
    scalar_chain = launch(band, chain_kernel)
    packet4_chain = launch(band, packet4_kernel)
    equality = {
        "tridiagonal": bool(torch.equal(production[0], generated[0])),
        "active_reflectors": bool(torch.equal(
            active_reflectors(production[1]), active_reflectors(generated[1])
        )),
        "packet4_matches_scalar_chain": bool(torch.equal(
            active_reflectors(scalar_chain[1]),
            active_reflectors(packet4_chain[1]),
        )),
    }
    timing = paired(
        lambda: launch(band, base_kernel),
        lambda: launch(band, chain_kernel),
    )
    packet_timing = paired(
        lambda: launch(band, chain_kernel),
        lambda: launch(band, packet4_kernel),
    )
    base_ms = timing["base_median_ms"]
    chain_ms = timing["candidate_median_ms"]
    result = {
        "experiment": "E924 mixed1024 packetization cost gate",
        "submission_sha256": observed,
        "batch": int(band.shape[0]),
        "generated_source_matches_production": equality,
        "timing": timing,
        "ideal_packet4_timing": packet_timing,
        "ledger": {
            "reflector_chain_plus_required_stores_ms": chain_ms,
            "matrix_update_remainder_ms": base_ms - chain_ms,
            "chain_fraction": chain_ms / base_ms,
            "ideal_packet4_chain_ms": packet_timing["candidate_median_ms"],
            "ideal_packet4_chain_saving_ms": (
                packet_timing["base_median_ms"]
                - packet_timing["candidate_median_ms"]
            ),
            "required_parent_saving_ms": 4.0,
            "interpretation": (
                "A viable packet must shorten the reflector chain itself; "
                "making only diagonal/cross updates free cannot be assumed."
            ),
        },
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
