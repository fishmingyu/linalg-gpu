"""E995a: p=2 local-packet mathematics and hard bound for the n1024 B32 chase.

Two adjacent output-column sweeps are the smallest genuinely blocked bulge
packet.  Unlike the closed p=8 spatial regrouping, their shifted B32 supports
have a 33-row union.  This source-locked oracle captures the exact production
reflectors for columns 62:64, composes the same-spatial p=2 factors, measures
the product bandwidth/fill and residual against production, and records an
optimistic local-flush traffic bound before any CUDA implementation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e995a_packet2_math_bound_e33fa851.json"
PANEL_LOW = 62
PANEL_HIGH = 64
SPATIAL_BLOCKS = 30


class CapturedSource(Exception):
    pass


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def generated_source():
    original = sub._fast_nvrtc_compile
    def capture(source, name):
        raise CapturedSource(source, name)
    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except CapturedSource as value:
        source, name = value.args
    finally:
        sub._fast_nvrtc_compile = original
    if name != sub._E549_BAND32_N1024_CLUSTER4_NAME:
        raise RuntimeError(name)
    return source


def compile_range(source, start, end, name):
    old_name = sub._E549_BAND32_N1024_CLUSTER4_NAME
    loop = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    replacement = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    if source.count(loop) != 1 or source.count(old_name) != 1:
        raise RuntimeError("generated source anchors changed")
    source = source.replace(loop, replacement, 1).replace(old_name, name, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def compile_chain_only_range(source, start, end, name):
    old_name = sub._E549_BAND32_N1024_CLUSTER4_NAME
    loop = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    replacement = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    source = source.replace(loop, replacement, 1)
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    tail_marker = "        cluster.sync();\n    }\n}\n"
    if source.count(marker) != 1 or not source.endswith(tail_marker):
        raise RuntimeError("chain-only anchors changed")
    begin = source.index(marker)
    tail = len(source) - len(tail_marker)
    source = source[:begin] + source[tail:]
    source = source.replace(old_name, name, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def launch(matrix, kernel, reflectors=None):
    output = matrix.clone()
    if reflectors is None:
        reflectors = torch.zeros(
            (matrix.shape[0], 1024, 32, 64), device=matrix.device
        )
    kernel.launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    return output, reflectors


@triton.jit
def build_p2_operators(reflectors, operators, spatial_blocks: tl.constexpr):
    batch = tl.program_id(0)
    spatial = tl.program_id(1)
    local = tl.arange(0, 64)
    rank = tl.arange(0, 16)
    active = rank < 2
    column = 63 - rank
    lane = local[:, None] - (1 - rank[None, :])
    support = column[None, :] + 1 + spatial * 32
    mask = active[None, :] & (lane >= 0) & (lane < 32) & (support + lane < 1024)
    vectors = tl.load(
        reflectors + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial) * 64 + lane,
        mask=mask,
        other=0.0,
    )
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
    row, col = rank[:, None], rank[None, :]
    triangular = tl.where((row == col) & active[:, None], 2.0, 0.0).to(tl.float32)
    for current in tl.static_range(1, 16):
        gram_column = tl.sum(tl.where(col == current, gram, 0.0), axis=1)
        overlap = tl.sum(
            tl.where(col < current, triangular * gram_column[None, :], 0.0),
            axis=1,
        )
        triangular = tl.where(
            (col == current) & (row < current), (-2.0 * overlap)[:, None], triangular
        )
    weighted = tl.dot(vectors, tl.trans(triangular), input_precision="ieee")
    product = tl.dot(weighted, tl.trans(vectors), input_precision="ieee")
    rr, cc = local[:, None], local[None, :]
    operator = tl.where(rr == cc, 1.0, 0.0) - product
    base = (batch * spatial_blocks + spatial) * 64 * 64
    tl.store(operators + base + rr * 64 + cc, operator)


@triton.jit
def apply_p2_right(matrix, operators, spatial_blocks: tl.constexpr):
    batch = tl.program_id(0)
    row_tile = tl.program_id(1)
    rows = row_tile * 32 + tl.arange(0, 32)
    local = tl.arange(0, 64)
    rr, cc = local[:, None], local[None, :]
    base = batch * 1024 * 1024
    for reverse in tl.range(0, spatial_blocks):
        spatial = spatial_blocks - 1 - reverse
        start = 63 + spatial * 32
        columns = start + local
        mask = columns < 1024
        operator = tl.load(
            operators + (batch * spatial_blocks + spatial) * 64 * 64 + rr * 64 + cc
        )
        tile = tl.load(
            matrix + base + rows[:, None] * 1024 + columns[None, :],
            mask=mask[None, :], other=0.0,
        )
        tile = tl.dot(tile, operator, input_precision="ieee")
        tl.store(
            matrix + base + rows[:, None] * 1024 + columns[None, :],
            tile, mask=mask[None, :],
        )


@triton.jit
def apply_p2_left(matrix, operators, spatial_blocks: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    columns = column_tile * 32 + tl.arange(0, 32)
    local = tl.arange(0, 64)
    rr, cc = local[:, None], local[None, :]
    base = batch * 1024 * 1024
    for reverse in tl.range(0, spatial_blocks):
        spatial = spatial_blocks - 1 - reverse
        start = 63 + spatial * 32
        rows = start + local
        mask = rows < 1024
        operator = tl.load(
            operators + (batch * spatial_blocks + spatial) * 64 * 64 + rr * 64 + cc
        )
        tile = tl.load(
            matrix + base + rows[:, None] * 1024 + columns[None, :],
            mask=mask[:, None], other=0.0,
        )
        tile = tl.dot(tl.trans(operator), tile, input_precision="ieee")
        tl.store(
            matrix + base + rows[:, None] * 1024 + columns[None, :],
            tile, mask=mask[:, None],
        )


@triton.jit
def apply_p2_left_local(matrix, operators, spatial_blocks: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    columns = column_tile * 32 + tl.arange(0, 32)
    local = tl.arange(0, 64)
    rr, cc = local[:, None], local[None, :]
    base = batch * 1024 * 1024
    for reverse in tl.range(0, spatial_blocks):
        spatial = spatial_blocks - 1 - reverse
        start = 63 + spatial * 32
        # Q_s differs from identity on 33 rows.  Before the left action the
        # active matrix is B32, hence only the four neighboring column tiles
        # can contribute to these rows.
        if (column_tile * 32 < start + 65) & ((column_tile + 1) * 32 > start - 32):
            rows = start + local
            mask = rows < 1024
            operator = tl.load(
                operators + (batch * spatial_blocks + spatial) * 64 * 64
                + rr * 64 + cc
            )
            tile = tl.load(
                matrix + base + rows[:, None] * 1024 + columns[None, :],
                mask=mask[:, None], other=0.0,
            )
            tile = tl.dot(tl.trans(operator), tile, input_precision="ieee")
            tl.store(
                matrix + base + rows[:, None] * 1024 + columns[None, :],
                tile, mask=mask[:, None],
            )


@triton.jit
def apply_p2_right_local(matrix, operators, spatial_blocks: tl.constexpr):
    batch = tl.program_id(0)
    row_tile = tl.program_id(1)
    rows = row_tile * 32 + tl.arange(0, 32)
    local = tl.arange(0, 64)
    rr, cc = local[:, None], local[None, :]
    base = batch * 1024 * 1024
    for reverse in tl.range(0, spatial_blocks):
        spatial = spatial_blocks - 1 - reverse
        start = 63 + spatial * 32
        # Q.T A has at most B94 support before the right action.  Restrict the
        # consumer to the eight row tiles intersecting that support.
        if (row_tile * 32 < start + 127) & ((row_tile + 1) * 32 > start - 94):
            columns = start + local
            mask = columns < 1024
            operator = tl.load(
                operators + (batch * spatial_blocks + spatial) * 64 * 64
                + rr * 64 + cc
            )
            tile = tl.load(
                matrix + base + rows[:, None] * 1024 + columns[None, :],
                mask=mask[None, :], other=0.0,
            )
            tile = tl.dot(tile, operator, input_precision="ieee")
            tl.store(
                matrix + base + rows[:, None] * 1024 + columns[None, :],
                tile, mask=mask[None, :],
            )


@torch.no_grad()
def operators(reflectors):
    result = torch.empty(
        (reflectors.shape[0], SPATIAL_BLOCKS, 64, 64), device=reflectors.device
    )
    build_p2_operators[(reflectors.shape[0], SPATIAL_BLOCKS)](
        reflectors, result, spatial_blocks=SPATIAL_BLOCKS,
        num_warps=2, num_stages=1
    )
    return result


@torch.no_grad()
def compact(checkpoint, op):
    output = checkpoint.clone()
    apply_p2_left[(output.shape[0], 32)](
        output, op, spatial_blocks=SPATIAL_BLOCKS, num_warps=2, num_stages=1
    )
    apply_p2_right[(output.shape[0], 32)](
        output, op, spatial_blocks=SPATIAL_BLOCKS, num_warps=2, num_stages=1
    )
    return output


@torch.no_grad()
def compact_local(checkpoint, op):
    output = checkpoint.clone()
    apply_p2_left_local[(output.shape[0], 32)](
        output, op, spatial_blocks=SPATIAL_BLOCKS, num_warps=2, num_stages=1
    )
    apply_p2_right_local[(output.shape[0], 32)](
        output, op, spatial_blocks=SPATIAL_BLOCKS, num_warps=2, num_stages=1
    )
    return output


def elapsed(function):
    clear_l2_cache()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record(); output = function(); b.record(); b.synchronize()
    value = float(a.elapsed_time(b)); del output
    return value


@torch.no_grad()
def exact_band():
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    exact = data[~(dense | (repeated & ~(dense | clustered)) | clustered)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False,
        symmetric_update=True, cluster_gram=True,
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0)


@torch.no_grad()
def main():
    if digest() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest()}")
    source = generated_source()
    prefix_kernel = compile_range(source, 0, PANEL_LOW, "e995a_prefix_0_62")
    panel_kernel = compile_range(source, PANEL_LOW, PANEL_HIGH, "e995a_panel_62_64")
    remainder_kernel = compile_range(source, PANEL_HIGH, 1022, "e995a_remainder_64_1022")
    chain_kernel = compile_chain_only_range(
        source, PANEL_LOW, PANEL_HIGH, "e995a_chain_only_62_64"
    )
    band = exact_band()
    checkpoint, reflectors = launch(band, prefix_kernel)
    production, reflectors = launch(checkpoint, panel_kernel, reflectors)
    op = operators(reflectors)
    candidate = compact(checkpoint, op)
    local_candidate = compact_local(checkpoint, op)
    delta = candidate - production
    local_delta = local_candidate - production
    axes = torch.arange(1024, device=band.device)
    active_band = (axes[:, None] - axes[None, :]).abs() <= 32
    local_band_delta = local_delta[:, active_band]

    # Rejoin the unchanged production chase at column 64, then run the exact
    # tridiagonal solve, sparse-WY replay, and both production polar steps.
    candidate_tri, candidate_reflectors = launch(
        candidate, remainder_kernel, reflectors
    )
    candidate_vectors, candidate_values = sub._e549_tridiag_solve1024(
        candidate_tri
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    candidate_vectors = sub._e549_sparse_wy1024_replay(
        candidate_vectors, candidate_reflectors
    )
    for _ in range(2):
        gram = candidate_vectors.mT @ candidate_vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        candidate_vectors = candidate_vectors @ gram
    torch.set_float32_matmul_precision(previous)
    end_to_end_checker = list(
        check_implementation(band, (candidate_vectors, candidate_values))
    )

    # Compose Q for one matrix and expose the exact structural fill of the p2 product.
    q = torch.eye(1024, device=band.device)[None]
    apply_p2_right[(1, 32)](
        q, op[:1], spatial_blocks=SPATIAL_BLOCKS, num_warps=2, num_stages=1
    )
    index = torch.arange(1024, device=band.device)
    distance = (index[:, None] - index[None, :]).abs()[None]
    nonzero = q != 0.0
    structure = {
        "exact_nonzeros": int(nonzero.sum()),
        "exact_bandwidth": int(distance[nonzero].amax()),
        "nonzeros_beyond_64": int((nonzero & (distance > 64)).sum()),
        "nonzeros_beyond_128": int((nonzero & (distance > 128)).sum()),
    }
    del q

    functions = {
        "clone_only": lambda: checkpoint.clone(),
        "chain_only_p2_lower_bound": lambda: launch(checkpoint, chain_kernel),
        "production_p2_panel": lambda: launch(checkpoint, panel_kernel),
        "known_reflector_build_plus_global_compact": lambda: compact(checkpoint, operators(reflectors)),
        "known_operator_global_compact": lambda: compact(checkpoint, op),
        "known_reflector_build_plus_local_compact": lambda: compact_local(checkpoint, operators(reflectors)),
        "known_operator_local_compact": lambda: compact_local(checkpoint, op),
    }
    for function in functions.values():
        function()
    samples = {name: [] for name in functions}
    for pair in range(20):
        names = tuple(functions)
        names = names[pair % 3 :] + names[: pair % 3]
        for name in names:
            samples[name].append(elapsed(functions[name]))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    optimistic_packet_floor = (
        medians["chain_only_p2_lower_bound"]
        + medians["known_reflector_build_plus_local_compact"]
        - medians["clone_only"]
    )

    b = 32
    block_counts = [(1024 - column - 2 + b - 1) // b for column in range(62, 64)]
    production_tile_elements_rw = sum(
        2 * (blocks * b * b + 2 * (blocks - 1) * b * b)
        for blocks in block_counts
    )
    packet_local_elements_rw = 2 * sum(
        33 * 33 + 2 * 33 * 32 for _ in range(max(block_counts))
    )
    result = {
        "experiment": "E995a p2 packet math and hard bound",
        "submission_sha256": digest(),
        "batch": int(band.shape[0]),
        "segment": [62, 64],
        "difference_vs_production": {
            "bitwise": bool(torch.equal(candidate, production)),
            "max_abs": float(delta.abs().amax()),
            "relative_frobenius": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(production)),
            "nonfinite": int((~torch.isfinite(candidate)).sum()),
        },
        "local_difference_vs_production": {
            "bitwise": bool(torch.equal(local_candidate, production)),
            "max_abs": float(local_delta.abs().amax()),
            "relative_frobenius": float(torch.linalg.vector_norm(local_delta) / torch.linalg.vector_norm(production)),
            "nonfinite": int((~torch.isfinite(local_candidate)).sum()),
            "active_b32_max_abs": float(local_band_delta.abs().amax()),
            "active_b32_relative_frobenius": float(
                torch.linalg.vector_norm(local_band_delta)
                / torch.linalg.vector_norm(production[:, active_band])
            ),
        },
        "operator_product_structure": structure,
        "one_packet_end_to_end_checker": end_to_end_checker,
        "timing_ms": medians,
        "samples_ms": samples,
        "hard_bound": {
            "production_tile_elements_read_write": production_tile_elements_rw,
            "ideal_local_packet_elements_read_write": packet_local_elements_rw,
            "ideal_traffic_reduction_fraction": 1.0 - packet_local_elements_rw / production_tile_elements_rw,
            "fixed_full_chase_reflector_producer_store_ms": 13.415,
            "full_chase_update_side_ms": 8.289,
            "maximum_update_only_saving_ms": 8.289,
            "target_saving_ms": 0.7,
            "p2_segment_production_ms": medians["production_p2_panel"],
            "p2_chain_only_lower_bound_ms": medians["chain_only_p2_lower_bound"],
            "clone_ms": medians["clone_only"],
            "incorrect_minimal_build_local_replay_ms": medians["known_reflector_build_plus_local_compact"],
            "optimistic_chain_plus_incorrect_local_floor_ms": optimistic_packet_floor,
            "optimistic_segment_saving_ms": medians["production_p2_panel"] - optimistic_packet_floor,
        },
        "decision": "MATH_GATE_ONLY",
        "submission_modified": False,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
