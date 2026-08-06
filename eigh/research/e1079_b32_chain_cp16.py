"""E1079: vectorize the B32 reflector-chain tile copies.

The chain producer previously issued one 4-byte cp.async per matrix element.
Columns are not generally 16-byte aligned, so this variant aligns each source
row downward, copies eight aligned float4 chunks, and copies only the 0--3
prefix-dependent trailing floats separately.  Arithmetic and reduction order
are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e1075_b32_pure_producer as capture
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1079_b32_chain_cp16.json"
NAME = "e1079_b32_chain_aligned_cp16"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source, old_name = capture.production_source()
    source = source.replace(old_name, NAME, 1)
    old_shared = "    __shared__ float chain_tile[2][32][32];"
    new_shared = "    __shared__ __align__(16) float chain_tile[2][32][36];"
    if source.count(old_shared) != 1:
        raise RuntimeError("chain shared anchor changed")
    source = source.replace(old_shared, new_shared, 1)

    support = "        const int first_support = output_column + 1;\n"
    if source.count(support) != 1:
        raise RuntimeError("chain prefix anchor changed")
    source = source.replace(
        support,
        support
        + "        const int chain_prefix = first_support & 3;\n"
        + "        const int chain_aligned_first = first_support - chain_prefix;\n",
        1,
    )

    initial = r'''            if (warp < length && lane < bandwidth) {
                const int dst = __cvta_generic_to_shared(
                    &chain_tile[1][warp][lane]);
                const float* src = matrices + matrix_base
                    + (long long)(support_start + warp) * n
                    + first_support + lane;
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 4;"
                    :: "r"(dst), "l"(src));
            }
'''
    initial_cp16 = r'''            if (warp < length) {
                if (lane < 8) {
                    const int column = lane << 2;
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[1][warp][column]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + warp) * n
                        + chain_aligned_first + column;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 16;"
                        :: "r"(dst), "l"(src));
                } else if (lane < 8 + chain_prefix) {
                    const int column = 32 + lane - 8;
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[1][warp][column]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + warp) * n
                        + chain_aligned_first + column;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst), "l"(src));
                }
            }
'''
    if source.count(initial) != 2:
        raise RuntimeError(f"initial chain-copy anchor changed: {source.count(initial)}")
    source = source.replace(initial, initial_cp16)

    following = r'''                if (warp < next_length && lane < bandwidth) {
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[(block + 1) & 1][warp][lane]);
                    const float* src = matrices + matrix_base
                        + (long long)(next_support + warp) * n
                        + next_previous + lane;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst), "l"(src));
                }
'''
    following_cp16 = r'''                if (warp < next_length) {
                    const int aligned_previous = next_previous - chain_prefix;
                    if (lane < 8) {
                        const int column = lane << 2;
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][warp][column]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + warp) * n
                            + aligned_previous + column;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 16;"
                            :: "r"(dst), "l"(src));
                    } else if (lane < 8 + chain_prefix) {
                        const int column = 32 + lane - 8;
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][warp][column]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + warp) * n
                            + aligned_previous + column;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
'''
    if source.count(following) != 2:
        raise RuntimeError(f"following chain-copy anchor changed: {source.count(following)}")
    source = source.replace(following, following_cp16)

    chain_load = "chain_tile[block & 1][row][j] * h_column"
    if source.count(chain_load) != 2:
        raise RuntimeError(f"chain-load anchor changed: {source.count(chain_load)}")
    source = source.replace(
        chain_load, "chain_tile[block & 1][row][j + chain_prefix] * h_column"
    )
    return source


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel().launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, enabled):
    with patched(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
    }
    stage = None
    checker = None
    parent_timing = None
    if equality["matrix"] and equality["reflectors"]:
        stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
        output = parent(matrix, True)
        checker = list(check_implementation(matrix, output))
        del output
        if checker[0] and stage["paired_saving_median_ms"] >= 0.10:
            parent_timing = harness.paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 20
            )
    result = {
        "experiment": "E1079 B32 aligned cp16 reflector chain",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
