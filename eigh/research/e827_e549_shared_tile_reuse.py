"""E827: reuse E549 diagonal/cross tiles from shared memory.

NCU on E825 reports 24.2 GB requested global loads and a 24.4% long-
scoreboard stall fraction.  Each tile is read once for its projection and
again for its update.  This candidate stores the first coalesced load in
shared memory and reuses it for the update.  It preserves FP32 arithmetic,
the safe-quad ownership schedule, and every existing CTA/cluster barrier.
Production is patched only in process.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_safe_quad as quad
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e827_e549_shared_tile_reuse.json"
NAME = "e827_e549_shared_tile_reuse"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"expected one source anchor, got {source.count(old)}: {old[:80]!r}")
    return source.replace(old, new, 1)


def candidate_source():
    source = quad.safe_source(NAME, quad=True)
    source = replace_once(
        source,
        "    __shared__ float scalar[4];",
        "    __shared__ float scalar[4];\n"
        "    __shared__ float diagonal_tile[4][32][32];\n"
        "    __shared__ float upper_tile[4][32][32];\n"
        "    __shared__ float lower_tile[4][32][32];",
    )

    old = """                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] * vectors[block][j];"""
    new = """                    const float tile_value = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j];
                    diagonal_tile[subgroup][row][j] = tile_value;
                    dot += tile_value * vectors[block][j];"""
    source = replace_once(source, old, new)

    old = """                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;"""
    new = """                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = diagonal_tile[subgroup][row][j]
                        - (w_row * vectors[block][j] + u_row * w_j);"""
    source = replace_once(source, old, new)

    old = """                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] * vectors[block + 1][j];"""
    new = """                    const float tile_value = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j];
                    upper_tile[subgroup][row][j] = tile_value;
                    dot += tile_value * vectors[block + 1][j];"""
    source = replace_once(source, old, new)

    old = """                    dot += matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] * vectors[block][j];"""
    new = """                    const float tile_value = matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j];
                    lower_tile[subgroup][row][j] = tile_value;
                    dot += tile_value * vectors[block][j];"""
    source = replace_once(source, old, new)

    old = """                    const float updated = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]"""
    new = """                    const float updated = upper_tile[subgroup][row][j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]"""
    source = replace_once(source, old, new)

    old = """                    const float updated = matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]"""
    new = """                    const float updated = lower_tile[subgroup][row][j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]"""
    source = replace_once(source, old, new)
    return source


_KERNEL = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)
    return _KERNEL


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32)
    kernel().launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    return output, reflectors


@contextlib.contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def common_band(matrix):
    exact = matrix[quad.exact_mask(matrix)].contiguous()
    return quad.common_band(exact)[0]


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new)) if not index & 1 else ((True, new), (False, old))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        a.append(row[False]); b.append(row[True]); savings.append(row[False] - row[True])
    return {
        "old_median_ms": statistics.median(a),
        "new_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "old_samples_ms": a, "new_samples_ms": b, "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream):
        raise RuntimeError("default stream required")
    matrix = matrix_for(); band = common_band(matrix)
    old, new = ORIGINAL(band), chase(band)
    equality = {
        "tridiagonal_bitwise": bool(torch.equal(old[0], new[0])),
        "reflectors_bitwise": bool(torch.equal(old[1], new[1])),
        "tridiagonal_max_abs": float((old[0] - new[0]).abs().amax().item()),
        "reflectors_max_abs": float((old[1] - new[1]).abs().amax().item()),
    }
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    checker = list(check_implementation(matrix, parent(matrix, True)))
    parent_timing = paired(lambda: parent(matrix, False), lambda: parent(matrix, True), 24) if checker[0] and stage["paired_saving_median_ms"] >= 0.15 else None
    rotations = []
    if parent_timing is not None and parent_timing["paired_saving_median_ms"] >= 0.15:
        for rotation in (17, 5907, 99173, 20260703, 271828, 314159):
            local = matrix_for(rotation); local_checker = list(check_implementation(local, parent(local, True)))
            rotations.append({"rotation": rotation, "checker": local_checker}); print(rotation, local_checker, flush=True)
            if not local_checker[0]:
                break
    result = {
        "experiment": "E827 E549 shared tile reuse", "submission_sha256": EXPECTED_HASH,
        "equality": equality, "stage": stage, "checker": checker,
        "parent": parent_timing, "rotations": rotations,
        "submission_sha256_at_finish": source_hash(), "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
