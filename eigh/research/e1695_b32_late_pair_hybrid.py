"""E1695: use 16-warp pair consumers only in the late B32 diamond.

The all-column pair schedule in E1684 lost 1.33 ms, but its extra warps per
block may still help when only five to eight spatial blocks remain.  Keep the
production eight-warp quad schedule everywhere else and sweep the exact
block-count crossover.  All candidates must remain bitwise identical.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1695_b32_late_pair_hybrid.json"
THRESHOLDS = (5, 6, 7, 8, 9, 10, 12, 16)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source(threshold: int):
    name = f"e1695_b32_late_pair_b{threshold}"
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, name, 1
    )
    schedule = '''            if (diamond_second) {
                active = false;
                quad = false;
                pair = false;
                strided = false;
                if (rank > 0) {
                    const int full_quads = (block_count - 1) >> 2;
                    const int quad_phases = (full_quads + 2) / 3;
                    const int group = phase * 3 + rank - 1;
                    if (phase < quad_phases && group < full_quads) {
                        active = true;
                        quad = true;
                        block_base = group << 2;
                    } else if (phase >= quad_phases) {
                        const int item = (phase - quad_phases) * 3 + rank - 1;
                        const int remainder = block_count - (full_quads << 2);
                        active = item < remainder;
                        block_base = (full_quads << 2) + item;
                    }
                }
            }'''
    schedule_new = f'''            if (diamond_second) {{
                active = false;
                quad = false;
                pair = false;
                strided = false;
                if (rank > 0 && block_count <= {threshold}) {{
                    const int full_pairs = (block_count - 1) >> 1;
                    const int pair_phases = (full_pairs + 2) / 3;
                    const int group = phase * 3 + rank - 1;
                    if (phase < pair_phases && group < full_pairs) {{
                        active = true;
                        pair = true;
                        block_base = group << 1;
                    }} else if (phase >= pair_phases) {{
                        const int item = (phase - pair_phases) * 3 + rank - 1;
                        const int remainder = block_count - (full_pairs << 1);
                        active = item < remainder;
                        block_base = (full_pairs << 1) + item;
                    }}
                }} else if (rank > 0) {{
                    const int full_quads = (block_count - 1) >> 2;
                    const int quad_phases = (full_quads + 2) / 3;
                    const int group = phase * 3 + rank - 1;
                    if (phase < quad_phases && group < full_quads) {{
                        active = true;
                        quad = true;
                        block_base = group << 2;
                    }} else if (phase >= quad_phases) {{
                        const int item = (phase - quad_phases) * 3 + rank - 1;
                        const int remainder = block_count - (full_quads << 2);
                        active = item < remainder;
                        block_base = (full_quads << 2) + item;
                    }}
                }}
            }}'''
    block = '''            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);'''
    block_new = '''            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup
                        : (diamond_second && pair
                           ? block_base + subgroup : block_base));'''
    load = '''                const bool load_next = block + 1 < block_count
                    && (strided || !quad || subgroup == 3);'''
    load_new = '''                const bool load_next = block + 1 < block_count
                    && (strided
                        || (!quad && !pair)
                        || (quad && subgroup == 3)
                        || (pair && subgroup == 1));'''
    for old, new, label in (
        (schedule, schedule_new, "schedule"),
        (block, block_new, "block"),
        (load, load_new, "load"),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"E1695 {label} anchor: {source.count(old)}")
        source = source.replace(old, new, 1)
    return name, source


@functools.cache
def kernel(threshold: int):
    name, source = candidate_source(threshold)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, threshold=None):
    reflectors = storage(matrix)
    (sub._e1208_b32_main_kernel() if threshold is None else kernel(threshold)).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1),
        (matrix, matrix.shape[0]),
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    return matrix, reflectors


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    reference = chase(band.clone())
    rows = []
    for threshold in THRESHOLDS:
        trial = chase(band.clone(), threshold)
        torch.cuda.synchronize()
        equality = difference(reference, trial)
        timing = None
        if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
            timing = base.paired(
                lambda: chase(band.clone()),
                lambda threshold=threshold: chase(band.clone(), threshold),
                pairs=20,
            )
        row = {
            "threshold": threshold,
            "equality": equality,
            "stage_ab": timing,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {
        "experiment": "E1695 B32 late pair hybrid",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "rows": rows,
        "decision": "RESEARCH_ONLY",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
