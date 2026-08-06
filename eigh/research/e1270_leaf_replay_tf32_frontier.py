"""E1270: call-shape screen for TF32 leaf replay before outer Newton.

Each lane changes exactly one reflector-replay size.  The production helper
keeps these small leaf replays in IEEE even when an outer full-size Newton
correction ultimately owns orthogonality.  This experiment tests the parent,
not just the isolated replay.
"""

from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "66c522972911cb897849acea7fe1a47f32902920f69bf5cd84922f995bf20467"
ORIGINAL = sub._tensor_wy_backtransform_saved_
LANES = {
    "dense512_n160": (160, 640, 512, 2, 1029, "dense"),
    "rankdef512_n96": (96, 640, 512, 0, 770003, "rankdef"),
    "lapack512_n128": (128, 640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    "nearrank1024_n192": (192, 60, 1024, 0, 770005, "nearrank"),
    "mixed512_n192": (192, 640, 512, 2, 770001, "mixed"),
    "geometric1024_n176": (176, 60, 1024, 0, 780007, "lapack_dense_geometric_spectrum"),
}


@torch.no_grad()
def replay(vectors, saved, target, *, factor_warps=4, block_cols=64):
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width),
        device=vectors.device,
        dtype=vectors.dtype,
    )
    sub._householder_compact_t16_kernel[(batch, panel_total)](
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        num_warps=factor_warps,
        num_stages=2,
    )
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * panel_width
        panel_count = min(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        sub._compact_wy_backtransform_kernel[
            (batch, triton.cdiv(n, block_cols))
        ](
            vectors,
            saved,
            triangular,
            n,
            active_start,
            panel_rows,
            n * n,
            panel_start * n + active_start,
            n,
            panel_count,
            0,
            panel_total * panel_width * panel_width,
            panel_id * panel_width * panel_width,
            panel_width=panel_width,
            masked_support=True,
            projection_stages=1,
            block_rows=32,
            block_cols=block_cols,
            use_tf32=n in (256, 320, target),
            num_warps=4,
            num_stages=1,
        )
    return vectors


@contextmanager
def patched(target, candidate):
    if candidate:
        sub._tensor_wy_backtransform_saved_ = (
            lambda vectors, saved, *, factor_warps=4, block_cols=64: replay(
                vectors,
                saved,
                target,
                factor_warps=factor_warps,
                block_cols=block_cols,
            )
        )
    else:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL


def matrix(spec, rotation=None):
    _, batch, n, cond, declared, case = spec
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


@torch.no_grad()
def parent(data, target, candidate):
    with patched(target, candidate):
        return sub.custom_kernel(data)


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, target, pairs=16):
    parent(data, target, False)
    parent(data, target, True)
    torch.cuda.synchronize()
    base, candidate, saving = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        local = {}
        for mode in order:
            local[mode] = elapsed(lambda mode=mode: parent(data, target, mode))
        base.append(local[False])
        candidate.append(local[True])
        saving.append(local[False] - local[True])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(saving),
        "wins": sum(value > 0 for value in saving),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", choices=LANES)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    spec = LANES[args.lane]
    target = spec[0]
    data = matrix(spec)
    checker = list(check_implementation(data, parent(data, target, True)))
    rotations = []
    if checker[0]:
        for rotation in (17, 5907, 99173, 20260703):
            rotated = matrix(spec, rotation)
            check = list(
                check_implementation(rotated, parent(rotated, target, True))
            )
            rotations.append({"rotation": rotation, "checker": check})
            if not check[0]:
                break
    timing = paired(data, target) if checker[0] else None
    result = {
        "experiment": "E1270 leaf replay TF32 frontier",
        "submission_sha256": EXPECTED,
        "lane": args.lane,
        "target_n": target,
        "checker": checker,
        "rotations": rotations,
        "timing": timing,
        "submission_modified": False,
    }
    result["decision"] = (
        "CONSIDER"
        if checker[0]
        and len(rotations) == 4
        and all(row["checker"][0] for row in rotations)
        and timing["paired_saving_median_ms"] > 0
        else "NO_GO"
    )
    output = ROOT / f"results/e1270_{args.lane}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
