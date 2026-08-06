"""E1253: identify which geometric1024 CQR176 calls benefit from TF32 Gram."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "acb1462a9014b37ac390e3886d49d143b80cc532c1e8a372319540e338b28b1d"
OUTPUT = ROOT / "results/e1253_geometric_cqr_call_masks.json"
ORIGINAL = sub._e202_n352_cqr176
CALL = 0
MASK = 0


@torch.no_grad()
def cqr(matrix, precision):
    batch, rows, _ = matrix.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (gram, lower, batch, 1.0e-6),
        shared_mem=(176 * 176 + 1) * 4,
    )
    output = torch.empty_like(matrix)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, (rows + 15) // 16, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return output


@torch.no_grad()
def selective_cqr(matrix):
    global CALL
    call = CALL
    CALL += 1
    return cqr(matrix, "high" if MASK & (1 << call) else "highest")


@contextmanager
def patched(mask):
    global CALL, MASK
    CALL = 0
    MASK = mask
    sub._e202_n352_cqr176 = selective_cqr if mask else ORIGINAL
    try:
        yield
    finally:
        sub._e202_n352_cqr176 = ORIGINAL


def matrix(rotation=None):
    declared = 780007
    if rotation is not None:
        from eval import _combine

        declared = _combine(declared, rotation)
    return generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def parent(data, mask):
    with patched(mask):
        return sub.custom_kernel(data)


def elapsed(data, mask):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = parent(data, mask)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, mask, pairs=16):
    parent(data, 0)
    parent(data, mask)
    torch.cuda.synchronize()
    base, candidate, saving = [], [], []
    for index in range(pairs):
        order = (0, mask) if not index & 1 else (mask, 0)
        local = {}
        for item in order:
            local[item] = elapsed(data, item)
        base.append(local[0])
        candidate.append(local[mask])
        saving.append(local[0] - local[mask])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(saving),
        "wins": sum(value > 0 for value in saving),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    rows = []
    for mask in range(1, 16):
        output = parent(data, mask)
        check = list(check_implementation(data, output))
        timing = paired(data, mask)
        row = {"mask": mask, "calls": [i for i in range(4) if mask & (1 << i)],
               "checker": check, "timing": timing}
        rows.append(row)
        print(json.dumps(row), flush=True)
    passing = [row for row in rows if row["checker"][0]]
    best = max(passing, key=lambda row: row["timing"]["paired_saving_median_ms"])
    rotations = []
    for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
        rotated = matrix(rotation)
        check = list(check_implementation(rotated, parent(rotated, best["mask"])))
        rotations.append({"rotation": rotation, "checker": check})
        if not check[0]:
            break
    result = {
        "experiment": "E1253 geometric CQR176 per-call TF32 mask",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "best": best,
        "rotations": rotations,
        "decision": "CONSIDER" if all(row["checker"][0] for row in rotations) else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best": best, "rotations": rotations}, indent=2), flush=True)


if __name__ == "__main__":
    main()
