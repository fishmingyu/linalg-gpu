"""E989b: source-locked LAPACK-even outer repair-row budget.

The production range16 route always repairs the top sixteen matrices with a
rank-128 local Rayleigh--Ritz solve.  This experiment changes only that fixed
row budget, preserving the risk ordering, exact repaired-row certificate,
safe fallback, and final full-batch Newton correction.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e989b_lapack_guard_row_budget_bad6f6e3.json"
ORIGINAL = sub._lapack_even_guarded_fast


def build_candidate(rows: int):
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _lapack_even_guarded_fast(",
        f"def e989b_lapack_even_guarded_fast_{rows}(",
        1,
    )
    anchor = "repair_rows = min(batch, 16)"
    if source.count(anchor) != 1:
        raise RuntimeError("guard row-budget anchor changed")
    source = source.replace(anchor, f"repair_rows = min(batch, {rows})", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, f"<e989b_guard_{rows}>", "exec"), namespace)
    return namespace[f"e989b_lapack_even_guarded_fast_{rows}"]


CANDIDATES = {rows: build_candidate(rows) for rows in (4, 8, 12)}


@contextmanager
def patched(rows: int | None):
    sub._lapack_even_guarded_fast = (
        ORIGINAL if rows is None else CANDIDATES[rows]
    )
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, rows: int | None):
    with patched(rows):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    data = matrix()
    variants = (None, 4, 8, 12)
    for rows in variants:
        parent(data, rows)
    torch.cuda.synchronize()

    samples = {str(rows): [] for rows in variants}
    paired_savings = {str(rows): [] for rows in variants if rows is not None}
    for repeat in range(24):
        order = variants if repeat % 2 == 0 else tuple(reversed(variants))
        row = {}
        for rows in order:
            key = str(rows)
            row[key] = elapsed(lambda r=rows: parent(data, r))
            samples[key].append(row[key])
        text = f"pair={repeat + 1:02d}/24 production={row['None']:.6f}"
        for rows in variants[1:]:
            key = str(rows)
            saving = row["None"] - row[key]
            paired_savings[key].append(saving)
            text += f" rows{rows}={row[key]:.6f} save={saving:+.6f}"
        print(text, flush=True)

    # Audit the cheapest candidates first.  A failed candidate is still
    # recorded, so timing can be interpreted against its numerical cost.
    audits = {str(rows): [] for rows in variants[1:]}
    rotations = (None, 17, 5907, 99173, 20260703, 271828, 314159)
    for rotation in rotations:
        value = data if rotation is None else matrix(rotation)
        for rows in variants[1:]:
            output = parent(value, rows)
            checker = check_implementation(value, output)
            audits[str(rows)].append(
                {"rotation": rotation, "checker": list(checker)}
            )
            print(f"rows={rows} rotation={rotation} checker={checker}", flush=True)
            del output
        if rotation is not None:
            del value

    timing = {
        "pairs": 24,
        "production_median_ms": statistics.median(samples["None"]),
        "candidates": {},
    }
    for rows in variants[1:]:
        key = str(rows)
        timing["candidates"][key] = {
            "median_ms": statistics.median(samples[key]),
            "paired_saving_median_ms": statistics.median(
                paired_savings[key]
            ),
            "wins": sum(value > 0 for value in paired_savings[key]),
            "samples_ms": samples[key],
            "paired_savings_ms": paired_savings[key],
        }
    timing["production_samples_ms"] = samples["None"]
    result = {
        "experiment": "E989b LAPACK guard repair-row budget",
        "submission_sha256": digest,
        "timing": timing,
        "audits": audits,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
