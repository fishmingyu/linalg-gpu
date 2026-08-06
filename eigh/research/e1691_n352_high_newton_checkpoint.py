"""E1691: replace the third n352 CQR checkpoint with Newton polar steps.

The two preceding projections produce H=(I-LL^T)^2 E.  Its singular values
are bounded above by one, so the unscaled polar Newton map

    H <- 1.5 H - 0.5 H (H^T H)

is stable.  This experiment measures how many steps are needed for the actual
n352 parent and whether tensor-core GEMMs beat the existing POTRF+TRSM.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1691_n352_high_newton_checkpoint.json"
ORIGINAL = sub._e202_n352_low_only_split
STEPS = (1, 2, 3, 4, 5, 6, 7, 8)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def high_newton(high: torch.Tensor, steps: int) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for _ in range(steps):
            gram = high.mT @ high
            high = torch.baddbmm(high, high, gram, beta=1.5, alpha=-0.5)
        return high
    finally:
        torch.set_float32_matmul_precision(previous)


def make_candidate(steps: int):
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _e202_n352_low_only_split (",
        f"def e1691_n352_high_newton_{steps} (",
        1,
    )
    old = "    high =_e202_n352_cqr176 (high )"
    new = f"    high =high_newton (high ,{steps} )"
    if source.count(old) != 1:
        raise RuntimeError("third CQR anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["high_newton"] = high_newton
    exec(source, namespace)
    return namespace[f"e1691_n352_high_newton_{steps}"]


@contextmanager
def patched(function):
    sub._e202_n352_low_only_split = function
    try:
        yield
    finally:
        sub._e202_n352_low_only_split = ORIGINAL


def parent(data, function):
    with patched(function):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, function, pairs=16):
    parent(data, ORIGINAL)
    parent(data, function)
    torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for pair in range(pairs):
        order = (ORIGINAL, function) if pair % 2 == 0 else (function, ORIGINAL)
        local = {}
        for current in order:
            label = "production" if current is ORIGINAL else "candidate"
            local[label] = elapsed(lambda current=current: parent(data, current))
            (production if label == "production" else candidate).append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(40, 352, 1, benchmark_input_seed(123456), "dense")
    production = parent(data, ORIGINAL)
    rows = []
    for steps in STEPS:
        function = make_candidate(steps)
        try:
            output = parent(data, function)
            torch.cuda.synchronize()
            checked = list(check_implementation(data, output))
            row = {
                "steps": steps,
                "checker": checked,
                "vectors_max_abs_vs_production": float(
                    (output[0] - production[0]).abs().amax()
                ),
                "values_max_abs_vs_production": float(
                    (output[1] - production[1]).abs().amax()
                ),
            }
            if checked[0]:
                row["parent_ab"] = paired(data, function)
            rows.append(row)
            print(json.dumps(row), flush=True)
        except Exception as error:
            torch.cuda.synchronize()
            row = {"steps": steps, "error": f"{type(error).__name__}: {error}"}
            rows.append(row)
            print(json.dumps(row), flush=True)
    result = {
        "experiment": "E1691 n352 third-CQR Newton checkpoint",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "rows": rows,
        "decision": "RESEARCH_ONLY",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
