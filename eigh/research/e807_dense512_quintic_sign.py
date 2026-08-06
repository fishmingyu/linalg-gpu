"""E807: replace the final two n320 cubic sign steps by one quintic step."""

from __future__ import annotations

import contextlib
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


EXPECTED_HASH = "b0cfa54727d795276d460979fc10831636240f64c75b14d502d8e031921feb18"
OUTPUT = ROOT / "results/e808_dense512_quintic_corrected.json"
ORIGINAL_SPLIT = sub._e083_split320


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def quintic_sign(sign: torch.Tensor, slope: float) -> torch.Tensor:
    # p(x)=a*x+b*x^3+c*x^5, p(1)=1 and p'(1)=0.
    # Horner form needs X^2, X^2@(bI+cX^2), and X@(...): three GEMMs.
    b = 2.5 - 2.0 * slope
    c = slope - 1.5
    square = torch.bmm(sign, sign)
    combination = torch.baddbmm(
        square, square, square, beta=b, alpha=c
    )
    combination.diagonal(dim1=-2, dim2=-1).add_(slope)
    return torch.bmm(sign, combination)


def make_candidate():
    source = inspect.getsource(sub._e083_split320_impl)
    source = source.replace(
        "def _e083_split320_impl(\n    projected: torch.Tensor, *, skip_first_checkpoint: bool\n) -> output_t:",
        "def _e807_split320_impl(\n"
        "    projected: torch.Tensor, *, skip_first_checkpoint: bool,\n"
        "    cubic_steps: int, quintic_slope: float, post_cubic_steps: int,\n"
        ") -> output_t:",
        1,
    )
    old = '''    for _ in range(7):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
'''
    new = '''    for _ in range(cubic_steps):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = quintic_sign(sign, quintic_slope)
    for _ in range(post_cubic_steps):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
'''
    if source.count(old) != 1:
        raise RuntimeError("n320 sign loop anchor changed")
    namespace = dict(sub.__dict__)
    namespace["quintic_sign"] = quintic_sign
    exec(source.replace(old, new, 1), namespace)
    return namespace["_e807_split320_impl"]


CANDIDATE = make_candidate()


@contextlib.contextmanager
def patched(config: tuple[int, float, int] | None):
    if config is None:
        sub._e083_split320 = ORIGINAL_SPLIT
    else:
        cubic_steps, slope, post_steps = config
        sub._e083_split320 = lambda projected: CANDIDATE(
            projected,
            skip_first_checkpoint=True,
            cubic_steps=cubic_steps,
            quintic_slope=slope,
            post_cubic_steps=post_steps,
        )
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL_SPLIT


@torch.no_grad()
def call(data, config):
    with patched(config):
        return sub.custom_kernel(data)


def matrix_for(rotation: int | None = None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, config, pairs=10):
    call(data, None); call(data, config); call(data, config); call(data, None)
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(pairs):
        order = ((False, None), (True, config))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, candidate in order:
            row[label] = elapsed(lambda c=candidate: call(data, c))
        old.append(row[False]); new.append(row[True]); savings.append(row[False] - row[True])
    return {
        "old_median_ms": statistics.median(old),
        "new_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "old_samples_ms": old,
        "new_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = matrix_for()
    configs = ((4, 2.15, 1), (4, 2.2, 1), (4, 2.25, 1), (4, 2.3, 1))
    rows = {}
    for config in configs:
        output = call(data, config)
        checker = list(check_implementation(data, output))
        timing = paired(data, config)
        row = {"checker": checker, "timing": timing}
        rows[str(config)] = row
        print(config, json.dumps(row, sort_keys=True), flush=True)
    eligible = [
        config for config in configs
        if rows[str(config)]["checker"][0]
    ]
    best = max(
        eligible,
        key=lambda config: rows[str(config)]["timing"]["paired_saving_median_ms"],
    )
    rotations = []
    for rotation in (17, 5907, 99173, 20260703, 271828, 314159):
        rotated = matrix_for(rotation)
        checker = list(check_implementation(rotated, call(rotated, best)))
        rotations.append({"rotation": rotation, "checker": checker})
        print(rotation, checker, flush=True)
        if not checker[0]:
            break
    result = {
        "experiment": "E808 dense512 quintic sign with cubic corrector",
        "submission_sha256": EXPECTED_HASH,
        "rows": rows,
        "best": list(best),
        "rotations": rotations,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
