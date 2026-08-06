"""E1616: can over-relaxed early sign steps replace n352's seventh step?"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "71ea1cef48cdd8dc56a6169fc39588eba92a5c23be6e74ce2b5f607b250e2e60"
OUTPUT = ROOT / "results/e1616_n352_six_step_growth_scan.json"
ORIGINAL_SIGN = sub._e202_n352_symmetric_sign
DECLARED_SEED = 1200
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)
CONFIGS = tuple(
    (alpha, growth_steps)
    for alpha in (1.60, 1.70, 1.80, 1.90)
    for growth_steps in (1, 2, 3, 4, 5)
)


def make_data(rotation: int | None = None) -> torch.Tensor:
    seed = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(40, 352, 1, benchmark_input_seed(seed), "dense")


def candidate_sign(alpha: float, growth_steps: int):
    def function(sign: torch.Tensor, steps: int, *, growth_alpha: float = 1.5,
                 growth_steps: int = 0) -> torch.Tensor:
        if steps == 7 and sign.shape[-1] == 352:
            return ORIGINAL_SIGN(
                sign, 6, growth_alpha=alpha, growth_steps=growth_steps_local
            )
        return ORIGINAL_SIGN(
            sign, steps, growth_alpha=growth_alpha, growth_steps=growth_steps
        )

    growth_steps_local = growth_steps
    return function


@contextmanager
def patched(function):
    sub._e202_n352_symmetric_sign = function
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = ORIGINAL_SIGN


@torch.no_grad()
def run(data: torch.Tensor, function):
    with patched(function):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data: torch.Tensor, function, pairs: int = 40) -> dict[str, object]:
    functions = {
        "production": lambda: sub.custom_kernel(data),
        "candidate": lambda: run(data, function),
    }
    for item in functions.values():
        item()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = make_data()
    baseline = sub.custom_kernel(data)
    result: dict[str, object] = {
        "experiment": "E1616 n352 six-step over-relaxed sign scan",
        "submission_sha256": digest,
        "configs": [],
    }
    passing = []
    for alpha, growth_steps in CONFIGS:
        function = candidate_sign(alpha, growth_steps)
        output = run(data, function)
        checker = list(check_implementation(data, output))
        row = {
            "alpha": alpha,
            "growth_steps": growth_steps,
            "checker": checker,
            "vectors_max_abs_vs_production": float((output[0] - baseline[0]).abs().amax()),
            "values_max_abs_vs_production": float((output[1] - baseline[1]).abs().amax()),
        }
        result["configs"].append(row)
        print(alpha, growth_steps, checker, flush=True)
        if checker[0]:
            passing.append((alpha, growth_steps, function))
        del output

    result["passing"] = [[alpha, steps] for alpha, steps, _ in passing]
    result["timings"] = []
    # Time all passing variants: one saved iteration should have similar cost,
    # but parameter-dependent convergence can change downstream library choices.
    for alpha, growth_steps, function in passing:
        timing = paired(data, function)
        row = {"alpha": alpha, "growth_steps": growth_steps, "timing": timing}
        result["timings"].append(row)
        print("timing", row, flush=True)

    selected = None
    if passing:
        rows = sorted(
            result["timings"],
            key=lambda row: row["timing"]["paired_saving_median_ms"],
            reverse=True,
        )
        best = rows[0]
        if best["timing"]["paired_saving_median_ms"] >= 0.025:
            selected = (best["alpha"], best["growth_steps"])
    result["selected"] = list(selected) if selected else None
    result["rotations"] = []
    if selected:
        function = candidate_sign(*selected)
        for rotation in ROTATIONS:
            local = make_data(rotation)
            output = run(local, function)
            row = {"rotation": rotation, "checker": list(check_implementation(local, output))}
            result["rotations"].append(row)
            print("rotation", row, flush=True)
            del local, output
    result["decision"] = (
        "PROMOTE"
        if selected
        and len(result["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] for row in result["rotations"])
        else "NO_GO"
    )
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__":
    main()
