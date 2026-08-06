"""E985: keep LAPACK root P^4 (and optionally range applies) in FP16."""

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
OUTPUT = ROOT / "results/e985_lapack_half_projector_range_bad6f6e3.json"
ORIGINAL = sub.reuse_zero_root_split


@torch.no_grad()
def half_square_first(matrix: torch.Tensor) -> torch.Tensor:
    half = matrix.to(torch.float16)
    return torch.bmm(half, half)


@torch.no_grad()
def half_square_float(matrix: torch.Tensor) -> torch.Tensor:
    return torch.bmm(matrix, matrix).to(torch.float32)


@torch.no_grad()
def half_square(matrix: torch.Tensor) -> torch.Tensor:
    return torch.bmm(matrix, matrix)


@torch.no_grad()
def half_apply(operator: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return torch.bmm(
        operator, matrix.to(torch.float16), out_dtype=torch.float32
    )


def build(mode: str):
    source = inspect.getsource(ORIGINAL).replace(
        "def reuse_zero_root_split(", f"def e985_root_{mode}(", 1
    )
    anchor = "low_projector = low_projector @ low_projector"
    first = source.index(anchor)
    second = source.index(anchor, first + len(anchor))
    source = (
        source[:first]
        + "low_projector = half_square_first(low_projector)"
        + source[first + len(anchor) : second]
        + (
            "low_projector = half_square_float(low_projector)"
            if mode == "squares"
            else "low_projector = half_square(low_projector)"
        )
        + source[second + len(anchor) :]
    )
    if mode == "range":
        old_seed = "low = low_projector[:, :, :rank].contiguous()"
        if source.count(old_seed) != 1:
            raise RuntimeError("root range seed anchor changed")
        source = source.replace(
            old_seed,
            "low = low_projector[:, :, :rank].contiguous().to(torch.float32)",
            1,
        )
        old_apply = "low = low_projector @ low"
        apply_start = source.index(old_apply, source.index(old_seed.split(" = ")[0]))
        if apply_start < 0:
            raise RuntimeError("root compact range anchor changed")
        source = (
            source[:apply_start]
            + "low = half_apply(low_projector, low)"
            + source[apply_start + len(old_apply) :]
        )
    namespace = dict(sub.__dict__)
    namespace.update(
        {
            "half_square_first": half_square_first,
            "half_square_float": half_square_float,
            "half_square": half_square,
            "half_apply": half_apply,
        }
    )
    exec(compile(source, f"<e985_{mode}>", "exec"), namespace)
    return namespace[f"e985_root_{mode}"]


CANDIDATES = {mode: build(mode) for mode in ("squares", "range")}


@contextmanager
def patched(mode: str | None):
    sub.reuse_zero_root_split = ORIGINAL if mode is None else CANDIDATES[mode]
    try:
        yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL


def matrix(rotation: int | None = None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data, mode: str | None):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, modes, pairs=24):
    functions = {
        "production": lambda: parent(data, None),
        **{mode: (lambda value=mode: parent(data, value)) for mode in modes},
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for repeat in range(pairs):
        order = names if repeat % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    baseline = samples["production"]
    return {
        "pairs": pairs,
        "medians_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_median_ms": {
            name: statistics.median(
                base - candidate
                for base, candidate in zip(baseline, samples[name])
            )
            for name in modes
        },
        "wins": {
            name: sum(
                base > candidate
                for base, candidate in zip(baseline, samples[name])
            )
            for name in modes
        },
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = matrix()
    checks = {}
    viable = []
    for mode in CANDIDATES:
        output = parent(actual, mode)
        check = check_implementation(actual, output)
        checks[mode] = [{"rotation": None, "checker": list(check)}]
        print(mode, check, flush=True)
        if check[0]:
            viable.append(mode)
    timing = paired(actual, viable) if viable else None
    if timing:
        print(json.dumps(timing, indent=2), flush=True)
    for mode in viable:
        # Do the broad rotation gate only for a candidate that first wins the
        # complete parent by a useful amount.
        saving = timing["paired_saving_median_ms"][mode]
        wins = timing["wins"][mode]
        if saving < 0.2 or wins < 18:
            continue
        for rotation in (17, 5907, 99173, 20260703, 271828, 314159):
            data = matrix(rotation)
            check = check_implementation(data, parent(data, mode))
            checks[mode].append(
                {"rotation": rotation, "checker": list(check)}
            )
            print(mode, rotation, check, flush=True)
            if not check[0]:
                break
    result = {
        "experiment": "E985 LAPACK half projector/range",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
