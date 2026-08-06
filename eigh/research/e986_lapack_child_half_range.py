"""E986: FP16 P^4 plus three range applications in LAPACK child256."""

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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e985_lapack_half_projector_range import (
    CANDIDATES as ROOT_CANDIDATES,
    half_apply,
    half_square,
)
from utils import clear_l2_cache


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e986_lapack_child_half_range_bad6f6e3.json"
ORIGINAL_ROOT = sub.reuse_zero_root_split
ORIGINAL_CHILD = sub._lapack_even_child_one_sided256


@torch.no_grad()
def child_half_projector(sign: torch.Tensor) -> torch.Tensor:
    return sub._lapack_child_projector(sign).to(torch.float16)


def build_child():
    source = inspect.getsource(ORIGINAL_CHILD).replace(
        "def _lapack_even_child_one_sided256(",
        "def e986_lapack_child_half_range(",
        1,
    )
    old_projector = "low_operator = _lapack_child_projector(sign)"
    if source.count(old_projector) != 1:
        raise RuntimeError("child projector anchor changed")
    source = source.replace(
        old_projector, "low_operator = child_half_projector(sign)", 1
    )
    old_square = "low_operator = low_operator @ low_operator"
    if source.count(old_square) != 2:
        raise RuntimeError("child square anchors changed")
    source = source.replace(
        old_square, "low_operator = half_square(low_operator)"
    )
    old_seed = "low = low_operator[:, :, :rank].contiguous()"
    if source.count(old_seed) != 1:
        raise RuntimeError("child seed anchor changed")
    source = source.replace(
        old_seed,
        "low = low_operator[:, :, :rank].contiguous().to(torch.float32)",
        1,
    )
    old_apply = "low = low_operator @ low"
    if source.count(old_apply) != 1:
        raise RuntimeError("child range anchor changed")
    source = source.replace(
        old_apply, "low = half_apply(low_operator, low)", 1
    )
    namespace = dict(sub.__dict__)
    namespace.update(
        {
            "child_half_projector": child_half_projector,
            "half_square": half_square,
            "half_apply": half_apply,
        }
    )
    exec(compile(source, "<e986_child>", "exec"), namespace)
    return namespace["e986_lapack_child_half_range"]


CANDIDATE_CHILD = build_child()


@contextmanager
def patched(mode: str):
    sub.reuse_zero_root_split = (
        ROOT_CANDIDATES["range"] if mode == "combined" else ORIGINAL_ROOT
    )
    sub._lapack_even_child_one_sided256 = CANDIDATE_CHILD
    try:
        yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL_ROOT
        sub._lapack_even_child_one_sided256 = ORIGINAL_CHILD


@torch.no_grad()
def parent(data, mode: str | None):
    if mode is None:
        return sub.custom_kernel(data)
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


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    modes = (None, "child", "combined")
    checks = {}
    viable = []
    for mode in modes[1:]:
        output = parent(data, mode)
        check = check_implementation(data, output)
        checks[mode] = list(check)
        print(mode, check, flush=True)
        if check[0]:
            viable.append(mode)
    functions = {"production": lambda: parent(data, None)}
    functions.update(
        {mode: (lambda selected=mode: parent(data, selected)) for mode in viable}
    )
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for repeat in range(24):
        order = names if repeat % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    timing = {
        "medians_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_median_ms": {
            name: statistics.median(
                base - candidate
                for base, candidate in zip(samples["production"], samples[name])
            )
            for name in viable
        },
        "wins": {
            name: sum(
                base > candidate
                for base, candidate in zip(samples["production"], samples[name])
            )
            for name in viable
        },
        "samples_ms": samples,
    }
    result = {
        "experiment": "E986 LAPACK child half range",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
