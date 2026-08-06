"""Audit the full-n1024 Newton at the end of active352 completion."""

from __future__ import annotations

import contextlib, hashlib, inspect, json, statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL = sub._active352_completion
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_raw():
    source = inspect.getsource(ORIGINAL).replace(
        "def _active352_completion(", "def e715_raw_completion(", 1
    )
    old = '''        # Preserve the production geometric completion's single high-precision
        # Newton correction and its matrix-product association.
        gram = result.mT @ result
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        result = result @ gram
        return result'''
    if source.count(old) != 1:
        raise RuntimeError("Newton anchor changed")
    source = source.replace(old, "        return result", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e715_raw_completion"]


RAW = build_raw()


def normalized(matrix):
    return sub.normalize_columns_(RAW(matrix))


@contextlib.contextmanager
def patched(function):
    sub._active352_completion = function
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


def matrix_for(rotation=None):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def parent(matrix, function=None):
    if function is None:
        return sub.custom_kernel(matrix)
    with patched(function):
        return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix, function, pairs=24):
    old = lambda: parent(matrix)
    new = lambda: parent(matrix, function)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
        production.append(row[False]); candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    actual = matrix_for()
    result = {"experiment": "E715 geometric active352 Newton ablation"}
    viable = []
    for name, function in (("raw", RAW), ("normalize", normalized)):
        output = parent(actual, function)
        check = check_implementation(actual, output)
        finite = bool(
            torch.isfinite(output[0]).all()
            and torch.isfinite(output[1]).all()
        )
        result[name] = {"actual": check, "finite": finite}
        print(name, check, finite, flush=True)
        if check[0] and finite:
            viable.append((name, function))
    for name, function in viable:
        rotations = []
        strict = True
        for rotation in ROTATIONS[1:]:
            matrix = matrix_for(rotation)
            output = parent(matrix, function)
            check = check_implementation(matrix, output)
            rotations.append({"rotation": rotation, "check": check})
            strict &= bool(check[0])
            print(name, rotation, check, flush=True)
            if not strict:
                break
        result[name]["rotations"] = rotations
        if strict:
            result[name]["parent24"] = paired(actual, function)
    result["source_hash"] = source_hash()
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e715_geometric_completion_newton_ablation.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
