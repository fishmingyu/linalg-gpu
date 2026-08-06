"""E1475: trade IEEE compact-WY replay for full-1024 Newton correction."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1475_geometric_ieee_replay_no_newton.json"
ORIGINAL = sub._active352_completion


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build(mode):
    source = inspect.getsource(ORIGINAL)
    name = f"e1475_active352_{mode}"
    source = source.replace(
        "def _active352_completion ", f"def {name} ", 1
    )
    replay_anchor = "        result =_e392_batched_identity1024"
    if mode.startswith("ieee"):
        if source.count(replay_anchor) != 1:
            raise RuntimeError("replay anchor changed")
        source = source.replace(
            replay_anchor,
            '        torch .set_float32_matmul_precision ("highest")\n'
            + replay_anchor,
            1,
        )
    newton = """        gram =result .mT @result 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        result =result @gram 
"""
    if source.count(newton) != 1:
        raise RuntimeError("Newton anchor changed")
    source = source.replace(newton, "", 1)
    if mode.endswith("normalize"):
        source = source.replace(
            "        return result \n",
            "        return normalize_columns_ (result .contiguous ())\n",
            1,
        )
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[name]


CANDIDATES = {
    "high_raw": build("high_raw"),
    "ieee_raw": build("ieee_raw"),
    "ieee_normalize": build("ieee_normalize"),
}


@contextmanager
def patched(function):
    sub._active352_completion = function
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


def matrix_for(rotation=None):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def parent(matrix, function):
    with patched(function):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix_for()
    rows = []
    for name, function in CANDIDATES.items():
        output = parent(actual, function)
        check = list(check_implementation(actual, output))
        gram = output[0].mT @ output[0]
        gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        gram_max = float(gram.abs().amax())
        del output, gram
        rotations = []
        if check[0]:
            for rotation in (17, 5907, 99173, 20260703):
                matrix = matrix_for(rotation)
                candidate = parent(matrix, function)
                rotations.append({
                    "rotation": rotation,
                    "checker": list(check_implementation(matrix, candidate)),
                })
                if not rotations[-1]["checker"][0]:
                    break
        viable = check[0] and all(row["checker"][0] for row in rotations)
        samples = [elapsed(lambda: parent(actual, function))
                   for _ in range(9)] if viable else []
        row = {
            "mode": name, "checker": check, "gram_max": gram_max,
            "rotations": rotations, "samples_ms": samples,
            "median_ms": statistics.median(samples) if samples else None,
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    baseline = [elapsed(lambda: sub.custom_kernel(actual)) for _ in range(9)]
    result = {
        "experiment": "E1475 geometric IEEE replay without Newton",
        "submission_sha256": EXPECTED,
        "baseline_samples_ms": baseline,
        "baseline_median_ms": statistics.median(baseline),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
