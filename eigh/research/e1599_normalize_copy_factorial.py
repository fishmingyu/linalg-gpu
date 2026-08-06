"""E1599: attribute fused strided normalize-copy wins by callsite."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1598_fused_strided_normalize_copy import (
    CANDIDATE_LAPACK_CHILD,
    CANDIDATE_RANKDEF_CHILD,
    CANDIDATE_ROOT,
    ORIGINAL_LAPACK_CHILD,
    ORIGINAL_RANKDEF_CHILD,
    ORIGINAL_ROOT,
)
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT = ROOT / "results/e1599_normalize_copy_factorial.json"
CASES = {
    "lapack512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
}
VARIANTS = {
    "production": (),
    "root": ("root",),
    "lapack_child": ("lapack_child",),
    "lapack_both": ("root", "lapack_child"),
    "rankdef_child": ("rankdef_child",),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(features):
    sub.reuse_zero_root_split = CANDIDATE_ROOT if "root" in features else ORIGINAL_ROOT
    sub._lapack_even_child_one_sided256 = (
        CANDIDATE_LAPACK_CHILD if "lapack_child" in features else ORIGINAL_LAPACK_CHILD
    )
    sub._rankdef_positive192_child_split_one_sided = (
        CANDIDATE_RANKDEF_CHILD if "rankdef_child" in features else ORIGINAL_RANKDEF_CHILD
    )
    try:
        yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL_ROOT
        sub._lapack_even_child_one_sided256 = ORIGINAL_LAPACK_CHILD
        sub._rankdef_positive192_child_split_one_sided = ORIGINAL_RANKDEF_CHILD


@torch.no_grad()
def run(data, features):
    with patched(features):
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


def paired(data, names, pairs=40):
    functions = {name: lambda f=features: run(data, f) for name, features in names.items()}
    for fn in functions.values():
        fn()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    order_names = tuple(functions)
    for index in range(pairs):
        order = order_names if index % 2 == 0 else tuple(reversed(order_names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    base = samples["production"]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "paired_saving_median_ms": {
            name: statistics.median(a - b for a, b in zip(base, row))
            for name, row in samples.items() if name != "production"
        },
        "wins": {
            name: sum(a > b for a, b in zip(base, row))
            for name, row in samples.items() if name != "production"
        },
        "pairs": pairs,
    }


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {"experiment": "E1599 normalize-copy factorial", "submission_sha256": digest(), "cases": {}}
    relevant = {
        "lapack512": {name: VARIANTS[name] for name in ("production", "root", "lapack_child", "lapack_both")},
        "rankdef512": {name: VARIANTS[name] for name in ("production", "rankdef_child")},
        "mixed512": VARIANTS,
    }
    for label, spec in CASES.items():
        batch, n, cond, declared_seed, case = spec
        data = generate_input(batch, n, cond, benchmark_input_seed(declared_seed), case)
        reference = run(data, ())
        correctness = {}
        for name, features in relevant[label].items():
            output = run(data, features)
            correctness[name] = {
                "checker": list(check_implementation(data, output)),
                "vectors_bitwise": bool(torch.equal(reference[0], output[0])),
                "values_bitwise": bool(torch.equal(reference[1], output[1])),
            }
        timing = paired(data, relevant[label])
        result["cases"][label] = {"correctness": correctness, "timing": timing}
        print(label, correctness, timing, flush=True)
        del data, reference
    result.update({"submission_sha256_at_finish": digest(), "submission_modified": False})
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
