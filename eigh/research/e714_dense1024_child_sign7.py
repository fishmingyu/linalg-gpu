"""Pure dense1024: eight to seven child FP16 sign iterations."""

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
ORIGINAL = sub._dense_1024_specialized
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _dense_1024_specialized(",
        "def e714_dense1024_child_sign7(",
        1,
    )
    if source.count("            child_sign=8,\n") != 1:
        raise RuntimeError("child sign anchor changed")
    source = source.replace(
        "            child_sign=8,\n", "            child_sign=7,\n", 1
    )
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e714_dense1024_child_sign7"]


CANDIDATE = build_candidate()


@contextlib.contextmanager
def patched(candidate):
    sub._dense_1024_specialized = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._dense_1024_specialized = ORIGINAL


def matrix_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False)
    new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
        production.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": candidate,
        "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    checks = []
    actual = None
    strict = True
    for rotation in ROTATIONS:
        matrix = matrix_for(rotation)
        if actual is None:
            actual = matrix
        output = parent(matrix, True)
        check = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all()
            and torch.isfinite(output[1]).all()
        )
        row = {"rotation": rotation, "check": check, "finite": finite}
        checks.append(row)
        print(row, flush=True)
        strict &= bool(check[0] and finite)
        if not strict:
            break
    timing = paired(actual) if strict else None
    decision = (
        "PROMOTE"
        if timing
        and timing["saving_median_ms"] >= 0.25
        and timing["wins"] >= 24
        else "NO_GO"
    )
    result = {
        "experiment": "E714 dense1024 child sign 8 to 7",
        "source_hash": source_hash(),
        "checks": checks,
        "parent32": timing,
        "decision": decision,
    }
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e714_dense1024_child_sign7.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
