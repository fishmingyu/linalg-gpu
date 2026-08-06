"""E1051: replace the nearrank1024 boundary n16 system eigensolve."""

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
EXPECTED = "b1bc100a606d91077d401d75dec39551aca871209749af3c177108306623f2b0"
OUTPUT = ROOT / "results/e1051_nearrank_owned_n16_rr_b1bc100a.json"
ORIGINAL = sub.nearrank_positive768_candidate


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def nearrank_positive768_candidate (",
        "def e1051_nearrank_positive768_candidate (",
        1,
    )
    old = "local_values ,rotation =torch .linalg .eigh (window .mT @matrix @window )"
    new = "rotation ,local_values =_e951_n16_eigh (window .mT @matrix @window )"
    if source.count(old) != 1:
        raise RuntimeError("n16 boundary anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1051_nearrank_positive768_candidate"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub.nearrank_positive768_candidate = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(data, repeats=24):
    for enabled in (False, True, True, False):
        value = parent(data, enabled)
        del value
    rows = []
    for index in range(repeats):
        order = (False, True) if not index & 1 else (True, False)
        row = {}
        for enabled in order:
            row["candidate" if enabled else "base"] = elapsed(
                lambda e=enabled: parent(data, e)
            )
        rows.append(row)
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "repeats": repeats,
        "rows": rows,
    }


def matrix_for(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    actual = matrix_for()
    output = parent(actual, True)
    checks = [{"rotation": None, "checker": list(check_implementation(actual, output))}]
    timing = paired(actual) if checks[0]["checker"][0] else None
    if timing is not None and timing["paired_saving_median_ms"] > 0.04:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            data = matrix_for(rotation)
            output = parent(data, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(data, output)),
            }
            checks.append(row)
            print(row, flush=True)
            if not row["checker"][0]:
                break
    result = {
        "experiment": "E1051 nearrank owned n16 RR",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "checks": checks,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
