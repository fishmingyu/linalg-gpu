"""E941: rely on dense512's outer finite repair, delete the inner scan/sync."""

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


EXPECTED_HASH = "9f91a3eec35a3d3a07cd9a49519e312fe85a3d9caf448b3be291141599ff78a7"
RESULT = ROOT / "results/e941_dense512_remove_inner_guard_9f91a3ee.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)


def build_candidate():
    source = inspect.getsource(sub._e083_split320_impl)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("recursive split anchor changed")
    source = source.replace(
        "_e083_split320_impl", "_e941_split320_outer_guard_owned"
    )
    begin = source.index("    if skip_first_checkpoint:")
    end = source.index("    return vectors, values", begin)
    source = source[:begin] + source[end:]
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e941_split320_outer_guard_owned"]


ORIGINAL_SPLIT = sub._e083_split320_impl
CANDIDATE_SPLIT = build_candidate()


@contextmanager
def patched(candidate: bool, safe_calls: list[bool] | None = None):
    original_dense_impl = sub._e083_dense512_impl

    def counted_dense_impl(data, *, safe_split):
        if safe_calls is not None:
            safe_calls.append(bool(safe_split))
        return original_dense_impl(data, safe_split=safe_split)

    sub._e083_split320_impl = CANDIDATE_SPLIT if candidate else ORIGINAL_SPLIT
    if safe_calls is not None:
        sub._e083_dense512_impl = counted_dense_impl
    try:
        yield
    finally:
        sub._e083_split320_impl = ORIGINAL_SPLIT
        sub._e083_dense512_impl = original_dense_impl


def parent(data, candidate: bool, safe_calls: list[bool] | None = None):
    with patched(candidate, safe_calls):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs=24):
    samples = {"baseline": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        savings.append(local["baseline"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        declared = 1029 if rotation is None else _combine(1029, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "dense"
        )
        safe_calls: list[bool] = []
        output = parent(data, True, safe_calls)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        checks.append(
            {
                "rotation": rotation,
                "checker": check,
                "dense_impl_calls": len(safe_calls),
                "safe_split_calls": sum(safe_calls),
            }
        )
        print(
            f"rotation={rotation} pass={check[0]} "
            f"calls={len(safe_calls)} safe={sum(safe_calls)}",
            flush=True,
        )
        if not check[0]:
            break

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    timing = paired(actual)
    result = {
        "experiment": "E941 dense512 redundant inner finite guard deletion",
        "submission_sha256": digest,
        "algorithm": (
            "delete only split320's inner finite scan/host sync; retain the "
            "outer n512 row scan and complete safe-split/exact repair"
        ),
        "checks": checks,
        "all_safe": len(checks) == len(ROTATIONS) + 1 and all(
            row["checker"][0] for row in checks
        ),
        "timing": timing,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
