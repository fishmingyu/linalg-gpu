"""E942: retain dense512 inner risk flags but defer repair to the outer guard."""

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
RESULT = ROOT / "results/e942_dense512_deferred_inner_guard_9f91a3ee.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)


def build_split():
    source = inspect.getsource(sub._e083_split320_impl)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("recursive split anchor changed")
    source = source.replace("_e083_split320_impl", "_e942_split320_deferred")
    begin = source.index("    if skip_first_checkpoint:")
    end = source.index("    return vectors, values", begin)
    replacement = '''    global _E942_INNER_FAILED
    if skip_first_checkpoint:
        _E942_INNER_FAILED = ~_e083_finite_rows(vectors, values)
    else:
        _E942_INNER_FAILED = torch.zeros(
            batch, device=vectors.device, dtype=torch.bool
        )
'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["_E942_INNER_FAILED"] = None
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e942_split320_deferred"]


ORIGINAL_SPLIT = sub._e083_split320_impl
ORIGINAL_DENSE = sub._e083_dense512
ORIGINAL_DENSE_IMPL = sub._e083_dense512_impl
CANDIDATE_SPLIT = build_split()


@torch.no_grad()
def candidate_dense(data: torch.Tensor):
    vectors, values = ORIGINAL_DENSE_IMPL(data, safe_split=False)
    split_globals = getattr(CANDIDATE_SPLIT, "__wrapped__", CANDIDATE_SPLIT).__globals__
    inner_failed = split_globals["_E942_INNER_FAILED"]
    failed = (~sub._e083_finite_rows(vectors, values)) | inner_failed
    if not bool(failed.any().item()):
        return vectors, values

    failed_data = data[failed].contiguous()
    safe_vectors, safe_values = ORIGINAL_DENSE_IMPL(
        failed_data, safe_split=True
    )
    still_failed = ~sub._e083_finite_rows(safe_vectors, safe_values)
    if bool(still_failed.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            failed_data[still_failed].contiguous()
        )
        safe_vectors = safe_vectors.clone()
        safe_values = safe_values.clone()
        safe_vectors[still_failed] = exact_vectors
        safe_values[still_failed] = exact_values

    vectors = vectors.clone()
    values = values.clone()
    vectors[failed] = safe_vectors
    values[failed] = safe_values
    return vectors, values


@contextmanager
def patched(candidate: bool, safe_calls: list[bool] | None = None):
    original_dense_impl = sub._e083_dense512_impl

    def counted_dense_impl(data, *, safe_split):
        if safe_calls is not None:
            safe_calls.append(bool(safe_split))
        return original_dense_impl(data, safe_split=safe_split)

    sub._e083_split320_impl = CANDIDATE_SPLIT if candidate else ORIGINAL_SPLIT
    sub._e083_dense512 = candidate_dense if candidate else ORIGINAL_DENSE
    if safe_calls is not None:
        # candidate_dense calls the captured original, so this counter is only
        # useful for the baseline; correctness is established by its output.
        sub._e083_dense512_impl = counted_dense_impl
    try:
        yield
    finally:
        sub._e083_split320_impl = ORIGINAL_SPLIT
        sub._e083_dense512 = ORIGINAL_DENSE
        sub._e083_dense512_impl = original_dense_impl


def parent(data, candidate: bool):
    with patched(candidate):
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
        baseline = parent(data, False)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        baseline_check = list(check_implementation(data, baseline))
        candidate_check = list(check_implementation(data, candidate))
        checks.append(
            {
                "rotation": rotation,
                "baseline_checker": baseline_check,
                "candidate_checker": candidate_check,
                "bitwise_vectors": bool(torch.equal(baseline[0], candidate[0])),
                "bitwise_values": bool(torch.equal(baseline[1], candidate[1])),
            }
        )
        print(
            f"rotation={rotation} baseline={baseline_check[0]} "
            f"candidate={candidate_check[0]} ",
            flush=True,
        )
        if not candidate_check[0]:
            break

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    timing = paired(actual)
    result = {
        "experiment": "E942 dense512 deferred inner finite guard",
        "submission_sha256": digest,
        "algorithm": (
            "retain split320 device finite flags; OR them into the outer n512 "
            "finite guard and make one host repair decision"
        ),
        "checks": checks,
        "all_safe": len(checks) == len(ROTATIONS) + 1 and all(
            row["candidate_checker"][0] for row in checks
        ),
        "timing": timing,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
