"""E949: deferred inner finite flag plus a cheap final-column residual guard."""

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


EXPECTED_HASH = "dbac0241f0924d352f9850eee4771bb2a183c6f1c57c390b889720d85aa3e164"
RESULT = ROOT / "results/e949_dense512_deferred_column_guard_dbac0241.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)
THRESHOLD = 6.0e-3


def build_split():
    source = inspect.getsource(sub._e083_split320_impl)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("recursive split anchor changed")
    source = source.replace("_e083_split320_impl", "_e949_split320_deferred")
    begin = source.index("    if skip_first_checkpoint:")
    end = source.index("    return vectors, values", begin)
    replacement = '''    global _E949_INNER_FAILED
    if skip_first_checkpoint:
        _E949_INNER_FAILED = ~_e083_finite_rows(vectors, values)
    else:
        _E949_INNER_FAILED = torch.zeros(
            batch, device=vectors.device, dtype=torch.bool
        )
'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["_E949_INNER_FAILED"] = None
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e949_split320_deferred"]


ORIGINAL_SPLIT = sub._e083_split320_impl
ORIGINAL_DENSE = sub._e083_dense512
ORIGINAL_DENSE_IMPL = sub._e083_dense512_impl
CANDIDATE_SPLIT = build_split()
RISK_LOG: list[dict] = []
LOG_DETAILS = True


def split_globals():
    function = getattr(CANDIDATE_SPLIT, "__wrapped__", CANDIDATE_SPLIT)
    return function.__globals__


@torch.no_grad()
def column_score(data, vectors, values):
    selected = vectors[:, :, 356:357]
    residual = data @ selected - selected * values[:, None, 356:357]
    return (
        residual.square().sum(dim=1).sqrt()[:, 0]
        / values.abs().amax(dim=1).clamp_min(1.0e-30)
    )


@torch.no_grad()
def candidate_dense(data):
    vectors, values = ORIGINAL_DENSE_IMPL(data, safe_split=False)
    inner_failed = split_globals()["_E949_INNER_FAILED"]
    score = column_score(data, vectors, values)
    outer_failed = ~sub._e083_finite_rows(vectors, values)
    failed = (
        inner_failed
        | outer_failed
        | (~torch.isfinite(score))
        | (score > THRESHOLD)
    )
    risk_count = int(failed.sum().item())
    if LOG_DETAILS:
        RISK_LOG.append(
            {
                "count": risk_count,
                "inner_count": int(inner_failed.sum().item()),
                "score_max": float(score.max().item()),
            }
        )
    if not risk_count:
        return vectors, values

    failed_data = data[failed].contiguous()
    safe_vectors, safe_values = ORIGINAL_DENSE_IMPL(
        failed_data, safe_split=True
    )
    safe_score = column_score(failed_data, safe_vectors, safe_values)
    still_failed = (
        (~sub._e083_finite_rows(safe_vectors, safe_values))
        | (~torch.isfinite(safe_score))
        | (safe_score > THRESHOLD)
    )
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
def patched(candidate):
    sub._e083_split320_impl = CANDIDATE_SPLIT if candidate else ORIGINAL_SPLIT
    sub._e083_dense512 = candidate_dense if candidate else ORIGINAL_DENSE
    try:
        yield
    finally:
        sub._e083_split320_impl = ORIGINAL_SPLIT
        sub._e083_dense512 = ORIGINAL_DENSE


def parent(data, candidate):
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


def paired(data, pairs=32):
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
        "candidate_wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    global LOG_DETAILS
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for rotation in (None, *ROTATIONS):
        declared = 1029 if rotation is None else _combine(1029, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "dense"
        )
        before = len(RISK_LOG)
        output = parent(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        log = RISK_LOG[before:]
        rows.append(
            {"rotation": rotation, "candidate_checker": check, "risk": log}
        )
        print(
            f"rotation={rotation} pass={check[0]} risk={log}",
            flush=True,
        )
        if not check[0]:
            break

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    LOG_DETAILS = False
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    timing = paired(actual)
    result = {
        "experiment": "E949 dense512 deferred single-column guard",
        "submission_sha256": digest,
        "column": 356,
        "threshold": THRESHOLD,
        "rows": rows,
        "all_candidate_safe": len(rows) == len(ROTATIONS) + 1 and all(
            row["candidate_checker"][0] for row in rows
        ),
        "timing": timing,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
