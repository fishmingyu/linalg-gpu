"""E947: defer n320 boundary risk into dense512's outer full-safe repair."""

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
RESULT = ROOT / "results/e947_dense512_deferred_boundary_guard_dbac0241.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)
LIMIT = 0.975 * 200.0 * 512.0 * torch.finfo(torch.float32).eps


def build_split():
    source = inspect.getsource(sub._e083_split320_impl)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("recursive split anchor changed")
    source = source.replace("_e083_split320_impl", "_e947_split320_deferred")
    begin = source.index("    if skip_first_checkpoint:")
    end = source.index("    return vectors, values", begin)
    replacement = '''    global _E947_INNER_FAILED
    if skip_first_checkpoint:
        finite = torch.isfinite(vectors).all(dim=(-2, -1)) & torch.isfinite(
            values
        ).all(dim=-1)
        selected = vectors[:, :, 154:166]
        selected_values = values[:, 154:166]
        residual = projected @ selected - selected * selected_values[:, None, :]
        matrix_scale = projected.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        boundary_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        _E947_INNER_FAILED = (
            (~finite)
            | (~torch.isfinite(boundary_score))
            | (boundary_score > _E947_LIMIT)
        )
    else:
        _E947_INNER_FAILED = torch.zeros(
            batch, device=vectors.device, dtype=torch.bool
        )
'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["_E947_LIMIT"] = LIMIT
    namespace["_E947_INNER_FAILED"] = None
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e947_split320_deferred"]


ORIGINAL_SPLIT = sub._e083_split320_impl
ORIGINAL_DENSE = sub._e083_dense512
ORIGINAL_DENSE_IMPL = sub._e083_dense512_impl
CANDIDATE_SPLIT = build_split()
RISK_COUNTS: list[int] = []


def split_globals():
    function = getattr(CANDIDATE_SPLIT, "__wrapped__", CANDIDATE_SPLIT)
    return function.__globals__


@torch.no_grad()
def candidate_dense(data):
    vectors, values = ORIGINAL_DENSE_IMPL(data, safe_split=False)
    inner_failed = split_globals()["_E947_INNER_FAILED"]
    failed = (~sub._e083_finite_rows(vectors, values)) | inner_failed
    risk_count = int(failed.sum().item())
    RISK_COUNTS.append(risk_count)
    if not risk_count:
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
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for rotation in (None, *ROTATIONS):
        declared = 1029 if rotation is None else _combine(1029, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "dense"
        )
        before = len(RISK_COUNTS)
        output = parent(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        counts = RISK_COUNTS[before:]
        rows.append(
            {
                "rotation": rotation,
                "candidate_checker": check,
                "risk_counts": counts,
            }
        )
        print(
            f"rotation={rotation} pass={check[0]} risk_counts={counts}",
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
        "experiment": "E947 dense512 deferred n320 boundary guard",
        "submission_sha256": digest,
        "limit": LIMIT,
        "window": [154, 166],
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
