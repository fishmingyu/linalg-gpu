"""E946: certify dense512's n320 split boundary inside its existing guard."""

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
RESULT = ROOT / "results/e946_dense512_inner_boundary_guard_dbac0241.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)
LIMIT = 0.975 * 200.0 * 512.0 * torch.finfo(torch.float32).eps


def build_candidate():
    source = inspect.getsource(sub._e083_split320_impl)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("recursive split anchor changed")
    source = source.replace("_e083_split320_impl", "_e946_split320_guarded")
    begin = source.index("    if skip_first_checkpoint:")
    end = source.index("    return vectors, values", begin)
    replacement = '''    if skip_first_checkpoint:
        finite = torch.isfinite(vectors).all(dim=(-2, -1)) & torch.isfinite(
            values
        ).all(dim=-1)
        selected = vectors[:, :, 154:166]
        selected_values = values[:, 154:166]
        residual = projected @ selected - selected * selected_values[:, None, :]
        matrix_scale = projected.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        boundary_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        failed = (~finite) | (~torch.isfinite(boundary_score)) | (
            boundary_score > _E946_LIMIT
        )
        risk_count = int(failed.sum().item())
        _E946_RISK_COUNTS.append(risk_count)
        if risk_count:
            safe_vectors, safe_values = _e946_split320_guarded(
                projected[failed].contiguous(),
                skip_first_checkpoint=False,
            )
            vectors = vectors.clone()
            values = values.clone()
            vectors[failed] = safe_vectors
            values[failed] = safe_values
'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["_E946_LIMIT"] = LIMIT
    namespace["_E946_RISK_COUNTS"] = []
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e946_split320_guarded"]


ORIGINAL = sub._e083_split320_impl
CANDIDATE = build_candidate()


def risk_log():
    function = getattr(CANDIDATE, "__wrapped__", CANDIDATE)
    return function.__globals__["_E946_RISK_COUNTS"]


@contextmanager
def patched(candidate):
    sub._e083_split320_impl = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e083_split320_impl = ORIGINAL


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


def paired(data, pairs=24):
    samples = {"baseline": [], "candidate": []}
    overheads = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        overheads.append(local["candidate"] - local["baseline"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_overheads_ms": overheads,
        "median_paired_overhead_ms": statistics.median(overheads),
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
        before = len(risk_log())
        output = parent(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        counts = risk_log()[before:]
        row = {
            "rotation": rotation,
            "candidate_checker": check,
            "risk_counts": counts,
        }
        rows.append(row)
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
        "experiment": "E946 dense512 inner n320 boundary guard",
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
