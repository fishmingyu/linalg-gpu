"""E1511: source-locked nested profile of E1500's mixed512 lowrank route."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1511_mixed512_lowrank_nested_profile.json"
NAMES = (
    "_identity_minus_scaled",
    "normalize_columns_",
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_householder_complement",
    "_e212_mixed_lowrank_root_split",
    "_e842_direct_n192_eigh",
    "_e204_rankdef_n96_eigh",
    "_e212_mixed_positive384_eigh",
    "_e951_n32_eigh",
    "_e951_n16_eigh",
    "_certify_eigh_output",
)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture_lowrank(data: torch.Tensor) -> torch.Tensor:
    original = sub._e212_mixed_lowrank512
    values = []

    def wrapped(matrix):
        values.append(matrix.detach().clone())
        return original(matrix)

    sub._e212_mixed_lowrank512 = wrapped
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_lowrank512 = original
    if len(values) != 1:
        raise RuntimeError(len(values))
    return values[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    lowrank = capture_lowrank(data)
    sub._e212_mixed_lowrank512(lowrank)
    torch.cuda.synchronize()

    records = []
    originals = {}
    for name in NAMES:
        if not hasattr(sub, name):
            continue
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = list(args[0].shape) if args and hasattr(args[0], "shape") else None
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            records.append((__name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub._e212_mixed_lowrank512(lowrank)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)

    rows = []
    for index, (name, shape, start, stop) in enumerate(records):
        rows.append({
            "index": index,
            "name": name,
            "shape": shape,
            "elapsed_ms": float(start.elapsed_time(stop)),
        })
    aggregate = {}
    for row in rows:
        aggregate.setdefault(row["name"], []).append(row["elapsed_ms"])
    aggregate = {
        name: {
            "count": len(samples),
            "sum_ms": sum(samples),
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        for name, samples in aggregate.items()
    }
    result = {
        "experiment": "E1511 mixed512 lowrank nested profile",
        "submission_sha256": EXPECTED,
        "shape": list(lowrank.shape),
        "total_ms": float(begin.elapsed_time(end)),
        "checker": list(check_implementation(lowrank, output)),
        "records": rows,
        "aggregate": aggregate,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
