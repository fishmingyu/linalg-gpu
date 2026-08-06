"""E952: current-SHA mixed512 route timeline and serialization ledger."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "c7652c1325936216cb48dd24a028f9efbbc04b75ee7946925983053d142256e4"
OUTPUT = ROOT / "results/e952_mixed512_route_timeline_c7652c13.json"
NAMES = (
    "_mixed512_eigh_scheduled",
    "_mixed512_owned_exact_packed",
    "_e212_mixed_lowrank512",
    "_e484_mixed_spectrum_pre",
    "mixed_dense_fast",
    "mixed_repeated_krylov_eigh",
    "_clustered512_eigh_qr",
    "_e208_dense1024_leaf_eigh",
    "_e484_mixed_spectrum_post",
    "_mixed512_rowscale_input_guard",
    "_e668_certify_mixed512_output",
)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def timeline(data):
    records = []
    originals = {}
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapper(*args, __name=name, __original=original, **kwargs):
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            row = {
                "sequence": sequence["value"],
                "depth": depth["value"],
                "name": __name,
                "shape": (
                    list(args[0].shape)
                    if args and isinstance(args[0], torch.Tensor) else None
                ),
                "begin": begin,
                "end": end,
            }
            sequence["value"] += 1
            depth["value"] += 1
            begin.record()
            cpu_begin = time.perf_counter_ns()
            output = __original(*args, **kwargs)
            row["cpu_call_ms"] = (time.perf_counter_ns() - cpu_begin) * 1.0e-6
            end.record()
            depth["value"] -= 1
            records.append(row)
            return output

        setattr(sub, name, wrapper)

    parent_begin, parent_end = torch.cuda.Event(True), torch.cuda.Event(True)
    try:
        clear_l2_cache()
        parent_begin.record()
        output = sub.custom_kernel(data)
        parent_end.record()
        parent_end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    rows = []
    for row in sorted(records, key=lambda item: item["sequence"]):
        rows.append(
            {key: value for key, value in row.items()
             if key not in ("begin", "end")}
            | {
                "start_ms": float(parent_begin.elapsed_time(row["begin"])),
                "end_ms": float(parent_begin.elapsed_time(row["end"])),
                "duration_ms": float(row["begin"].elapsed_time(row["end"])),
            }
        )
    return {
        "parent_ms": float(parent_begin.elapsed_time(parent_end)),
        "checker": list(check_implementation(data, output)),
        "calls": rows,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(13)]
    trace = timeline(data)
    result = {
        "experiment": "E952 mixed512 current route timeline",
        "submission_sha256": digest,
        "parent_samples_ms": samples,
        "parent_median_ms": statistics.median(samples),
        "timeline": trace,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
