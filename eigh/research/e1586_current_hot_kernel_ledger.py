"""E1586: current-source CUDA-kernel ledger across the Full13 hot rows.

The score is the sum, across benchmark rows, of each kernel's fraction of the
row's measured CUDA work.  This mirrors geometric-mean leverage better than
sorting by absolute milliseconds from one large parent.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1586_current_hot_kernel_ledger.json"
CASES = {
    "dense512": (640, 512, 2, 1029, "dense"),
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "lapack_even512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    "geometric1024": (60, 1024, 0, 780007, "lapack_dense_geometric_spectrum"),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def make_data(spec):
    batch, n, cond, declared, case = spec
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


@torch.no_grad()
def profile_case(data):
    warm = sub.custom_kernel(data)
    torch.cuda.synchronize()
    checked = list(check_implementation(data, warm))
    if not checked[0]:
        raise RuntimeError(checked[1])
    del warm
    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    checked = list(check_implementation(data, output))
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total) / 1000.0
    rows = [
        {"name": name, "count": count, "device_time_ms": milliseconds}
        for name, (count, milliseconds) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    total = sum(row["device_time_ms"] for row in rows)
    for row in rows:
        row["fraction"] = row["device_time_ms"] / total
    return {"checker": checked, "cuda_sum_ms": total, "kernels": rows}


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1586 current Full13 hot-kernel leverage ledger",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "cases": {},
    }
    leverage = defaultdict(float)
    appearances = defaultdict(int)
    milliseconds = defaultdict(float)
    for label, spec in CASES.items():
        data = make_data(spec)
        row = profile_case(data)
        result["cases"][label] = {"spec": list(spec), **row}
        for kernel in row["kernels"]:
            leverage[kernel["name"]] += kernel["fraction"]
            appearances[kernel["name"]] += 1
            milliseconds[kernel["name"]] += kernel["device_time_ms"]
        print(label, row["cuda_sum_ms"], row["kernels"][:5], flush=True)
        del data
        torch.cuda.empty_cache()
    summary = [
        {
            "name": name,
            "geomean_leverage_sum": score,
            "case_appearances": appearances[name],
            "profiled_ms_sum": milliseconds[name],
        }
        for name, score in leverage.items()
    ]
    summary.sort(key=lambda row: row["geomean_leverage_sum"], reverse=True)
    result["aggregate"] = summary
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("AGGREGATE", json.dumps(summary[:40], indent=2), flush=True)


if __name__ == "__main__":
    main()
