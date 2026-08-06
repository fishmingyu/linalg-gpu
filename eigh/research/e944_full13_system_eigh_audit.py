"""E944: source-locked audit of residual torch.linalg.eigh boundaries."""

from __future__ import annotations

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


EXPECTED_HASH = "dbac0241f0924d352f9850eee4771bb2a183c6f1c57c390b889720d85aa3e164"
OUTPUT = ROOT / "results/e944_full13_system_eigh_audit_dbac0241.json"
CASES = (
    (20, 32, 1, "dense", 43214),
    (40, 176, 1, "dense", 423011),
    (40, 352, 1, "dense", 123456),
    (640, 512, 2, "dense", 1029),
    (60, 1024, 2, "dense", 75342),
    (8, 2048, 1, "dense", 224466),
    (640, 512, 2, "mixed", 770001),
    (60, 1024, 2, "mixed", 770002),
    (640, 512, 0, "rankdef", 770003),
    (640, 512, 0, "clustered", 770004),
    (60, 1024, 0, "nearrank", 770005),
    (640, 512, 0, "lapack_dense_even_spectrum", 780001),
    (60, 1024, 0, "lapack_dense_geometric_spectrum", 780007),
)


def label(case) -> str:
    batch, n, cond, kind, seed = case
    return f"b{batch}_n{n}_c{cond}_{kind}_s{seed}"


@torch.no_grad()
def profile_case(case) -> dict:
    batch, n, cond, kind, seed = case
    data = generate_input(
        batch, n, cond, benchmark_input_seed(seed), kind
    )
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    original = torch.linalg.eigh
    records = []

    def wrapper(matrix, *args, **kwargs):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        cpu_begin = time.perf_counter_ns()
        output = original(matrix, *args, **kwargs)
        cpu_end = time.perf_counter_ns()
        end.record()
        records.append(
            {
                "shape": list(matrix.shape),
                "cpu_call_ms": (cpu_end - cpu_begin) * 1.0e-6,
                "begin": begin,
                "end": end,
            }
        )
        return output

    clear_l2_cache()
    total_begin = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    torch.linalg.eigh = wrapper
    try:
        total_begin.record()
        output = sub.custom_kernel(data)
        total_end.record()
        total_end.synchronize()
    finally:
        torch.linalg.eigh = original
    checker = list(check_implementation(data, output))
    resolved = [
        {
            "shape": row["shape"],
            "cpu_call_ms": row["cpu_call_ms"],
            "gpu_interval_ms": float(row["begin"].elapsed_time(row["end"])),
        }
        for row in records
    ]
    by_shape = {}
    for row in resolved:
        key = "x".join(str(value) for value in row["shape"])
        aggregate = by_shape.setdefault(
            key,
            {"count": 0, "gpu_interval_ms": 0.0, "cpu_call_ms": 0.0},
        )
        aggregate["count"] += 1
        aggregate["gpu_interval_ms"] += row["gpu_interval_ms"]
        aggregate["cpu_call_ms"] += row["cpu_call_ms"]
    result = {
        "label": label(case),
        "case": {
            "batch": batch,
            "n": n,
            "cond": cond,
            "kind": kind,
            "declared_seed": seed,
        },
        "parent_ms": float(total_begin.elapsed_time(total_end)),
        "checker": checker,
        "calls": resolved,
        "by_shape": by_shape,
        "total_eigh_gpu_interval_ms": sum(
            row["gpu_interval_ms"] for row in resolved
        ),
        "total_eigh_cpu_call_ms": sum(row["cpu_call_ms"] for row in resolved),
    }
    del data, output
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for case in CASES:
        row = profile_case(case)
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {
        "experiment": "E944 Full13 residual system-eigh boundary audit",
        "submission_sha256": digest,
        "all_correct": all(row["checker"][0] for row in rows),
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
