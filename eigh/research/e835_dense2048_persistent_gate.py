"""E835 source-locked dense2048 hotspot and persistent CQR ownership gate."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e835_dense2048_persistent_gate_504cd8ce.json"
LOG = ROOT / "results/e835_dense2048_persistent_gate_504cd8ce.log"
FULL13_GEOMEAN_MS = 9.310058671738604
FULL13_DENSE2048_MS = 26.5697
TARGET_GEOMEAN_DELTA_MS = 0.15


def load_submission():
    spec = importlib.util.spec_from_file_location("e835_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(f"environment mismatch uuid={uuid} stream={current}/{default}")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "clock_rate_khz": props.clock_rate,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign, "archive_hash": digest(SOURCE),
        "active_hash": digest(ROOT / "submission.py"),
    }


NAMES = (
    "_guarded_large_eigh",
    "spectral_split_eigh_2048",
    "spectral_split_fast_cholesky",
    "cholesky_orthonormalize",
    "_owned_right_solve1024",
    "_e084_cholesky_orthonormalize512",
    "_e084_factor512",
    "_e084_solve512",
    "_e084_trsm256_tensor_strided",
    "_e503_large_dense_recursive512_leaf",
    "_e208_dense1024_leaf_eigh",
)


@torch.no_grad()
def nested(data):
    originals = {}
    rows = []
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            local_sequence = sequence["value"]
            sequence["value"] += 1
            depth["value"] += 1
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            begin.record(); output = __original(*args, **kwargs); end.record()
            depth["value"] -= 1
            rows.append((local_sequence, local_depth, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)

    original_cholesky = torch.linalg.cholesky
    cholesky_rows = []

    def wrapped_cholesky(matrix, *args, **kwargs):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = original_cholesky(matrix, *args, **kwargs); end.record()
        cholesky_rows.append((list(matrix.shape), begin, end))
        return output

    torch.linalg.cholesky = wrapped_cholesky
    total_begin = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    try:
        total_begin.record(); output = sub.custom_kernel(data); total_end.record()
        total_end.synchronize()
    finally:
        torch.linalg.cholesky = original_cholesky
        for name, original in originals.items():
            setattr(sub, name, original)
    checked = check_implementation(data, output)
    calls = [
        {
            "sequence": seq, "depth": dep, "name": name, "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for seq, dep, name, shape, begin, end in sorted(rows)
    ]
    factors = [
        {"shape": shape, "milliseconds": float(begin.elapsed_time(end))}
        for shape, begin, end in cholesky_rows
    ]
    return {
        "total_ms": float(total_begin.elapsed_time(total_end)),
        "checker": list(checked), "calls": calls,
        "torch_cholesky_calls": factors,
    }


@torch.no_grad()
def kernels(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data); torch.cuda.synchronize()
    checked = check_implementation(data, output)
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {
            "name": name, "count": count,
            "device_time_ms": microseconds / 1000.0,
            "mean_device_us": microseconds / count,
        }
        for name, (count, microseconds) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {"checker": list(checked), "top_cuda": rows[:80]}


def timing(data, repeats=7):
    for _ in range(2):
        output = sub.custom_kernel(data); del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = sub.custom_kernel(data); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def geomean_delta(parent_saving_ms):
    if parent_saving_ms <= 0 or parent_saving_ms >= FULL13_DENSE2048_MS:
        return 0.0
    return FULL13_GEOMEAN_MS * (
        1.0
        - ((FULL13_DENSE2048_MS - parent_saving_ms) / FULL13_DENSE2048_MS)
        ** (1.0 / 13.0)
    )


@torch.no_grad()
def main():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("archive hash mismatch")
    start = environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    warm = sub.custom_kernel(data)
    warm_check = check_implementation(data, warm)
    if not warm_check[0]:
        raise RuntimeError(warm_check[1])
    parent_timing = timing(data)
    nested_row = nested(data)
    kernel_row = kernels(data)

    root_solves = [
        row for row in nested_row["calls"]
        if row["name"] == "_owned_right_solve1024"
        and row["shape"] == [8, 2048, 1024]
    ]
    root_factors = [
        row for row in nested_row["torch_cholesky_calls"]
        if row["shape"] == [8, 1024, 1024]
    ]
    root_solve_sum = sum(row["milliseconds"] for row in root_solves)
    root_factor_sum = sum(row["milliseconds"] for row in root_factors)
    factor_solve_budget = root_solve_sum + root_factor_sum
    required_fraction = 1.0 - (
        (FULL13_GEOMEAN_MS - TARGET_GEOMEAN_DELTA_MS) / FULL13_GEOMEAN_MS
    ) ** 13
    required_parent_saving = FULL13_DENSE2048_MS * required_fraction

    result = {
        "experiment": "E835 dense2048 source-locked hotspot and persistent CQR gate",
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "full13_gate": {
            "baseline_geomean_ms": FULL13_GEOMEAN_MS,
            "dense2048_parent_ms": FULL13_DENSE2048_MS,
            "required_geomean_contribution_ms": TARGET_GEOMEAN_DELTA_MS,
            "required_dense2048_parent_saving_ms": required_parent_saving,
            "required_dense2048_target_ms": FULL13_DENSE2048_MS - required_parent_saving,
        },
        "parent_timing": parent_timing,
        "nested": nested_row,
        "kernels": kernel_row,
        "candidate": {
            "name": "B200 persistent four-panel root CQR factor-and-right-solve owner",
            "mechanism": (
                "One persistent row-tile owner would retain solved 256-column "
                "panels across the four dependent root TRSM panels and use TMA "
                "for diagonal/coupling factor tiles. A cluster factor owner would "
                "publish each diagonal panel before row owners advance."
            ),
            "root_factor_calls": root_factors,
            "root_solve_calls": root_solves,
            "root_factor_sum_ms": root_factor_sum,
            "root_solve_sum_ms": root_solve_sum,
            "entire_factor_solve_budget_ms": factor_solve_budget,
            "perfect_deletion_geomean_contribution_ms": geomean_delta(factor_solve_budget),
            "required_fraction_of_factor_solve_budget": (
                required_parent_saving / factor_solve_budget
                if factor_solve_budget else math.inf
            ),
            "prototype_run": False,
            "prototype_skip_reason": (
                "The end-to-end gate is applied to the entire inclusive factor+solve "
                "budget before implementation. A real persistent kernel cannot "
                "delete Gram formation, factor arithmetic, or four triangular "
                "dependencies and must do worse than perfect deletion."
            ),
        },
        "closed_branches_not_repeated": [
            "E818 direct four-way/shared-projector arithmetic no-go",
            "E785 n256 leaf cluster/DSM ideal saving below old parent gate",
            "E749 wider rank512 TRSM regression",
            "BW482 cluster-fused factor/solve serialization regression",
            "E726 guard RHS packing negative at parent",
            "E782/BW410 ordinary tcgen05/cluster GEMM no-go",
        ],
        "decision": (
            "STATIC_NO_GO_GEOMEAN_GATE"
            if factor_solve_budget < required_parent_saving
            else "NEEDS_PERSISTENT_PROTOTYPE"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
        "finish_hash": digest(SOURCE),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"parent_median={parent_timing['median_ms']:.6f} nested={nested_row['total_ms']:.6f}",
        f"required_parent_saving={required_parent_saving:.6f}ms",
        f"root_factor calls={len(root_factors)} sum={root_factor_sum:.6f}ms",
        f"root_solve calls={len(root_solves)} sum={root_solve_sum:.6f}ms",
        f"perfect_factor_solve_budget={factor_solve_budget:.6f}ms geomean={geomean_delta(factor_solve_budget):.6f}ms",
        f"decision={result['decision']}",
    ]
    for row in nested_row["calls"]:
        if row["depth"] <= 2:
            lines.append(
                f"{'  '*row['depth']}{row['name']} {row['shape']} {row['milliseconds']:.6f}ms"
            )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
