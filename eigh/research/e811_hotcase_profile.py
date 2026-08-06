"""E811 source-locked nested/CUDA profile for the six Full13 hot cases."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
START_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e811_hotcase_profile_504cd8ce.json"
LOG = ROOT / "results/e811_hotcase_profile_504cd8ce.log"
CASES = {
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "lapack_even512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
}
NAMES = (
    "_e094_fused_n1024_route", "_e154_fused_n512_route",
    "_mixed_1024_repeated_partitioned", "_dense_1024_specialized",
    "mixed_repeated_krylov_eigh", "_e549_clustered1024",
    "_e549_owned_exact1024", "_e549_native_band32_mask",
    "dense_to_band32", "_e549_band32_to_tridiagonal_n1024",
    "_e549_tridiag_solve1024", "_e549_sparse_wy1024_replay",
    "dense_panel_backtransform", "_mixed512_eigh_scheduled",
    "_mixed512_owned_exact_packed", "_e214_band32_to_tridiagonal_n512",
    "_band16_repair_twisted512", "_e243_band32_sparse_wy_replay",
    "_e212_mixed_lowrank512", "_e212_mixed_positive384_eigh",
    "_e212_mixed_lowrank_root_split", "_e212_mixed_lowrank_child_split",
    "mixed_dense_fast", "_clustered512_eigh_qr",
    "_e208_dense1024_leaf_eigh", "_guarded_large_eigh",
    "spectral_split_eigh_2048", "spectral_split_fast_cholesky",
    "_nearrank1024_eigh", "nearrank1024_qr_candidate",
    "nearrank_positive768_candidate", "_nearrank_complete_qr768",
    "_rankdef_cqr192", "_rankdef_cqr96", "_e204_rankdef_n96_eigh",
    "_lapack_even_guarded_fast", "_lapack_even_fast_solver",
    "lapack_even_manual", "_lapack_even_safe_solver",
    "_lapack_even_child_one_sided256", "_lapack_child_cqr128",
    "_lapack_child_active128_complete", "_rankdef_eigh_512_guarded",
    "_rankdef_positive384_root_split_one_sided", "_rankdef_positive_eigh_512",
    "_certify_eigh_output",
)


def load_submission():
    spec = importlib.util.spec_from_file_location("e811_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import locked source {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()


def source_hash():
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def active_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def environment(stage):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID:
        raise RuntimeError(f"wrong GPU: {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign, "source_hash": source_hash(),
        "active_source_hash": active_hash(),
    }


def make_data(spec):
    batch, n, cond, declared, structure = spec
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared), structure
    )


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def nested(data):
    originals, records = {}, []
    depth, sequence = {"value": 0}, {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth, local_seq = depth["value"], sequence["value"]
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            sequence["value"] += 1; depth["value"] += 1; begin.record()
            output = __original(*args, **kwargs)
            end.record(); depth["value"] -= 1
            records.append((local_seq, local_depth, __name, shape, begin, end))
            return output
        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record(); output = sub.custom_kernel(data); end.record(); end.synchronize()
    finally:
        for name, original in originals.items(): setattr(sub, name, original)
    checked = check_implementation(data, output)
    rows = [
        {"sequence": seq, "depth": dep, "name": name, "shape": shape,
         "milliseconds": float(start.elapsed_time(stop))}
        for seq, dep, name, shape, start, stop in sorted(records)
    ]
    return {"total_ms": float(begin.elapsed_time(end)), "checker": list(checked), "calls": rows}


@torch.no_grad()
def kernels(data):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data); torch.cuda.synchronize()
    checked = check_implementation(data, output)
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower(): continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {"name": name, "count": count, "device_time_ms": us / 1000.0,
         "mean_device_us": us / count}
        for name, (count, us) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {"checker": list(checked), "top_cuda": rows[:50]}


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != START_HASH:
        raise RuntimeError(f"startup hash mismatch: {observed}")
    result = {
        "experiment": "E811 six hot-case nested/CUDA profile",
        "measurement_hash": START_HASH,
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "environment_start": environment("start"), "cases": {},
        "submission_modified": False,
    }
    lines = []
    for label, spec in CASES.items():
        data = make_data(spec)
        warm = sub.custom_kernel(data)
        checked = check_implementation(data, warm)
        if not checked[0]: raise RuntimeError(f"{label}: {checked[1]}")
        torch.cuda.synchronize()
        samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(5)]
        nested_row = nested(data)
        kernel_row = kernels(data)
        result["cases"][label] = {
            "spec": list(spec), "timing5": {"median_ms": statistics.median(samples),
            "samples_ms": samples}, "nested": nested_row, "kernels": kernel_row,
        }
        lines.append(f"{label} median={statistics.median(samples):.6f} nested={nested_row['total_ms']:.6f}")
        for row in nested_row["calls"]:
            lines.append(f"{'  '*row['depth']}{row['name']} {row['shape']} {row['milliseconds']:.6f}ms")
        lines.append("CUDA_TOP")
        for row in kernel_row["top_cuda"][:20]:
            lines.append(f"{row['device_time_ms']:.6f}ms count={row['count']} {row['name']}")
        del data
    result["environment_finish"] = environment("finish")
    result["finish_hash"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__": main()
