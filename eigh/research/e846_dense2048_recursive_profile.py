"""E846 source-locked dense2048 recursive profile and layer-deletion gate."""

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
import tarfile

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / "archive/e843_candidate_73809c35_freeze.tar.gz"
SOURCE = Path("/tmp/e845_73809c35/submission.py")
EXPECTED_HASH = "73809c35442895f124817b6a8d733a129029603bbdf90474b79d7d8282cc6785"
GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e846_dense2048_recursive_profile.json"
LOG = ROOT / "results/e846_dense2048_recursive_profile.log"
PARENT_TARGET_MS = 24.72
SAVING_GATE_MS = 4.0


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_submission():
    with tarfile.open(FREEZE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("submission.py missing from E843 freeze")
        source = member.read()
    if digest_bytes(source) != EXPECTED_HASH:
        raise RuntimeError("E843 freeze hash mismatch")
    if not SOURCE.is_file() or SOURCE.read_bytes() != source:
        raise RuntimeError("source-locked E843 /tmp extraction unavailable")
    spec = importlib.util.spec_from_file_location("e846_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = load_submission()

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAMES = (
    "_guarded_large_eigh",
    "spectral_split_eigh_2048",
    "spectral_split_fast_cholesky",
    "stochastic_lanczos_stats",
    "_asymmetric_split_finish",
    "normalize_columns_",
    "cholesky_orthonormalize",
    "block_inverse_triangular_solve",
    "_owned_right_solve1024",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "_e084_factor512",
    "_e084_solve512",
    "_e503_large_dense_recursive512_leaf",
    "_large_dense_owned_exact512_no_repair",
    "_e208_dense1024_leaf_eigh",
    "repair_twisted256_adjacent",
    "_tensor_wy_backtransform_saved_",
)


def environment(stage: str):
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(
            f"environment mismatch uuid={uuid} stream={current}/{default}"
        )
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU3 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "sm_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "archive_hash": EXPECTED_HASH,
        "active_submission_hash_ignored": digest(ROOT / "submission.py"),
    }


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timing(function, repeats: int):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def nested(data):
    originals = {}
    rows = []
    depth = {"value": 0}
    sequence = {"value": 0}
    captured = {}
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
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            if __name == "_e503_large_dense_recursive512_leaf":
                captured["leaf"] = args[0]
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            rows.append(
                (local_sequence, local_depth, __name, shape, begin, end)
            )
            return output

        setattr(sub, name, wrapped)
    total_begin = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    try:
        total_begin.record()
        output = sub.custom_kernel(data)
        total_end.record()
        total_end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    calls = [
        {
            "sequence": sequence_id,
            "depth": local_depth,
            "name": name,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for sequence_id, local_depth, name, shape, begin, end in sorted(rows)
    ]
    return {
        "total_ms": float(total_begin.elapsed_time(total_end)),
        "checker": list(check_implementation(data, output)),
        "calls": calls,
        "leaf": captured["leaf"],
    }


@torch.no_grad()
def kernel_profile(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {
            "name": name,
            "count": count,
            "device_time_ms": microseconds / 1000.0,
            "mean_device_us": microseconds / count,
        }
        for name, (count, microseconds) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {
        "checker": list(check_implementation(data, output)),
        "top_cuda": rows[:100],
    }


def aggregate_calls(calls):
    totals = defaultdict(lambda: {"count": 0, "sum_ms": 0.0})
    for row in calls:
        key = f"{row['name']}:{row['shape']}"
        totals[key]["count"] += 1
        totals[key]["sum_ms"] += row["milliseconds"]
    return dict(totals)


@torch.no_grad()
def main():
    start = environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    warm = sub.custom_kernel(data)
    warm_checker = list(check_implementation(data, warm))
    if not warm_checker[0]:
        raise RuntimeError(warm_checker[1])
    parent_timing = timing(lambda: sub.custom_kernel(data), 9)
    nested_result = nested(data)
    leaf = nested_result.pop("leaf")
    leaf_recursive = timing(
        lambda: sub._e503_large_dense_recursive512_leaf(leaf), 11
    )
    leaf_direct = timing(
        lambda: sub._large_dense_owned_exact512_no_repair(leaf), 11
    )
    leaf_saving = leaf_recursive["median_ms"] - leaf_direct["median_ms"]
    profiler = kernel_profile(data)
    call_totals = aggregate_calls(nested_result["calls"])

    def budget(name, shape):
        key = f"{name}:{shape}"
        return call_totals.get(key, {"count": 0, "sum_ms": 0.0})["sum_ms"]

    root_split = budget("spectral_split_fast_cholesky", [8, 2048, 2048])
    child_split = budget("spectral_split_fast_cholesky", [16, 1024, 1024])
    leaf_layer = budget(
        "_e503_large_dense_recursive512_leaf", [32, 512, 512]
    )
    wave_ledger = [
        {
            "layer": "root split",
            "shape": [8, 2048, 2048],
            "independent_nodes": 8,
            "batched_together": True,
            "dependency": "child matrices require root basis and transformed diagonal blocks",
        },
        {
            "layer": "child split",
            "shape": [16, 1024, 1024],
            "independent_nodes": 16,
            "batched_together": True,
            "dependency": "n512 leaves require child basis and transformed diagonal blocks",
        },
        {
            "layer": "n512 recursive leaf",
            "shape": [32, 512, 512],
            "independent_nodes": 32,
            "batched_together": True,
            "dependency": "n256 leaves require n512 split basis",
        },
        {
            "layer": "direct n256 reduction",
            "shape": [64, 256, 256],
            "independent_nodes": 64,
            "grid_ctas": 64,
            "sm_count": start["sm_count"],
            "minimum_waves": 1,
            "first_wave_sm_fill": 64 / start["sm_count"],
        },
        {
            "layer": "direct n256 solve",
            "shape": [64, 256, 256],
            "independent_nodes": 64,
            "grid_ctas": 64,
            "sm_count": start["sm_count"],
            "minimum_waves": 1,
            "first_wave_sm_fill": 64 / start["sm_count"],
        },
        {
            "layer": "adjacent repair cluster4",
            "shape": [64, 256, 256],
            "independent_nodes": 64,
            "grid_ctas": 256,
            "clusters": 64,
            "resident_clusters_upper_bound": start["sm_count"] // 4,
            "minimum_cluster_waves": 2,
        },
    ]
    result = {
        "experiment": "E846 dense2048 recursive parent profile",
        "source_lock": {
            "archive": str(FREEZE.relative_to(ROOT)),
            "sha256": EXPECTED_HASH,
            "loaded_source": str(SOURCE),
        },
        "environment_start": start,
        "target": {
            "observed_full13_dense2048_median_ms": PARENT_TARGET_MS,
            "candidate_parent_saving_gate_ms": SAVING_GATE_MS,
        },
        "warm_checker": warm_checker,
        "parent_timing": parent_timing,
        "nested": nested_result,
        "call_totals": call_totals,
        "kernel_profile": profiler,
        "wave_ledger": wave_ledger,
        "layer_budgets_ms": {
            "root_split_inclusive": root_split,
            "child_split_inclusive": child_split,
            "n512_recursive_leaf_inclusive": leaf_layer,
            "root_plus_child": root_split + child_split,
        },
        "direct_fixed_n512_screen": {
            "recursive": leaf_recursive,
            "existing_direct": leaf_direct,
            "stage_saving_ms": leaf_saving,
            "static_parent_gate_passed": leaf_saving >= SAVING_GATE_MS,
        },
        "static_observations": {
            "same_shape_batching": "already complete at batches 8, 16, 32, and 64",
            "root_child_share": "not independent: every child matrix is produced by the preceding transformed split",
            "ordinary_gemm": "kept on the library path",
        },
        "submission_modified": False,
        "environment_finish": environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"source={EXPECTED_HASH}",
        f"parent_median={parent_timing['median_ms']:.6f}ms target_row={PARENT_TARGET_MS:.6f}ms",
        f"root_split={root_split:.6f}ms child_split={child_split:.6f}ms leaf_layer={leaf_layer:.6f}ms",
        f"leaf_recursive={leaf_recursive['median_ms']:.6f}ms direct={leaf_direct['median_ms']:.6f}ms saving={leaf_saving:+.6f}ms",
        f"direct_gate={leaf_saving >= SAVING_GATE_MS}",
    ]
    for row in nested_result["calls"]:
        if row["depth"] <= 3:
            lines.append(
                f"{'  ' * row['depth']}{row['name']} {row['shape']} {row['milliseconds']:.6f}ms"
            )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
