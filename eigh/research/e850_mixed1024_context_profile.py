"""E850 mixed1024 parent-context deletion bounds on the 30db freeze."""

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
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "archive/e849_source_30db17d9/freeze.tar.gz"
EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e850_mixed1024_context_profile.json"
LOG = ROOT / "results/e850_mixed1024_context_profile.log"


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


_TEMP = tempfile.TemporaryDirectory(prefix="e850_30db17d9_")


def load_frozen():
    with tarfile.open(ARCHIVE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("submission.py missing from E849 archive")
        source = member.read()
    observed = digest(source)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"archive drift: {observed}")
    path = Path(_TEMP.name) / "submission.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("e850_frozen_submission", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not create frozen module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = load_frozen()

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def environment(stage: str):
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != GPU_UUID:
        raise RuntimeError(f"expected physical GPU0, got {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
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
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU0 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "archive_member_sha256": EXPECTED_HASH,
        "workspace_submission_sha256_ignored": digest(
            (ROOT / "submission.py").read_bytes()
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": device,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for(seed: int = 770002):
    return generate_input(
        60, 1024, 2, benchmark_input_seed(seed), "mixed"
    )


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


PROFILE_NAMES = (
    "_mixed_1024_repeated_partitioned",
    "_dense_1024_specialized",
    "dense512_manual_eigh",
    "spectral_split_fast_cholesky",
    "_asymmetric_split_finish",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "_e189_fused_n1024_lanczos3",
    "_e192_fused_n512_lanczos5",
    "mixed_qr_active",
    "_e507_dense1024_leaf_eigh_skip_newton",
    "_e208_dense1024_leaf_eigh",
    "_certify_eigh_output",
    "mixed_repeated_krylov_eigh",
    "_e549_clustered1024",
    "_e549_clustered1024_impl",
    "compact_wy_orthogonalize_1024x384",
    "_e549_owned_exact1024",
    "dense_to_band32",
    "_e549_band32_to_tridiagonal_n1024",
    "_e549_tridiag_solve1024",
    "_e549_sparse_wy1024_replay",
    "dense_panel_backtransform",
)


@torch.no_grad()
def nested_profile(data):
    originals = {}
    records = []
    depth = {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapper(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            metadata = {}
            if __name == "spectral_split_fast_cholesky":
                for key in (
                    "sign_iterations",
                    "range_iterations",
                    "reorthogonalize_every",
                    "low_precision_sign",
                    "asymmetric_high_iterations",
                    "asymmetric_complete_qr",
                    "asymmetric_skip_final_low_cqr",
                ):
                    metadata[key] = kwargs.get(key)
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append(
                (local_depth, __name, shape, metadata, begin, end)
            )
            return output

        setattr(sub, name, wrapper)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return {
        "checker": list(check_implementation(data, output)),
        "calls": [
            {
                "depth": depth_value,
                "name": name,
                "shape": shape,
                "metadata": metadata,
                "milliseconds": float(begin.elapsed_time(end)),
            }
            for depth_value, name, shape, metadata, begin, end in records
        ],
    }


@torch.no_grad()
def route_masks(data):
    flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius2 = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius2.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    exact_data = data[exact].contiguous()
    native_band = sub._e549_native_band32_mask(exact_data)
    return {
        "flags": int(flags),
        "dense": dense,
        "repeated": repeated,
        "clustered": clustered,
        "exact": exact,
        "native_exact": native_band,
    }


@torch.no_grad()
def exact_phase_profile(matrix):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
    labels = (
        "native_mask_and_pack",
        "dense_to_band32",
        "band32_chase",
        "tridiag_solve",
        "sparse_wy_replay",
        "polar_step_1",
        "polar_step_2",
        "dense_panel_backtransform",
        "scatter",
        "total_tail",
    )
    events[0].record()
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native_band].contiguous()
    events[1].record()
    reduced, panels = sub.dense_to_band32(
        dense_input,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
        cluster_gram=True,
    )
    band = torch.cat((reduced, band_input), dim=0)
    dense_count = dense_input.shape[0]
    events[2].record()
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    events[3].record()
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    events[4].record()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    events[5].record()
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    events[6].record()
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    events[7].record()
    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(), panels, precision="highest"
    )
    events[8].record()
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    events[9].record()
    output_values.add_(0.0)
    events[10].record()
    events[-1].synchronize()
    return (output_vectors, output_values), {
        label: float(events[index].elapsed_time(events[index + 1]))
        for index, label in enumerate(labels)
    }


@torch.no_grad()
def cuda_profile(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as p:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in p.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {
            "name": name,
            "count": count,
            "device_time_ms": microseconds / 1000.0,
        }
        for name, (count, microseconds) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {
        "checker": list(check_implementation(data, output)),
        "top_cuda": rows[:80],
    }


@torch.no_grad()
def main():
    start = environment("e850_start")
    data = matrix_for()
    warm = sub.custom_kernel(data)
    warm_check = list(check_implementation(data, warm))
    if not warm_check[0]:
        raise RuntimeError(f"warm checker failed: {warm_check}")
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    parent_samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(7)]
    masks = route_masks(data)
    counts = {
        name: int(masks[name].sum().item())
        for name in ("dense", "repeated", "clustered", "exact")
    }
    counts["exact_native_band"] = int(masks["native_exact"].sum().item())
    counts["exact_dense_reduced"] = counts["exact"] - counts["exact_native_band"]
    nested = nested_profile(data)
    exact_data = data[masks["exact"]].contiguous()
    exact_output, exact_phases = exact_phase_profile(exact_data)
    exact_check = list(check_implementation(exact_data, exact_output))
    cuda = cuda_profile(data)

    calls = nested["calls"]
    split_calls = [row for row in calls if row["name"] == "spectral_split_fast_cholesky"]
    exact_calls = [row for row in calls if row["name"] == "_e549_owned_exact1024"]
    dense_calls = [row for row in calls if row["name"] == "_dense_1024_specialized"]
    repeated_calls = [row for row in calls if row["name"] == "mixed_repeated_krylov_eigh"]
    clustered_calls = [row for row in calls if row["name"] == "_e549_clustered1024"]
    hard_bounds = {
        "dense_entire_route_ms": max((row["milliseconds"] for row in dense_calls), default=0.0),
        "dense_root_split_ms": max((row["milliseconds"] for row in split_calls if row["shape"] == [counts["dense"], 1024, 1024]), default=0.0),
        "dense_child_split_ms": max((row["milliseconds"] for row in split_calls if row["shape"] == [2 * counts["dense"], 512, 512]), default=0.0),
        "exact_entire_route_ms": max((row["milliseconds"] for row in exact_calls), default=0.0),
        "exact_band32_chase_ms": exact_phases["band32_chase"],
        "exact_two_polar_steps_ms": exact_phases["polar_step_1"] + exact_phases["polar_step_2"],
        "exact_one_polar_step_max_ms": max(exact_phases["polar_step_1"], exact_phases["polar_step_2"]),
        "repeated_entire_route_ms": max((row["milliseconds"] for row in repeated_calls), default=0.0),
        "clustered_entire_route_ms": max((row["milliseconds"] for row in clustered_calls), default=0.0),
    }
    result = {
        "experiment": "E850 mixed1024 parent-context deletion bounds",
        "environment_start": start,
        "route_flags": masks["flags"],
        "route_counts": counts,
        "warm_checker": warm_check,
        "parent_timing7": {
            "median_ms": statistics.median(parent_samples),
            "samples_ms": parent_samples,
        },
        "nested": nested,
        "exact_phase_profile": {
            "checker": exact_check,
            "phases_ms": exact_phases,
        },
        "cuda_profile": cuda,
        "deletion_hard_bounds": hard_bounds,
        "environment_finish": environment("e850_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        "\n".join(
            (
                f"route_counts={counts}",
                f"parent_samples={parent_samples}",
                f"exact_phases={exact_phases}",
                f"hard_bounds={hard_bounds}",
                f"exact_check={exact_check}",
            )
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "route_counts": counts,
                "parent_timing7": result["parent_timing7"],
                "exact_phases": exact_phases,
                "hard_bounds": hard_bounds,
                "nested_calls": calls,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
