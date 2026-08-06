"""E853 source-locked hard profile and perfect-deletion gates for n176/n352.

This is a read-only research harness.  It imports the frozen 30db17d9 source,
records parent/stage/kernel budgets on physical GPU3's default stream, and
uses cached same-input stage outputs only as optimistic parent-context bounds.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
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
FREEZE = ROOT / "archive/e849_source_30db17d9/freeze.tar.gz"
SOURCE = Path("/tmp/e849_30db17d9/submission.py")
EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e853_small_rows_hard_profile_30db17d9.json"
LOG = ROOT / "results/e853_small_rows_hard_profile_30db17d9.log"
PAIRS = 9
GATES_MS = {176: 0.08, 352: 0.25}


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_submission():
    with tarfile.open(FREEZE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("submission.py missing from E849 freeze")
        source = member.read()
    if digest_bytes(source) != EXPECTED_HASH:
        raise RuntimeError("E849 freeze hash mismatch")
    if not SOURCE.is_file() or SOURCE.read_bytes() != source:
        raise RuntimeError("source-locked E849 /tmp extraction unavailable")
    spec = importlib.util.spec_from_file_location("e853_submission", SOURCE)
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


CASES = {
    176: (40, 176, 1, 423011, "dense"),
    352: (40, 352, 1, 123456, "dense"),
}

PROFILE_NAMES = {
    176: (
        "_e185_guarded_n176_eigh",
        "_e185_fast_n176_eigh",
        "_tensor_wy_backtransform_saved_",
    ),
    352: (
        "_e133_n352_probe",
        "_e096_fused_lanczos3",
        "_e202_small_n352_eigh",
        "_e202_n352_low_only_split",
        "_e202_n352_symmetric_sign",
        "_e202_n352_symmetric_square",
        "_e202_n352_cqr176",
        "_e202_n352_child176_eigh",
        "_tensor_wy_backtransform_saved_",
        "_small_n24_eigh",
    ),
}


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


def make_data(n: int):
    batch, size, cond, seed, case = CASES[n]
    return generate_input(
        batch, size, cond, benchmark_input_seed(seed), case
    )


def elapsed(function) -> float:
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


def timing(function, repeats: int = 13):
    for _ in range(4):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def nested_profile(data: torch.Tensor, names):
    originals = {}
    rows = []
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in names:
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
    }


@torch.no_grad()
def kernel_profile(data: torch.Tensor):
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


def paired(baseline, candidate, pairs: int = PAIRS):
    for function in (baseline, candidate, candidate, baseline) * 2:
        output = function()
        del output
    torch.cuda.synchronize()
    old_samples, new_samples, savings, raw = [], [], [], []
    for index in range(pairs):
        values = [
            elapsed(baseline),
            elapsed(candidate),
            elapsed(candidate),
            elapsed(baseline),
        ]
        old = 0.5 * (values[0] + values[3])
        new = 0.5 * (values[1] + values[2])
        old_samples.append(old)
        new_samples.append(new)
        savings.append(old - new)
        raw.append(values)
    return {
        "baseline_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "positive_pairs": sum(value > 0 for value in savings),
        "baseline_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
        "raw_base_candidate_candidate_base_ms": raw,
    }


@torch.no_grad()
def n176_bounds(data: torch.Tensor):
    original_guarded = sub._e185_guarded_n176_eigh
    original_fast = sub._e185_fast_n176_eigh
    original_replay = sub._tensor_wy_backtransform_saved_
    cache = {}

    def capture_guarded(matrix):
        output = original_guarded(matrix)
        cache["whole"] = output
        return output

    def capture_replay(*args, **kwargs):
        output = original_replay(*args, **kwargs)
        cache["replay"] = output
        return output

    sub._e185_guarded_n176_eigh = capture_guarded
    sub._tensor_wy_backtransform_saved_ = capture_replay
    try:
        captured = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e185_guarded_n176_eigh = original_guarded
        sub._tensor_wy_backtransform_saved_ = original_replay
    checker = list(check_implementation(data, captured))

    @contextlib.contextmanager
    def patched(mode: str):
        if mode == "skip_output_guard_and_host_sync":
            sub._e185_guarded_n176_eigh = lambda matrix: original_fast(
                matrix, output_guard=None
            )
        elif mode == "perfect_skip_replay":
            sub._tensor_wy_backtransform_saved_ = lambda *args, **kwargs: cache[
                "replay"
            ]
        elif mode == "perfect_skip_complete_fast_leaf":
            sub._e185_guarded_n176_eigh = lambda matrix: cache["whole"]
        try:
            yield
        finally:
            sub._e185_guarded_n176_eigh = original_guarded
            sub._tensor_wy_backtransform_saved_ = original_replay

    def candidate(mode):
        with patched(mode):
            return sub.custom_kernel(data)

    modes = (
        "skip_output_guard_and_host_sync",
        "perfect_skip_replay",
        "perfect_skip_complete_fast_leaf",
    )
    bounds = {}
    for mode in modes:
        output = candidate(mode)
        check = list(check_implementation(data, output))
        bounds[mode] = {
            "checker": check,
            "timing": paired(
                lambda: sub.custom_kernel(data), lambda m=mode: candidate(m)
            ),
        }
        print("n176", mode, bounds[mode]["timing"], flush=True)
    return {"capture_checker": checker, "bounds": bounds}


@torch.no_grad()
def n352_bounds(data: torch.Tensor):
    names = {
        "probe": "_e133_n352_probe",
        "sign": "_e202_n352_symmetric_sign",
        "cqr": "_e202_n352_cqr176",
        "child": "_e202_n352_child176_eigh",
        "replay": "_tensor_wy_backtransform_saved_",
        "split": "_e202_n352_low_only_split",
        "leaf": "_e202_small_n352_eigh",
    }
    originals = {key: getattr(sub, name) for key, name in names.items()}
    cache = {key: [] for key in names}

    def make_capture(key):
        original = originals[key]

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            output = original(*args, **kwargs)
            cache[key].append(output)
            return output

        return wrapper

    for key, name in names.items():
        setattr(sub, name, make_capture(key))
    try:
        captured = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for key, name in names.items():
            setattr(sub, name, originals[key])
    checker = list(check_implementation(data, captured))
    counts = {key: len(value) for key, value in cache.items()}
    expected = {
        "probe": 1,
        "sign": 1,
        "cqr": 3,
        "child": 1,
        "replay": 1,
        "split": 1,
        "leaf": 1,
    }
    if counts != expected:
        raise RuntimeError(f"unexpected capture counts {counts}")

    @contextlib.contextmanager
    def patched(mode: str):
        counters = {key: 0 for key in names}

        def make_wrapper(key):
            original = originals[key]

            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                index = counters[key]
                counters[key] += 1
                selected = False
                if mode == "perfect_skip_probe" and key == "probe":
                    selected = True
                elif mode == "perfect_skip_sign" and key == "sign":
                    selected = True
                elif mode == "perfect_skip_all_cqr" and key == "cqr":
                    selected = True
                elif mode.startswith("perfect_skip_cqr_") and key == "cqr":
                    selected = index == int(mode.rsplit("_", 1)[1])
                elif mode == "perfect_skip_child176" and key == "child":
                    selected = True
                elif mode == "perfect_skip_child_replay" and key == "replay":
                    selected = True
                elif mode == "perfect_skip_split" and key == "split":
                    selected = True
                elif mode == "perfect_skip_complete_n352_leaf" and key == "leaf":
                    selected = True
                if selected:
                    return cache[key][index]
                return original(*args, **kwargs)

            return wrapper

        for key, name in names.items():
            setattr(sub, name, make_wrapper(key))
        try:
            yield
        finally:
            for key, name in names.items():
                setattr(sub, name, originals[key])

    def candidate(mode):
        with patched(mode):
            return sub.custom_kernel(data)

    modes = (
        "perfect_skip_probe",
        "perfect_skip_sign",
        "perfect_skip_cqr_0",
        "perfect_skip_cqr_1",
        "perfect_skip_cqr_2",
        "perfect_skip_all_cqr",
        "perfect_skip_child176",
        "perfect_skip_child_replay",
        "perfect_skip_split",
        "perfect_skip_complete_n352_leaf",
    )
    bounds = {}
    for mode in modes:
        output = candidate(mode)
        check = list(check_implementation(data, output))
        bounds[mode] = {
            "checker": check,
            "timing": paired(
                lambda: sub.custom_kernel(data), lambda m=mode: candidate(m)
            ),
        }
        print("n352", mode, bounds[mode]["timing"], flush=True)
    return {
        "capture_checker": checker,
        "capture_counts": counts,
        "bounds": bounds,
    }


def wave_ledger(sm_count: int):
    def row(stage, ctas, detail):
        return {
            "stage": stage,
            "grid_ctas": ctas,
            "sm_count": sm_count,
            "minimum_single_resident_cta_waves": (ctas + sm_count - 1)
            // sm_count,
            "first_wave_sm_fill": min(ctas, sm_count) / sm_count,
            "detail": detail,
        }

    return {
        "n176": [
            row("packed reduction", 40, "40 matrices x one 768-thread CTA"),
            row("two-CTA solve", 80, "40 matrices x two 256-thread CTAs"),
            row("output guard", 1, "one 32-thread CTA, overlapped with replay"),
        ],
        "n352": [
            row("route/lanczos probe", 40, "40 matrices x one 512-thread CTA"),
            row("one upper-triangle sign/square kernel", 840, "40 x 21 tiles"),
            row("one CQR POTRF", 40, "40 matrices x one 640-thread CTA"),
            row("one CQR TRSM", 880, "40 x ceil(352/16) row tiles"),
            row("child176 reduction", 80, "80 children x one 768-thread CTA"),
            row("child176 solve", 160, "80 children x two 256-thread CTAs"),
        ],
        "closed_history": {
            "n176_cluster_dsm": "rank-one assistance and cluster tile remapping already lose; FP32 DSM partial combine is 1.75--2.75x slower",
            "n352_persistent_sign": "E402 persistent cluster CUDA was substantially slower than the tiled Triton path",
        },
    }


@torch.no_grad()
def main():
    start = environment("start")
    result = {
        "experiment": "E853 current30db small-row hard profile and parent skip bounds",
        "source_lock": {
            "archive": str(FREEZE.relative_to(ROOT)),
            "sha256": EXPECTED_HASH,
            "loaded_source": str(SOURCE),
        },
        "environment_start": start,
        "gates_ms": GATES_MS,
        "rows": {},
        "wave_ledger": wave_ledger(start["sm_count"]),
        "submission_modified": False,
    }
    for n in (176, 352):
        data = make_data(n)
        warm = sub.custom_kernel(data)
        warm_checker = list(check_implementation(data, warm))
        if not warm_checker[0]:
            raise RuntimeError(warm_checker[1])
        row = {
            "input": {
                "batch": CASES[n][0],
                "n": n,
                "cond": CASES[n][2],
                "declared_seed": CASES[n][3],
                "case": CASES[n][4],
            },
            "warm_checker": warm_checker,
            "parent_timing": timing(lambda: sub.custom_kernel(data)),
            "nested": nested_profile(data, PROFILE_NAMES[n]),
            "kernel_profile": kernel_profile(data),
        }
        row["perfect_deletion"] = (
            n176_bounds(data) if n == 176 else n352_bounds(data)
        )
        gate = GATES_MS[n]
        row["gate_passes"] = {
            mode: bound["timing"]["paired_saving_median_ms"] >= gate
            for mode, bound in row["perfect_deletion"]["bounds"].items()
        }
        result["rows"][str(n)] = row
        print(
            f"n{n} parent={row['parent_timing']['median_ms']:.6f}ms "
            f"gate={gate:.3f}ms",
            flush=True,
        )
    result["environment_finish"] = environment("finish")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"source={EXPECTED_HASH}",
        f"device={start['name']} uuid={start['uuid']} sm={start['sm_count']}",
    ]
    for n in (176, 352):
        row = result["rows"][str(n)]
        lines.append(f"n{n} parent_median={row['parent_timing']['median_ms']:.6f}ms")
        for mode, bound in row["perfect_deletion"]["bounds"].items():
            timing_row = bound["timing"]
            lines.append(
                f"n{n} {mode} saving={timing_row['paired_saving_median_ms']:.6f}ms "
                f"wins={timing_row['positive_pairs']}/{PAIRS} "
                f"gate_pass={row['gate_passes'][mode]}"
            )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
