"""E861 source-locked clustered512 ledger and preliminary-CQR audit.

The production file is never imported or edited.  This harness loads the
E855 d7692a21 freeze, profiles the homogeneous b640 clustered parent on GPU0,
and compares production with the two historically scripted (but never
durably measured) preliminary-CQR removals.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import functools
import hashlib
import importlib.util
import inspect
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
FREEZE = ROOT / "archive/e855_source_d7692a21/freeze.tar.gz"
EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e861_clustered512_profile_d7692a21.json"
LOG = ROOT / "results/e861_clustered512_profile_d7692a21.log"
PAIRS = 16
GATE_MS = 0.25


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


_TEMP = tempfile.TemporaryDirectory(prefix="e861_d7692a21_")
with tarfile.open(FREEZE, "r:gz") as bundle:
    member = bundle.extractfile("submission.py")
    if member is None:
        raise RuntimeError("submission.py missing from E855 freeze")
    SOURCE = member.read()
if digest(SOURCE) != EXPECTED_HASH:
    raise RuntimeError("E861 frozen source drift")
TEMP_SOURCE = Path(_TEMP.name) / "submission.py"
TEMP_SOURCE.write_bytes(SOURCE)
spec = importlib.util.spec_from_file_location("e861_frozen_submission", TEMP_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E861 frozen source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_ROUTE = sub._clustered512_eigh_qr
ORIGINAL_EIGH = torch.linalg.eigh


def build_candidate(mode: str):
    source = inspect.getsource(ORIGINAL_ROUTE).replace(
        "def _clustered512_eigh_qr(", f"def _e861_{mode}(", 1
    )
    old = '''    low = cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )'''
    if mode == "drop_cqr":
        new = ""
    elif mode == "normalize":
        new = "    low = normalize_columns_(low)"
    else:
        raise ValueError(mode)
    if source.count(old) != 1:
        raise RuntimeError("clustered preliminary-CQR anchor drift")
    source = source.replace(old, new, 1)
    exec(compile(source, str(TEMP_SOURCE), "exec"), sub.__dict__)
    return getattr(sub, f"_e861_{mode}")


CANDIDATES = {
    "drop_cqr": build_candidate("drop_cqr"),
    "normalize": build_candidate("normalize"),
}


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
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
            foreign.append({"pid": int(fields[0]), "memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU0 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "measurement_source": str(FREEZE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "active_hash_ignored": digest((ROOT / "submission.py").read_bytes()),
    }


def matrix(rotation=None):
    declared = 770004 if rotation is None else (770004 ^ int(rotation))
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "clustered"
    )


@contextlib.contextmanager
def patched_route(route):
    sub._clustered512_eigh_qr = route
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL_ROUTE


@torch.no_grad()
def parent(data, route=ORIGINAL_ROUTE):
    with patched_route(route):
        return sub.custom_kernel(data)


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


def timing(function, repeats=13):
    for _ in range(4):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(baseline, candidate, pairs=PAIRS):
    for function in (baseline, candidate, candidate, baseline) * 2:
        output = function()
        del output
    torch.cuda.synchronize()
    base, new, savings, raw = [], [], [], []
    for _ in range(pairs):
        values = [
            elapsed(baseline), elapsed(candidate),
            elapsed(candidate), elapsed(baseline),
        ]
        old = 0.5 * (values[0] + values[3])
        cand = 0.5 * (values[1] + values[2])
        base.append(old)
        new.append(cand)
        savings.append(old - cand)
        raw.append(values)
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "positive_pairs": sum(value > 0 for value in savings),
        "baseline_samples_ms": base,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
        "raw_base_candidate_candidate_base_ms": raw,
    }


@torch.no_grad()
def correctness_and_guard(data, route):
    shapes = []

    def eigh(value, *args, **kwargs):
        shapes.append(list(value.shape))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    torch.linalg.eigh = eigh
    try:
        output = parent(data, route)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return {
        "checker": list(check_implementation(data, output)),
        "torch_linalg_eigh_shapes": shapes,
        "exact_fallback_rows": sum(
            shape[0] for shape in shapes if shape[-2:] == [512, 512]
        ),
    }


@torch.no_grad()
def nested_profile(data):
    names = (
        "clustered_low_projector_512",
        "cholesky_orthonormalize",
        "clustered_pack_qr_seed176",
        "_clustered_qr_active176",
        "_clustered_qr_active176_compact",
    )
    originals, rows = {}, []
    depth = {"value": 0}
    for name in names:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            local_depth = depth["value"]
            depth["value"] += 1
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            rows.append((__name, local_depth, list(args[0].shape), begin, end))
            return output

        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return {
        "total_ms": float(begin.elapsed_time(end)),
        "checker": list(check_implementation(data, output)),
        "calls": [
            {
                "name": name,
                "depth": local_depth,
                "shape": shape,
                "milliseconds": float(local_begin.elapsed_time(local_end)),
            }
            for name, local_depth, shape, local_begin, local_end in rows
        ],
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
        "top_cuda": rows[:80],
    }


@torch.no_grad()
def cached_perfect_deletions(data):
    names = (
        "clustered_low_projector_512",
        "cholesky_orthonormalize",
        "clustered_pack_qr_seed176",
        "_clustered_qr_active176",
    )
    cached = {}
    originals = {name: getattr(sub, name) for name in names}
    for name in names:
        original = originals[name]

        @functools.wraps(original)
        def capture(*args, __name=name, __original=original, **kwargs):
            output = __original(*args, **kwargs)
            cached[__name] = output
            return output

        setattr(sub, name, capture)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    capture_checker = list(check_implementation(data, output))
    result = {"capture_checker": capture_checker, "bounds": {}}
    for name in names:
        original = getattr(sub, name)

        def replacement(*_args, __name=name, **_kwargs):
            return cached[__name]

        setattr(sub, name, replacement)
        try:
            def baseline(__name=name, __original=original):
                setattr(sub, __name, __original)
                try:
                    return parent(data, ORIGINAL_ROUTE)
                finally:
                    setattr(sub, __name, replacement)

            row = paired(
                baseline,
                lambda: sub.custom_kernel(data),
                pairs=9,
            )
        finally:
            setattr(sub, name, original)
        result["bounds"][name] = row
    return result


@torch.no_grad()
def rotation_checks(route):
    rows = []
    for rotation in (17, 5907, 99173, 20260703, 271828, 314159):
        data = matrix(rotation)
        audit = correctness_and_guard(data, route)
        rows.append({"rotation": rotation, **audit})
        del data
    return rows


@torch.no_grad()
def main():
    payload = {
        "experiment": "E861 clustered512 ledger and preliminary-CQR audit",
        "source_lock": {
            "archive": str(FREEZE.relative_to(ROOT)),
            "sha256": EXPECTED_HASH,
        },
        "gate_ms": GATE_MS,
        "environment_start": environment("start"),
        "history": {
            "e332_cqr_order": "script only; no durable result artifact",
            "e406_drop_cqr": "script only; no durable result artifact",
            "e801_final_newton": "no-go and absent from current route",
            "e822_compact_wy_dsm": "fast reduction-order variants fail exact continuation; resident owner >2x slower",
            "e853_n176_dsm": "FP32 DSM partial combine 1.75-2.75x slower; mechanical remap closed",
        },
    }
    data = matrix()
    payload["baseline_audit"] = correctness_and_guard(data, ORIGINAL_ROUTE)
    payload["parent_timing"] = timing(lambda: parent(data, ORIGINAL_ROUTE))
    payload["nested_profile"] = nested_profile(data)
    payload["kernel_profile"] = kernel_profile(data)
    payload["perfect_deletion"] = cached_perfect_deletions(data)

    screens = {}
    for name, route in CANDIDATES.items():
        screens[name] = {
            "audit": correctness_and_guard(data, route),
            "timing": paired(
                lambda: parent(data, ORIGINAL_ROUTE),
                lambda route=route: parent(data, route),
                pairs=PAIRS,
            ),
        }
    payload["candidate_screens"] = screens
    viable = [
        name for name, row in screens.items()
        if row["audit"]["checker"][0]
        and row["timing"]["paired_saving_median_ms"] >= GATE_MS
    ]
    if viable:
        winner = max(
            viable,
            key=lambda name: screens[name]["timing"]["paired_saving_median_ms"],
        )
        payload["winner"] = winner
        payload["rotations"] = rotation_checks(CANDIDATES[winner])
    else:
        payload["winner"] = None
        payload["rotations"] = []
    payload["environment_end"] = environment("end")
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        f"source={EXPECTED_HASH}",
        f"parent={payload['parent_timing']['median_ms']:.6f} ms",
    ]
    for name, row in payload["perfect_deletion"]["bounds"].items():
        lines.append(
            f"perfect_delete {name}: "
            f"{row['paired_saving_median_ms']:.6f} ms "
            f"wins={row['positive_pairs']}/9"
        )
    for name, row in screens.items():
        lines.append(
            f"candidate {name}: check={row['audit']['checker'][0]} "
            f"fallback_rows={row['audit']['exact_fallback_rows']} "
            f"saving={row['timing']['paired_saving_median_ms']:.6f} ms "
            f"wins={row['timing']['positive_pairs']}/{PAIRS}"
        )
    lines.append(f"winner={payload['winner']}")
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
