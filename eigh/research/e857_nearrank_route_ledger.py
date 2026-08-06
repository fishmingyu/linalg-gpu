"""E857 source-locked nearrank1024 route and perfect-deletion ledger."""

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
SOURCE = Path("/tmp/e854_integration/submission.py")
EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e857_nearrank_route_ledger_d7692a21.json"
LOG = ROOT / "results/e857_nearrank_route_ledger_d7692a21.log"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(SOURCE) != EXPECTED_HASH:
    raise RuntimeError(f"E857 source lock mismatch: {digest(SOURCE)}")
spec = importlib.util.spec_from_file_location("e857_submission", SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E857 source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def environment(stage: str) -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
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
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign physical GPU1 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "source_hash": digest(SOURCE),
        "active_hash_ignored": digest(ROOT / "submission.py"),
    }


def matrix():
    return generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )


PROFILE_NAMES = (
    "_nearrank1024_eigh",
    "nearrank1024_qr_candidate",
    "nearrank_positive768_candidate",
    "spectral_split_fast_cholesky",
    "_asymmetric_split_finish",
    "_nearrank_complete_qr768",
    "_rankdef_cqr192",
    "_rankdef_right_solve192",
    "_e842_direct_n192_eigh",
    "_tensor_wy_backtransform_saved_",
    "cholesky_orthonormalize",
    "compact_wy_orthogonalize_1024x384",
    "_certify_eigh_output",
)


@torch.no_grad()
def nested_profile(data: torch.Tensor) -> dict:
    originals = {}
    rows = []
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dep = depth["value"]
            seq = sequence["value"]
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            sequence["value"] += 1
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            rows.append((seq, dep, __name, shape, begin, end))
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
                "sequence": seq,
                "depth": dep,
                "name": name,
                "shape": shape,
                "milliseconds": float(start.elapsed_time(finish)),
            }
            for seq, dep, name, shape, start, finish in sorted(rows)
        ],
    }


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


def timing(function, repeats: int = 7) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def cubic_chain(initial: torch.Tensor, iterations: int):
    sign = initial.clone()
    for _ in range(iterations):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    return sign


def aggregate(calls):
    result = defaultdict(lambda: {"count": 0, "sum_ms": 0.0})
    for row in calls:
        key = f"{row['name']}:{row['shape']}"
        result[key]["count"] += 1
        result[key]["sum_ms"] += row["milliseconds"]
    return dict(result)


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = environment("start")
    data = matrix()
    warm = sub.custom_kernel(data)
    warm_checker = list(check_implementation(data, warm))
    if not warm_checker[0]:
        raise RuntimeError(warm_checker[1])
    torch.cuda.synchronize()
    profile = nested_profile(data)

    captured = {}
    signs = {}
    original_split = sub.spectral_split_fast_cholesky
    original_shift = sub._shift_scale_symmetric_half

    @functools.wraps(original_shift)
    def capture_shift(value, center, radius):
        output = original_shift(value, center, radius)
        n = value.shape[-1]
        if n in (768, 384) and n not in signs:
            signs[n] = output.detach().clone()
        return output

    @functools.wraps(original_split)
    def capture_split(value, *args, **kwargs):
        n = value.shape[-1]
        if n in (768, 384) and n not in captured:
            captured[n] = (value.detach().clone(), args, dict(kwargs))
        return original_split(value, *args, **kwargs)

    sub._shift_scale_symmetric_half = capture_shift
    sub.spectral_split_fast_cholesky = capture_split
    try:
        capture_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._shift_scale_symmetric_half = original_shift
        sub.spectral_split_fast_cholesky = original_split
    capture_checker = list(check_implementation(data, capture_output))

    split_timings = {}
    sign_timings = {}
    for n, iterations in ((768, 6), (384, 9)):
        value, args, kwargs = captured[n]
        split_timings[str(n)] = timing(
            lambda value=value, args=args, kwargs=kwargs: original_split(
                value, *args, **kwargs
            ),
            7,
        )
        sign_timings[str(n)] = timing(
            lambda initial=signs[n], iterations=iterations: cubic_chain(
                initial, iterations
            ),
            9,
        )

    totals = aggregate(profile["calls"])

    def call(name, shape):
        return totals.get(
            f"{name}:{shape}", {"count": 0, "sum_ms": 0.0}
        )["sum_ms"]

    positive = call("nearrank_positive768_candidate", [60, 768, 768])
    root_split = call("spectral_split_fast_cholesky", [60, 768, 768])
    child_split = call("spectral_split_fast_cholesky", [120, 384, 384])
    direct192 = call("_e842_direct_n192_eigh", [240, 192, 192])
    certificate = call("_certify_eigh_output", [60, 1024, 1024])
    parent_core = call("_nearrank1024_eigh", [60, 1024, 1024])
    root_complete_qr = call("_nearrank_complete_qr768", [60, 768, 384])
    child_cqr = call("_rankdef_cqr192", [240, 384, 192])
    positive_merge_rr = positive - root_split - child_split - direct192
    outer_nonpositive = parent_core - positive
    perfect_deletion = {
        "root_split_ms": root_split,
        "child_split_ms": child_split,
        "direct192_ms": direct192,
        "positive_merge_and_rr_ms": positive_merge_rr,
        "outer_before_after_positive_ms": outer_nonpositive,
        "certificate_ms": certificate,
        "root_complete_qr_ms": root_complete_qr,
        "child_cqr192_sum_ms": child_cqr,
        "root_sign_chain_standalone_ms": sign_timings["768"]["median_ms"],
        "child_sign_chain_standalone_ms": sign_timings["384"]["median_ms"],
    }
    result = {
        "experiment": "E857 nearrank1024 route ledger and perfect-deletion bound",
        "measurement_source": str(SOURCE),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "warm_checker": warm_checker,
        "capture_checker": capture_checker,
        "profile": profile,
        "aggregate_calls": totals,
        "captured_shapes": {
            str(n): list(row[0].shape) for n, row in captured.items()
        },
        "split_timings": split_timings,
        "sign_timings": sign_timings,
        "perfect_deletion_ledger": perfect_deletion,
        "candidate_gate_ms": 0.75,
        "production_modified": False,
        "environment_finish": environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"profile_total={profile['total_ms']:.6f} checker={profile['checker'][0]}",
        f"perfect_deletion={perfect_deletion}",
        f"split_timings={split_timings}",
        f"sign_timings={sign_timings}",
    ]
    for row in profile["calls"]:
        lines.append(
            f"{'  ' * row['depth']}{row['name']} {row['shape']} "
            f"{row['milliseconds']:.6f}ms"
        )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
