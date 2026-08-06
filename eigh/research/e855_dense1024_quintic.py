"""E855 source-locked dense1024 corrected-quintic schedules.

Only the low-precision matrix-sign recurrence is replaced at runtime.  The
production source is loaded from the d769 freeze and is never edited.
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
OUTPUT = ROOT / "results/e855_dense1024_quintic.json"
LOG = ROOT / "results/e855_dense1024_quintic.log"
PAIRS = 16
GATE_MS = 0.5
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


_TEMP = tempfile.TemporaryDirectory(prefix="e855_d7692a21_")
with tarfile.open(FREEZE, "r:gz") as bundle:
    member = bundle.extractfile("submission.py")
    if member is None:
        raise RuntimeError("submission.py missing from E855 freeze")
    SOURCE = member.read()
if digest(SOURCE) != EXPECTED_HASH:
    raise RuntimeError("E855 frozen source drift")
TEMP_SOURCE = Path(_TEMP.name) / "submission.py"
TEMP_SOURCE.write_bytes(SOURCE)
spec = importlib.util.spec_from_file_location("e855_frozen_submission", TEMP_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E855 frozen source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_MANUAL = sub.dense512_manual_eigh
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_BMM = torch.bmm
ORIGINAL_BADDBMM = torch.baddbmm


def cubic(sign: torch.Tensor) -> torch.Tensor:
    square = torch.bmm(sign, sign)
    return torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)


def apply_schedule(sign, sign_iterations: int, n: int):
    schedule = sub._E855_SCHEDULES.get(n)
    if schedule is None:
        for _ in range(sign_iterations):
            sign = cubic(sign)
        return sign
    for token in schedule:
        if token == "c":
            sign = cubic(sign)
        elif token == "q":
            sign = sub._quintic_sign_corrected_step(sign)
        else:
            raise ValueError(token)
    return sign


sub._E855_SCHEDULES = {}
sub._e855_apply_schedule = apply_schedule


def build_candidate_split():
    source = inspect.getsource(ORIGINAL_SPLIT).replace(
        "def spectral_split_fast_cholesky(",
        "def _e855_spectral_split_fast_cholesky(",
        1,
    )
    old = '''        sign = _shift_scale_symmetric_half(matrix, center, radius)
        for _ in range(sign_iterations):
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        sign = sign.to(torch.float32)'''
    new = '''        sign = _shift_scale_symmetric_half(matrix, center, radius)
        sign = _e855_apply_schedule(sign, sign_iterations, n)
        sign = sign.to(torch.float32)'''
    if source.count(old) != 1:
        raise RuntimeError("low-precision sign anchor drift")
    source = source.replace(old, new, 1)
    exec(compile(source, str(TEMP_SOURCE), "exec"), sub.__dict__)
    return sub._e855_spectral_split_fast_cholesky


CANDIDATE_SPLIT = build_candidate_split()


def label(layer: str, prefix: int, order: str) -> str:
    return f"{layer}_p{prefix}_{order}"


SCHEDULES = {"production": {}}
for prefix in range(4):
    for order in ("qc", "cq"):
        SCHEDULES[label("root", prefix, order)] = {
            1024: "c" * prefix + order
        }
for prefix in range(6):
    for order in ("qc", "cq"):
        SCHEDULES[label("child", prefix, order)] = {
            512: "c" * prefix + order
        }
# Equal-small-signal-gain single-layer and combined candidates.
MAIN_LABELS = (
    "root_p3_qc",
    "root_p3_cq",
    "child_p5_qc",
    "child_p5_cq",
    "combo_qc_qc",
    "combo_qc_cq",
    "combo_cq_qc",
    "combo_cq_cq",
)
SCHEDULES.update(
    {
        "combo_qc_qc": {1024: "cccqc", 512: "cccccqc"},
        "combo_qc_cq": {1024: "cccqc", 512: "ccccccq"},
        "combo_cq_qc": {1024: "ccccq", 512: "cccccqc"},
        "combo_cq_cq": {1024: "ccccq", 512: "ccccccq"},
    }
)


@contextlib.contextmanager
def patched(name: str):
    schedule = SCHEDULES[name]
    sub._E855_SCHEDULES = schedule
    sub.spectral_split_fast_cholesky = (
        ORIGINAL_SPLIT if not schedule else CANDIDATE_SPLIT
    )
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._E855_SCHEDULES = {}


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


def matrix_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def parent(data, name: str):
    with patched(name):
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


@torch.no_grad()
def audit(data, name: str):
    shapes = []
    certificate_calls = 0

    def eigh(matrix, *args, **kwargs):
        shapes.append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def certificate(*args, **kwargs):
        nonlocal certificate_calls
        certificate_calls += 1
        return ORIGINAL_CERTIFICATE(*args, **kwargs)

    torch.linalg.eigh = eigh
    sub._certify_eigh_output = certificate
    try:
        output = parent(data, name)
        torch.cuda.synchronize()
    finally:
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE
        torch.linalg.eigh = ORIGINAL_EIGH
    exact_rows = sum(
        shape[0] for shape in shapes if shape[-2:] == [1024, 1024]
    )
    return output, {
        "torch_linalg_eigh_shapes": shapes,
        "exact_n1024_rows": exact_rows,
        "certificate_calls": certificate_calls,
    }


def split_metrics(matrix, production, candidate):
    basis_p, _ = production
    basis_c, children_c = candidate
    n = matrix.shape[-1]
    rank = n // 2
    eye = torch.eye(n, device=matrix.device)
    orth = (basis_c.mT @ basis_c - eye).abs().sum(dim=1).amax(dim=1)
    cross = basis_c[:, :, :rank].mT @ matrix @ basis_c[:, :, rank:]
    scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    overlap = basis_p[:, :, :rank].mT @ basis_c[:, :, :rank]
    loss = 1.0 - overlap.square().sum(dim=(-2, -1)) / float(rank)
    return {
        "finite": bool(
            torch.isfinite(basis_c).all().item()
            and torch.isfinite(children_c).all().item()
        ),
        "max_orthogonality_l1": float(orth.max().item()),
        "max_cross_relative_l1": float(
            (cross.abs().sum(dim=1).amax(dim=1) / scale).max().item()
        ),
        "max_subspace_loss_vs_production": float(loss.max().item()),
    }


@torch.no_grad()
def sign_and_cqr_profile(data):
    # Warm all kernels before events are inserted.
    parent(data, "production")
    torch.cuda.synchronize()
    sign_records = []
    cqr_records = []
    originals = {
        "root": sub._e084_cholesky_orthonormalize512,
        "child": sub._e084_cholesky_orthonormalize256,
    }

    def timed_sign(name, function, args, kwargs):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function(*args, **kwargs)
        end.record()
        shape = list(args[-2].shape)
        sign_records.append((name, shape, begin, end))
        return output

    def bmm(*args, **kwargs):
        return timed_sign("bmm", ORIGINAL_BMM, args, kwargs)

    def baddbmm(*args, **kwargs):
        return timed_sign("baddbmm", ORIGINAL_BADDBMM, args, kwargs)

    def make_cqr(layer, original):
        @functools.wraps(original)
        def wrapper(matrix, *args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = original(matrix, *args, **kwargs)
            end.record()
            cqr_records.append(
                (layer, list(matrix.shape), kwargs.get("gram_precision"), begin, end)
            )
            return output

        return wrapper

    torch.bmm = bmm
    torch.baddbmm = baddbmm
    sub._e084_cholesky_orthonormalize512 = make_cqr("root", originals["root"])
    sub._e084_cholesky_orthonormalize256 = make_cqr("child", originals["child"])
    try:
        output = parent(data, "production")
        torch.cuda.synchronize()
    finally:
        sub._e084_cholesky_orthonormalize512 = originals["root"]
        sub._e084_cholesky_orthonormalize256 = originals["child"]
        torch.bmm = ORIGINAL_BMM
        torch.baddbmm = ORIGINAL_BADDBMM
    calls = [
        {
            "name": name,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for name, shape, begin, end in sign_records
    ]
    sign = {}
    for batch, n, layer in ((60, 1024, "root"), (120, 512, "child")):
        selected = [row for row in calls if row["shape"] == [batch, n, n]]
        sign[layer] = {
            "call_count": len(selected),
            "total_ms": sum(row["milliseconds"] for row in selected),
            "one_gemm_average_ms": (
                sum(row["milliseconds"] for row in selected) / len(selected)
            ),
        }
    cqrs = [
        {
            "layer": layer,
            "shape": shape,
            "gram_precision": precision,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for layer, shape, precision, begin, end in cqr_records
    ]
    return {
        "checker": list(check_implementation(data, output)),
        "sign": sign,
        "cqr_calls": cqrs,
        "source_audit": {
            "root_final_low_cqr_skipped": True,
            "child_final_low_cqr_skipped": True,
            "root_complete_qr_newton_steps": 0,
            "child_complete_qr": True,
            "leaf_newton_skipped_by_e507": True,
            "outer_dense_newton_steps": 1,
        },
    }


@torch.no_grad()
def no_outer_newton_audit(data):
    def wrapper(*args, **kwargs):
        kwargs["final_newton_steps"] = 0
        return ORIGINAL_MANUAL(*args, **kwargs)

    sub.dense512_manual_eigh = wrapper
    try:
        output, fallback = audit(data, "production")
    finally:
        sub.dense512_manual_eigh = ORIGINAL_MANUAL
    return {
        "checker": list(check_implementation(data, output)),
        "fallback": fallback,
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
    }


def paired(data, name, pairs=PAIRS):
    for current in ("production", name, name, "production"):
        parent(data, current)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ("production", name) if index % 2 == 0 else (name, "production")
        row = {}
        for current in order:
            key = "production" if current == "production" else "candidate"
            row[key] = elapsed(lambda current=current: parent(data, current))
            samples[key].append(row[key])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"pair={index + 1:02d}/{pairs} production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    start = environment("e855_start")
    data = matrix_for()
    production_output, production_fallback = audit(data, "production")
    production_checker = list(check_implementation(data, production_output))
    if not production_checker[0]:
        raise RuntimeError("production checker failed")
    profile = sign_and_cqr_profile(data)
    no_newton = no_outer_newton_audit(data)

    # Capture the actual root and child inputs/arguments once.
    captured = {}

    def capture(value, *args, **kwargs):
        captured[value.shape[-1]] = (value.detach().clone(), args, dict(kwargs))
        return ORIGINAL_SPLIT(value, *args, **kwargs)

    sub.spectral_split_fast_cholesky = capture
    try:
        capture_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
    capture_checker = list(check_implementation(data, capture_output))

    prefix_search = {}
    for n, layer, prefixes in ((1024, "root", range(4)), (512, "child", range(6))):
        value, args, kwargs = captured[n]
        production = ORIGINAL_SPLIT(value, *args, **kwargs)
        rows = {}
        for prefix in prefixes:
            for order in ("qc", "cq"):
                name = label(layer, prefix, order)
                with patched(name):
                    candidate = sub.spectral_split_fast_cholesky(
                        value, *args, **kwargs
                    )
                rows[name] = split_metrics(value, production, candidate)
        prefix_search[layer] = rows

    screens = {}
    for name in MAIN_LABELS:
        output, fallback = audit(data, name)
        checker = list(check_implementation(data, output))
        samples = [elapsed(lambda name=name: parent(data, name)) for _ in range(3)]
        screens[name] = {
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "fallback": fallback,
            "fallback_parity": fallback == production_fallback,
            "timing3": {
                "median_ms": statistics.median(samples),
                "samples_ms": samples,
            },
        }
    safe = [
        name
        for name, row in screens.items()
        if row["checker"][0]
        and row["finite"]
        and row["fallback_parity"]
    ]
    selected = min(
        safe,
        key=lambda name: screens[name]["timing3"]["median_ms"],
        default=None,
    )
    parent_timing = paired(data, selected) if selected else None

    rotations = []
    if (
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= GATE_MS
        and parent_timing["wins"] >= 12
    ):
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            base_output, base_fallback = audit(local, "production")
            candidate_output, candidate_fallback = audit(local, selected)
            rotations.append(
                {
                    "rotation": rotation,
                    "production_checker": list(
                        check_implementation(local, base_output)
                    ),
                    "candidate_checker": list(
                        check_implementation(local, candidate_output)
                    ),
                    "production_fallback": base_fallback,
                    "candidate_fallback": candidate_fallback,
                    "fallback_parity": base_fallback == candidate_fallback,
                }
            )
            if (
                not rotations[-1]["candidate_checker"][0]
                or not rotations[-1]["fallback_parity"]
            ):
                break

    if selected is None:
        decision = "NO_GO_CORRECTNESS_OR_FALLBACK"
    elif parent_timing["paired_saving_median_ms"] < GATE_MS or parent_timing["wins"] < 12:
        decision = "NO_GO_PARENT_GATE"
    elif len(rotations) != len(ROTATIONS):
        decision = "NO_GO_ROTATIONS"
    else:
        decision = "GO"

    result = {
        "experiment": "E855 dense1024 corrected-quintic schedules",
        "environment_start": start,
        "production_checker": production_checker,
        "production_fallback": production_fallback,
        "capture_checker": capture_checker,
        "profile": profile,
        "no_outer_newton_audit": no_newton,
        "schedules": SCHEDULES,
        "prefix_split_search": prefix_search,
        "parent_screens": screens,
        "safe_labels": safe,
        "selected": selected,
        "parent_paired": parent_timing,
        "parent_gate_ms": GATE_MS,
        "required_wins": 12,
        "rotations": rotations,
        "decision": decision,
        "environment_finish": environment("e855_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        "\n".join(
            (
                f"production_checker={production_checker}",
                f"production_fallback={production_fallback}",
                f"profile={profile}",
                f"no_outer_newton={no_newton}",
                f"prefix_search={prefix_search}",
                f"screens={screens}",
                f"selected={selected}",
                f"parent={parent_timing}",
                f"rotations={rotations}",
                f"decision={decision}",
            )
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "profile": profile,
                "no_outer_newton": no_newton,
                "prefix_search": prefix_search,
                "screens": screens,
                "selected": selected,
                "parent": parent_timing,
                "rotations": rotations,
                "decision": decision,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
