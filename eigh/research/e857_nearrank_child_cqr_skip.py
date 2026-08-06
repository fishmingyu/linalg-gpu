"""E857 nearrank child CQR checkpoint replacement screen."""

from __future__ import annotations

from contextlib import contextmanager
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
OUTPUT = ROOT / "results/e857_nearrank_child_cqr_skip_d7692a21.json"
LOG = ROOT / "results/e857_nearrank_child_cqr_skip_d7692a21.log"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(SOURCE) != EXPECTED_HASH:
    raise RuntimeError("E857 source hash mismatch")
spec = importlib.util.spec_from_file_location("e857_cqr_submission", SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E857 source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_CQR = sub._rankdef_cqr192
VARIANTS = {
    "production": (),
    "skip0": (0,),
    "skip1": (1,),
    "skip2": (2,),
    "skip3": (3,),
    "skip01": (0, 1),
    "skip12": (1, 2),
    "skip23": (2, 3),
    "skip02": (0, 2),
    "skip13": (1, 3),
    "skip4": (4,),
    "skip5": (5,),
}


def environment(stage: str):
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
        raise RuntimeError(f"foreign GPU1 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "source_hash": digest(SOURCE),
        "active_hash_ignored": digest(ROOT / "submission.py"),
    }


def matrix(declared: int = 770005):
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@contextmanager
def patched(label: str):
    skips = set(VARIANTS[label])
    state = {"call": 0, "records": []}

    @functools.wraps(ORIGINAL_CQR)
    def cqr(value, *args, **kwargs):
        call = state["call"]
        state["call"] += 1
        skipped = call in skips
        state["records"].append(
            {"call": call, "shape": list(value.shape), "skipped": skipped}
        )
        if skipped:
            return sub.normalize_columns_(value)
        return ORIGINAL_CQR(value, *args, **kwargs)

    sub._rankdef_cqr192 = cqr
    try:
        yield state
    finally:
        sub._rankdef_cqr192 = ORIGINAL_CQR


@torch.no_grad()
def parent_call(data: torch.Tensor, label: str):
    with patched(label):
        return sub.custom_kernel(data)


@torch.no_grad()
def raw_call(data: torch.Tensor, label: str):
    with patched(label):
        return sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )


@torch.no_grad()
def certificate_scores(data: torch.Tensor, output) -> dict:
    vectors, values = output
    n = data.shape[-1]
    route_stats = sub._e094_fused_n1024_route(data)[3]
    gaps = (values[:, 1:] - values[:, :-1]).abs()
    relative_gap = torch.minimum(gaps[:, :-1], gaps[:, 1:]) / values[
        :, 1:-1
    ].abs().clamp_min(1e-30)
    indices = relative_gap[:, n // 4 - 1 :].topk(
        8, dim=1, largest=False
    ).indices + n // 4
    fixed = torch.arange(n // 4 - 4, n // 4 + 4, device=data.device)
    indices = torch.cat((indices, fixed[None].expand(data.shape[0], -1)), dim=1)
    selected = vectors.gather(2, indices[:, None, :].expand(-1, n, -1))
    selected_values = values.gather(1, indices)
    residual = data @ selected - selected * selected_values[:, None, :]
    eigen = (
        residual.abs().sum(dim=1).amax(dim=1)
        / route_stats[:, 4].clamp_min(1e-30)
    )
    eye = torch.eye(selected.shape[-1], device=data.device)
    orthogonality = (
        selected.mT @ selected - eye
    ).abs().sum(dim=1).amax(dim=1)
    value_scale = values.abs().amax(dim=1).clamp_min(1.0)
    ordering = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale
    eps = torch.finfo(torch.float32).eps
    safe = (
        (eigen <= 0.82 * 200.0 * n * eps)
        & (orthogonality <= 0.002)
        & (ordering <= 0.975 * 100.0 * n * eps)
        & torch.isfinite(eigen)
        & torch.isfinite(orthogonality)
        & torch.isfinite(ordering)
    )
    return {
        "unsafe_rows": (~safe).nonzero().flatten().tolist(),
        "max_eigen_score": float(eigen.max().item()),
        "max_orthogonality_score": float(orthogonality.max().item()),
        "max_ordering_score": float(ordering.max().item()),
    }


@torch.no_grad()
def audit_parent(data: torch.Tensor, label: str):
    original_eigh = torch.linalg.eigh
    exact = []

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 1024:
            exact.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        with patched(label) as state:
            output = sub.custom_kernel(data)
            torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, exact, state["records"]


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


def timing(function, repeats=5):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(data, label, pairs=16):
    parent_call(data, "production")
    parent_call(data, label)
    torch.cuda.synchronize()
    samples = {"production_ms": [], "candidate_ms": []}
    savings = []
    for iteration in range(pairs):
        order = (
            ("production", label) if iteration % 2 == 0 else (label, "production")
        )
        local = {}
        for current in order:
            value = elapsed(lambda current=current: parent_call(data, current))
            key = "production" if current == "production" else "candidate"
            samples[f"{key}_ms"].append(value)
            local[key] = value
        savings.append(local["production"] - local["candidate"])
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = environment("start")
    data = matrix()
    prod_output, prod_fallbacks, prod_calls = audit_parent(data, "production")
    prod_checker = list(check_implementation(data, prod_output))
    prod_cert = certificate_scores(data, raw_call(data, "production"))
    prod_timing = timing(lambda: parent_call(data, "production"), 7)
    screens = {}
    for label in VARIANTS:
        if label == "production":
            continue
        output, fallbacks, calls = audit_parent(data, label)
        checker = list(check_implementation(data, output))
        cert = certificate_scores(data, raw_call(data, label))
        screens[label] = {
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "fallbacks": fallbacks,
            "fallback_parity": fallbacks == prod_fallbacks,
            "certificate": cert,
            "certificate_parity": cert["unsafe_rows"] == prod_cert["unsafe_rows"],
            "calls": calls,
            "timing": timing(lambda label=label: parent_call(data, label), 5),
        }
    safe = [
        label
        for label, row in screens.items()
        if row["checker"][0]
        and row["finite"]
        and row["fallback_parity"]
        and row["certificate_parity"]
    ]
    selected = min(
        safe,
        key=lambda label: screens[label]["timing"]["median_ms"],
        default=None,
    )
    parent = paired(data, selected, 16) if selected else None
    rotations = []
    if parent is not None and parent["median_paired_saving_ms"] >= 0.75:
        for rotation in (17, 5907, 99173, 20260703, 314159, 675891):
            declared = _combine(770005, rotation)
            rotated = matrix(declared)
            prod_out, prod_fb, _ = audit_parent(rotated, "production")
            cand_out, cand_fb, _ = audit_parent(rotated, selected)
            prod_rot_cert = certificate_scores(
                rotated, raw_call(rotated, "production")
            )
            cand_rot_cert = certificate_scores(rotated, raw_call(rotated, selected))
            rotations.append(
                {
                    "rotation": rotation,
                    "production_checker": list(check_implementation(rotated, prod_out)),
                    "candidate_checker": list(check_implementation(rotated, cand_out)),
                    "production_fallbacks": prod_fb,
                    "candidate_fallbacks": cand_fb,
                    "fallback_parity": prod_fb == cand_fb,
                    "production_certificate": prod_rot_cert,
                    "candidate_certificate": cand_rot_cert,
                    "certificate_parity": (
                        prod_rot_cert["unsafe_rows"]
                        == cand_rot_cert["unsafe_rows"]
                    ),
                }
            )
            del rotated, prod_out, cand_out
    rotations_safe = bool(
        rotations
        and all(
            row["candidate_checker"][0]
            and row["fallback_parity"]
            and row["certificate_parity"]
            for row in rotations
        )
    )
    result = {
        "experiment": "E857 nearrank child CQR checkpoint replacement",
        "measurement_source": str(SOURCE),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "production_checker": prod_checker,
        "production_fallbacks": prod_fallbacks,
        "production_certificate": prod_cert,
        "production_calls": prod_calls,
        "production_timing": prod_timing,
        "variants": VARIANTS,
        "screens": screens,
        "safe_variants": safe,
        "selected": selected,
        "parent": parent,
        "gate_ms": 0.75,
        "rotations": rotations,
        "decision": (
            "GO"
            if parent is not None
            and parent["median_paired_saving_ms"] >= 0.75
            and rotations_safe
            else "NO_GO_PARENT_OR_ROTATION_GATE"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"production timing={prod_timing} checker={prod_checker[0]} fallback={prod_fallbacks} cert={prod_cert}",
        f"screens={screens}",
        f"selected={selected} parent={parent}",
        f"rotations={rotations}",
        f"decision={result['decision']}",
    ]
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
