"""E849 route-local corrected-quintic schedules for dense2048.

Source-locked to current 30db.  The candidate dynamically clones the frozen
``spectral_split_fast_cholesky`` and changes only the low-precision sign
recurrence at selected matrix sizes.  No production file is edited.
"""

from __future__ import annotations

from contextlib import contextmanager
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

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / "archive/e849_source_30db17d9/freeze.tar.gz"
EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e849_dense2048_quintic_schedule_30db17d9.json"
LOG = ROOT / "results/e849_dense2048_quintic_schedule_30db17d9.log"


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


with tarfile.open(FREEZE) as bundle:
    member = bundle.extractfile("submission.py")
    if member is None:
        raise RuntimeError("E849 freeze has no submission.py")
    SOURCE_BYTES = member.read()
if digest_bytes(SOURCE_BYTES) != EXPECTED_HASH:
    raise RuntimeError("E849 source hash mismatch")
TEMP_SOURCE = Path("/tmp/e849_30db17d9/submission.py")
TEMP_SOURCE.parent.mkdir(parents=True, exist_ok=True)
if not TEMP_SOURCE.exists() or TEMP_SOURCE.read_bytes() != SOURCE_BYTES:
    TEMP_SOURCE.write_bytes(SOURCE_BYTES)
spec = importlib.util.spec_from_file_location("e849_dense_submission", TEMP_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E849 frozen source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky


def _e849_cubic(sign: torch.Tensor) -> torch.Tensor:
    square = torch.bmm(sign, sign)
    return torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)


def _e849_apply_sign_schedule(
    sign: torch.Tensor, sign_iterations: int, n: int
) -> torch.Tensor:
    schedule = sub._E849_SIGN_SCHEDULES.get(n)
    if schedule is None:
        for _ in range(sign_iterations):
            sign = _e849_cubic(sign)
        return sign
    equivalent = sum(2 if token == "q" else 1 for token in schedule)
    if equivalent != sign_iterations:
        raise RuntimeError(
            f"schedule {schedule} equivalent={equivalent}, expected={sign_iterations}"
        )
    for token in schedule:
        if token == "c":
            sign = _e849_cubic(sign)
        elif token == "q":
            sign = sub._quintic_sign_corrected_step(sign)
        else:
            raise ValueError(token)
    return sign


sub._e849_apply_sign_schedule = _e849_apply_sign_schedule
sub._E849_SIGN_SCHEDULES = {}


def build_candidate_split():
    source = inspect.getsource(ORIGINAL_SPLIT)
    source = source.replace(
        "def spectral_split_fast_cholesky(",
        "def _e849_spectral_split_fast_cholesky(",
        1,
    )
    anchor = '''        sign = _shift_scale_symmetric_half(matrix, center, radius)
        for _ in range(sign_iterations):
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        sign = sign.to(torch.float32)'''
    replacement = '''        sign = _shift_scale_symmetric_half(matrix, center, radius)
        sign = _e849_apply_sign_schedule(sign, sign_iterations, n)
        sign = sign.to(torch.float32)'''
    if source.count(anchor) != 1:
        raise RuntimeError("low-precision sign anchor drifted")
    source = source.replace(anchor, replacement, 1)
    exec(compile(source, str(TEMP_SOURCE), "exec"), sub.__dict__)
    return sub._e849_spectral_split_fast_cholesky


CANDIDATE_SPLIT = build_candidate_split()


SCHEDULES = {
    "production": {},
    # One corrected quintic has the small-signal gain of two cubics and costs
    # three GEMMs instead of four.  Keep a final cubic to contract overshoot.
    "root_qc": {2048: "qc"},
    "root_cq": {2048: "cq"},
    "child_ccqc": {1024: "ccqc"},
    "leaf_cccqc": {512: "cccqc"},
    "root_child": {2048: "qc", 1024: "ccqc"},
    "all_layers": {2048: "qc", 1024: "ccqc", 512: "cccqc"},
}


@contextmanager
def patched(label: str):
    schedule = SCHEDULES[label]
    sub._E849_SIGN_SCHEDULES = schedule
    sub.spectral_split_fast_cholesky = (
        ORIGINAL_SPLIT if not schedule else CANDIDATE_SPLIT
    )
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._E849_SIGN_SCHEDULES = {}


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
        raise RuntimeError(f"foreign physical GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "measurement_hash": digest_bytes(SOURCE_BYTES),
        "active_hash_ignored": digest_path(ROOT / "submission.py"),
    }


def matrix(seed: int = 224466) -> torch.Tensor:
    return generate_input(8, 2048, 1, benchmark_input_seed(seed), "dense")


@torch.no_grad()
def parent_call(data: torch.Tensor, label: str):
    with patched(label):
        return sub.custom_kernel(data)


@torch.no_grad()
def raw_large(data: torch.Tensor, label: str):
    def orthogonalize_large(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    with patched(label):
        return sub.spectral_split_eigh_2048(
            data,
            sign_iterations=3,
            range_iterations=8,
            reorthogonalize_every=4,
            lanczos_steps=3,
            split_levels=2,
            child_sign_iterations=5,
            child_range_iterations=8,
            child_lanczos_steps=3,
            child_boundary_width=0,
            boundary_width=0,
            newton_steps=1,
            rayleigh_values=False,
            low_precision_sign=True,
            asymmetric_high_iterations=1,
            asymmetric_direct_complement=False,
            asymmetric_normalize_high=False,
            orthogonalize_fn=orthogonalize_large,
            leaf_solver=sub._e503_large_dense_recursive512_leaf,
        )


@torch.no_grad()
def guard_scores(data: torch.Tensor, output) -> dict:
    vectors, values = output
    n = data.shape[-1]
    probes = sub._rademacher_probes(n, 16, data.device)
    source_probe = data @ probes
    compressed_vectors = vectors @ probes
    compressed_scaled = (vectors * values[:, None, :]) @ probes
    compressed_residual = data @ compressed_vectors - compressed_scaled
    eigen = (
        compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1e-30)
    )
    orthogonality = (
        vectors.mT @ compressed_vectors - probes
    ).square().sum(dim=1).sqrt().amax(dim=1)
    centers = torch.tensor((n // 4, n // 2, 3 * n // 4), device=data.device)
    offsets = torch.arange(-2, 2, device=data.device)
    indices = (centers[:, None] + offsets[None, :]).reshape(-1)
    boundary_vectors = vectors.index_select(2, indices)
    boundary_values = values.index_select(1, indices)
    boundary_residual = (
        data @ boundary_vectors
        - boundary_vectors * boundary_values[:, None, :]
    )
    boundary = (
        boundary_residual.abs().sum(dim=1).amax(dim=1)
        / data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    )
    safe = (eigen <= 0.025) & (orthogonality <= 0.001) & (boundary <= 0.03)
    return {
        "unsafe_rows": (~safe).nonzero().flatten().tolist(),
        "max_eigen_score": float(eigen.max().item()),
        "max_orthogonality_score": float(orthogonality.max().item()),
        "max_boundary_score": float(boundary.max().item()),
    }


@torch.no_grad()
def audit_parent(data: torch.Tensor, label: str):
    original_eigh = torch.linalg.eigh
    exact_fallbacks = []

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 2048:
            exact_fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = parent_call(data, label)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, exact_fallbacks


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


def timing(function, repeats: int = 5) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def split_oracle(matrix_value, production, candidate) -> dict:
    basis_p, _ = production
    basis_c, children_c = candidate
    n = matrix_value.shape[-1]
    rank = n // 2
    eye = torch.eye(n, device=matrix_value.device)
    gram = basis_c.mT @ basis_c
    orthogonality = (gram - eye).abs().sum(dim=1).amax(dim=1)
    cross = (
        basis_c[:, :, :rank].mT
        @ matrix_value
        @ basis_c[:, :, rank:]
    )
    scale = matrix_value.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    cross_score = cross.abs().sum(dim=1).amax(dim=1) / scale
    overlap = basis_p[:, :, :rank].mT @ basis_c[:, :, :rank]
    subspace_loss = 1.0 - overlap.square().sum(dim=(-2, -1)) / float(rank)
    return {
        "finite": bool(
            torch.isfinite(basis_c).all().item()
            and torch.isfinite(children_c).all().item()
        ),
        "max_orthogonality_l1": float(orthogonality.max().item()),
        "max_cross_block_relative_l1": float(cross_score.max().item()),
        "max_production_subspace_loss": float(subspace_loss.max().item()),
    }


def paired_parent(data: torch.Tensor, label: str, pairs: int = 12) -> dict:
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
        "candidate_wins": sum(value > 0.0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    torch.cuda.set_device(0)
    start = environment("start")
    data = matrix()
    production_output, production_fallbacks = audit_parent(data, "production")
    production_checker = list(check_implementation(data, production_output))
    raw_production = raw_large(data, "production")
    production_guard = guard_scores(data, raw_production)

    captured = {}
    original = sub.spectral_split_fast_cholesky

    def capture(value, *args, **kwargs):
        captured[value.shape[-1]] = (
            value.detach().clone(), args, dict(kwargs)
        )
        return original(value, *args, **kwargs)

    sub.spectral_split_fast_cholesky = capture
    try:
        capture_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.spectral_split_fast_cholesky = original
    capture_checker = list(check_implementation(data, capture_output))

    isolated = {}
    layer_labels = {
        2048: ("root_qc", "root_cq"),
        1024: ("child_ccqc",),
        512: ("leaf_cccqc",),
    }
    for n, labels in layer_labels.items():
        value, args, kwargs = captured[n]
        production = ORIGINAL_SPLIT(value, *args, **kwargs)
        production_timing = timing(
            lambda value=value, args=args, kwargs=kwargs: ORIGINAL_SPLIT(
                value, *args, **kwargs
            ),
            5,
        )
        rows = {}
        for label in labels:
            with patched(label):
                candidate = sub.spectral_split_fast_cholesky(
                    value, *args, **kwargs
                )
            rows[label] = {
                "timing": timing(
                    lambda value=value, args=args, kwargs=kwargs, label=label:
                    _split_call(value, args, kwargs, label),
                    5,
                ),
                "oracle": split_oracle(value, production, candidate),
            }
            rows[label]["saving_ms"] = (
                production_timing["median_ms"]
                - rows[label]["timing"]["median_ms"]
            )
        isolated[str(n)] = {
            "shape": list(value.shape),
            "production_timing": production_timing,
            "candidates": rows,
        }

    screens = {}
    for label in SCHEDULES:
        if label == "production":
            continue
        output, fallbacks = audit_parent(data, label)
        checker = list(check_implementation(data, output))
        raw = raw_large(data, label)
        guard = guard_scores(data, raw)
        screens[label] = {
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "exact_fallbacks": fallbacks,
            "guard": guard,
            "parent_timing": timing(
                lambda label=label: parent_call(data, label), 5
            ),
        }

    safe_labels = [
        label
        for label, row in screens.items()
        if row["checker"][0]
        and row["finite"]
        and row["exact_fallbacks"] == production_fallbacks
        and row["guard"]["unsafe_rows"] == production_guard["unsafe_rows"]
    ]
    selected = min(
        safe_labels,
        key=lambda label: screens[label]["parent_timing"]["median_ms"],
        default=None,
    )
    parent = paired_parent(data, selected, 12) if selected else None
    rotations = []
    if parent is not None and parent["median_paired_saving_ms"] >= 1.5:
        for rotation in (17, 5907, 99173, 20260703, 314159, 675891):
            declared = _combine(224466, rotation)
            rotated = matrix(declared)
            prod_out, prod_fallbacks = audit_parent(rotated, "production")
            cand_out, cand_fallbacks = audit_parent(rotated, selected)
            rotations.append(
                {
                    "rotation": rotation,
                    "production_checker": list(
                        check_implementation(rotated, prod_out)
                    ),
                    "candidate_checker": list(
                        check_implementation(rotated, cand_out)
                    ),
                    "production_fallbacks": prod_fallbacks,
                    "candidate_fallbacks": cand_fallbacks,
                    "fallback_parity": prod_fallbacks == cand_fallbacks,
                }
            )
            del rotated, prod_out, cand_out
    rotations_safe = bool(
        rotations
        and all(
            row["candidate_checker"][0] and row["fallback_parity"]
            for row in rotations
        )
    )
    result = {
        "experiment": "E849 dense2048 route-local corrected quintic schedule",
        "measurement_source": str(FREEZE.relative_to(ROOT)) + "!submission.py",
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "production_checker": production_checker,
        "capture_checker": capture_checker,
        "production_fallbacks": production_fallbacks,
        "production_guard": production_guard,
        "captured_shapes": {str(n): list(row[0].shape) for n, row in captured.items()},
        "schedules": SCHEDULES,
        "isolated_layers": isolated,
        "parent_screens": screens,
        "safe_labels": safe_labels,
        "selected": selected,
        "parent": parent,
        "parent_gate_ms": 1.5,
        "rotations": rotations,
        "decision": (
            "GO"
            if parent is not None
            and parent["median_paired_saving_ms"] >= 1.5
            and rotations_safe
            else "NO_GO_PARENT_OR_ROTATION_GATE"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"production_checker={production_checker[0]} fallback={production_fallbacks} guard={production_guard}",
        f"isolated={isolated}",
        f"screens={screens}",
        f"selected={selected} parent={parent}",
        f"rotations={rotations}",
        f"decision={result['decision']}",
    ]
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def _split_call(value, args, kwargs, label):
    with patched(label):
        return sub.spectral_split_fast_cholesky(value, *args, **kwargs)


if __name__ == "__main__":
    main()
