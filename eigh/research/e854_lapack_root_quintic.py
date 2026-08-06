"""E854 source-locked LAPACK-even root corrected-quintic experiment."""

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
import tarfile

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / "archive/e849_source_30db17d9/freeze.tar.gz"
EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e854_lapack_root_quintic_30db17d9.json"
LOG = ROOT / "results/e854_lapack_root_quintic_30db17d9.log"


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


with tarfile.open(FREEZE) as bundle:
    member = bundle.extractfile("submission.py")
    if member is None:
        raise RuntimeError("E854 freeze has no submission.py")
    SOURCE_BYTES = member.read()
if digest_bytes(SOURCE_BYTES) != EXPECTED_HASH:
    raise RuntimeError("E854 source hash mismatch")
TEMP_SOURCE = Path("/tmp/e854_30db17d9/submission.py")
TEMP_SOURCE.parent.mkdir(parents=True, exist_ok=True)
if not TEMP_SOURCE.exists() or TEMP_SOURCE.read_bytes() != SOURCE_BYTES:
    TEMP_SOURCE.write_bytes(SOURCE_BYTES)
spec = importlib.util.spec_from_file_location("e854_submission", TEMP_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E854 frozen source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_ROOT = sub.reuse_zero_root_split
VARIANTS = {
    "production": None,
    "qc": ("q", "c"),
    "cq": ("c", "q"),
    # The same corrected quintic family with exact two-cubic small-signal
    # slope.  Screen only if the validated default slope changes a guard.
    "qc_s225": ("q225", "c"),
    "cq_s225": ("c", "q225"),
}


def cubic(sign: torch.Tensor) -> torch.Tensor:
    square = sign @ sign
    return torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)


@torch.no_grad()
def candidate_root(
    matrix: torch.Tensor,
    *,
    cholesky_fn,
    normalize_fn,
    reuse_sign_iterations: int = 4,
    shifted_refine_iterations: int = 0,
    center_gain: float | None = None,
    polynomial_shift: bool = False,
    center_scale: float = 1.0,
    inertia_coefficients: tuple[float, ...] | None = None,
    root_range_iterations: int = 12,
    root_reorthogonalize_every: int = 6,
    **_,
):
    schedule = sub._E854_ROOT_SCHEDULE
    if reuse_sign_iterations != 3 or inertia_coefficients is not None:
        return ORIGINAL_ROOT(
            matrix,
            cholesky_fn=cholesky_fn,
            normalize_fn=normalize_fn,
            reuse_sign_iterations=reuse_sign_iterations,
            shifted_refine_iterations=shifted_refine_iterations,
            center_gain=center_gain,
            polynomial_shift=polynomial_shift,
            center_scale=center_scale,
            inertia_coefficients=inertia_coefficients,
            root_range_iterations=root_range_iterations,
            root_reorthogonalize_every=root_reorthogonalize_every,
        )
    batch, n, _ = matrix.shape
    if n != 512:
        raise ValueError("E854 root schedule is route-local to n512")
    rank = 256
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    sign = matrix / 1.2
    for token in schedule:
        if token == "c":
            sign = cubic(sign)
        elif token == "q":
            sign = sub._quintic_sign_corrected_step(sign)
        elif token == "q225":
            sign = sub._quintic_sign_corrected_step(sign, slope=2.25)
        else:
            raise ValueError(token)
    signed_trace = sign.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    zero_rank = 0.5 * (n - signed_trace)
    center = (rank - zero_rank) * (1.1 / rank)
    if polynomial_shift:
        shift = center_scale * center / 1.2
        # Preserve the source's scalar shift recurrence.  This branch is not
        # active in the real fast root but remains mechanically complete.
        for _ in range(reuse_sign_iterations):
            shift = 1.5 * shift - 0.5 * shift.square() * shift
    else:
        if center_gain is None:
            center_gain = (1.5**reuse_sign_iterations) / 1.2
        shift = center_gain * center
    if shifted_refine_iterations == 0:
        low_projector = sub._e483_shifted_sign_projector(sign, shift)
    else:
        sign = sign - shift[:, None, None] * eye
        for _ in range(shifted_refine_iterations):
            sign = cubic(sign)
        low_projector = 0.5 * (eye - sign)
    if root_range_iterations == 12:
        low_projector = low_projector @ low_projector
        low_projector = low_projector @ low_projector
        range_steps = 3
        checkpoint_every = 1
    else:
        range_steps = root_range_iterations
        checkpoint_every = root_reorthogonalize_every
    if root_range_iterations == 12:
        low = low_projector[:, :, :rank].contiguous()
        sub.normalize_columns_(low)
        for iteration in range(1, range_steps):
            low = low_projector @ low
            if iteration + 1 != range_steps:
                low = cholesky_fn(
                    low, passes=1, ridge=1e-6, inverse_precision="high"
                )
    else:
        low = eye[:, :, :rank].clone()
        for iteration in range(range_steps):
            low = low_projector @ low
            if iteration == 0 or (iteration + 1) % checkpoint_every == 0:
                low = cholesky_fn(
                    low, passes=1, ridge=1e-6, inverse_precision="high"
                )
            else:
                normalize_fn(low)
    if root_range_iterations == 12:
        basis = sub._lapack_active256_complete(low.contiguous())
    else:
        high = sub._rankdef_householder_complement(low)
        basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, children


sub._E854_ROOT_SCHEDULE = None


@contextmanager
def patched(label: str):
    schedule = VARIANTS[label]
    sub._E854_ROOT_SCHEDULE = schedule
    sub.reuse_zero_root_split = ORIGINAL_ROOT if schedule is None else candidate_root
    try:
        yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL_ROOT
        sub._E854_ROOT_SCHEDULE = None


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


def matrix(seed: int = 780001) -> torch.Tensor:
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(seed),
        "lapack_dense_even_spectrum",
    )


def root_call(data: torch.Tensor, label: str):
    function = ORIGINAL_ROOT if label == "production" else candidate_root
    sub._E854_ROOT_SCHEDULE = VARIANTS[label]
    try:
        return function(
            data,
            cholesky_fn=sub.cholesky_orthonormalize,
            normalize_fn=lambda basis: basis,
            reuse_sign_iterations=3,
            center_gain=3.4,
            root_range_iterations=12,
            root_reorthogonalize_every=6,
        )
    finally:
        sub._E854_ROOT_SCHEDULE = None


@torch.no_grad()
def parent_call(data: torch.Tensor, label: str):
    with patched(label):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit_parent(data: torch.Tensor, label: str):
    original_safe = sub._lapack_even_safe_solver
    original_eigh = torch.linalg.eigh
    safe_reruns = []
    exact_fallbacks = []

    @functools.wraps(original_safe)
    def traced_safe(value, *args, **kwargs):
        safe_reruns.append(list(value.shape))
        return original_safe(value, *args, **kwargs)

    def traced_eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 512:
            exact_fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    sub._lapack_even_safe_solver = traced_safe
    torch.linalg.eigh = traced_eigh
    try:
        output = parent_call(data, label)
        torch.cuda.synchronize()
    finally:
        sub._lapack_even_safe_solver = original_safe
        torch.linalg.eigh = original_eigh
    return output, {"safe_reruns": safe_reruns, "exact_fallbacks": exact_fallbacks}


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


def timing(function, repeats: int) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def oracle(data: torch.Tensor, production, candidate) -> dict:
    production_basis, _ = production
    basis, children = candidate
    rank = 256
    eye = torch.eye(512, device=data.device)
    gram_score = (basis.mT @ basis - eye).abs().sum(dim=1).amax(dim=1)
    cross = basis[:, :, :rank].mT @ data @ basis[:, :, rank:]
    scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    cross_score = cross.abs().sum(dim=1).amax(dim=1) / scale
    overlap = production_basis[:, :, :rank].mT @ basis[:, :, :rank]
    subspace_loss = 1.0 - overlap.square().sum(dim=(-2, -1)) / float(rank)
    return {
        "finite": bool(
            torch.isfinite(basis).all().item()
            and torch.isfinite(children).all().item()
        ),
        "max_orthogonality_l1": float(gram_score.max().item()),
        "max_cross_block_relative_l1": float(cross_score.max().item()),
        "max_production_subspace_loss": float(subspace_loss.max().item()),
    }


def paired_parent(data: torch.Tensor, label: str, pairs: int = 16) -> dict:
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
    production_root = root_call(data, "production")
    production_root_timing = timing(lambda: root_call(data, "production"), 7)
    production_output, production_guard = audit_parent(data, "production")
    production_checker = list(check_implementation(data, production_output))
    variants = {}
    for label in ("qc", "cq", "qc_s225", "cq_s225"):
        candidate = root_call(data, label)
        root_timing = timing(lambda label=label: root_call(data, label), 7)
        output, guard = audit_parent(data, label)
        checker = list(check_implementation(data, output))
        parent_timing = timing(lambda label=label: parent_call(data, label), 7)
        variants[label] = {
            "root_oracle": oracle(data, production_root, candidate),
            "root_timing": root_timing,
            "root_saving_ms": (
                production_root_timing["median_ms"] - root_timing["median_ms"]
            ),
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "guard": guard,
            "guard_parity": guard == production_guard,
            "parent_timing": parent_timing,
        }
    safe = [
        label
        for label, row in variants.items()
        if row["checker"][0]
        and row["finite"]
        and row["guard_parity"]
        and row["root_oracle"]["finite"]
    ]
    selected = min(
        safe,
        key=lambda label: variants[label]["parent_timing"]["median_ms"],
        default=None,
    )
    parent = paired_parent(data, selected, 16) if selected else None
    rotations = []
    if parent is not None and parent["median_paired_saving_ms"] >= 0.5:
        for rotation in (17, 5907, 99173, 20260703, 314159, 675891):
            declared = _combine(780001, rotation)
            rotated = matrix(declared)
            prod_out, prod_guard = audit_parent(rotated, "production")
            cand_out, cand_guard = audit_parent(rotated, selected)
            rotations.append(
                {
                    "rotation": rotation,
                    "production_checker": list(
                        check_implementation(rotated, prod_out)
                    ),
                    "candidate_checker": list(
                        check_implementation(rotated, cand_out)
                    ),
                    "production_guard": prod_guard,
                    "candidate_guard": cand_guard,
                    "guard_parity": prod_guard == cand_guard,
                }
            )
            del rotated, prod_out, cand_out
    rotations_safe = bool(
        rotations
        and all(
            row["candidate_checker"][0] and row["guard_parity"]
            for row in rotations
        )
    )
    result = {
        "experiment": "E854 LAPACK-even root corrected quintic",
        "measurement_source": str(FREEZE.relative_to(ROOT)) + "!submission.py",
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "production_checker": production_checker,
        "production_guard": production_guard,
        "production_root_timing": production_root_timing,
        "variants": variants,
        "safe_variants": safe,
        "selected": selected,
        "parent": parent,
        "parent_gate_ms": 0.5,
        "rotations": rotations,
        "decision": (
            "GO"
            if parent is not None
            and parent["median_paired_saving_ms"] >= 0.5
            and rotations_safe
            else "NO_GO_PARENT_OR_ROTATION_GATE"
        ),
        "excluded_repeats": [
            "rankdef root/child quintic schedules",
            "LAPACK child quintic schedule",
            "direct n256",
        ],
        "production_modified": False,
        "environment_finish": environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"production checker={production_checker[0]} guard={production_guard} root={production_root_timing}",
        f"variants={variants}",
        f"selected={selected} parent={parent}",
        f"rotations={rotations}",
        f"decision={result['decision']}",
    ]
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
