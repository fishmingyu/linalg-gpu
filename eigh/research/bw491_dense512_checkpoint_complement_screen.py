"""Screen structural E083 split320 checkpoint/complement candidates.

Research only.  The candidates retain production sign iteration, three
low-projector applications, both n160 child solves, Sylvester correction,
boundary repair, inner Newton, Rayleigh values, and sorting.  They vary only:

* whether the middle low-range CQR checkpoint is replaced by no operation or
  inexpensive column normalization while the final FP32 CQR remains; and
* whether the high half uses production's Householder complement or a direct
  projection of the shared DCT/coordinate seed followed by the same full CQR.

This is a smoke/screen harness.  A winner is audited separately with stage24,
actual plus four rotations, and parent32.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "ee7e51edc22207fe761b40c005880862aff9ccf56d6da5ad6fd23a61530df0fe"
RESULT_PATH = ROOT / "results/bw491_dense512_checkpoint_complement_screen.json"
DECLARED_SEED = 1029
ORIGINAL_SPLIT = sub._e083_split320
PIVOT_GUARD_COUNTS = []


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def foreign_processes(uuid: str):
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@torch.no_grad()
def cqr_at(matrix: torch.Tensor, checkpoint: int) -> torch.Tensor:
    ridges = (3.0e-6, 3.0e-7, 1.0e-8)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    solve = sub._e106_trsm160_half2 if checkpoint < 2 else sub._e083_trsm160
    return solve(matrix, sub._e083_potrf160(gram, ridges[checkpoint]))


def dct320(device):
    rows = torch.arange(320, device=device)[:, None] + 0.5
    columns = torch.arange(320, device=device)[None]
    dct = torch.cos(torch.pi * rows * columns / 320) * 0.07905694150420949
    dct[:, 0] *= 0.7071067811865476
    return dct


@torch.no_grad()
def projected_complement(
    low: torch.Tensor,
    seed: torch.Tensor,
    projections: int,
):
    high = seed.expand(low.shape[0], -1, -1).clone()
    for _ in range(projections):
        high = torch.baddbmm(
            high,
            low,
            low.mT @ high,
            beta=1.0,
            alpha=-1.0,
        )
    return cqr_at(high, 2)


@torch.no_grad()
def candidate_split(
    projected: torch.Tensor,
    *,
    checkpoint_mode: str,
    complement_mode: str,
    operator_mode: str = "p4_p4_p4",
):
    batch, n, _ = projected.shape
    rank = 160
    eye = torch.eye(n, device=projected.device).expand(batch, -1, -1)
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lanczos_median, lower, upper = sub._e188_fused_n320_lanczos3(projected)
    spectral_scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
    center = torch.where(
        (lower >= -1.0e-2 * spectral_scale)
        | (upper <= 1.0e-2 * spectral_scale),
        lanczos_median,
        trace_center,
    )
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1.0e-20) * 1.2
    sign = (
        (projected - center[:, None, None] * eye)
        / radius[:, None, None]
    ).to(torch.float16)
    for _ in range(7):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_projector = 0.5 * (eye - sign.to(torch.float32))

    dct = dct320(projected.device)
    low = dct[:, :rank].expand(batch, -1, -1).clone()
    low_operator2 = low_projector @ low_projector
    low_operator4 = low_operator2 @ low_operator2
    operators = {
        "p4_p4_p4": (low_operator4, low_operator4, low_operator4),
        "p4_p2_p2": (low_operator4, low_operator2, low_operator2),
        "p2_p2_p2": (low_operator2, low_operator2, low_operator2),
    }[operator_mode]
    if checkpoint_mode in ("pivot_guard", "pivot_guard_normalize"):
        first_low = operators[0] @ low
        second_low = operators[1] @ first_low
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = second_low.mT @ second_low
        torch.set_float32_matmul_precision(previous)
        lower_factor = sub._e083_potrf160(gram, 3.0e-7)
        low = sub._e106_trsm160_half2(second_low, lower_factor)
        diagonal = lower_factor.diagonal(dim1=-2, dim2=-1)
        ratio = diagonal.amin(dim=-1) / diagonal.amax(dim=-1).clamp_min(1.0e-30)
        risk = (~torch.isfinite(ratio)) | (ratio < 3.0e-3)
        risk_count = int(risk.sum().item())
        PIVOT_GUARD_COUNTS.append(risk_count)
        if risk_count:
            repaired = first_low[risk].contiguous()
            if checkpoint_mode == "pivot_guard_normalize":
                repaired = sub.normalize_columns_(repaired)
            else:
                repaired = cqr_at(repaired, 0)
            repaired = operators[1][risk] @ repaired
            repaired = cqr_at(repaired, 1)
            low = low.clone()
            low[risk] = repaired
        low = operators[2] @ low
        low = cqr_at(low, 2)
    else:
      for checkpoint in range(3):
        low = operators[checkpoint] @ low
        action = {
            "production": ("cqr", "cqr", "cqr"),
            "skip_middle": ("cqr", "none", "cqr"),
            "normalize_middle": ("cqr", "normalize", "cqr"),
            "skip_first": ("none", "cqr", "cqr"),
            "normalize_first": ("normalize", "cqr", "cqr"),
            "only_final": ("none", "none", "cqr"),
            "normalize_until_final": ("normalize", "normalize", "cqr"),
        }[checkpoint_mode][checkpoint]
        if action == "cqr":
            low = cqr_at(low, checkpoint)
        elif action == "normalize":
            low = sub.normalize_columns_(low)

    if complement_mode == "householder":
        high = sub._rankdef_householder_complement(low)
    else:
        if complement_mode.startswith("dct"):
            seed = dct[:, rank:]
        elif complement_mode.startswith("coordinate"):
            seed = torch.eye(n, device=projected.device)[:, rank:]
        else:
            raise ValueError(complement_mode)
        projections = 2 if complement_mode.endswith("2") else 1
        high = projected_complement(low, seed, projections)

    low_product = projected @ low
    high_product = projected @ high
    children = torch.empty(
        (2 * batch, rank, rank),
        device=projected.device,
        dtype=projected.dtype,
    )
    torch.bmm(low.mT, low_product, out=children[:batch])
    torch.bmm(high.mT, high_product, out=children[batch:])
    cross_block = low.mT @ high_product
    child_vectors, child_values = sub._e107_eigh160(children)
    low_child = child_vectors[:batch]
    high_child = child_vectors[batch:]
    low_vectors = low @ low_child
    high_vectors = high @ high_child
    low_values = child_values[:batch]
    high_values = child_values[batch:]

    cross = low_child.mT @ cross_block @ high_child
    denominator = high_values[:, None, :] - low_values[:, :, None]
    signed_floor = torch.where(
        denominator >= 0.0,
        torch.full_like(denominator, 1.0e-8),
        torch.full_like(denominator, -1.0e-8),
    )
    denominator = torch.where(
        denominator.abs() >= 1.0e-8, denominator, signed_floor
    )
    correction = (cross / denominator).clamp(min=-0.05, max=0.05)
    original_low, original_high = low_vectors, high_vectors
    low_vectors = original_low - original_high @ correction.mT
    high_vectors = original_high + original_low @ correction
    vectors = torch.cat((low_vectors, high_vectors), dim=-1)
    values = torch.cat((low_values, high_values), dim=-1)

    begin, end = rank - 4, rank + 4
    window = vectors[:, :, begin:end]
    local_values, rotation = torch.linalg.eigh(
        window.mT @ projected @ window
    )
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    torch.set_float32_matmul_precision("high")
    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision("high")
    values = (vectors * (projected @ vectors)).sum(dim=1)
    values, order = values.sort(dim=-1)
    vectors = sub._e160_gather_columns320(vectors, order)
    return vectors, values


CONFIGS = {
    "production_replica": ("production", "householder"),
    "skip_middle": ("skip_middle", "householder"),
    "normalize_middle": ("normalize_middle", "householder"),
    "skip_first": ("skip_first", "householder"),
    "normalize_first": ("normalize_first", "householder"),
    "only_final": ("only_final", "householder"),
    "normalize_until_final": ("normalize_until_final", "householder"),
    "dct1": ("production", "dct1"),
    "dct2": ("production", "dct2"),
    "coordinate1": ("production", "coordinate1"),
    "coordinate2": ("production", "coordinate2"),
    "skip_middle_dct1": ("skip_middle", "dct1"),
}


@contextlib.contextmanager
def patched(function):
    sub._e083_split320 = function
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL_SPLIT


def parent(data: torch.Tensor, function):
    with patched(function):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_projected(data: torch.Tensor):
    captured = {}

    def wrapper(projected):
        captured["projected"] = projected.detach().clone()
        return ORIGINAL_SPLIT(projected)

    output = parent(data, wrapper)
    del output
    torch.cuda.synchronize()
    if "projected" not in captured:
        raise RuntimeError("dense512 did not route through E083 split320")
    return captured["projected"]


def timed(function, repeats: int):
    output = function()
    del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("screen must use the default CUDA stream")
    properties = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(properties.uuid))
    if outsiders:
        raise RuntimeError(f"assigned GPU is not exclusive: {outsiders}")

    data = generate_input(
        640, 512, 2, benchmark_input_seed(DECLARED_SEED), "dense"
    )
    projected = capture_projected(data)
    rows = {}
    for name, (checkpoint_mode, complement_mode) in CONFIGS.items():
        function = lambda cm=checkpoint_mode, hm=complement_mode: candidate_split(
            projected, checkpoint_mode=cm, complement_mode=hm
        )
        try:
            output = function()
            torch.cuda.synchronize()
            stage_check = check_implementation(projected, output)
            del output
            stage_median, samples = timed(function, 5)
            parent_function = lambda matrix, cm=checkpoint_mode, hm=complement_mode: (
                candidate_split(matrix, checkpoint_mode=cm, complement_mode=hm)
            )
            parent_output = parent(data, parent_function)
            torch.cuda.synchronize()
            parent_check = check_implementation(data, parent_output)
            del parent_output
            rows[name] = {
                "checkpoint_mode": checkpoint_mode,
                "complement_mode": complement_mode,
                "stage_check": stage_check,
                "parent_check": parent_check,
                "stage_median_ms": stage_median,
                "stage_samples_ms": samples,
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            rows[name] = {
                "checkpoint_mode": checkpoint_mode,
                "complement_mode": complement_mode,
                "error": repr(error),
            }
        print(f"{name}: {rows[name]}", flush=True)

    result = {
        "experiment": "BW491_dense512_checkpoint_complement_screen",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": properties.name,
            "uuid": str(properties.uuid),
            "default_stream_verified": True,
        },
        "data_shape": list(data.shape),
        "projected_shape": list(projected.shape),
        "rows": rows,
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
