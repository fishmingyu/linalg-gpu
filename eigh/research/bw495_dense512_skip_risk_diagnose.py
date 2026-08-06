"""Diagnose per-matrix risk metrics for E083 skip-first CQR output."""

from __future__ import annotations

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
from eval import _combine
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw491_dense512_checkpoint_complement_screen import candidate_split
from utils import clear_l2_cache


EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
RESULT_PATH = ROOT / "results/bw495_dense512_skip_risk_diagnose.json"
DECLARED_SEED = 1029
ROTATIONS = (0, 17, 5907, 99173, 20260703)
ORIGINAL = sub._e083_split320


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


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


def matrix_for(rotation: int):
    declared = DECLARED_SEED if rotation == 0 else _combine(DECLARED_SEED, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def capture_projected(data):
    captured = {}

    def wrapper(projected):
        captured["projected"] = projected.detach().clone()
        return ORIGINAL(projected)

    sub._e083_split320 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
    finally:
        sub._e083_split320 = ORIGINAL
    torch.cuda.synchronize()
    return captured["projected"]


@torch.no_grad()
def raw_fast(projected):
    return candidate_split(
        projected,
        checkpoint_mode="skip_first",
        complement_mode="householder",
    )


@torch.no_grad()
def scores(projected, output):
    vectors, values = output
    product = projected @ vectors
    residual = product - vectors * values[:, None, :]
    matrix_norm = torch.linalg.vector_norm(projected, dim=(-2, -1)).clamp_min(1e-30)
    eigen_fro = torch.linalg.vector_norm(residual, dim=(-2, -1)) / matrix_norm
    eigen_max = residual.abs().amax(dim=(-2, -1)) / projected.abs().amax(
        dim=(-2, -1)
    ).clamp_min(1e-30)
    gram = vectors.mT @ vectors
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    orth_fro = torch.linalg.vector_norm(gram, dim=(-2, -1)) / (320.0**0.5)
    finite = (
        torch.isfinite(eigen_fro)
        & torch.isfinite(eigen_max)
        & torch.isfinite(orth_fro)
    )
    return {
        "eigen_fro": eigen_fro,
        "eigen_max": eigen_max,
        "orth_fro": orth_fro,
        "finite": finite,
    }


def summarize(metric):
    finite = metric[torch.isfinite(metric)].float().cpu()
    if finite.numel() == 0:
        return {"finite_count": 0}
    return {
        "finite_count": int(finite.numel()),
        "minimum": float(finite.min().item()),
        "median": float(finite.median().item()),
        "p90": float(torch.quantile(finite, 0.90).item()),
        "p99": float(torch.quantile(finite, 0.99).item()),
        "p999": float(torch.quantile(finite, 0.999).item()),
        "maximum": float(finite.max().item()),
    }


@torch.no_grad()
def risk_only(projected, vectors, values):
    product = projected @ vectors
    residual = product - vectors * values[:, None, :]
    numerator = residual.square().sum(dim=(-2, -1))
    denominator = projected.square().sum(dim=(-2, -1)).clamp_min(1e-30)
    return numerator / denominator


def timed_risk(projected, vectors, values, repeats=24):
    risk_only(projected, vectors, values)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = risk_only(projected, vectors, values)
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("default stream required")
    props = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(props.uuid))
    if outsiders:
        raise RuntimeError(f"foreign GPU processes: {outsiders}")

    rows = {}
    timing = None
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        projected = capture_projected(data)
        fast = raw_fast(projected)
        safe = sub._e083_split320_impl(
            projected, skip_first_checkpoint=False
        )
        torch.cuda.synchronize()
        fast_scores = scores(projected, fast)
        safe_scores = scores(projected, safe)
        finite = fast_scores["finite"]
        rows[str(rotation)] = {
            "fast": {
                key: summarize(value)
                for key, value in fast_scores.items()
                if key != "finite"
            },
            "safe": {
                key: summarize(value)
                for key, value in safe_scores.items()
                if key != "finite"
            },
            "fast_nonfinite_count": int((~finite).sum().item()),
            "fast_nonfinite_indices": torch.nonzero(~finite)[:, 0]
            .cpu()
            .tolist(),
            "top_fast_eigen_fro": [
                {
                    "index": int(index),
                    "score": float(fast_scores["eigen_fro"][index].item()),
                    "safe_score": float(safe_scores["eigen_fro"][index].item()),
                }
                for index in torch.nan_to_num(
                    fast_scores["eigen_fro"], nan=float("inf"), posinf=float("inf")
                )
                .topk(12)
                .indices.cpu()
                .tolist()
            ],
        }
        if rotation == 0:
            timing = timed_risk(projected, fast[0], fast[1])
        print(f"rotation={rotation} {rows[str(rotation)]}", flush=True)
        del data, projected, fast, safe

    result = {
        "experiment": "BW495_dense512_skip_risk_diagnose",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
        },
        "rows": rows,
        "risk_timing": timing,
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
