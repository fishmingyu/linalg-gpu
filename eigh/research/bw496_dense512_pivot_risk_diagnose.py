"""Inspect the already-computed checkpoint-1 CQR pivots for skip-first risk."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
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


EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
RESULT_PATH = ROOT / "results/bw496_dense512_pivot_risk_diagnose.json"
DECLARED_SEED = 1029
ROTATIONS = (0, 17, 5907, 99173, 20260703)
ORIGINAL_SPLIT = sub._e083_split320
ORIGINAL_POTRF = sub._e083_potrf160


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid):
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


def matrix_for(rotation):
    declared = DECLARED_SEED if rotation == 0 else _combine(DECLARED_SEED, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def capture_projected(data):
    captured = {}

    def wrapper(projected):
        captured["projected"] = projected.detach().clone()
        return ORIGINAL_SPLIT(projected)

    sub._e083_split320 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
    finally:
        sub._e083_split320 = ORIGINAL_SPLIT
    torch.cuda.synchronize()
    return captured["projected"]


@contextlib.contextmanager
def capture_first_potrf(container):
    state = {"call": 0}

    def wrapped(gram, ridge):
        lower = ORIGINAL_POTRF(gram, ridge)
        if state["call"] == 0:
            container["lower"] = lower
            container["gram_diagonal"] = gram.diagonal(
                dim1=-2, dim2=-1
            )
        state["call"] += 1
        return lower

    sub._e083_potrf160 = wrapped
    try:
        yield
    finally:
        sub._e083_potrf160 = ORIGINAL_POTRF


@torch.no_grad()
def raw_with_pivots(projected):
    captured = {}
    with capture_first_potrf(captured):
        output = candidate_split(
            projected,
            checkpoint_mode="skip_first",
            complement_mode="householder",
        )
    return output, captured["lower"], captured["gram_diagonal"]


def summarize(value):
    finite = value[torch.isfinite(value)].float().cpu()
    return {
        "finite_count": int(finite.numel()),
        "minimum": float(finite.min().item()) if finite.numel() else None,
        "p001": float(torch.quantile(finite, 0.001).item()) if finite.numel() else None,
        "p01": float(torch.quantile(finite, 0.01).item()) if finite.numel() else None,
        "median": float(finite.median().item()) if finite.numel() else None,
        "p99": float(torch.quantile(finite, 0.99).item()) if finite.numel() else None,
        "maximum": float(finite.max().item()) if finite.numel() else None,
    }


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
        raise RuntimeError(f"foreign processes: {outsiders}")

    rows = {}
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        projected = capture_projected(data)
        output, lower, gram_diagonal = raw_with_pivots(projected)
        torch.cuda.synchronize()
        pivot = lower.diagonal(dim1=-2, dim2=-1)
        pivot_min = pivot.amin(dim=-1)
        pivot_max = pivot.amax(dim=-1)
        pivot_ratio = pivot_min / pivot_max
        gram_min = gram_diagonal.amin(dim=-1)
        gram_max = gram_diagonal.amax(dim=-1)
        gram_ratio = gram_min / gram_max
        output_finite = torch.isfinite(output[0]).all(dim=(-2, -1)) & torch.isfinite(
            output[1]
        ).all(dim=-1)
        risky_order = torch.nan_to_num(
            pivot_ratio, nan=-float("inf"), neginf=-float("inf")
        ).argsort()
        rows[str(rotation)] = {
            "output_nonfinite_indices": torch.nonzero(~output_finite)[:, 0]
            .cpu()
            .tolist(),
            "pivot_min": summarize(pivot_min),
            "pivot_ratio": summarize(pivot_ratio),
            "gram_ratio": summarize(gram_ratio),
            "lowest_pivot_ratio": [
                {
                    "index": int(index),
                    "pivot_min": float(pivot_min[index].item()),
                    "pivot_max": float(pivot_max[index].item()),
                    "pivot_ratio": float(pivot_ratio[index].item()),
                    "gram_ratio": float(gram_ratio[index].item()),
                    "output_finite": bool(output_finite[index].item()),
                }
                for index in risky_order[:16].cpu().tolist()
            ],
        }
        print(f"rotation={rotation} {rows[str(rotation)]}", flush=True)
        del data, projected, output, lower, gram_diagonal

    result = {
        "experiment": "BW496_dense512_pivot_risk_diagnose",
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
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
