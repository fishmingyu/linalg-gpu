"""Explicit parent A/B of old geometric CQR route versus integrated E470.

The baseline copies ``_lowrank_geometric352_eigh`` and replaces only its
first rank-352 range checkpoint with the old generic one-pass CQR.  The
candidate calls the currently integrated route unchanged.  This avoids the
invalid generic-symbol monkeypatch after E470 became a direct call site.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703)
CURRENT_ROUTE = sub._lowrank_geometric352_eigh


@torch.no_grad()
def baseline_route(data: torch.Tensor):
    """Current route with only E470 replaced by the former generic CQR."""
    batch, n, _ = data.shape
    rank = 352
    padded_rank = 384
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    basis = eye[:, :, :rank].clone()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        basis = sub.cholesky_orthonormalize(
            basis,
            passes=1,
            ridge=3.0e-6,
            final_ridge=1.0e-7,
            inverse_precision="high",
        )
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        seed = torch.empty(
            (batch, n, padded_rank),
            device=data.device,
            dtype=torch.float32,
        )
        seed[:, :, :rank] = basis
        seed[:, :, rank:] = eye[:, :, rank:padded_rank]
        full_basis = sub.compact_wy_orthogonalize_1024x384(
            None,
            seed,
            complete=True,
            newton_steps=1,
            newton_precision="high",
            paired_replay=True,
        )
        basis = full_basis[:, :, :rank]
        complement = full_basis[:, :, rank:]
        projected = basis.mT @ data @ basis
        rotation, dominant_values = sub._e209_geometric_magnitude_split_n352(
            projected
        )
        dominant = basis @ rotation
        return sub._merge_geometric352_output(
            complement, dominant, dominant_values
        )
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def baseline_parent_route():
    sub._lowrank_geometric352_eigh = baseline_route
    try:
        yield
    finally:
        sub._lowrank_geometric352_eigh = CURRENT_ROUTE


def data_for(seed: int):
    return generate_input(60, 1024, 0, seed, "lapack_dense_geometric_spectrum")


@torch.no_grad()
def parent(data, candidate: bool):
    if candidate:
        return sub.custom_kernel(data)
    with baseline_parent_route():
        return sub.custom_kernel(data)


@torch.no_grad()
def direct(data, candidate: bool):
    return CURRENT_ROUTE(data) if candidate else baseline_route(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def paired(data, pairs: int):
    for _ in range(4):
        parent(data, False)
        parent(data, True)
    torch.cuda.synchronize()
    samples = {"baseline_old_cqr": [], "candidate_e470": []}
    deltas = []
    for pair_index in range(pairs):
        order = (("baseline_old_cqr", False), ("candidate_e470", True))
        if pair_index & 1:
            order = tuple(reversed(order))
        local = {}
        for name, candidate in order:
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        deltas.append(local["candidate_e470"] - local["baseline_old_cqr"])
        print(pair_index, local, flush=True)
    baseline = statistics.median(samples["baseline_old_cqr"])
    candidate = statistics.median(samples["candidate_e470"])
    return {
        "pairs": pairs,
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "speedup": baseline / candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
    }


@torch.no_grad()
def checks(data):
    baseline_parent = parent(data, False)
    candidate_parent = parent(data, True)
    baseline_direct = direct(data, False)
    candidate_direct = direct(data, True)
    torch.cuda.synchronize()
    return {
        "baseline_parent": check_implementation(data, baseline_parent),
        "candidate_parent": check_implementation(data, candidate_parent),
        "baseline_direct": check_implementation(data, baseline_direct),
        "candidate_direct": check_implementation(data, candidate_direct),
    }


@torch.no_grad()
def checkpoint_metrics(data):
    eye = torch.eye(1024, device=data.device).expand(60, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    checkpoint = data @ (data @ eye[:, :, :352].clone())
    torch.set_float32_matmul_precision("highest")
    baseline = sub.cholesky_orthonormalize(
        checkpoint,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-7,
        inverse_precision="high",
    )
    candidate = sub._e470_geometric_cqr352(checkpoint)
    torch.set_float32_matmul_precision(previous)
    identity = torch.eye(352, device=data.device)
    return {
        "baseline_orth_max": float((baseline.mT @ baseline - identity).abs().amax()),
        "candidate_orth_max": float((candidate.mT @ candidate - identity).abs().amax()),
        "projector_max_abs_difference": float(
            (baseline @ baseline.mT - candidate @ candidate.mT).abs().amax()
        ),
        "absolute_output_max_difference": float(
            (baseline.abs() - candidate.abs()).abs().amax()
        ),
        "candidate_finite": bool(torch.isfinite(candidate).all()),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw465_e470_explicit_route_ab.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "comparison": "explicit old generic route versus integrated E470 route",
        "checkpoint": checkpoint_metrics(actual),
        "actual": checks(actual),
        "timing": paired(actual, args.pairs),
        "rotations": [],
        "known_fuzz": None,
        "submission_modified": False,
    }
    for global_seed in ROTATIONS:
        seed = _combine(DECLARED_SEED, global_seed)
        row = {"global_seed": global_seed, "combined_seed": seed, **checks(data_for(seed))}
        result["rotations"].append(row)
        print("rotation", global_seed, row, flush=True)
    result["known_fuzz"] = {"raw_seed": 99173, **checks(data_for(99173))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
