"""Source-locked stage ledger for the current mixed512 native-band route.

This is a read-only profiler.  It decomposes the exact band51 path into the
cluster8 bulge chase, sharded tridiagonal solve, adjacent-vector repair,
compact-WY construction/replay, and the checker-aligned race certificate.
All work is issued on the default CUDA stream.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
DECLARED_SEED = 770001


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def environment() -> dict:
    require_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    return {
        "device": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def timed(function, repeats: int = 16) -> dict:
    function()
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
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main() -> None:
    report = {
        "experiment": "E1007 mixed512 band51 production stage profile",
        "submission_sha256": source_hash(),
        "environment": environment(),
    }
    actual_seed = benchmark_input_seed(DECLARED_SEED)
    data = generate_input(640, 512, 2, actual_seed, "mixed")
    masks = sub.mixed_profile_masks(data)
    band = data[masks["band"]].contiguous()
    count = band.shape[0]
    if count != 51:
        raise RuntimeError(f"expected band51, got {count}")

    tri, reflectors = sub._e214_band32_to_tridiagonal_n512(band)

    def solve():
        vectors = torch.empty_like(band)
        values = torch.empty((count, 512), device=band.device)
        workspace = torch.empty_like(band)
        sub._e187_mixed_tridiag24_kernel().launch(
            (count * sub._E187_MIXED_TRI24_SHARDS, 1, 1),
            (sub._E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
            (tri, vectors, values, workspace),
        )
        return vectors, values

    tri_vectors, tri_values = solve()
    repaired = sub._band16_repair_twisted512(
        tri_vectors, tri_values, gap=1.0e-4
    )
    operators = torch.empty(
        (count, 136, 64, 64), device=band.device, dtype=torch.float32
    )

    def build_operators():
        output = torch.empty_like(operators)
        sub._e243_build_band32_sparse_wy_kernel[(count, 136)](
            reflectors, output, num_warps=2, num_stages=1
        )
        return output

    operators.copy_(build_operators())

    def replay_apply():
        output = repaired.clone()
        sub._e243_band32_sparse_wy_replay_kernel[(count, 8)](
            output,
            operators,
            block_cols=64,
            num_warps=4,
            num_stages=1,
        )
        return output

    band_output = sub._mixed512_owned_exact_packed(band[:0], band, 0)[1]

    def certificate_compute():
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            products = band @ band_output[0]
            residual = (
                products - band_output[0] * band_output[1][:, None, :]
            ).abs().sum(dim=1).amax(dim=1)
            scale = band.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
            score = residual / (
                torch.finfo(torch.float32).eps * 512 * scale
            )
            return score > 100.0
        finally:
            torch.set_float32_matmul_precision(previous)

    def certificate_with_sync():
        risk = certificate_compute()
        return bool(risk.any().item())

    phase_functions = {
        "input_clone": lambda: band.clone(),
        "band32_to_tridiagonal": lambda: sub._e214_band32_to_tridiagonal_n512(
            band
        ),
        "tridiagonal_solve": solve,
        "adjacent_repair": lambda: sub._band16_repair_twisted512(
            tri_vectors, tri_values, gap=1.0e-4
        ),
        "wy_operator_build": build_operators,
        "replay_clone": lambda: repaired.clone(),
        "wy_replay_apply_with_clone": replay_apply,
        "complete_wy_replay": lambda: sub._e243_band32_sparse_wy_replay(
            repaired, reflectors
        ),
        "complete_band_block": lambda: sub._mixed512_owned_exact_packed(
            band[:0], band, 0
        )[1],
        "certificate_compute": certificate_compute,
        "certificate_with_host_sync": certificate_with_sync,
    }
    report["seed"] = {
        "declared": DECLARED_SEED,
        "actual": actual_seed,
        "batch": count,
    }
    report["phases"] = {
        name: timed(function) for name, function in phase_functions.items()
    }
    risk = certificate_compute()
    torch.cuda.synchronize()
    report["race_certificate"] = {
        "risk_count": int(risk.sum().item()),
        "risk_indices": risk.nonzero().flatten().cpu().tolist(),
    }
    checker = check_implementation(band, band_output)
    report["correctness"] = {
        "passed": bool(checker),
        "message": str(checker),
    }
    phase_sum = sum(
        report["phases"][name]["median_ms"]
        for name in (
            "band32_to_tridiagonal",
            "tridiagonal_solve",
            "adjacent_repair",
            "complete_wy_replay",
        )
    )
    report["derived"] = {
        "isolated_phase_sum_ms": phase_sum,
        "complete_block_ms": report["phases"]["complete_band_block"][
            "median_ms"
        ],
        "framework_gap_ms": report["phases"]["complete_band_block"][
            "median_ms"
        ]
        - phase_sum,
        "replay_apply_kernel_estimate_ms": report["phases"][
            "wy_replay_apply_with_clone"
        ]["median_ms"]
        - report["phases"]["replay_clone"]["median_ms"],
        "certificate_sync_tax_ms": report["phases"][
            "certificate_with_host_sync"
        ]["median_ms"]
        - report["phases"]["certificate_compute"]["median_ms"],
    }
    require_hash("finish")
    destination = ROOT / "results/e1007_mixed512_band51_stage_profile_7417ba4a.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
