"""Independent E466 block-owned CQR352 + leaf-budget recheck.

The exact E466 candidate has two changes:

1. the single outer (60,1024,352) CholeskyQR checkpoint uses a 2x2 block
   factor with owned n176 POTRF/TRSM kernels, then keeps the framework's full
   triangular solve for the tall RHS;
2. the projected n352 magnitude leaf reduces symmetric-sign steps 26 -> 23
   and removes the duplicate high-against-low projection.

This script measures the combined parent with alternating pairs, attributes
checkpoint/leaf error, checks four official seed rotations, and repeats the
known raw-seed-99173 fuzz case.  It never modifies ``submission.py``.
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
from research.e463_geometric352_combined import make_candidate
from research.e464_cqr352_block176 import actual_checkpoint_input
from research.e466_cqr352_factor_solve_attribution import make_cqr
from research.e460_geometric352_leaf_alternatives import projected_leaf
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352
CANDIDATE_CQR = make_cqr("block_owned", "torch")
CANDIDATE_LEAF = make_candidate(23, True)


@contextmanager
def patched(cqr=CANDIDATE_CQR, leaf=CANDIDATE_LEAF):
    sub.cholesky_orthonormalize = cqr
    sub._e209_geometric_magnitude_split_n352 = leaf
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL_LEAF


def data_for(seed: int):
    return generate_input(
        60, 1024, 0, seed, "lapack_dense_geometric_spectrum"
    )


@torch.no_grad()
def parent(data, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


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
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        order = (("production", False), ("candidate", True))
        if pair_index & 1:
            order = tuple(reversed(order))
        local = {}
        for name, candidate in order:
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        deltas.append(local["candidate"] - local["production"])
        print(pair_index, local, flush=True)
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "paired_delta_median_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
    }


def orth_error(q: torch.Tensor):
    identity = torch.eye(q.shape[-1], device=q.device)
    return float((q.mT @ q - identity).abs().amax())


@torch.no_grad()
def checkpoint_metrics(data):
    checkpoint = actual_checkpoint_input(data)
    production = ORIGINAL_CQR(
        checkpoint,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-7,
        inverse_precision="high",
    )
    candidate = CANDIDATE_CQR(
        checkpoint,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-7,
        inverse_precision="high",
    )
    projector_difference = float(
        (production @ production.mT - candidate @ candidate.mT).abs().amax()
    )
    return {
        "shape": list(checkpoint.shape),
        "production_orth_max": orth_error(production),
        "candidate_orth_max": orth_error(candidate),
        "projector_max_abs_difference": projector_difference,
        "output_max_abs_difference": float(
            (production.abs() - candidate.abs()).abs().amax()
        ),
        "finite": bool(torch.isfinite(candidate).all()),
    }


@torch.no_grad()
def leaf_metrics(data):
    leaf = projected_leaf(data)
    production = ORIGINAL_LEAF(leaf)
    candidate = CANDIDATE_LEAF(leaf)
    value_scale = production[1].abs().amax().clamp_min(1.0e-30)
    return {
        "shape": list(leaf.shape),
        "production_checker": check_implementation(leaf, production),
        "candidate_checker": check_implementation(leaf, candidate),
        "eigenvalue_max_abs_difference": float(
            (production[1] - candidate[1]).abs().amax()
        ),
        "eigenvalue_max_relative_to_scale": float(
            (production[1] - candidate[1]).abs().amax() / value_scale
        ),
        "eigenvector_abs_max_difference": float(
            (production[0].abs() - candidate[0].abs()).abs().amax()
        ),
        "production_orth_max": orth_error(production[0]),
        "candidate_orth_max": orth_error(candidate[0]),
    }


@torch.no_grad()
def candidate_checks(data):
    with patched():
        output = sub.custom_kernel(data)
        direct = sub._lowrank_geometric352_eigh(data)
    torch.cuda.synchronize()
    return {
        "parent": check_implementation(data, output),
        "direct_before_certificate": check_implementation(data, direct),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw463_geometric_cqr352_recheck.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW463 requires the default CUDA queue")
    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": {
            "outer_checkpoint": "block-owned 176+176 Cholesky factor; torch tall triangular solve",
            "leaf": "n352 sign 26->23; duplicate high-low projection 2->1",
        },
        "checkpoint": checkpoint_metrics(actual),
        "leaf": leaf_metrics(actual),
        "actual_checker": candidate_checks(actual),
        "parent_timing": paired(actual, args.pairs),
        "rotations": [],
        "known_fuzz": None,
        "submission_modified": False,
    }
    for global_seed in ROTATIONS:
        seed = _combine(DECLARED_SEED, global_seed)
        data = data_for(seed)
        checks = candidate_checks(data)
        result["rotations"].append(
            {"global_seed": global_seed, "combined_seed": seed, **checks}
        )
        print("rotation", global_seed, checks, flush=True)
    fuzz = data_for(99173)
    result["known_fuzz"] = {
        "raw_seed": 99173,
        **candidate_checks(fuzz),
    }
    all_official = (
        result["actual_checker"]["parent"][0]
        and result["actual_checker"]["direct_before_certificate"][0]
        and all(
            row["parent"][0] and row["direct_before_certificate"][0]
            for row in result["rotations"]
        )
    )
    result["decision"] = (
        "close: known raw-seed fuzz failure"
        if not result["known_fuzz"]["direct_before_certificate"][0]
        else (
            "promote for integration audit"
            if all_official and result["parent_timing"]["improvement_fraction"] >= 0.005
            else "close: official checker or timing gate failed"
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "timing": result["parent_timing"],
                "actual": result["actual_checker"],
                "known_fuzz": result["known_fuzz"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
