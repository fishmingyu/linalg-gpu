"""E1636: iteration/correction sweep for the 11-ms direct-band recursive core."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from utils import clear_l2_cache


EXPECTED_HASH = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"


def timed(function, repeats: int = 4) -> dict:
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
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


def make_owned_orthogonalizers():
    root_call = 0
    child_call = 0

    def root(matrix: torch.Tensor, **kwargs):
        nonlocal root_call
        kwargs["gram_precision"] = "highest" if root_call == 0 else "high"
        root_call += 1
        return sub._e1074_cholesky_orthonormalize512_pdl(matrix, **kwargs)

    def child(matrix: torch.Tensor, **kwargs):
        nonlocal child_call
        kwargs["gram_precision"] = "highest" if child_call == 0 else "high"
        child_call += 1
        return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

    return root, child


@torch.no_grad()
def solve(band, oracle_stats, config):
    root_orthogonalize, child_orthogonalize = make_owned_orthogonalizers()
    return sub.dense512_manual_eigh(
        band,
        root_sign=config["root_sign"],
        root_range=config["root_range"],
        root_reorth=config["root_reorth"],
        child_sign=config["child_sign"],
        child_range=config["child_range"],
        child_reorth=config["child_reorth"],
        boundary=config.get("boundary", 48),
        root_lanczos=3,
        child_lanczos=config.get("child_lanczos", 5),
        power_range=False,
        child_power_range=False,
        final_newton_steps=config.get("final_newton", 1),
        leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
        boundary_eigh_fn=sub._e204_rankdef_n96_eigh,
        root_orthogonalize_fn=root_orthogonalize,
        child_orthogonalize_fn=child_orthogonalize,
        root_lanczos_stats_fn=oracle_stats,
        child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
        root_low_precision_sign=False,
        child_low_precision_sign=False,
        root_asymmetric_high_iterations=config.get("root_high_iterations", 1),
        root_asymmetric_direct_complement=False,
        root_asymmetric_normalize_high=True,
        root_asymmetric_complete_qr=True,
        root_asymmetric_skip_final_low_cqr=config.get("root_skip_low_cqr", True),
        child_asymmetric_high_iterations=config.get("child_high_iterations", 0),
        child_asymmetric_direct_complement=True,
        child_asymmetric_normalize_high=False,
        child_asymmetric_complete_qr=True,
        child_asymmetric_skip_final_low_cqr=config.get("child_skip_low_cqr", True),
    )


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)

    oracle_values = torch.linalg.eigvalsh(band)
    center = 0.5 * (oracle_values[:, 511] + oracle_values[:, 512])
    lower = oracle_values[:, 0]
    upper = oracle_values[:, -1]

    def oracle_stats(_matrix, *, steps=3, probes=1):
        del steps, probes
        return center, lower, upper

    configurations = {
        "baseline_6_6__8_8": {
            "root_sign": 6,
            "root_range": 6,
            "root_reorth": 3,
            "child_sign": 8,
            "child_range": 8,
            "child_reorth": 8,
        },
        "root8_range6": {
            "root_sign": 8,
            "root_range": 6,
            "root_reorth": 3,
            "child_sign": 8,
            "child_range": 8,
            "child_reorth": 8,
        },
        "root8_range8": {
            "root_sign": 8,
            "root_range": 8,
            "root_reorth": 4,
            "child_sign": 8,
            "child_range": 8,
            "child_reorth": 8,
        },
        "root10_range8": {
            "root_sign": 10,
            "root_range": 8,
            "root_reorth": 4,
            "child_sign": 8,
            "child_range": 8,
            "child_reorth": 8,
        },
        "root10_child10": {
            "root_sign": 10,
            "root_range": 8,
            "root_reorth": 4,
            "child_sign": 10,
            "child_range": 10,
            "child_reorth": 5,
        },
        "root12_child12": {
            "root_sign": 12,
            "root_range": 10,
            "root_reorth": 5,
            "child_sign": 12,
            "child_range": 10,
            "child_reorth": 5,
            "boundary": 64,
            "final_newton": 2,
        },
        "restore_low_cqr": {
            "root_sign": 8,
            "root_range": 8,
            "root_reorth": 4,
            "child_sign": 10,
            "child_range": 10,
            "child_reorth": 5,
            "root_skip_low_cqr": False,
            "child_skip_low_cqr": False,
        },
    }
    rows = {}
    for name, config in configurations.items():
        try:
            output = solve(band, oracle_stats, config)
            torch.cuda.synchronize()
            checker = list(check_implementation(band, output))
            timing = timed(lambda: solve(band, oracle_stats, config))
            rows[name] = {
                "configuration": config,
                "checker": checker,
                "timing": timing,
            }
        except Exception as error:
            rows[name] = {"configuration": config, "error": repr(error)}

    report = {
        "experiment": "E1636 direct-band recursive iteration sweep",
        "submission_sha256": digest,
        "shape": list(band.shape),
        "promotion_budget_ms": 15.0,
        "rows": rows,
    }
    path = ROOT / "results/e1636_direct_band_iteration_sweep.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
