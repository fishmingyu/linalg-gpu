"""E1634: reuse the current recursive dense1024 solver on band32 state.

The candidate is mathematically a direct-band eigensolver because it consumes
the band matrix and returns its eigenvectors without executing the B32 chase
or sparse reflector replay.  The first experiment bypasses only the final
certificate so raw solver quality and cost are visible; all numerical checks
use the official checker.
"""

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


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def timed(function, repeats: int = 6) -> dict:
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


@torch.no_grad()
def raw_dense_solver(
    band: torch.Tensor,
    *,
    low_precision_sign: bool,
    pure_dense_assets: bool,
    root_lanczos_stats_fn=None,
):
    original = sub._certify_eigh_output

    def bypass(_data, vectors, values, *_args, **_kwargs):
        return vectors, values

    sub._certify_eigh_output = bypass
    try:
        if root_lanczos_stats_fn is not None:
            root_cqr_call = 0
            child_cqr_call = 0

            def root_orthogonalize(matrix: torch.Tensor, **kwargs):
                nonlocal root_cqr_call
                kwargs["gram_precision"] = (
                    "highest" if root_cqr_call == 0 else "high"
                )
                root_cqr_call += 1
                return sub._e1074_cholesky_orthonormalize512_pdl(
                    matrix, **kwargs
                )

            def child_orthogonalize(matrix: torch.Tensor, **kwargs):
                nonlocal child_cqr_call
                kwargs["gram_precision"] = (
                    "highest" if child_cqr_call == 0 else "high"
                )
                child_cqr_call += 1
                return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

            return sub.dense512_manual_eigh(
                band,
                root_sign=6,
                root_range=6,
                root_reorth=3,
                child_sign=8,
                child_range=8,
                child_reorth=8,
                boundary=48,
                root_lanczos=3,
                child_lanczos=5,
                power_range=False,
                child_power_range=False,
                final_newton_steps=1,
                leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
                boundary_eigh_fn=sub._e204_rankdef_n96_eigh,
                root_orthogonalize_fn=root_orthogonalize,
                child_orthogonalize_fn=child_orthogonalize,
                root_lanczos_stats_fn=root_lanczos_stats_fn,
                child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
                root_low_precision_sign=low_precision_sign,
                child_low_precision_sign=low_precision_sign,
                root_asymmetric_high_iterations=1,
                root_asymmetric_direct_complement=False,
                root_asymmetric_normalize_high=True,
                root_asymmetric_complete_qr=True,
                root_asymmetric_skip_final_low_cqr=True,
                child_asymmetric_high_iterations=0,
                child_asymmetric_direct_complement=True,
                child_asymmetric_normalize_high=False,
                child_asymmetric_complete_qr=True,
                child_asymmetric_skip_final_low_cqr=True,
            )
        if pure_dense_assets:
            return sub._dense_1024_specialized(
                band,
                low_precision_sign=low_precision_sign,
                leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
                child_complete_qr=True,
            )
        return sub._dense_1024_specialized(
            band,
            low_precision_sign=low_precision_sign,
        )
    finally:
        sub._certify_eigh_output = original


@torch.no_grad()
def restore_exact_order(
    matrix: torch.Tensor,
    native: torch.Tensor,
    dense_count: int,
    panels,
    band_output,
):
    vectors, values = band_output
    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(),
        panels,
        precision="highest",
    )
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[~native] = dense_vectors
    output_values[~native] = values[:dense_count]
    output_vectors[native] = vectors[dense_count:]
    output_values[native] = values[dense_count:]
    return output_vectors, output_values


@torch.no_grad()
def main() -> None:
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    native, dense_input, native_input, band, panels = prepare_band(exact_data)

    oracle_values = torch.linalg.eigvalsh(band)
    oracle_center = 0.5 * (oracle_values[:, 511] + oracle_values[:, 512])
    oracle_lower = oracle_values[:, 0]
    oracle_upper = oracle_values[:, -1]

    def oracle_stats(_matrix, *, steps=3, probes=1):
        del steps, probes
        return oracle_center, oracle_lower, oracle_upper

    configurations = (
        ("fast_tf32_pure", True, True, None),
        ("fp32_sign_pure", False, True, None),
        ("fp32_sign_conservative", False, False, None),
        ("oracle_center_tf32_pure", True, True, oracle_stats),
        ("oracle_center_fp32_pure", False, True, oracle_stats),
    )
    rows = {}
    for (
        name,
        low_precision_sign,
        pure_dense_assets,
        root_lanczos_stats_fn,
    ) in configurations:
        try:
            output = raw_dense_solver(
                band,
                low_precision_sign=low_precision_sign,
                pure_dense_assets=pure_dense_assets,
                root_lanczos_stats_fn=root_lanczos_stats_fn,
            )
            torch.cuda.synchronize()
            band_checker = list(check_implementation(band, output))
            exact_output = restore_exact_order(
                exact_data,
                native,
                dense_input.shape[0],
                panels,
                output,
            )
            exact_checker = list(check_implementation(exact_data, exact_output))
            timing = timed(
                lambda: raw_dense_solver(
                    band,
                    low_precision_sign=low_precision_sign,
                    pure_dense_assets=pure_dense_assets,
                    root_lanczos_stats_fn=root_lanczos_stats_fn,
                ),
                repeats=5,
            )
            rows[name] = {
                "low_precision_sign": low_precision_sign,
                "pure_dense_assets": pure_dense_assets,
                "band_checker": band_checker,
                "complete_exact_checker": exact_checker,
                "solver_timing": timing,
            }
        except Exception as error:
            rows[name] = {
                "low_precision_sign": low_precision_sign,
                "pure_dense_assets": pure_dense_assets,
                "error": repr(error),
            }

    report = {
        "experiment": "E1634 current recursive dense1024 solver on band32",
        "submission_sha256": digest,
        "device": torch.cuda.get_device_name(),
        "default_queue_only": True,
        "exact_shape": list(exact_data.shape),
        "band_shape": list(band.shape),
        "dense_reduced_count": int(dense_input.shape[0]),
        "native_band_count": int(native_input.shape[0]),
        "current_tail_timing_ms": 22.2105,
        "promotion_budget_ms": 15.0,
        "configurations": rows,
    }
    path = ROOT / "results/e1634_dense_solver_on_band.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
