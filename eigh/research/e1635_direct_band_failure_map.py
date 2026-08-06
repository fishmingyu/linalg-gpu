"""E1635: map recursive direct-band failures to mixed input profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reference
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from research.e1634_dense_solver_on_band import raw_dense_solver


EXPECTED_HASH = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"


def mixed_labels(batch: int, n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    # Consume exactly the random input generated before _generate_mixed draws
    # its profile labels.
    torch.randn((batch, n, n), device="cuda", dtype=torch.float32, generator=gen)
    weights = torch.tensor(reference._MIXED_WEIGHTS, device="cuda")
    labels = torch.multinomial(weights, batch, replacement=True, generator=gen)
    if batch >= 2:
        is_dense = labels == 0
        if not bool(is_dense.any()):
            labels[int(torch.randint(0, batch, (1,), device="cuda", generator=gen))] = 0
        elif bool(is_dense.all()):
            pos = int(torch.randint(0, batch, (1,), device="cuda", generator=gen))
            labels[pos] = int(
                torch.randint(
                    1,
                    len(reference._MIXED_PROFILES),
                    (1,),
                    device="cuda",
                    generator=gen,
                )
            )
    return labels


@torch.no_grad()
def row_scores(matrix: torch.Tensor, output) -> dict[str, torch.Tensor]:
    vectors, values = output
    n = matrix.shape[-1]
    eps = torch.finfo(torch.float32).eps
    a = matrix.double()
    q = vectors.double()
    l = values.double()
    scale = torch.linalg.matrix_norm(a, ord=1, dim=(-2, -1)).clamp_min(1.0e-30)
    eigen = torch.linalg.matrix_norm(
        a @ q - q * l[:, None, :], ord=1, dim=(-2, -1)
    )
    identity = torch.eye(n, device=matrix.device, dtype=torch.float64)
    orth = torch.linalg.matrix_norm(
        q.mT @ q - identity, ord=1, dim=(-2, -1)
    )
    return {
        "eigen_scaled": eigen / (eps * n * scale),
        "orth_scaled": orth / (eps * n),
        "finite": torch.isfinite(vectors).all(dim=2).all(dim=1),
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual_seed = benchmark_input_seed(770002)
    data = reference.generate_input(60, 1024, 2, actual_seed, "mixed")
    labels = mixed_labels(60, 1024, actual_seed)
    _, _, _, exact = route_masks(data)
    original_exact_indices = torch.nonzero(exact).flatten()
    exact_data = data[exact].contiguous()
    native, dense_input, _, band, _ = prepare_band(exact_data)
    exact_native_indices = torch.nonzero(native).flatten()
    exact_dense_indices = torch.nonzero(~native).flatten()
    band_to_exact = torch.cat((exact_dense_indices, exact_native_indices))
    band_to_original = original_exact_indices[band_to_exact]

    oracle_values = torch.linalg.eigvalsh(band)
    oracle_center = 0.5 * (oracle_values[:, 511] + oracle_values[:, 512])
    oracle_lower = oracle_values[:, 0]
    oracle_upper = oracle_values[:, -1]

    def oracle_stats(_matrix, *, steps=3, probes=1):
        del steps, probes
        return oracle_center, oracle_lower, oracle_upper

    output = raw_dense_solver(
        band,
        low_precision_sign=False,
        pure_dense_assets=True,
        root_lanczos_stats_fn=oracle_stats,
    )
    scores = row_scores(band, output)
    gaps = oracle_values[:, 1:] - oracle_values[:, :-1]
    spectral_scale = oracle_values.abs().amax(dim=1).clamp_min(1.0e-30)
    minimum_gap = gaps.abs().amin(dim=1) / spectral_scale
    near_zero = (oracle_values.abs() <= 1.0e-5 * spectral_scale[:, None]).sum(dim=1)

    rows = []
    for band_index in range(band.shape[0]):
        original_index = int(band_to_original[band_index])
        profile_id = int(labels[original_index])
        rows.append(
            {
                "band_index": band_index,
                "exact_index": int(band_to_exact[band_index]),
                "original_index": original_index,
                "profile": reference._MIXED_PROFILES[profile_id],
                "native_band": bool(native[int(band_to_exact[band_index])]),
                "eigen_scaled": float(scores["eigen_scaled"][band_index]),
                "orth_scaled": float(scores["orth_scaled"][band_index]),
                "finite": bool(scores["finite"][band_index]),
                "minimum_relative_gap": float(minimum_gap[band_index]),
                "near_zero_count": int(near_zero[band_index]),
                "lambda_min": float(oracle_values[band_index, 0]),
                "lambda_median_left": float(oracle_values[band_index, 511]),
                "lambda_median_right": float(oracle_values[band_index, 512]),
                "lambda_max": float(oracle_values[band_index, -1]),
            }
        )
    rows.sort(key=lambda row: row["eigen_scaled"], reverse=True)
    profile_summary = {}
    for profile in reference._MIXED_PROFILES:
        selected = [row for row in rows if row["profile"] == profile]
        if selected:
            profile_summary[profile] = {
                "count": len(selected),
                "pass_eigen_200": sum(row["eigen_scaled"] <= 200 for row in selected),
                "pass_orth_100": sum(row["orth_scaled"] <= 100 for row in selected),
                "worst_eigen_scaled": max(row["eigen_scaled"] for row in selected),
                "worst_orth_scaled": max(row["orth_scaled"] for row in selected),
            }
    report = {
        "experiment": "E1635 direct-band recursive solver failure map",
        "submission_sha256": digest,
        "actual_seed": actual_seed,
        "profile_summary": profile_summary,
        "rows_worst_first": rows,
    }
    path = ROOT / "results/e1635_direct_band_failure_map.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
