"""E1645: error geometry of the 10.6 ms coarse direct-band eigensolver."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from research.e1634_dense_solver_on_band import raw_dense_solver


def row_values(tensor):
    return [float(value) for value in tensor.detach().cpu()]


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    native, dense_input, _, band, _ = prepare_band(exact_data)
    q, l = raw_dense_solver(
        band, low_precision_sign=True, pure_dense_assets=True
    )
    torch.cuda.synchronize()

    a = band.double()
    q64 = q.double()
    l64 = l.double()
    identity = torch.eye(1024, device="cuda", dtype=torch.float64)
    aq = a @ q64
    gram = q64.mT @ q64
    rayleigh = q64.mT @ aq
    diagonal = rayleigh.diagonal(dim1=-2, dim2=-1)
    offdiag = rayleigh - torch.diag_embed(diagonal)
    residual = aq - q64 * l64[:, None, :]
    rayleigh_residual = aq - q64 * diagonal[:, None, :]

    oracle_l, oracle_q = torch.linalg.eigh(a)
    eigenvalue_scale = oracle_l.abs().amax(dim=1).clamp_min(1.0e-30)
    sorted_diagonal, order = diagonal.sort(dim=1)
    sorted_q = q64.gather(2, order[:, None, :].expand_as(q64))

    # Polarized Q isolates subspace/eigenvector error from loss of orthogonality.
    gram_l, gram_q = torch.linalg.eigh(gram)
    inverse_sqrt = gram_q @ torch.diag_embed(
        gram_l.clamp_min(1.0e-30).rsqrt()
    ) @ gram_q.mT
    polar_q = q64 @ inverse_sqrt
    polar_aq = a @ polar_q
    polar_b = polar_q.mT @ polar_aq
    polar_d = polar_b.diagonal(dim1=-2, dim2=-1)
    polar_offdiag = polar_b - torch.diag_embed(polar_d)
    polar_residual = polar_aq - polar_q * polar_d[:, None, :]

    # Root-split principal angle: this determines whether a local correction
    # can retain the current recursive partition.
    coarse_lower = torch.linalg.qr(q64[:, :, :512], mode="reduced").Q
    overlap = oracle_q[:, :, :512].mT @ coarse_lower
    principal = torch.linalg.svdvals(overlap)

    denominator = polar_d[:, None, :] - polar_d[:, :, None]
    scale = polar_d.abs().amax(dim=1)[:, None, None].clamp_min(1.0e-30)
    safe = denominator.abs() > 1.0e-5 * scale
    sylvester = torch.where(safe, polar_offdiag / denominator, 0.0)

    a_fro = torch.linalg.matrix_norm(a, ord="fro").clamp_min(1.0e-30)
    metrics = {
        "native": [bool(value) for value in native.cpu()],
        "finite": [
            bool(value)
            for value in (torch.isfinite(q).all(dim=2).all(dim=1) & torch.isfinite(l).all(dim=1)).cpu()
        ],
        "orthogonality_max": row_values((gram - identity).abs().amax(dim=(1, 2))),
        "gram_eigenvalue_min": row_values(gram_l.amin(dim=1)),
        "gram_eigenvalue_max": row_values(gram_l.amax(dim=1)),
        "coarse_residual_fro_relative": row_values(
            torch.linalg.matrix_norm(residual, ord="fro") / a_fro
        ),
        "rayleigh_residual_fro_relative": row_values(
            torch.linalg.matrix_norm(rayleigh_residual, ord="fro") / a_fro
        ),
        "rayleigh_offdiag_fro_relative": row_values(
            torch.linalg.matrix_norm(offdiag, ord="fro") / a_fro
        ),
        "polar_residual_fro_relative": row_values(
            torch.linalg.matrix_norm(polar_residual, ord="fro") / a_fro
        ),
        "polar_offdiag_fro_relative": row_values(
            torch.linalg.matrix_norm(polar_offdiag, ord="fro") / a_fro
        ),
        "coarse_value_max_relative_error": row_values(
            (l64 - oracle_l).abs().amax(dim=1) / eigenvalue_scale
        ),
        "rayleigh_value_max_relative_error": row_values(
            (sorted_diagonal - oracle_l).abs().amax(dim=1) / eigenvalue_scale
        ),
        "root_split_min_cosine": row_values(principal.amin(dim=1)),
        "root_split_median_cosine": row_values(principal.median(dim=1).values),
        "sylvester_max_abs_gap1e5": row_values(sylvester.abs().amax(dim=(1, 2))),
        "sylvester_fro_gap1e5": row_values(
            torch.linalg.matrix_norm(sylvester, ord="fro")
        ),
    }

    rows = []
    for index in range(band.shape[0]):
        row = {key: values[index] for key, values in metrics.items()}
        row["index"] = index
        row["checker"] = list(
            check_implementation(
                band[index : index + 1],
                (q[index : index + 1], l[index : index + 1]),
            )
        )
        polar_values, polar_order = polar_d[index].sort()
        polar_vectors = polar_q[index][:, polar_order]
        row["polar_rayleigh_checker"] = list(
            check_implementation(
                band[index : index + 1],
                (polar_vectors.float()[None], polar_values.float()[None]),
            )
        )
        rows.append(row)

    report = {
        "experiment": "E1645 coarse direct-band error geometry",
        "shape": list(band.shape),
        "dense_reduced_count": int(dense_input.shape[0]),
        "coarse_checker": list(check_implementation(band, (q, l))),
        "rows": rows,
    }
    path = ROOT / "results/e1645_coarse_band_error_map.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
