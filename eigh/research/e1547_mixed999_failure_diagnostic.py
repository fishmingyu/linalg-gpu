"""E1547: diagnose the pre-existing mixed512 rotation999 residual miss."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import triton

import submission as sub
from reference import _matrix_l1_norm, check_implementation
from research.e1544_mixed512_lowrank_residual_scores import mixed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ff7382a771ac5cee038d9713a749da3686aadee5e679680510c73177159a5d33"
OUTPUT = ROOT / "results/e1547_mixed999_failure_diagnostic.json"
ROUTES = ("lowrank", "unknown", "spectrum", "band", "dense", "repeated", "clustered", "psd", "rowscale")


@torch.no_grad()
def route_state(data):
    stats = sub._e153_fused_n512_stats(data)
    batch = data.shape[0]
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats, route_ids, counts,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    return stats, route_ids, counts, order


@torch.no_grad()
def per_row_scaled(data, vectors, values):
    a = data.double()
    q = vectors.double()
    residual = _matrix_l1_norm(a @ q - q * values.double().unsqueeze(-2))
    scale = _matrix_l1_norm(a)
    return residual / (scale * data.shape[-1] * torch.finfo(torch.float32).eps)


@torch.no_grad()
def probe_scores(data, vectors, values, count):
    probes = sub._rademacher_probes(512, count, data.device)
    source = data @ probes
    compressed = vectors @ probes
    scaled = (vectors * values[:, None, :]) @ probes
    residual = data @ compressed - scaled
    return (
        residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )


@torch.no_grad()
def main():
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError(observed)
    data = mixed(999)
    stats, route_ids, counts, order = route_state(data)
    captured = {}
    exact_inputs = []
    original_cert = sub._e668_certify_mixed512_output
    original_eigh = torch.linalg.eigh

    def cert(local_data, vectors, values, windows, eigen_margin):
        captured["data"] = local_data.detach().clone()
        captured["vectors"] = vectors.detach().clone()
        captured["values"] = values.detach().clone()
        result = original_cert(local_data, vectors, values, windows, eigen_margin)
        captured["result"] = tuple(value.detach().clone() for value in result)
        return result

    def eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 512:
            exact_inputs.append(matrix.detach().clone())
        return original_eigh(matrix, *args, **kwargs)

    sub._e668_certify_mixed512_output = cert
    torch.linalg.eigh = eigh
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = original_cert
        torch.linalg.eigh = original_eigh

    scaled = per_row_scaled(data, output[0], output[1])
    worst_values, worst_indices = scaled.topk(12)
    lowrank_original = order[: int(counts[0].item())]
    target_original = int(worst_indices[0].item())
    target_positions = torch.nonzero(lowrank_original == target_original, as_tuple=False)
    target_local = int(target_positions[0, 0].item()) if target_positions.numel() else None

    local_data = captured["data"]
    local_vectors = captured["vectors"]
    local_values = captured["values"]
    local_scaled = per_row_scaled(local_data, local_vectors, local_values)
    probe_summary = {}
    for count in (1, 2, 4, 8):
        scores = probe_scores(local_data, local_vectors, local_values, count)
        rank = int((scores > scores[target_local]).sum().item()) if target_local is not None else None
        probe_summary[str(count)] = {
            "target_score": float(scores[target_local]) if target_local is not None else None,
            "target_descending_rank": rank,
            "maximum": float(scores.max()),
            "p99": float(torch.quantile(scores, 0.99)),
            "median": float(scores.median()),
        }

    column_summary = None
    if target_local is not None:
        a = local_data[target_local].double()
        q = local_vectors[target_local].double()
        values = local_values[target_local].double()
        residual = (a @ q - q * values[None, :]).abs().sum(dim=0)
        scale = _matrix_l1_norm(a)
        column_scaled = residual / (scale * 512 * torch.finfo(torch.float32).eps)
        top_values, top_indices = column_scaled.topk(16)
        column_summary = [
            {"column": int(index), "scaled": float(value), "eigenvalue": float(values[index])}
            for value, index in zip(top_values, top_indices)
        ]

    exact_matches = []
    for exact in exact_inputs:
        exact_stats = sub._e153_fused_n512_stats(exact)
        for row in exact_stats:
            relative = ((stats - row).abs() / stats.abs().clamp_min(1.0e-20)).amax(dim=1)
            index = int(relative.argmin().item())
            exact_matches.append({"original_index": index, "route": ROUTES[int(route_ids[index])], "relative_stat_error": float(relative[index])})

    result = {
        "experiment": "E1547 mixed rotation999 failure diagnostic",
        "submission_sha256": EXPECTED,
        "checker": list(check_implementation(data, output)),
        "route_counts": {name: int(counts[index]) for index, name in enumerate(ROUTES)},
        "worst_rows": [
            {
                "index": int(index),
                "scaled": float(value),
                "route": ROUTES[int(route_ids[index])],
                "stats": [float(item) for item in stats[index]],
            }
            for value, index in zip(worst_values, worst_indices)
        ],
        "target_original": target_original,
        "target_local": target_local,
        "target_local_pre_certificate_scaled": float(local_scaled[target_local]) if target_local is not None else None,
        "target_columns": column_summary,
        "probe_scores": probe_summary,
        "exact_matches": exact_matches,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
