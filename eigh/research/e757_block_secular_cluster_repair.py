"""E757: precision and clustered-eigenspace repair for E756."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e756_block_secular1024_math as base


OUTPUT = ROOT / "results/e757_block_secular_cluster_repair.json"
SELECTED = (0, 2, 6, 20, 21, 23, 24, 27)
STEPS = 26


def setup():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_data = exact[native].contiguous()
    reduced, panels = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    band = torch.cat((reduced, native_data), dim=0)
    halves = torch.cat(
        (band[:, :512, :512], band[:, 512:, 512:]), dim=0
    ).contiguous()
    _, half_output = sub._mixed512_owned_exact_packed(
        halves[:0], halves, 0
    )
    q, l = half_output
    count = band.shape[0]
    coupling = torch.zeros((64, 64), device=band.device, dtype=torch.float64)
    coupling[:32, 32:] = torch.eye(32, device=band.device, dtype=torch.float64)
    coupling[32:, :32] = torch.eye(32, device=band.device, dtype=torch.float64)
    return exact, native, dense, panels, band, q[:count], q[count:], l[:count], l[count:], coupling


def cluster_runs(values: torch.Tensor, relative_gap: float):
    span = max(float((values[-1] - values[0]).abs()), 1.0)
    gaps = (values[1:] - values[:-1]).abs().cpu()
    close = gaps < relative_gap * span
    runs = []
    begin = None
    for index, value in enumerate(close.tolist(), start=1):
        if value and begin is None:
            begin = index - 1
        if not value and begin is not None:
            runs.append((begin, index))
            begin = None
    if begin is not None:
        runs.append((begin, values.numel()))
    return runs


@torch.no_grad()
def candidate(
    matrix, q0, q1, l0, l1, coupling,
    *, relative_gap: float, shift_scale: float,
):
    diagonal, w = base.direct_secular_factors(matrix, q0, q1, l0, l1)
    previous_steps = base.BISECTION_STEPS
    base.BISECTION_STEPS = STEPS
    try:
        values, interval = base.secular_roots(matrix, diagonal, w, coupling)
    finally:
        base.BISECTION_STEPS = previous_steps
    span = max(float((values[-1] - values[0]).abs()), 1.0)
    vectors = base.block_inverse_vectors(
        matrix, values + shift_scale * span
    ).mT
    runs = cluster_runs(values, relative_gap)
    for begin, end in runs:
        local = vectors[:, begin:end]
        local = torch.linalg.qr(local, mode="reduced").Q
        projected = local.mT @ matrix @ local
        local_values, rotation = torch.linalg.eigh(projected)
        vectors[:, begin:end] = local @ rotation
        values[begin:end] = local_values
    identity = torch.eye(1024, device=matrix.device)
    for _ in range(2):
        vectors = vectors @ (1.5 * identity - 0.5 * (vectors.mT @ vectors))
    values = (vectors * (matrix @ vectors)).sum(dim=0)
    values, order = values.sort()
    return vectors[:, order], values, interval, runs


@torch.no_grad()
def main():
    if base.source_hash() != base.EXPECTED_HASH:
        raise RuntimeError(f"source drift: {base.source_hash()}")
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    configs = (
        ("g5e5_s1e7", 5.0e-5, 1.0e-7),
        ("g1e4_s1e7", 1.0e-4, 1.0e-7),
        ("g2e4_s2e7", 2.0e-4, 2.0e-7),
    )
    result = {
        "experiment": "E757 block-secular cluster repair screen",
        "submission_sha256": base.EXPECTED_HASH,
        "selected_matrices": list(SELECTED),
        "steps": STEPS,
        "configs": {},
        "submission_modified": False,
    }
    for name, gap, shift in configs:
        rows = []
        safe = True
        for index in SELECTED:
            q, l, interval, runs = candidate(
                band[index], q0[index], q1[index], l0[index], l1[index],
                coupling, relative_gap=gap, shift_scale=shift,
            )
            checked = check_implementation(
                band[index : index + 1], (q[None], l[None])
            )
            row = {
                "matrix": index,
                "native": bool(index >= dense.shape[0]),
                "checker": list(checked),
                "interval": interval,
                "cluster_runs": [list(value) for value in runs],
                "clustered_columns": sum(end - begin for begin, end in runs),
            }
            rows.append(row)
            safe &= bool(checked[0])
            print(
                f"{name} matrix={index:02d} native={row['native']} "
                f"pass={checked[0]} clusters={len(runs)} "
                f"columns={row['clustered_columns']}",
                flush=True,
            )
        result["configs"][name] = {"rows": rows, "safe": safe}
    winners = [name for name, row in result["configs"].items() if row["safe"]]
    result["winners"] = winners
    result["decision"] = "ADVANCE" if winners else "CLOSE_CLUSTER_SCREEN"
    result["submission_sha256_at_finish"] = base.source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": result["decision"], "winners": winners}, indent=2))


if __name__ == "__main__":
    main()
