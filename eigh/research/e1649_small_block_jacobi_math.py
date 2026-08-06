"""E1649: n176/n352 block-Jacobi convergence and block-size screen."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e473_block_jacobi1024_math import round_robin, sweep


def off_ratio(matrix):
    diagonal = torch.diag_embed(matrix.diagonal(dim1=-2, dim2=-1))
    numerator = torch.linalg.matrix_norm(matrix - diagonal, ord="fro", dim=(1, 2))
    denominator = torch.linalg.matrix_norm(matrix, ord="fro", dim=(1, 2))
    return numerator / denominator.clamp_min(1.0e-30)


@torch.no_grad()
def run(n, block, seed, batch=4, max_sweeps=8):
    data = generate_input(batch, n, 1, benchmark_input_seed(seed), "dense")
    matrix = data.clone()
    vectors = torch.eye(n, device="cuda").expand(batch, -1, -1).clone()
    schedule = round_robin(n // block)
    sweeps = []
    for sweep_index in range(1, max_sweeps + 1):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        matrix, vectors = sweep(matrix, vectors, schedule, block)
        torch.cuda.synchronize()
        values, order = matrix.diagonal(dim1=-2, dim2=-1).sort(dim=-1)
        ordered_vectors = vectors.gather(2, order[:, None, :].expand_as(vectors))
        checker = list(check_implementation(data, (ordered_vectors, values)))
        sweeps.append(
            {
                "sweep": sweep_index,
                "wall_ms": 1000.0 * (time.perf_counter() - begin),
                "off_ratio_max": float(off_ratio(matrix).max()),
                "checker": checker,
            }
        )
        if checker[0]:
            break
    return {
        "n": n,
        "block": block,
        "blocks": n // block,
        "rounds_per_sweep": len(schedule),
        "batch": batch,
        "sweeps": sweeps,
        "first_passing_sweep": next(
            (row["sweep"] for row in sweeps if row["checker"][0]), None
        ),
    }


def main():
    tests = {}
    for n, seed, blocks in (
        (176, 423011, (11, 22, 44)),
        (352, 123456, (11, 22, 44, 88)),
    ):
        for block in blocks:
            name = f"n{n}_b{block}"
            tests[name] = run(n, block, seed)
            print(name, tests[name]["first_passing_sweep"], flush=True)
    report = {"experiment": "E1649 small block-Jacobi math screen", "tests": tests}
    path = ROOT / "results/e1649_small_block_jacobi_math.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
