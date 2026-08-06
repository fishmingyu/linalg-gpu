"""Test synchronization boundaries in the E748 band pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import e748_production_nondeterminism as e748


OUTPUT = ROOT / "results/e748_band_sync_isolation.json"
REPEATS = 12
MODES = (
    "no_sync",
    "sync_after_e214",
    "sync_after_e187",
    "sync_after_repair",
    "sync_all",
)


def failed(orth: dict) -> bool:
    return orth["worst_residual"] > orth["allowed"]


@torch.no_grad()
def run_pipeline(
    data: torch.Tensor,
    indices: list[int],
    mode: str,
) -> dict:
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(data)
    if mode in ("sync_after_e214", "sync_all"):
        torch.cuda.synchronize()
    vectors = torch.empty_like(data)
    values = torch.empty(
        (data.shape[0], 512), device=data.device, dtype=torch.float32
    )
    workspace = torch.empty_like(data)
    sub._e187_mixed_tridiag24_kernel().launch(
        (data.shape[0] * sub._E187_MIXED_TRI24_SHARDS, 1, 1),
        (sub._E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    if mode in ("sync_after_e187", "sync_all"):
        torch.cuda.synchronize()
    repaired = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    if mode in ("sync_after_repair", "sync_all"):
        torch.cuda.synchronize()
    replayed = sub._e243_band32_sparse_wy_replay(repaired, reflectors)
    torch.cuda.synchronize()
    pre_orth = e748.orthogonality((vectors, values), indices)
    repaired_orth = e748.orthogonality((repaired, values), indices)
    final_orth = e748.orthogonality((replayed, values), indices)
    result = {
        "pre_repair_orthogonality": pre_orth,
        "after_repair_orthogonality": repaired_orth,
        "after_replay_orthogonality": final_orth,
        "pre_repair_failed": failed(pre_orth),
        "after_repair_failed": failed(repaired_orth),
        "after_replay_failed": failed(final_orth),
    }
    del (
        tridiagonal,
        reflectors,
        vectors,
        values,
        workspace,
        repaired,
        replayed,
    )
    return result


@torch.no_grad()
def main() -> None:
    e748.watchdog("sync_start")
    environment = e748.environment()
    matrix, declared = e748.matrix_for_counterexample()
    route_info, _ = e748.route_information(matrix)
    indices = route_info["band"]["global_indices"]
    data = matrix[torch.tensor(indices, device=matrix.device)].contiguous()
    results = {}
    for mode_index, mode in enumerate(MODES):
        rows = []
        for iteration in range(REPEATS):
            disturbance = e748.disturb(mode_index * REPEATS + iteration)
            row = run_pipeline(data, indices, mode)
            row["iteration"] = iteration
            row["disturbance"] = disturbance
            rows.append(row)
            print(
                f"{mode} {iteration:02d} "
                f"pre={row['pre_repair_failed']} "
                f"repair={row['after_repair_failed']} "
                f"replay={row['after_replay_failed']} "
                f"orth={row['after_replay_orthogonality']['worst_residual']:.8f} "
                f"worst={row['after_replay_orthogonality']['worst_global_index']}",
                flush=True,
            )
            e748.watchdog(f"{mode}_{iteration}")
        results[mode] = {
            "rows": rows,
            "pre_repair_failures": sum(
                row["pre_repair_failed"] for row in rows
            ),
            "after_repair_failures": sum(
                row["after_repair_failed"] for row in rows
            ),
            "after_replay_failures": sum(
                row["after_replay_failed"] for row in rows
            ),
        }

    result = {
        "experiment": "E748 band synchronization isolation",
        "submission_sha256": e748.EXPECTED_HASH,
        "environment": environment,
        "submission_modified": False,
        "declared_seed": declared,
        "rotation": e748.ROTATION,
        "band_count": len(indices),
        "results": results,
        "summary": {
            mode: {
                key: value
                for key, value in rows.items()
                if key != "rows"
            }
            for mode, rows in results.items()
        },
        "submission_sha256_at_finish": e748.source_hash(),
    }
    e748.watchdog("sync_finish")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
