"""Stage-isolate the band-row nondeterminism found by E748."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import e748_production_nondeterminism as e748
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e748_band_stage_isolation.json"
REPEATS = 12


def allocator_perturb(iteration: int) -> None:
    junk = torch.empty(
        (7 + iteration % 4, 512, 512),
        device="cuda",
        dtype=torch.float32,
    )
    junk.fill_(float(iteration + 1))
    torch.cuda.synchronize()
    del junk


def summarize(rows: list[dict], key: str) -> dict:
    values = [row[key] for row in rows]
    return {
        "passes": sum(value["passed"] for value in values),
        "failures": sum(not value["passed"] for value in values),
        "worst_orth_residual": max(
            value["orthogonality"]["worst_residual"] for value in values
        ),
    }


@torch.no_grad()
def main() -> None:
    e748.watchdog("stage_start")
    environment = e748.environment()
    matrix, declared = e748.matrix_for_counterexample()
    route_info, _ = e748.route_information(matrix)
    indices = route_info["band"]["global_indices"]
    data = matrix[torch.tensor(indices, device=matrix.device)].contiguous()
    empty = data[:0]
    rows = []
    for iteration in range(REPEATS):
        mode = e748.disturb(iteration)
        tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(data)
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
        torch.cuda.synchronize()
        before = e748.evaluate(tridiagonal, (vectors, values), indices)

        if iteration & 1:
            allocator_perturb(iteration)
            first_mode = "allocator_perturb"
        else:
            clear_l2_cache()
            first_mode = "clear_l2"
        repaired_first = sub._band16_repair_twisted512(
            vectors, values, gap=1.0e-4
        )
        torch.cuda.synchronize()
        after_first = e748.evaluate(
            tridiagonal, (repaired_first, values), indices
        )

        if iteration & 1:
            clear_l2_cache()
            second_mode = "clear_l2"
        else:
            allocator_perturb(iteration)
            second_mode = "allocator_perturb"
        repaired_second = sub._band16_repair_twisted512(
            vectors, values, gap=1.0e-4
        )
        torch.cuda.synchronize()
        after_second = e748.evaluate(
            tridiagonal, (repaired_second, values), indices
        )

        replayed_first = sub._e243_band32_sparse_wy_replay(
            repaired_first, reflectors
        )
        replayed_second = sub._e243_band32_sparse_wy_replay(
            repaired_second, reflectors
        )
        replay_first_check = e748.evaluate(
            data, (replayed_first, values), indices
        )
        replay_second_check = e748.evaluate(
            data, (replayed_second, values), indices
        )
        row = {
            "iteration": iteration,
            "pipeline_disturbance": mode,
            "before_repair": before,
            "first_repair_mode": first_mode,
            "after_first_repair": after_first,
            "second_repair_mode": second_mode,
            "after_second_repair": after_second,
            "repair_outputs_max_abs_difference": float(
                (repaired_first - repaired_second).abs().amax().item()
            ),
            "after_first_sparse_wy_replay": replay_first_check,
            "after_second_sparse_wy_replay": replay_second_check,
        }
        rows.append(row)
        print(
            f"stage {iteration:02d} pre={before['passed']} "
            f"pre_orth={before['orthogonality']['worst_residual']:.8f} "
            f"repair1={after_first['passed']} "
            f"r1_orth={after_first['orthogonality']['worst_residual']:.8f} "
            f"repair2={after_second['passed']} "
            f"r2_orth={after_second['orthogonality']['worst_residual']:.8f} "
            f"diff={row['repair_outputs_max_abs_difference']:.8f} "
            f"replay={replay_first_check['passed']}/"
            f"{replay_second_check['passed']}",
            flush=True,
        )
        del (
            tridiagonal,
            reflectors,
            vectors,
            values,
            workspace,
            repaired_first,
            repaired_second,
            replayed_first,
            replayed_second,
        )
        e748.watchdog(f"stage_{iteration}")

    result = {
        "experiment": "E748 band stage isolation",
        "submission_sha256": e748.EXPECTED_HASH,
        "environment": environment,
        "submission_modified": False,
        "declared_seed": declared,
        "rotation": e748.ROTATION,
        "band_count": len(indices),
        "target_global_row": 595,
        "target_band_local_row": indices.index(595),
        "rows": rows,
        "summary": {
            "before_repair": summarize(rows, "before_repair"),
            "first_repair": summarize(rows, "after_first_repair"),
            "second_repair": summarize(rows, "after_second_repair"),
            "first_replay": summarize(
                rows, "after_first_sparse_wy_replay"
            ),
            "second_replay": summarize(
                rows, "after_second_sparse_wy_replay"
            ),
            "repair_outputs_differ": sum(
                row["repair_outputs_max_abs_difference"] != 0.0
                for row in rows
            ),
        },
        "root_cause_anchor": (
            "submission.py::_band16_repair_twisted512 / "
            "_BAND16_REPAIR512_SOURCE (cluster8 adjacent-MGS repair)"
        ),
        "submission_sha256_at_finish": e748.source_hash(),
    }
    e748.watchdog("stage_finish")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
