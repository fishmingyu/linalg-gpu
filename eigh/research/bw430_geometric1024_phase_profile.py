"""Phase ledger for the current geometric1024 parent on the default queue."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def timed(function, repeats: int = 7) -> dict:
    for _ in range(2):
        output = function()
        del output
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
        samples.append(begin.elapsed_time(end))
        del output
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main() -> None:
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    batch, n, _ = data.shape
    rank, padded_rank = 352, 384
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    basis0 = eye[:, :, :rank].clone()
    original_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        basis1 = data @ (data @ basis0)
        torch.set_float32_matmul_precision("highest")
        basis_q = sub.cholesky_orthonormalize(
            basis1,
            passes=1,
            ridge=3.0e-6,
            final_ridge=1.0e-7,
            inverse_precision="high",
        )
        torch.set_float32_matmul_precision("high")
        basis2 = data @ (data @ basis_q)
        torch.set_float32_matmul_precision("highest")
        seed = torch.empty(
            (batch, n, padded_rank), device=data.device, dtype=torch.float32
        )
        seed[:, :, :rank] = basis2
        seed[:, :, rank:] = eye[:, :, rank:padded_rank]
        full_basis = sub.compact_wy_orthogonalize_1024x384(
            None,
            seed,
            complete=True,
            newton_steps=1,
            newton_precision="high",
            paired_replay=True,
        )
        basis = full_basis[:, :, :rank]
        complement = full_basis[:, :, rank:]
        projected = basis.mT @ data @ basis
        rotation, dominant_values = sub._e209_geometric_magnitude_split_n352(
            projected
        )
        dominant = basis @ rotation
        output = sub._merge_geometric352_output(
            complement, dominant, dominant_values
        )
        torch.cuda.synchronize()

        stages = {}
        torch.set_float32_matmul_precision("high")
        stages["first_a2_range"] = timed(lambda: data @ (data @ basis0))
        torch.set_float32_matmul_precision("highest")
        stages["cqr352"] = timed(
            lambda: sub.cholesky_orthonormalize(
                basis1,
                passes=1,
                ridge=3.0e-6,
                final_ridge=1.0e-7,
                inverse_precision="high",
            )
        )
        torch.set_float32_matmul_precision("high")
        stages["second_a2_range"] = timed(lambda: data @ (data @ basis_q))
        torch.set_float32_matmul_precision("highest")
        stages["compact_wy_complete"] = timed(
            lambda: sub.compact_wy_orthogonalize_1024x384(
                None,
                seed,
                complete=True,
                newton_steps=1,
                newton_precision="high",
                paired_replay=True,
            )
        )
        stages["project352"] = timed(lambda: basis.mT @ data @ basis)
        stages["owned352_leaf"] = timed(
            lambda: sub._e209_geometric_magnitude_split_n352(projected)
        )
        stages["dominant_backtransform"] = timed(lambda: basis @ rotation)
        stages["merge_and_sort"] = timed(
            lambda: sub._merge_geometric352_output(
                complement, dominant, dominant_values
            )
        )
        stages["complete_parent"] = timed(lambda: sub.custom_kernel(data))
    finally:
        torch.set_float32_matmul_precision(original_precision)

    result = {
        "device": torch.cuda.get_device_name(),
        "shape": list(data.shape),
        "seed": benchmark_input_seed(780007),
        "stages": stages,
        "isolated_stage_sum_ms": sum(
            value["median_ms"]
            for name, value in stages.items()
            if name != "complete_parent"
        ),
        "checker": check_implementation(data, output),
    }
    path = Path("results/bw430_geometric1024_phase_profile.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
