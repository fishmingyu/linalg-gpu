"""Find the smallest robust prefix complement repair for mixed n1024 PSD."""

from __future__ import annotations

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.e305_subspace_repair1024 import repair_range
from research.tmp_mixed1024_owned import mixed_labels


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    mixed = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    matrix = mixed[labels == ref._MIXED_PROFILES.index("psd")].contiguous()
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal, steps=30)
    for rank in (384,):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        repaired_q, repaired_l = repair_range(
            tridiagonal, vectors, values, 0, rank
        )
        end.record()
        end.synchronize()
        repaired_q = sparse_replay(repaired_q, reflectors)
        repaired_q = sub.dense_panel_backtransform(
            repaired_q, panels, precision="highest"
        )
        if rank == 384:
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            eye = torch.eye(1024, device=matrix.device).expand(
                matrix.shape[0], -1, -1
            )
            newton_q = 0.5 * repaired_q @ (
                3.0 * eye - repaired_q.mT @ repaired_q
            )
            newton_l = (newton_q * (matrix @ newton_q)).sum(1)
            newton_l, order = newton_l.sort(1)
            newton_q = newton_q.gather(
                2, order[:, None, :].expand(-1, 1024, -1)
            )
            torch.set_float32_matmul_precision(previous)
            print(
                "rank=384+newton "
                f"check={check_implementation(matrix, (newton_q, newton_l))}"
            )
        print(
            f"rank={rank} repair_ms={begin.elapsed_time(end):.4f} "
            f"check={check_implementation(matrix, (repaired_q, repaired_l))}"
        )


if __name__ == "__main__":
    main()
