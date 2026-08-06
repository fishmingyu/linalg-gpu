"""Replace slow PSD CQR repair with the resident n1024 compact-WY QR."""

from __future__ import annotations

import statistics

import torch
import triton

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def repair(tridiagonal, vectors, values, projection_passes: int):
    rank = 384
    outside = vectors[:, :, rank:]
    basis = torch.empty(
        (vectors.shape[0], 1024, rank), device=vectors.device
    )
    sub._e095_rademacher128_kernel[(triton.cdiv(basis.numel(), 256),)](
        basis, total=basis.numel(), num_warps=8, num_stages=1
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    for iteration in range(projection_passes):
        basis -= outside @ (outside.mT @ basis)
        basis = sub.compact_wy_orthogonalize_1024x384(
            None,
            basis.contiguous(),
            complete=False,
            newton_steps=2,
            newton_precision="highest",
            paired_replay=False,
        )
    local_values = (basis * (tridiagonal @ basis)).sum(1)
    local_values, order = local_values.sort(1)
    basis = basis.gather(2, order[:, None, :].expand(-1, 1024, -1))
    output_q = vectors.clone()
    output_l = values.clone()
    output_q[:, :, :rank] = basis
    output_l[:, :rank] = local_values
    torch.set_float32_matmul_precision(previous)
    return output_q, output_l


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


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
    for passes in (1, 2):
        fn = lambda p=passes: repair(tridiagonal, vectors, values, p)
        median, samples = timed(fn)
        q, l = fn()
        q = sparse_replay(q, reflectors)
        q = sub.dense_panel_backtransform(q, panels, precision="highest")
        eye = torch.eye(1024, device=matrix.device).expand(matrix.shape[0], -1, -1)
        q = 0.5 * q @ (3.0 * eye - q.mT @ q)
        l = (q * (matrix @ q)).sum(1)
        l, order = l.sort(1)
        q = q.gather(2, order[:, None, :].expand(-1, 1024, -1))
        print(
            f"passes={passes} repair_ms={median:.4f} samples={samples} "
            f"check={check_implementation(matrix, (q, l))}"
        )


if __name__ == "__main__":
    main()
