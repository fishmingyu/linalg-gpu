"""Block-176 CholeskyQR for the geometric1024 rank-352 range checkpoint.

The production checkpoint factors one 352x352 Gram matrix through generic
framework calls.  This prototype preserves the same block Cholesky algebra,
but maps both diagonal blocks to the owned 176 POTRF/TRSM kernels and leaves
the two dense coupling updates as GEMMs.
"""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e463_geometric352_combined import make_candidate
from utils import clear_l2_cache


@torch.no_grad()
def cqr352_block176(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1.0e-5,
    final_ridge: float = 1.0e-8,
    inverse_precision: str = "highest",
    gram_precision: str = "highest",
) -> torch.Tensor:
    if matrix.shape[-1] != 352 or passes != 1:
        return ORIGINAL_CQR(
            matrix,
            passes=passes,
            ridge=ridge,
            final_ridge=final_ridge,
            inverse_precision=inverse_precision,
            gram_precision=gram_precision,
        )

    batch, rows, _ = matrix.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)

    # Add the *global* ridge before splitting.  The two owned POTRF calls then
    # receive ridge=0, making this algebraically identical to a block factor of
    # the regularized full Gram matrix.
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    diagonal_scale = diagonal.mean(dim=-1)
    diagonal.add_(float(ridge) * diagonal_scale[:, None])

    gram00 = gram[:, :176, :176].contiguous()
    lower00 = torch.empty_like(gram00)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (gram00, lower00, batch, 0.0),
        shared_mem=(176 * 176 + 1) * 4,
    )

    gram10 = gram[:, 176:, :176].contiguous()
    lower10 = torch.empty_like(gram10)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, 11, 1),
        (256, 1, 1),
        (gram10, lower00, lower10, batch, 176),
        shared_mem=176 * 16 * 4,
    )

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    schur = torch.baddbmm(
        gram[:, 176:, 176:].contiguous(),
        lower10,
        lower10.mT,
        beta=1.0,
        alpha=-1.0,
    )
    torch.set_float32_matmul_precision(previous)
    lower11 = torch.empty_like(schur)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (schur, lower11, batch, 0.0),
        shared_mem=(176 * 176 + 1) * 4,
    )

    source0 = matrix[:, :, :176].contiguous()
    result0 = torch.empty_like(source0)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, (rows + 15) // 16, 1),
        (256, 1, 1),
        (source0, lower00, result0, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(inverse_precision)
    residual1 = torch.baddbmm(
        matrix[:, :, 176:].contiguous(),
        result0,
        lower10.mT,
        beta=1.0,
        alpha=-1.0,
    )
    torch.set_float32_matmul_precision(previous)
    result1 = torch.empty_like(residual1)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, (rows + 15) // 16, 1),
        (256, 1, 1),
        (residual1, lower11, result1, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return torch.cat((result0, result1), dim=-1)


ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352


@contextmanager
def patched(*, custom_cqr: bool, leaf_function=None):
    sub.cholesky_orthonormalize = (
        cqr352_block176 if custom_cqr else ORIGINAL_CQR
    )
    sub._e209_geometric_magnitude_split_n352 = (
        leaf_function if leaf_function is not None else ORIGINAL_LEAF
    )
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL_LEAF


def parent(data, *, custom_cqr=False, leaf_function=None):
    with patched(custom_cqr=custom_cqr, leaf_function=leaf_function):
        return sub.custom_kernel(data)


def elapsed(call, warmup=3, repeats=15):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = call()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


def paired(data, configurations, pairs=16):
    for configuration in configurations:
        parent(data, **configuration)
    torch.cuda.synchronize()
    samples = [[] for _ in configurations]
    for pair in range(pairs):
        order = range(len(configurations)) if pair % 2 == 0 else reversed(
            range(len(configurations))
        )
        for index in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            output = parent(data, **configurations[index])
            end.record()
            end.synchronize()
            samples[index].append(begin.elapsed_time(end))
            del output
    return [statistics.median(item) for item in samples], samples


@torch.no_grad()
def actual_checkpoint_input(data):
    batch, n, _ = data.shape
    basis = torch.eye(n, device=data.device).expand(batch, -1, -1)[
        :, :, :352
    ].clone()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    basis = data @ (data @ basis)
    torch.set_float32_matmul_precision(previous)
    return basis


@torch.no_grad()
def main():
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    checkpoint = actual_checkpoint_input(data)
    production = ORIGINAL_CQR(
        checkpoint,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-7,
        inverse_precision="high",
    )
    candidate = cqr352_block176(
        checkpoint,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-7,
        inverse_precision="high",
    )
    identity = torch.eye(352, device=data.device)
    print(
        "checkpoint "
        f"production_orth={(production.mT @ production - identity).abs().amax().item():.8g} "
        f"candidate_orth={(candidate.mT @ candidate - identity).abs().amax().item():.8g} "
        f"projector_diff={(production @ production.mT - candidate @ candidate.mT).abs().amax().item():.8g}",
        flush=True,
    )
    for name, function in (
        ("production", lambda: ORIGINAL_CQR(checkpoint, passes=1, ridge=3.0e-6,
                                             final_ridge=1.0e-7,
                                             inverse_precision="high")),
        ("block176", lambda: cqr352_block176(checkpoint, passes=1,
                                              ridge=3.0e-6,
                                              final_ridge=1.0e-7,
                                              inverse_precision="high")),
    ):
        median, samples = elapsed(function)
        print(f"checkpoint_timing {name} median={median:.6f} samples={samples}", flush=True)

    leaf23 = make_candidate(23, True)
    configurations = [
        {},
        {"custom_cqr": True},
        {"leaf_function": leaf23},
        {"custom_cqr": True, "leaf_function": leaf23},
    ]
    medians, samples = paired(data, configurations)
    for configuration, median, item in zip(configurations, medians, samples):
        output = parent(data, **configuration)
        print(
            f"parent config={configuration} median={median:.6f} samples={item} "
            f"check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
