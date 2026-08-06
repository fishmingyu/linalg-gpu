"""B200 WMMA/TF32x3 block solve experiment for E470 CQR352.

The production Gram, ridge, block packing, POTRF176, factor-panel TRSM176,
Schur update, and second POTRF176 are deliberately unchanged.  The only
candidate difference is the final tall solve:

* two 176-column right TRSMs use a WMMA TF32x3 trailing update;
* the coupling residual uses a Triton ``tl.dot(..., tf32x3)`` kernel;
* strided source/destination support avoids split/cat copies.

This is a research-only prototype.  It never patches ``submission.py`` on
disk and only enters parent/fuzz testing after a stable 0.5% isolated-CQR
gate and direct/parent checker pass on the declared input.
"""

from __future__ import annotations

import contextlib
import functools
import json
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CQR = sub._e470_geometric_cqr352
KERNEL_NAME = "bw446_right_trsm176_wmma_tf32x3_w4"


@functools.cache
def trsm176_x3_kernel():
    """Adapt the proven E318 tensor TRSM to eleven rank-16 panels."""
    source = sub._E084_TENSOR_TRSM256_SOURCE
    source = source.replace("constexpr int N = 256;", "constexpr int N = 176;")
    source = source.replace("right_trsm256_wmma_tf32x1_w4", KERNEL_NAME)
    source = source.replace(
        "float* a_hi = stage + (warp * 3 + 0) * TILE;\n"
        "  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n"
        "  float* b1_hi = stage + (warp * 3 + 2) * TILE;",
        "float* a_hi = stage + (warp * 6 + 0) * TILE;\n"
        "  float* a_lo = stage + (warp * 6 + 1) * TILE;\n"
        "  float* b0_hi = stage + (warp * 6 + 2) * TILE;\n"
        "  float* b0_lo = stage + (warp * 6 + 3) * TILE;\n"
        "  float* b1_hi = stage + (warp * 6 + 4) * TILE;\n"
        "  float* b1_lo = stage + (warp * 6 + 5) * TILE;",
    )
    source = source.replace(
        "a_hi[index] = wmma::__float_to_tf32(av);\n"
        "        b0_hi[index] = -wmma::__float_to_tf32(b0);\n"
        "        b1_hi[index] = -wmma::__float_to_tf32(b1);",
        "const float ah = wmma::__float_to_tf32(av);\n"
        "        const float b0h = wmma::__float_to_tf32(b0);\n"
        "        const float b1h = wmma::__float_to_tf32(b1);\n"
        "        a_hi[index] = ah;\n"
        "        a_lo[index] = wmma::__float_to_tf32(av - ah);\n"
        "        b0_hi[index] = -b0h;\n"
        "        b0_lo[index] = -wmma::__float_to_tf32(b0 - b0h);\n"
        "        b1_hi[index] = -b1h;\n"
        "        b1_lo[index] = -wmma::__float_to_tf32(b1 - b1h);",
    )
    source = source.replace(
        "wmma::precision::tf32, wmma::row_major> ah;\n"
        "        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n"
        "                       wmma::precision::tf32, wmma::row_major> b0h, b1h;\n"
        "        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n"
        "        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);\n"
        "        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n"
        "        wmma::mma_sync(c0, ah, b0h, c0);\n"
        "        wmma::mma_sync(c1, ah, b1h, c1);",
        "wmma::precision::tf32, wmma::row_major> ah, al;\n"
        "        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n"
        "                       wmma::precision::tf32, wmma::row_major> "
        "b0h, b0l, b1h, b1l;\n"
        "        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n"
        "        wmma::load_matrix_sync(al, a_lo + k0, 16);\n"
        "        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);\n"
        "        wmma::load_matrix_sync(b0l, b0_lo + k0 * 16, 16);\n"
        "        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n"
        "        wmma::load_matrix_sync(b1l, b1_lo + k0 * 16, 16);\n"
        "        wmma::mma_sync(c0, ah, b0h, c0);\n"
        "        wmma::mma_sync(c0, al, b0h, c0);\n"
        "        wmma::mma_sync(c0, ah, b0l, c0);\n"
        "        wmma::mma_sync(c1, ah, b1h, c1);\n"
        "        wmma::mma_sync(c1, al, b1h, c1);\n"
        "        wmma::mma_sync(c1, ah, b1l, c1);",
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, KERNEL_NAME), KERNEL_NAME
    )


def launch_trsm176_x3(
    source: torch.Tensor,
    lower: torch.Tensor,
    output: torch.Tensor,
    *,
    source_columns: int,
    source_column_offset: int,
    destination_columns: int,
    destination_column_offset: int,
) -> None:
    batch = source.shape[0]
    rows = output.shape[1]
    trsm176_x3_kernel().launch(
        (batch, triton.cdiv(rows, 32), 1),
        (128, 1, 1),
        (
            source,
            lower,
            output,
            batch,
            source.shape[1],
            source_columns,
            0,
            source_column_offset,
            rows,
            destination_columns,
            destination_column_offset,
        ),
        shared_mem=(176 * 32 + 4 * 6 * 256) * 4,
    )


@triton.jit
def coupling_residual_x3_kernel(
    source,
    left,
    coupling,
    residual,
    rows: tl.constexpr,
    source_stride: tl.constexpr,
    left_stride: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    batch = tl.program_id(0)
    row = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    column = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, 176, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            left
            + batch * rows * left_stride
            + row[:, None] * left_stride
            + k[None, :],
            mask=(row[:, None] < rows) & (k[None, :] < 176),
            other=0.0,
        )
        b = tl.load(
            coupling
            + batch * 176 * 176
            + column[:, None] * 176
            + k[None, :],
            mask=(column[:, None] < 176) & (k[None, :] < 176),
            other=0.0,
        )
        accumulator += tl.dot(a, tl.trans(b), input_precision="tf32x3")
    original = tl.load(
        source
        + batch * rows * source_stride
        + row[:, None] * source_stride
        + 176
        + column[None, :],
        mask=(row[:, None] < rows) & (column[None, :] < 176),
        other=0.0,
    )
    tl.store(
        residual + batch * rows * 176 + row[:, None] * 176 + column[None, :],
        original - accumulator,
        mask=(row[:, None] < rows) & (column[None, :] < 176),
    )


@torch.no_grad()
def block_solve_x3(
    matrix: torch.Tensor,
    lower00: torch.Tensor,
    lower10: torch.Tensor,
    lower11: torch.Tensor,
) -> torch.Tensor:
    batch, rows, _ = matrix.shape
    result = torch.empty_like(matrix)
    launch_trsm176_x3(
        matrix,
        lower00,
        result,
        source_columns=352,
        source_column_offset=0,
        destination_columns=352,
        destination_column_offset=0,
    )
    residual = torch.empty(
        (batch, rows, 176), device=matrix.device, dtype=matrix.dtype
    )
    coupling_residual_x3_kernel[
        (batch, triton.cdiv(rows, 64), triton.cdiv(176, 64))
    ](
        matrix,
        result,
        lower10,
        residual,
        rows=rows,
        source_stride=352,
        left_stride=352,
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=32,
        num_warps=8,
        num_stages=2,
    )
    launch_trsm176_x3(
        residual,
        lower11,
        result,
        source_columns=176,
        source_column_offset=0,
        destination_columns=352,
        destination_column_offset=176,
    )
    return result


@torch.no_grad()
def factor_blocks(matrix: torch.Tensor):
    """Run the byte-for-byte production E470 factor path."""
    batch = matrix.shape[0]
    gram = matrix.mT @ matrix
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    diagonal_scale = diagonal.mean(dim=-1)
    diagonal.add_(3.0e-6 * diagonal_scale[:, None])
    elements = 176 * 176
    packed = torch.empty(
        (3, batch, 176, 176), device=matrix.device, dtype=matrix.dtype
    )
    sub._e475_pack_geometric_gram_blocks_kernel[
        (batch, 3, triton.cdiv(elements, 4096))
    ](
        gram,
        packed,
        elements=elements,
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    gram00, gram10, gram11 = packed[0], packed[1], packed[2]
    lower00 = torch.empty_like(gram00)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (gram00, lower00, batch, 0.0),
        shared_mem=(176 * 176 + 1) * 4,
    )
    lower10 = torch.empty_like(gram10)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, 11, 1),
        (256, 1, 1),
        (gram10, lower00, lower10, batch, 176),
        shared_mem=176 * 16 * 4,
    )
    schur = torch.baddbmm(
        gram11, lower10, lower10.mT, beta=1.0, alpha=-1.0
    )
    lower11 = torch.empty_like(schur)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (schur, lower11, batch, 0.0),
        shared_mem=(176 * 176 + 1) * 4,
    )
    return gram, lower00, lower10, lower11


@torch.no_grad()
def assemble_full_lower(
    gram: torch.Tensor,
    lower00: torch.Tensor,
    lower10: torch.Tensor,
    lower11: torch.Tensor,
) -> torch.Tensor:
    elements = 176 * 176
    sub._e475_assemble_geometric_lower_kernel[
        (gram.shape[0], 3, triton.cdiv(elements, 4096))
    ](
        lower00,
        lower10,
        lower11,
        gram,
        elements=elements,
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return gram


@torch.no_grad()
def candidate_cqr(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.shape[-1] != 352:
        raise ValueError("geometric CQR requires rank 352")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _, lower00, lower10, lower11 = factor_blocks(matrix)
        return block_solve_x3(matrix, lower00, lower10, lower11)
    finally:
        torch.set_float32_matmul_precision(previous)


def event():
    return torch.cuda.Event(enable_timing=True)


def elapsed(function):
    clear_l2_cache()
    begin = event()
    end = event()
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(a, b, pairs: int):
    for _ in range(4):
        a()
        b()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", a), ("candidate", b))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "paired_delta_median_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
    }


def data_for(seed: int):
    return generate_input(
        60, 1024, 0, seed, "lapack_dense_geometric_spectrum"
    )


@torch.no_grad()
def checkpoint_input(data: torch.Tensor):
    eye = torch.eye(1024, device=data.device).expand(60, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return data @ (data @ eye[:, :, :352].clone())
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched():
    sub._e470_geometric_cqr352 = candidate_cqr
    try:
        yield
    finally:
        sub._e470_geometric_cqr352 = ORIGINAL_CQR


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def checks(data: torch.Tensor):
    with patched():
        parent_output = sub.custom_kernel(data)
        direct_output = sub._lowrank_geometric352_eigh(data)
    return {
        "parent": check_implementation(data, parent_output),
        "direct_before_certificate": check_implementation(data, direct_output),
    }


@torch.no_grad()
def main() -> None:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    checkpoint = checkpoint_input(actual)

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram, lower00, lower10, lower11 = factor_blocks(checkpoint)
        full_lower = assemble_full_lower(
            gram, lower00, lower10, lower11
        )
        production_solve = torch.linalg.solve_triangular(
            full_lower, checkpoint.mT, upper=False
        ).mT
        candidate_solve = block_solve_x3(
            checkpoint, lower00, lower10, lower11
        )
        torch.cuda.synchronize()
        solve_numerical = {
            "max_abs_difference": float(
                (candidate_solve - production_solve).abs().amax()
            ),
            "mean_abs_difference": float(
                (candidate_solve - production_solve).abs().mean()
            ),
            "relative_frobenius": float(
                torch.linalg.vector_norm(candidate_solve - production_solve)
                / torch.linalg.vector_norm(production_solve)
            ),
            "finite": bool(torch.isfinite(candidate_solve).all()),
        }
        isolated_solve = paired(
            lambda: torch.linalg.solve_triangular(
                full_lower, checkpoint.mT, upper=False
            ).mT,
            lambda: block_solve_x3(
                checkpoint, lower00, lower10, lower11
            ),
            40,
        )
    finally:
        torch.set_float32_matmul_precision(previous)

    production = ORIGINAL_CQR(checkpoint)
    candidate = candidate_cqr(checkpoint)
    identity = torch.eye(352, device=checkpoint.device)
    torch.cuda.synchronize()
    cqr_numerical = {
        "max_abs_difference": float((candidate - production).abs().amax()),
        "mean_abs_difference": float((candidate - production).abs().mean()),
        "production_orthogonality_max": float(
            (production.mT @ production - identity).abs().amax()
        ),
        "candidate_orthogonality_max": float(
            (candidate.mT @ candidate - identity).abs().amax()
        ),
        "projector_max_difference": float(
            (production @ production.mT - candidate @ candidate.mT)
            .abs()
            .amax()
        ),
        "finite": bool(torch.isfinite(candidate).all()),
    }
    isolated_cqr = paired(
        lambda: ORIGINAL_CQR(checkpoint), lambda: candidate_cqr(checkpoint), 40
    )
    stable = (
        isolated_cqr["improvement_fraction"] >= 0.005
        and isolated_cqr["paired_delta_median_ms"] < 0.0
        and isolated_cqr["faster_pairs"] >= 24
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": (
            "two strided WMMA TF32x3 TRSM176 kernels plus Triton "
            "TF32x3 coupling residual; production factor path unchanged"
        ),
        "fixed_factor_solve_numerical": solve_numerical,
        "isolated_fixed_factor_solve": isolated_solve,
        "cqr_numerical": cqr_numerical,
        "isolated_cqr": isolated_cqr,
        "parent_gate": (
            "CQR improvement >=0.5%, negative paired delta, >=24/40 wins, "
            "then declared actual direct+parent PASS"
        ),
        "submission_modified": False,
    }
    print("solve_numerical", solve_numerical, flush=True)
    print("isolated_solve", isolated_solve, flush=True)
    print("cqr_numerical", cqr_numerical, flush=True)
    print("isolated_cqr", isolated_cqr, flush=True)
    if not solve_numerical["finite"] or not cqr_numerical["finite"]:
        result["decision"] = "kill: non-finite numerical result"
    elif not stable:
        result["decision"] = "kill: stable isolated CQR gate failed"
    else:
        actual_checks = checks(actual)
        result["actual_checker"] = actual_checks
        actual_pass = (
            actual_checks["parent"][0]
            and actual_checks["direct_before_certificate"][0]
        )
        print("actual_checker", actual_checks, flush=True)
        if not actual_pass:
            result["decision"] = "kill: declared actual checker failure"
        else:
            result["parent_timing"] = paired(
                lambda: parent(actual, False),
                lambda: parent(actual, True),
                36,
            )
            result["rotations"] = []
            for global_seed in ROTATIONS:
                seed = _combine(DECLARED_SEED, global_seed)
                row = {
                    "global_seed": global_seed,
                    "combined_seed": seed,
                    **checks(data_for(seed)),
                }
                result["rotations"].append(row)
                print("rotation", global_seed, row, flush=True)
            result["known_fuzz"] = {
                "raw_seed": 99173,
                **checks(data_for(99173)),
            }
            all_checks = all(
                row["parent"][0] and row["direct_before_certificate"][0]
                for row in result["rotations"]
            ) and result["known_fuzz"]["parent"][0] and result[
                "known_fuzz"
            ]["direct_before_certificate"][0]
            result["decision"] = (
                "promote for integration audit"
                if all_checks
                else "kill: rotation/fuzz validation failure"
            )
            print("parent", result["parent_timing"], flush=True)
            print("raw99173", result["known_fuzz"], flush=True)
    path = ROOT / "results" / "bw446_e470_cqr352_wmma_x3_solve.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
