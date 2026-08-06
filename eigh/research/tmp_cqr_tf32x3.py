"""Research-only TF32x3 Gram variants for the n1024/n512 CQR path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import submission as sub


def _trsm256_rows64_source(warps: int) -> tuple[str, str]:
    name = f"research_right_trsm256_rows64_w{warps}"
    source = (
        sub._E084_TENSOR_TRSM256_SOURCE
        .replace("constexpr int ROWS = 32;", "constexpr int ROWS = 64;")
        .replace("constexpr int WARPS = 4;", f"constexpr int WARPS = {warps};")
        .replace("right_trsm256_wmma_tf32x1_w4", name)
        .replace("__launch_bounds__(512, 1)", f"__launch_bounds__({warps * 32}, 1)")
        .replace("(warp * 3 + 0)", "(warp * 5 + 0)")
        .replace("(warp * 3 + 1)", "(warp * 5 + 1)")
        .replace("(warp * 3 + 2)", "(warp * 5 + 2)")
    )
    source = source.replace(
        "  float* b1_hi = stage + (warp * 5 + 2) * TILE;",
        "  float* b1_hi = stage + (warp * 5 + 2) * TILE;\n"
        "  float* b2_hi = stage + (warp * 5 + 3) * TILE;\n"
        "  float* b3_hi = stage + (warp * 5 + 4) * TILE;",
    )
    source = source.replace(
        "        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n"
        "        a_hi[index] = wmma::__float_to_tf32(av);\n"
        "        b0_hi[index] = -wmma::__float_to_tf32(b0);\n"
        "        b1_hi[index] = -wmma::__float_to_tf32(b1);",
        "        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n"
        "        const float b2 = rhs[(panel + i) * ROWS + 32 + j];\n"
        "        const float b3 = rhs[(panel + i) * ROWS + 48 + j];\n"
        "        a_hi[index] = wmma::__float_to_tf32(av);\n"
        "        b0_hi[index] = -wmma::__float_to_tf32(b0);\n"
        "        b1_hi[index] = -wmma::__float_to_tf32(b1);\n"
        "        b2_hi[index] = -wmma::__float_to_tf32(b2);\n"
        "        b3_hi[index] = -wmma::__float_to_tf32(b3);",
    )
    source = source.replace(
        "      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;",
        "      wmma::fragment<wmma::accumulator, 16, 16, 8, float> "
        "c0, c1, c2, c3;",
    ).replace(
        "      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n"
        "                             ROWS, wmma::mem_row_major);",
        "      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n"
        "                             ROWS, wmma::mem_row_major);\n"
        "      wmma::load_matrix_sync(c2, rhs + output_column * ROWS + 32,\n"
        "                             ROWS, wmma::mem_row_major);\n"
        "      wmma::load_matrix_sync(c3, rhs + output_column * ROWS + 48,\n"
        "                             ROWS, wmma::mem_row_major);",
    )
    source = source.replace(
        "                       wmma::precision::tf32, wmma::row_major> b0h, b1h;",
        "                       wmma::precision::tf32, wmma::row_major> "
        "b0h, b1h, b2h, b3h;",
    ).replace(
        "        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n"
        "        wmma::mma_sync(c0, ah, b0h, c0);\n"
        "        wmma::mma_sync(c1, ah, b1h, c1);",
        "        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n"
        "        wmma::load_matrix_sync(b2h, b2_hi + k0 * 16, 16);\n"
        "        wmma::load_matrix_sync(b3h, b3_hi + k0 * 16, 16);\n"
        "        wmma::mma_sync(c0, ah, b0h, c0);\n"
        "        wmma::mma_sync(c1, ah, b1h, c1);\n"
        "        wmma::mma_sync(c2, ah, b2h, c2);\n"
        "        wmma::mma_sync(c3, ah, b3h, c3);",
    ).replace(
        "      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n"
        "                              c1, ROWS, wmma::mem_row_major);",
        "      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n"
        "                              c1, ROWS, wmma::mem_row_major);\n"
        "      wmma::store_matrix_sync(rhs + output_column * ROWS + 32,\n"
        "                              c2, ROWS, wmma::mem_row_major);\n"
        "      wmma::store_matrix_sync(rhs + output_column * ROWS + 48,\n"
        "                              c3, ROWS, wmma::mem_row_major);",
    )
    return source, name


@sub.memo(maxsize=None)
def _trsm256_rows64_kernel(warps: int):
    source, name = _trsm256_rows64_source(warps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def trsm256_rows64(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    source_rows: int,
    source_columns: int,
    row_offset: int,
    column_offset: int,
    rows: int,
    destination: torch.Tensor | None = None,
    destination_column_offset: int = 0,
    warps: int = 4,
) -> torch.Tensor:
    if destination is None:
        destination = torch.empty(
            (matrix.shape[0], rows, 256),
            device=matrix.device,
            dtype=matrix.dtype,
        )
    _trsm256_rows64_kernel(warps).launch(
        (matrix.shape[0], (rows + 63) // 64, 1),
        (warps * 32, 1, 1),
        (
            matrix,
            lower,
            destination,
            matrix.shape[0],
            source_rows,
            source_columns,
            row_offset,
            column_offset,
            rows,
            destination.shape[-1],
            destination_column_offset,
        ),
        shared_mem=(256 * 64 + warps * 5 * 256) * 4,
    )
    return destination[
        :, :, destination_column_offset : destination_column_offset + 256
    ]


@triton.jit
def _gram_tf32x3_kernel(
    matrix,
    gram,
    rows,
    rank: tl.constexpr,
    block_k: tl.constexpr,
    block_n: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    cols_m = tile_m * block_n + tl.arange(0, block_n)
    cols_n = tile_n * block_n + tl.arange(0, block_n)
    accumulator = tl.zeros((block_n, block_n), tl.float32)
    for start in tl.range(0, rows, block_k, num_stages=2):
        inner = start + tl.arange(0, block_k)
        left = tl.load(
            matrix + batch * rows * rank
            + inner[:, None] * rank + cols_m[None, :],
            mask=(inner[:, None] < rows) & (cols_m[None, :] < rank),
            other=0.0,
        )
        right = tl.load(
            matrix + batch * rows * rank
            + inner[:, None] * rank + cols_n[None, :],
            mask=(inner[:, None] < rows) & (cols_n[None, :] < rank),
            other=0.0,
        )
        accumulator += tl.dot(
            tl.trans(left), right, input_precision="tf32x3"
        )
    tl.store(
        gram + batch * rank * rank
        + cols_m[:, None] * rank + cols_n[None, :],
        accumulator,
        mask=(cols_m[:, None] < rank) & (cols_n[None, :] < rank),
    )


@torch.no_grad()
def gram_tf32x3(matrix: torch.Tensor) -> torch.Tensor:
    batch, rows, rank = matrix.shape
    output = torch.empty(
        (batch, rank, rank), device=matrix.device, dtype=torch.float32
    )
    _gram_tf32x3_kernel[
        (batch, triton.cdiv(rank, 32), triton.cdiv(rank, 32))
    ](
        matrix,
        output,
        rows,
        rank=rank,
        block_k=32,
        block_n=32,
        num_warps=4,
        num_stages=2,
    )
    return output


@torch.no_grad()
def cqr512_tf32x3(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    result = matrix
    for pass_index in range(passes):
        gram = gram_tf32x3(result)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = sub._e084_solve512(
            result, sub._e084_factor512(gram, pass_ridge)
        )
    return result


@torch.no_grad()
def cqr256_tf32x3(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    result = matrix
    for pass_index in range(passes):
        gram = gram_tf32x3(result)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        lower = sub._e084_potrf256_strided(
            gram,
            scale,
            leading_dimension=256,
            row_offset=0,
            column_offset=0,
            ridge=pass_ridge,
        )
        result = sub._e084_trsm256_tensor_strided(
            result,
            lower,
            source_rows=result.shape[1],
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=result.shape[1],
        )
    return result


@torch.no_grad()
def cqr512_tf32(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    """Use the library's fast TF32 Gram; keep POTRF/TRSM unchanged."""
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = sub._e084_solve512(
            result, sub._e084_factor512(gram, pass_ridge)
        )
    return result


@torch.no_grad()
def cqr256_tf32(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        lower = sub._e084_potrf256_strided(
            gram,
            scale,
            leading_dimension=256,
            row_offset=0,
            column_offset=0,
            ridge=pass_ridge,
        )
        result = sub._e084_trsm256_tensor_strided(
            result,
            lower,
            source_rows=result.shape[1],
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=result.shape[1],
        )
    return result


@torch.no_grad()
def dense1024_tf32_gram(
    data: torch.Tensor, *, child_single_checkpoint: bool = False
):
    child_reorth = 8 if child_single_checkpoint else 4
    return sub.dense512_manual_eigh(
        data,
        root_sign=6,
        root_range=6,
        root_reorth=3,
        child_sign=8,
        child_range=8,
        child_reorth=child_reorth,
        boundary=48,
        root_lanczos=3,
        child_lanczos=5,
        power_range=False,
        child_power_range=False,
        final_newton_steps=1,
        leaf_eigh_fn=sub._dense1024_leaf_eigh,
        root_orthogonalize_fn=cqr512_tf32,
        child_orthogonalize_fn=cqr256_tf32,
        root_lanczos_stats_fn=sub._e189_fused_n1024_lanczos3,
        child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
        root_low_precision_sign=True,
        child_low_precision_sign=True,
        root_asymmetric_high_iterations=1,
        root_asymmetric_direct_complement=False,
        root_asymmetric_normalize_high=True,
        child_asymmetric_high_iterations=0,
        child_asymmetric_direct_complement=True,
        child_asymmetric_normalize_high=False,
    )


def _selective_gram_cqr(rank: int, selected_calls: frozenset[int]):
    state = {"call": 0}

    @torch.no_grad()
    def orthogonalize(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
        call = state["call"]
        state["call"] += 1
        passes = int(kwargs.get("passes", 2))
        ridge = float(kwargs.get("ridge", 1.0e-5))
        final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
        result = matrix
        for pass_index in range(passes):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(
                "high" if call in selected_calls else "highest"
            )
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
            pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
            if rank == 512:
                result = sub._e084_solve512(
                    result, sub._e084_factor512(gram, pass_ridge)
                )
            else:
                scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
                lower = sub._e084_potrf256_strided(
                    gram,
                    scale,
                    leading_dimension=256,
                    row_offset=0,
                    column_offset=0,
                    ridge=pass_ridge,
                )
                result = sub._e084_trsm256_tensor_strided(
                    result,
                    lower,
                    source_rows=result.shape[1],
                    source_columns=256,
                    row_offset=0,
                    column_offset=0,
                    rows=result.shape[1],
                )
        return result

    return orthogonalize


@torch.no_grad()
def dense1024_selective_tf32_gram(
    data: torch.Tensor,
    *,
    child_single_checkpoint: bool = False,
    leaf_eigh_fn=None,
):
    child_reorth = 8 if child_single_checkpoint else 4
    child_selected = frozenset((1,)) if child_single_checkpoint else frozenset((1, 2))
    return sub.dense512_manual_eigh(
        data,
        root_sign=6,
        root_range=6,
        root_reorth=3,
        child_sign=8,
        child_range=8,
        child_reorth=child_reorth,
        boundary=48,
        root_lanczos=3,
        child_lanczos=5,
        power_range=False,
        child_power_range=False,
        final_newton_steps=1,
        leaf_eigh_fn=(
            sub._dense1024_leaf_eigh if leaf_eigh_fn is None else leaf_eigh_fn
        ),
        root_orthogonalize_fn=_selective_gram_cqr(512, frozenset((1, 2))),
        child_orthogonalize_fn=_selective_gram_cqr(256, child_selected),
        root_lanczos_stats_fn=sub._e189_fused_n1024_lanczos3,
        child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
        root_low_precision_sign=True,
        child_low_precision_sign=True,
        root_asymmetric_high_iterations=1,
        root_asymmetric_direct_complement=False,
        root_asymmetric_normalize_high=True,
        child_asymmetric_high_iterations=0,
        child_asymmetric_direct_complement=True,
        child_asymmetric_normalize_high=False,
    )
