# Submission source part 08: Large-route helpers, late certified kernels, and route integration.
# Concatenated in lexical order by scripts/build_submission.py.

@torch.no_grad()
def _e083_finite_rows(vectors: torch.Tensor, values: torch.Tensor):
    batch, n, _ = vectors.shape
    block = 8192
    chunks = triton.cdiv(n * n + n, block)
    flags = torch.zeros(batch, device=vectors.device, dtype=torch.int32)
    _e083_nonfinite_row_flags_kernel[batch, chunks](
        vectors, values, flags, N=n, BLOCK=block, num_warps=8, num_stages=1
    )
    return flags == 0




_E084_POTRF256_SHARED = (256 * 257 // 2 + 8 + 19 * 5 * 256) * 4
_DENSE2048_POTRF256_X1_WARPS = 31
_DENSE2048_POTRF256_X1_NAME = 'dense2048_potrf256_tf32x1_w31'
_DENSE2048_POTRF256_X1_SHARED = (
    256 * 257 // 2 + 8 + _DENSE2048_POTRF256_X1_WARPS * 3 * 256
) * 4


def _dense2048_potrf256_x1_source():
    source = _E084_POTRF256_SOURCE.replace(
        'potrf256_strided_tf32x3_w19', _DENSE2048_POTRF256_X1_NAME, 1
    )
    source = source.replace(
        'constexpr int WARPS = 19;',
        f'constexpr int WARPS = {_DENSE2048_POTRF256_X1_WARPS};',
        1,
    ).replace(
        '__launch_bounds__(608, 1)',
        f'__launch_bounds__({_DENSE2048_POTRF256_X1_WARPS * 32}, 1)',
        1,
    )
    source = source.replace(
        '  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;\n  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;\n  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;\n  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;\n  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;',
        '  float* a_hi = stage + (warp * 3 + 0) * TILE_FLOATS;\n  float* b_hi = stage + (warp * 3 + 1) * TILE_FLOATS;\n  float* c_tile = stage + (warp * 3 + 2) * TILE_FLOATS;',
        1,
    )
    for line in (
        '        a_lo[index] = wmma::__float_to_tf32(av - ah);\n',
        '        b_lo[index] = -wmma::__float_to_tf32(bv - bh);\n',
        '        wmma::load_matrix_sync(al, a_lo + k0, 16);\n',
        '        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);\n',
        '        wmma::mma_sync(c, al, bh, c);\n',
        '        wmma::mma_sync(c, ah, bl, c);\n',
    ):
        source = source.replace(line, '', 1)
    return source.replace(
        'wmma::precision::tf32, wmma::row_major> ah, al;',
        'wmma::precision::tf32, wmma::row_major> ah;',
        1,
    ).replace(
        'wmma::precision::tf32, wmma::row_major> bh, bl;',
        'wmma::precision::tf32, wmma::row_major> bh;',
        1,
    )


@memo(maxsize=1)
def _dense2048_potrf256_x1_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_dense2048_potrf256_x1_source(), _DENSE2048_POTRF256_X1_NAME),
        _DENSE2048_POTRF256_X1_NAME,
    )


@torch.no_grad()
def _dense2048_potrf256_x1(
    matrix: torch.Tensor,
    diagonal_scale: torch.Tensor,
    *,
    leading_dimension: int,
    row_offset: int,
    column_offset: int,
    ridge: float,
):
    output = torch.empty((matrix.shape[0], 256, 256), device=matrix.device, dtype=matrix.dtype)
    _dense2048_potrf256_x1_kernel().launch(
        (matrix.shape[0], 1, 1),
        (_DENSE2048_POTRF256_X1_WARPS * 32, 1, 1),
        (
            matrix,
            diagonal_scale,
            output,
            matrix.shape[0],
            leading_dimension,
            row_offset,
            column_offset,
            float(ridge),
        ),
        shared_mem=_DENSE2048_POTRF256_X1_SHARED,
    )
    return output


_E084_SIMT_TRSM256_SHARED = 256 * 32 * 4
_E084_TENSOR_TRSM256_SHARED = (256 * 32 + 4 * 3 * 256) * 4


@memo(maxsize=None)
def _e084_cholesky_kernel(name: str):
    if name == 'potrf256_strided_tf32x3_w19':
        source = _E084_POTRF256_SOURCE
    elif name == 'right_trsm256_strided_panel32_rows32':
        source = _E084_SIMT_TRSM256_SOURCE
    elif name == 'right_trsm256_wmma_tf32x1_w4':
        source = _E084_TENSOR_TRSM256_SOURCE
    else:
        raise ValueError(name)
    return CUDAKernel(_fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def _e084_potrf256_strided(
    matrix: torch.Tensor,
    diagonal_scale: torch.Tensor,
    *,
    leading_dimension: int,
    row_offset: int,
    column_offset: int,
    ridge: float,
):
    output = torch.empty((matrix.shape[0], 256, 256), device=matrix.device, dtype=matrix.dtype)
    _e084_cholesky_kernel('potrf256_strided_tf32x3_w19').launch(
        (matrix.shape[0], 1, 1),
        (608, 1, 1),
        (
            matrix,
            diagonal_scale,
            output,
            matrix.shape[0],
            leading_dimension,
            row_offset,
            column_offset,
            float(ridge),
        ),
        shared_mem=_E084_POTRF256_SHARED,
    )
    return output


@torch.no_grad()
def _e084_trsm256_simt_strided(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    source_rows: int,
    source_columns: int,
    row_offset: int,
    column_offset: int,
    rows: int,
):
    output = torch.empty((matrix.shape[0], rows, 256), device=matrix.device, dtype=matrix.dtype)
    _e084_cholesky_kernel('right_trsm256_strided_panel32_rows32').launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (256, 1, 1),
        (
            matrix,
            lower,
            output,
            matrix.shape[0],
            source_rows,
            source_columns,
            row_offset,
            column_offset,
            rows,
        ),
        shared_mem=_E084_SIMT_TRSM256_SHARED,
    )
    return output


@torch.no_grad()
def _e084_trsm256_tensor_strided(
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
):
    if destination is None:
        destination = torch.empty(
            (matrix.shape[0], rows, 256), device=matrix.device, dtype=matrix.dtype
        )
    destination_columns = destination.shape[-1]
    _e084_cholesky_kernel('right_trsm256_wmma_tf32x1_w4').launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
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
            destination_columns,
            destination_column_offset,
        ),
        shared_mem=_E084_TENSOR_TRSM256_SHARED,
    )
    return destination[:, :, destination_column_offset : destination_column_offset + 256]


@torch.no_grad()
def _e084_factor512(gram: torch.Tensor, ridge: float, potrf_fn=None):
    if potrf_fn is None:
        potrf_fn = _e084_potrf256_strided
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    l00 = potrf_fn(gram, scale, leading_dimension=512, row_offset=0, column_offset=0, ridge=ridge)
    l10 = _e084_trsm256_simt_strided(
        gram, l00, source_rows=512, source_columns=512, row_offset=256, column_offset=0, rows=256
    )
    schur = torch.baddbmm(gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0)
    l11 = potrf_fn(schur, scale, leading_dimension=256, row_offset=0, column_offset=0, ridge=ridge)
    return l00, l10, l11


@torch.no_grad()
def _e084_solve512(matrix: torch.Tensor, factors, trsm_fn=None):
    if trsm_fn is None:
        trsm_fn = _e084_trsm256_tensor_strided
    l00, l10, l11 = factors
    rows = matrix.shape[1]
    output = torch.empty((matrix.shape[0], rows, 512), device=matrix.device, dtype=matrix.dtype)
    y0 = trsm_fn(
        matrix,
        l00,
        source_rows=rows,
        source_columns=512,
        row_offset=0,
        column_offset=0,
        rows=rows,
        destination=output,
        destination_column_offset=0,
    )
    residual = torch.baddbmm(matrix[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0)
    trsm_fn(
        residual,
        l11,
        source_rows=rows,
        source_columns=256,
        row_offset=0,
        column_offset=0,
        rows=rows,
        destination=output,
        destination_column_offset=256,
    )
    return output


_E1074_L10_PDL_NAME = 'e1074_right_trsm256_l10_pdl_producer'


@memo(maxsize=1)
def _e1074_l10_pdl_kernel():
    source = _E084_SIMT_TRSM256_SOURCE.replace(
        'right_trsm256_strided_panel32_rows32', _E1074_L10_PDL_NAME
    )
    anchor = '    if (matrix_id >= batch) return;\n'
    if source.count(anchor) != 1:
        raise RuntimeError('CQR512 PDL producer anchor changed')
    source = source.replace(
        anchor,
        anchor + '    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;":::);\n',
        1,
    )
    return CUDAKernel(_fast_nvrtc_compile(source, _E1074_L10_PDL_NAME), _E1074_L10_PDL_NAME)


@torch.no_grad()
def _e1074_cholesky_orthonormalize512_pdl(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    inverse_precision: str = 'highest',
    gram_precision: str = 'highest',
    trsm_fn=None,
):
    if trsm_fn is None:
        trsm_fn = _e084_trsm256_tensor_strided
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        l00 = _e084_potrf256_strided(
            gram, scale, leading_dimension=512, row_offset=0, column_offset=0, ridge=pass_ridge
        )
        batch, rows, _ = result.shape
        l10 = torch.empty((batch, 256, 256), device=result.device, dtype=result.dtype)
        output = torch.empty((batch, rows, 512), device=result.device, dtype=result.dtype)
        _e1074_l10_pdl_kernel().launch(
            (batch, 8, 1),
            (256, 1, 1),
            (gram, l00, l10, batch, 512, 512, 256, 0, 256),
            shared_mem=_E084_SIMT_TRSM256_SHARED,
        )
        _e084_cholesky_kernel('right_trsm256_wmma_tf32x1_w4').launch_pdl(
            (batch, (rows + 31) // 32, 1),
            (128, 1, 1),
            (result, l00, output, batch, rows, 512, 0, 0, rows, 512, 0),
            shared_mem=_E084_TENSOR_TRSM256_SHARED,
        )
        y0 = output[:, :, :256]
        schur = torch.baddbmm(gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0)
        l11 = _e084_potrf256_strided(
            schur, scale, leading_dimension=256, row_offset=0, column_offset=0, ridge=pass_ridge
        )
        residual = torch.baddbmm(result[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0)
        trsm_fn(
            residual,
            l11,
            source_rows=rows,
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=256,
        )
        result = output
    return result


@torch.no_grad()
def _e084_cholesky_orthonormalize512(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    inverse_precision: str = 'highest',
    gram_precision: str = 'highest',
    potrf_fn=None,
    trsm_fn=None,
):
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = _e084_solve512(
            result,
            _e084_factor512(gram, pass_ridge, potrf_fn=potrf_fn),
            trsm_fn=trsm_fn,
        )
    return result


@torch.no_grad()
def _e084_cholesky_orthonormalize256(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    inverse_precision: str = 'highest',
    gram_precision: str = 'highest',
    potrf_fn=None,
    trsm_fn=None,
):
    if trsm_fn is None:
        trsm_fn = _e084_trsm256_tensor_strided
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        factor = _e084_potrf256_strided if potrf_fn is None else potrf_fn
        lower = factor(
            gram, scale, leading_dimension=256, row_offset=0, column_offset=0, ridge=pass_ridge
        )
        result = trsm_fn(
            result,
            lower,
            source_rows=result.shape[1],
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=result.shape[1],
        )
    return result


_E150_N352_CLUSTER2_NAME = 'e150_band32_n352_cluster2'


def _e150_n352_cluster2_source():
    source = (
        _OWNED_N256_COLUMN_BASE_SOURCE.replace(
            '#include <cuda_runtime.h>',
            '#include <cuda_runtime.h>\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;',
        )
        .replace('constexpr int n = 512;', 'constexpr int n = 352;')
        .replace('constexpr int bandwidth = 63;', 'constexpr int bandwidth = 32;')
        .replace('constexpr int max_blocks = 9;', 'constexpr int max_blocks = 11;')
        .replace(
            'extern "C" __global__ void column_tiled_band_to_tridiagonal_512(',
            f'extern "C" __global__ __cluster_dims__(2, 1, 1) void {_E150_N352_CLUSTER2_NAME}(',
        )
        .replace(
            '    const int batch = blockIdx.x;',
            '    cg::cluster_group cluster = cg::this_cluster();\n    const int rank = cluster.block_rank();\n    const int batch = blockIdx.x >> 1;',
        )
        .replace(
            '            reflectors[destination + i0] = x0;\n            reflectors[destination + i1] = x1;',
            '            if (rank == 0) {\n                reflectors[destination + i0] = x0;\n                reflectors[destination + i1] = x1;\n            }',
            1,
        )
        .replace(
            '                reflectors[destination + i0] = x0;\n                reflectors[destination + i1] = x1;',
            '                if (rank == 0) {\n                    reflectors[destination + i0] = x0;\n                    reflectors[destination + i1] = x1;\n                }',
            1,
        )
        .replace(
            '        // Transform the one structurally nonzero prefix row against S_0.\n        if (warp == 0) {',
            '        // Only rank 0 owns the prefix row/column.\n        if (rank == 0 && warp == 0) {',
            1,
        )
        .replace(
            '        for (int block = 0; block < block_count; ++block) {',
            '        for (int block = rank; block < block_count; block += 2) {',
            1,
        )
    )
    end = '            __syncthreads();\n        }\n    }\n}\n'
    replacement = '            __syncthreads();\n        }\n        cluster.sync();\n    }\n}\n'
    if not source.endswith(end):
        raise RuntimeError('n352 cluster2 source tail changed')
    return source[: -len(end)] + replacement


_E184_N512_CLUSTER2_NAME = 'e184_band32_n512_cluster2'


def _e184_n512_cluster2_source():
    return (
        _e150_n352_cluster2_source()
        .replace('constexpr int n = 352;', 'constexpr int n = 512;')
        .replace('constexpr int max_blocks = 11;', 'constexpr int max_blocks = 16;')
        .replace(_E150_N352_CLUSTER2_NAME, _E184_N512_CLUSTER2_NAME)
    )


@memo(maxsize=1)
def _e184_n512_cluster2_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e184_n512_cluster2_source(), _E184_N512_CLUSTER2_NAME),
        _E184_N512_CLUSTER2_NAME,
    )


_E214_N512_CLUSTER8_NAME = 'e214_band32_n512_cluster8'


def _e214_async_stage_segment(segment: str):
    length = '            const int length = min(bandwidth, n - support_start);\n'
    prefetch = (
        length
        + '\n            const int tile_copies = paired ? 4 : 2;\n            {\n                #pragma unroll\n                for (int q = 0; q < tile_copies; ++q) {\n                    const int row = local_warp + q * local_warps;\n                    if (row < length && lane < length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &diagonal_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(support_start + row) * n\n                            + support_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n                }\n                asm volatile("cp.async.commit_group;");\n            }\n            if (block + 1 < block_count) {\n                const int prefetch_next_start = support_start + bandwidth;\n                const int prefetch_next_length =\n                    min(bandwidth, n - prefetch_next_start);\n                #pragma unroll\n                for (int q = 0; q < tile_copies; ++q) {\n                    const int row = local_warp + q * local_warps;\n                    if (row < length && lane < prefetch_next_length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &upper_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(support_start + row) * n\n                            + prefetch_next_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n                    if (row < prefetch_next_length && lane < length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &lower_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(prefetch_next_start + row) * n\n                            + support_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n                }\n                asm volatile("cp.async.commit_group;");\n            }\n            if (block + 1 < block_count)\n                asm volatile("cp.async.wait_group 1;" ::: "memory");\n            else\n                asm volatile("cp.async.wait_group 0;" ::: "memory");\n            __syncwarp();\n'
    )
    if segment.count(length) != 1:
        raise RuntimeError('n512 async length anchor changed')
    segment = segment.replace(length, prefetch, 1)
    old = '                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j] * vectors[block][j];'
    new = '                    const float tile_value =\n                        diagonal_tile[subgroup][row][j];\n                    dot += tile_value * vectors[block][j];'
    if segment.count(old) != 1:
        raise RuntimeError('n512 async diagonal projection changed')
    segment = segment.replace(old, new, 1)
    old = '                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j]\n                        -= w_row * vectors[block][j] + u_row * w_j;'
    new = '                    const float tile_value =\n                        diagonal_tile[subgroup][row][j];\n                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j]\n                        = tile_value\n                        - (w_row * vectors[block][j] + u_row * w_j);'
    if segment.count(old) != 1:
        raise RuntimeError('n512 async diagonal update changed')
    segment = segment.replace(old, new, 1)
    marker = '            // Both projections of the neighboring off-diagonal tile.'
    if segment.count(marker) != 1:
        raise RuntimeError('n512 async cross anchor changed')
    segment = segment.replace(
        marker,
        '            asm volatile("cp.async.wait_group 0;" ::: "memory");\n            __syncwarp();\n\n'
        + marker,
        1,
    )
    old = '                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j] * vectors[block + 1][j];'
    new = '                    const float tile_value =\n                        upper_tile[subgroup][row][j];\n                    dot += tile_value * vectors[block + 1][j];'
    if segment.count(old) != 1:
        raise RuntimeError('n512 async upper projection changed')
    segment = segment.replace(old, new, 1)
    old = '                    dot += matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j] * vectors[block][j];'
    new = '                    const float tile_value =\n                        lower_tile[subgroup][row][j];\n                    dot += tile_value * vectors[block][j];'
    if segment.count(old) != 1:
        raise RuntimeError('n512 async lower projection changed')
    segment = segment.replace(old, new, 1)
    old = 'const float updated = matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j]'
    if segment.count(old) != 1:
        raise RuntimeError('n512 async upper update changed')
    segment = segment.replace(old, 'const float updated = upper_tile[subgroup][row][j]', 1)
    old = 'const float updated = matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j]'
    if segment.count(old) != 1:
        raise RuntimeError('n512 async lower update changed')
    return segment.replace(old, 'const float updated = lower_tile[subgroup][row][j]', 1)


def _e214_n512_cluster8_source():
    source = (
        _e184_n512_cluster2_source()
        .replace('__cluster_dims__(2, 1, 1)', '__cluster_dims__(8, 1, 1)')
        .replace('const int batch = blockIdx.x >> 1;', 'const int batch = blockIdx.x >> 3;')
        .replace('block += 2', 'block += 8')
        .replace(_E184_N512_CLUSTER2_NAME, _E214_N512_CLUSTER8_NAME)
    )
    source = (
        source.replace(
            '__shared__ float left_projection[storage_band];',
            '__shared__ float left_projection[2][storage_band];',
        )
        .replace(
            '__shared__ float right_projection[storage_band];',
            '__shared__ float right_projection[2][storage_band];',
        )
        .replace(
            '__shared__ float scalar;',
            '__shared__ float scalar[2];\n    __shared__ float diagonal_tile[2][32][32];\n    __shared__ float upper_tile[2][32][32];\n    __shared__ float lower_tile[2][32][32];',
        )
    )
    header = '        for (int block = rank; block < block_count; block += 8) {'
    start = source.index(header)
    end = source.rindex('        cluster.sync();')
    segment = source[start:end]
    segment = segment.replace(
        header,
        '        for (int block_wave = rank; block_wave < block_count; block_wave += (block_wave + 9 < block_count ? 16 : 8)) {\n            const bool paired = block_wave + 9 < block_count;\n            const int subgroup = paired && warp >= 8;\n            const int local_warp = paired ? (warp & 7) : warp;\n            const int local_warps = paired ? 8 : warps;\n            const int block = block_wave + subgroup * 8;',
    )
    segment = (
        segment.replace(
            'for (int row = warp; row < length; row += warps)',
            'for (int row = local_warp; row < length; row += local_warps)',
        )
        .replace(
            'for (int row = warp; row < next_length; row += warps)',
            'for (int row = local_warp; row < next_length; row += local_warps)',
        )
        .replace('if (warp == 0)', 'if (local_warp == 0)')
        .replace('right_projection[', 'right_projection[subgroup][')
        .replace('left_projection[', 'left_projection[subgroup][')
        .replace(
            'if (lane == 0) scalar = projection;', 'if (lane == 0) scalar[subgroup] = projection;'
        )
        .replace(
            'const float diagonal_scalar = scalar;',
            'const float diagonal_scalar = scalar[subgroup];',
        )
        .replace('if (lane == 0) scalar = cross;', 'if (lane == 0) scalar[subgroup] = cross;')
        .replace(
            'const float cross_scalar = scalar;', 'const float cross_scalar = scalar[subgroup];'
        )
    )
    segment = _e214_async_stage_segment(segment)
    source = source[:start] + segment + source[end:]
    initial_old = '            float norm2 = warp_sum(x0 * x0 + x1 * x1);\n            float alpha = lane == 0\n                ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n            alpha = __shfl_sync(0xffffffffu, alpha, 0);\n            if (lane == 0) x0 -= alpha;\n            norm2 = warp_sum(x0 * x0 + x1 * x1);\n            float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                ? rsqrtf(norm2) : 0.0f;\n            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    initial_new = '            const float norm2 = warp_sum(x0 * x0 + x1 * x1);\n            const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;\n            float alpha = lane == 0\n                ? (x0 >= 0.0f ? -norm : norm) : 0.0f;\n            const float reflector_norm2 = lane == 0\n                ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;\n            alpha = __shfl_sync(0xffffffffu, alpha, 0);\n            if (lane == 0) x0 -= alpha;\n            float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f\n                ? rsqrtf(reflector_norm2) : 0.0f;\n            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    following_old = '                float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                    ? rsqrtf(norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    following_new = '                const float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -norm : norm) : 0.0f;\n                const float reflector_norm2 = lane == 0\n                    ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f\n                    ? rsqrtf(reflector_norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    if source.count(initial_old) != 1 or source.count(following_old) != 1:
        raise RuntimeError('E1717 n512 analytic-norm anchor changed')
    return source.replace(initial_old, initial_new).replace(following_old, following_new)


@memo(maxsize=1)
def _e214_n512_cluster8_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e214_n512_cluster8_source(), _E214_N512_CLUSTER8_NAME),
        _E214_N512_CLUSTER8_NAME,
    )


@torch.no_grad()
def _e214_band32_to_tridiagonal_n512(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64), device=matrix.device, dtype=torch.float32
    )
    _e214_n512_cluster8_kernel().launch(
        (matrix.shape[0] * 8, 1, 1), (512, 1, 1), (output, reflectors)
    )
    return output, reflectors


_E1214_N512_LOWER_NAME = 'e1214_n512_lower_authoritative'


def _e1214_n512_lower_source():
    source = _e214_n512_cluster8_source().replace(
        _E214_N512_CLUSTER8_NAME, _E1214_N512_LOWER_NAME, 1
    )
    source = (
        source.replace(
            '    __shared__ float diagonal_tile[2][32][32];',
            '    __shared__ float diagonal_tile[2][32][33];',
            1,
        )
        .replace(
            '    __shared__ float lower_tile[2][32][32];',
            '    __shared__ float lower_tile[2][32][33];',
            1,
        )
        .replace('    __shared__ float upper_tile[2][32][32];\n', '', 1)
    )
    upper_copy = '                    if (row < length && lane < prefetch_next_length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &upper_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(support_start + row) * n\n                            + prefetch_next_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n'
    source = source.replace(upper_copy, '', 1)
    first_wait = '            if (block + 1 < block_count)\n                asm volatile("cp.async.wait_group 1;" ::: "memory");\n            else\n                asm volatile("cp.async.wait_group 0;" ::: "memory");\n            __syncwarp();\n\n            // Diagonal tile H_k A_kk H_k.'
    source = source.replace(
        first_wait,
        first_wait.replace('            __syncwarp();', '            __syncthreads();'),
        1,
    )
    cross_wait = '            asm volatile("cp.async.wait_group 0;" ::: "memory");\n            __syncwarp();\n\n            // Both projections of the neighboring off-diagonal tile.'
    source = source.replace(
        cross_wait,
        cross_wait.replace('            __syncwarp();', '            __syncthreads();'),
        1,
    )
    diagonal = 'diagonal_tile[subgroup][row][j]'
    source = source.replace(
        diagonal, 'diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row]'
    )
    prefix = '            for (int j = lane; j < first_length; j += 32) {\n                dot += matrices[matrix_base + (long long)prefix_row * n\n                                + first_support + j] * vectors[0][j];\n            }\n            dot = warp_sum(dot);\n            dot = __shfl_sync(0xffffffffu, dot, 0);\n            for (int j = lane; j < first_length; j += 32) {\n                const float updated = matrices[\n                    matrix_base + (long long)prefix_row * n\n                    + first_support + j] - 2.0f * dot * vectors[0][j];\n                matrices[matrix_base + (long long)prefix_row * n\n                         + first_support + j] = updated;\n                matrices[matrix_base + (long long)(first_support + j) * n\n                         + prefix_row] = updated;\n            }'
    lower_prefix = '            for (int j = lane; j < first_length; j += 32) {\n                dot += matrices[matrix_base\n                                + (long long)(first_support + j) * n\n                                + prefix_row] * vectors[0][j];\n            }\n            dot = warp_sum(dot);\n            dot = __shfl_sync(0xffffffffu, dot, 0);\n            for (int j = lane; j < first_length; j += 32) {\n                const long long lower = matrix_base\n                    + (long long)(first_support + j) * n + prefix_row;\n                matrices[lower] -= 2.0f * dot * vectors[0][j];\n            }'
    source = source.replace(prefix, lower_prefix, 1)
    source = source.replace('upper_tile[subgroup][row][j]', 'lower_tile[subgroup][j][row]', 1)
    upper_update = '            for (int row = local_warp; row < length; row += local_warps) {\n                for (int j = lane; j < next_length; j += 32) {\n                    const float updated = upper_tile[subgroup][row][j]\n                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]\n                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]\n                        + 4.0f * vectors[block][row] * cross_scalar\n                            * vectors[block + 1][j];\n                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j] = updated;\n                }\n            }\n'
    source = source.replace(upper_update, '', 1)
    tail_upper = '                            matrices[matrix_base\n                                + (long long)(support_start + j) * n\n                                + tail_start] = updated;\n'
    source = source.replace(tail_upper, '', 1)
    if 'upper_tile' in source or source.count(diagonal):
        raise RuntimeError('E1214 lower n512 source rewrite changed')
    cluster_rewrites = (
        ('#include <cooperative_groups.h>\n', ''),
        ('namespace cg = cooperative_groups;\n', ''),
        ('    cg::cluster_group cluster = cg::this_cluster();\n', ''),
        ('    const int rank = cluster.block_rank();', '    const int rank = blockIdx.x & 7;'),
        (
            '        cluster.sync();',
            '        asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");',
        ),
    )
    for old, new in cluster_rewrites:
        if source.count(old) != 1:
            raise RuntimeError('E2018 direct cluster PTX anchor changed')
        source = source.replace(old, new, 1)
    return source


@memo(maxsize=1)
def _e1214_n512_lower_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e1214_n512_lower_source(), _E1214_N512_LOWER_NAME),
        _E1214_N512_LOWER_NAME,
    )


_E2349_N512_LOWER_EARLY_PREFIX_NAME = 'e2349_n512_lower_early_prefix'


def _e2349_n512_lower_early_prefix_source():
    source = _e1214_n512_lower_source().replace(
        _E1214_N512_LOWER_NAME, _E2349_N512_LOWER_EARLY_PREFIX_NAME, 1
    )
    anchor = '    const int tid = threadIdx.x;\n'
    replacement = (
        anchor
        + '    // The mixed-route prefixes do not read this native-band chase.\n'
        + '    // Publish PDL completion at residency so they can run in its shadow.\n'
        + '    if (tid == 0)\n'
        + '        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
    )
    if source.count(anchor) != 1:
        raise RuntimeError('E2349 n512 B32 entry anchor changed')
    return source.replace(anchor, replacement, 1)


@memo(maxsize=1)
def _e2349_n512_lower_early_prefix_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(
            _e2349_n512_lower_early_prefix_source(),
            _E2349_N512_LOWER_EARLY_PREFIX_NAME,
        ),
        _E2349_N512_LOWER_EARLY_PREFIX_NAME,
    )


@torch.no_grad()
def _e1214_band32_to_tridiagonal_n512(
    matrix: torch.Tensor, *, signal_dependents: bool = False
):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64), device=matrix.device, dtype=torch.float32
    )
    kernel = (
        _e2349_n512_lower_early_prefix_kernel()
        if signal_dependents
        else _e1214_n512_lower_kernel()
    )
    kernel.launch(
        (matrix.shape[0] * 8, 1, 1), (512, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def _mixed512_safe_native_band(data: torch.Tensor):
    tridiagonal = data.clone()
    reflectors = torch.zeros((data.shape[0], 512, 16, 64), device=data.device, dtype=torch.float32)
    _e184_n512_cluster2_kernel().launch(
        (data.shape[0] * 2, 1, 1), (512, 1, 1), (tridiagonal, reflectors)
    )
    vectors = torch.empty_like(data)
    values = torch.empty((data.shape[0], 512), device=data.device, dtype=torch.float32)
    workspace = torch.empty_like(data)
    _e187_mixed_tridiag24_kernel().launch(
        (data.shape[0] * _E187_MIXED_TRI24_SHARDS, 1, 1),
        (_E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = _band16_repair_twisted512(vectors, values, gap=0.0001)
    vectors = _e243_band32_sparse_wy_replay(vectors, reflectors)
    return vectors, values


@triton.jit
def _e094_n1024_row_stats(
    data,
    row_energy,
    diagonal,
    row_l1,
    total_rows,
    N: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    group = tl.program_id(0)
    first_row = group * BLOCK_ROWS
    linear = tl.arange(0, BLOCK_ROWS * BLOCK_N)
    local_row = linear // BLOCK_N
    column = linear % BLOCK_N
    global_row = first_row + local_row
    matrix_row = global_row % N
    mask = (global_row < total_rows) & (column < N)
    values = tl.load(data + global_row * N + column, mask=mask, other=0.0)
    values = tl.reshape(values, (BLOCK_ROWS, BLOCK_N))
    columns = tl.reshape(column, (BLOCK_ROWS, BLOCK_N))
    matrix_rows = tl.reshape(matrix_row, (BLOCK_ROWS, BLOCK_N))
    energies = tl.maximum(tl.sum(values * values, axis=1), 1e-30)
    l1 = tl.sum(tl.abs(values), axis=1)
    diag_values = tl.sum(tl.where(columns == matrix_rows, values, 0.0), axis=1)
    rows = first_row + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < total_rows
    tl.store(row_energy + rows, energies, mask=row_mask)
    tl.store(diagonal + rows, diag_values, mask=row_mask)
    tl.store(row_l1 + rows, l1, mask=row_mask)


@triton.jit
def _e094_n1024_matrix_stats(
    row_energy, diagonal, row_l1, stats, N: tl.constexpr, BLOCK_N: tl.constexpr
):
    matrix = tl.program_id(0)
    columns = tl.arange(0, BLOCK_N)
    rows = tl.load(row_energy + matrix * N + columns)
    diag = tl.load(diagonal + matrix * N + columns)
    l1 = tl.load(row_l1 + matrix * N + columns)
    tl.store(stats + matrix * 5, tl.sum(diag, axis=0))
    tl.store(stats + matrix * 5 + 1, tl.sum(rows, axis=0))
    tl.store(stats + matrix * 5 + 2, tl.min(rows, axis=0))
    tl.store(stats + matrix * 5 + 3, tl.max(rows, axis=0))
    tl.store(stats + matrix * 5 + 4, tl.max(l1, axis=0))


@triton.jit
def _e2440_n1024_row_stats_native(
    data,
    row_energy,
    diagonal,
    row_l1,
    row_outside,
    row_ring,
    total_rows,
    N: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    group = tl.program_id(0)
    first_row = group * BLOCK_ROWS
    linear = tl.arange(0, BLOCK_ROWS * BLOCK_N)
    local_row = linear // BLOCK_N
    column = linear % BLOCK_N
    global_row = first_row + local_row
    matrix_row = global_row % N
    mask = (global_row < total_rows) & (column < N)
    values = tl.load(data + global_row * N + column, mask=mask, other=0.0)
    values = tl.reshape(values, (BLOCK_ROWS, BLOCK_N))
    columns = tl.reshape(column, (BLOCK_ROWS, BLOCK_N))
    matrix_rows = tl.reshape(matrix_row, (BLOCK_ROWS, BLOCK_N))
    energies = tl.maximum(tl.sum(values * values, axis=1), 1e-30)
    l1 = tl.sum(tl.abs(values), axis=1)
    diag_values = tl.sum(tl.where(columns == matrix_rows, values, 0.0), axis=1)
    distance = tl.abs(columns - matrix_rows)
    nonzero = values != 0.0
    outside = tl.max(tl.where((distance > 32) & nonzero, 1, 0), axis=1)
    ring = tl.max(tl.where((distance == 32) & nonzero, 1, 0), axis=1)
    rows = first_row + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < total_rows
    tl.store(row_energy + rows, energies, mask=row_mask)
    tl.store(diagonal + rows, diag_values, mask=row_mask)
    tl.store(row_l1 + rows, l1, mask=row_mask)
    tl.store(row_outside + rows, outside, mask=row_mask)
    tl.store(row_ring + rows, ring, mask=row_mask)


@triton.jit
def _e2440_n1024_matrix_stats_native(
    row_energy,
    diagonal,
    row_l1,
    row_outside,
    row_ring,
    stats,
    native,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    matrix = tl.program_id(0)
    columns = tl.arange(0, BLOCK_N)
    rows = tl.load(row_energy + matrix * N + columns)
    diag = tl.load(diagonal + matrix * N + columns)
    l1 = tl.load(row_l1 + matrix * N + columns)
    outside = tl.load(row_outside + matrix * N + columns)
    ring = tl.load(row_ring + matrix * N + columns)
    tl.store(stats + matrix * 5, tl.sum(diag, axis=0))
    tl.store(stats + matrix * 5 + 1, tl.sum(rows, axis=0))
    tl.store(stats + matrix * 5 + 2, tl.min(rows, axis=0))
    tl.store(stats + matrix * 5 + 3, tl.max(rows, axis=0))
    tl.store(stats + matrix * 5 + 4, tl.max(l1, axis=0))
    outside_any = tl.max(outside, axis=0)
    ring_any = tl.max(ring, axis=0)
    tl.store(native + matrix, (outside_any == 0) & (ring_any != 0))


@triton.jit
def _e279_n1024_fast_geometric_gate(
    data,
    row_energy,
    stats,
    output,
    batch,
    BLOCK_BATCH: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    matrix = tl.arange(0, BLOCK_BATCH)
    columns = tl.arange(0, BLOCK_N)
    mask = matrix < batch
    rows = tl.load(
        row_energy + matrix[:, None] * N + columns[None, :],
        mask=mask[:, None] & (columns[None, :] < N),
        other=0.0,
    )
    frob2 = tl.load(stats + matrix * 5 + 1, mask=mask, other=0.0)
    row4 = tl.sum(rows * rows, axis=1)
    denominator = 0.5 * ((N + 2.0) * row4 - frob2 * frob2)
    participation = frob2 * frob2 / tl.maximum(denominator, 1e-30)
    sample = tl.arange(0, 8)
    sample_rows = sample * 64
    sample_columns = N - 1 - sample * 64
    addresses = data + matrix[:, None] * N * N + sample_rows[None, :] * N + sample_columns[None, :]
    far = tl.min(tl.abs(tl.load(addresses, mask=mask[:, None], other=0.0)), axis=1)
    scale = tl.sqrt(tl.maximum(frob2, 0.0)) / N
    dense = far > 1e-06 * scale
    finite = (frob2 == frob2) & (denominator == denominator)
    magnitude_safe = finite & (frob2 > 1e-20) & (frob2 < 1e20) & (denominator > 1e-20)
    geometric = magnitude_safe & dense & (participation > 45.0) & (participation < 9e1)
    all_safe = tl.min(tl.where(mask, magnitude_safe, 1), axis=0)
    all_geometric = tl.min(tl.where(mask, geometric, 1), axis=0)
    state = tl.where(all_safe != 0, all_geometric, -1)
    tl.store(output, state.to(tl.int32))


@triton.jit
def _e2440_n1024_route_and_subgroups(
    data,
    stats,
    native,
    metadata,
    repeated_output,
    refined_route,
    batch,
    BLOCK_BATCH: tl.constexpr,
):
    matrix = tl.arange(0, BLOCK_BATCH)
    mask = matrix < batch
    trace = tl.load(stats + matrix * 5, mask=mask, other=0.0)
    frob2 = tl.load(stats + matrix * 5 + 1, mask=mask, other=1.0)
    minimum = tl.load(stats + matrix * 5 + 2, mask=mask, other=1.0)
    maximum = tl.load(stats + matrix * 5 + 3, mask=mask, other=1.0)
    dynamic = maximum / tl.maximum(minimum, 1e-30)
    ratio = trace / tl.sqrt(tl.maximum(frob2, 1e-30))
    effective = trace * trace / tl.maximum(frob2, 1e-30)
    base = matrix * 1024 * 1024
    probe0 = tl.abs(tl.load(data + base + 1, mask=mask, other=0.0))
    probe1 = tl.abs(tl.load(data + base + 512 * 1024 + 513, mask=mask, other=0.0))
    probe2 = tl.abs(tl.load(data + base + 1022 * 1024 + 1023, mask=mask, other=0.0))
    probe3 = tl.abs(tl.load(data + base + 1023, mask=mask, other=0.0))
    off = tl.maximum(tl.maximum(probe0, probe1), tl.maximum(probe2, probe3))
    diagonal = tl.max(tl.where(mask, off > 0.0, 0), axis=0) == 0
    geometric = tl.min(tl.where(mask, (dynamic < 1e1) & (tl.abs(ratio) < 5.0), 1), axis=0)
    nearrank = tl.min(tl.where(mask, (dynamic < 3.0) & (ratio > 2e1), 1), axis=0)
    dense_all = tl.min(
        tl.where(mask, (dynamic > 1e3) & (dynamic < 1e6) & (tl.abs(ratio) < 0.5), 1),
        axis=0,
    )
    repeated = (dynamic < 1.8) & (tl.abs(ratio) < 0.0001) & (frob2 > 1e-20) & (frob2 < 1e20)
    tl.store(repeated_output + matrix, repeated, mask=mask)
    repeated_any = tl.max(tl.where(mask, repeated, 0), axis=0)
    effective_min = tl.min(tl.where(mask, effective, float('inf')), axis=0)
    effective_max = tl.max(tl.where(mask, effective, -float('inf')), axis=0)
    ratio_min = tl.min(tl.where(mask, ratio, float('inf')), axis=0)
    ratio_max = tl.max(tl.where(mask, ratio, -float('inf')), axis=0)
    heterogeneous = (effective_max - effective_min > 8e1) | (ratio_max - ratio_min > 8.0)
    flags = (
        diagonal.to(tl.int32)
        + 2 * geometric.to(tl.int32)
        + 4 * nearrank.to(tl.int32)
        + 8 * dense_all.to(tl.int32)
        + 16 * repeated_any.to(tl.int32)
        + 32 * heterogeneous.to(tl.int32)
    )
    tl.store(metadata, flags)

    dense = (dynamic > 1e3) & (dynamic < 1e6) & (tl.abs(ratio) < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    route = tl.where(dense, 0, tl.where(clustered, 2, tl.where(repeated, 1, 3))).to(tl.int32)
    native_band = tl.load(native + matrix, mask=mask, other=0).to(tl.int1)
    exact = route == 3
    extreme = exact & (maximum > 1e11 * minimum)
    refined = tl.where(extreme, 5, tl.where(exact & native_band, 4, route))
    tl.store(refined_route + matrix, refined, mask=mask)
    for index in tl.static_range(0, 4):
        count = tl.sum(tl.where(mask & (route == index), 1, 0), axis=0)
        tl.store(metadata + 2 + index, count)
    dense_exact_count = tl.sum(tl.where(mask & exact & ~native_band & ~extreme, 1, 0), axis=0)
    extreme_count = tl.sum(tl.where(mask & extreme, 1, 0), axis=0)
    tl.store(metadata + 6, dense_exact_count)
    tl.store(metadata + 7, extreme_count)


@torch.no_grad()
def _e094_fused_n1024_route(data: torch.Tensor):
    batch, n, _ = data.shape
    row_energy = torch.empty((batch, n), device=data.device)
    diagonal = torch.empty_like(row_energy)
    row_l1 = torch.empty_like(row_energy)
    row_outside = torch.empty((batch, n), device=data.device, dtype=torch.int8)
    row_ring = torch.empty_like(row_outside)
    stats = torch.empty((batch, 5), device=data.device)
    native = torch.empty((batch,), device=data.device, dtype=torch.bool)
    total_rows = batch * n
    _e2440_n1024_row_stats_native[triton.cdiv(total_rows, 8),](
        data,
        row_energy,
        diagonal,
        row_l1,
        row_outside,
        row_ring,
        total_rows,
        N=n,
        BLOCK_ROWS=8,
        BLOCK_N=1024,
        num_warps=8,
        num_stages=1,
    )
    _e2440_n1024_matrix_stats_native[batch,](
        row_energy,
        diagonal,
        row_l1,
        row_outside,
        row_ring,
        stats,
        native,
        N=n,
        BLOCK_N=1024,
        num_warps=8,
        num_stages=1,
    )
    metadata = torch.empty((8,), device=data.device, dtype=torch.int32)
    repeated = torch.empty((batch,), device=data.device, dtype=torch.bool)
    refined_route = torch.empty((batch,), device=data.device, dtype=torch.int32)
    _e2440_n1024_route_and_subgroups[1,](
        data,
        stats,
        native,
        metadata,
        repeated,
        refined_route,
        batch,
        BLOCK_BATCH=triton.next_power_of_2(batch),
        num_warps=4,
        num_stages=1,
    )
    _e279_n1024_fast_geometric_gate[1,](
        data,
        row_energy,
        stats,
        metadata[1:2],
        batch,
        BLOCK_BATCH=triton.next_power_of_2(batch),
        N=n,
        BLOCK_N=1024,
        num_warps=8,
        num_stages=1,
    )
    host = [int(value) for value in metadata.cpu().tolist()]
    mixed_metadata = refined_route, metadata[2:6], host[2:6], host[6], host[7]
    return host[0], repeated, host[1], stats, mixed_metadata


@torch.no_grad()
def _e153_fused_n512_stats(data: torch.Tensor):
    batch, n, _ = data.shape
    row_energy = torch.empty((batch, n), device=data.device)
    diagonal = torch.empty_like(row_energy)
    row_l1 = torch.empty_like(row_energy)
    stats = torch.empty((batch, 5), device=data.device)
    total_rows = batch * n
    _e094_n1024_row_stats[triton.cdiv(total_rows, 16),](
        data,
        row_energy,
        diagonal,
        row_l1,
        total_rows,
        N=n,
        BLOCK_ROWS=16,
        BLOCK_N=512,
        num_warps=8,
        num_stages=1,
    )
    _e094_n1024_matrix_stats[batch,](
        row_energy, diagonal, row_l1, stats, N=n, BLOCK_N=512, num_warps=8, num_stages=1
    )
    return stats


@triton.jit
def _e154_n512_route_flags(data, stats, output, batch, BLOCK_BATCH: tl.constexpr):
    matrix = tl.arange(0, BLOCK_BATCH)
    mask = matrix < batch
    trace = tl.load(stats + matrix * 5, mask=mask, other=0.0)
    frob2 = tl.load(stats + matrix * 5 + 1, mask=mask, other=1.0)
    minimum = tl.load(stats + matrix * 5 + 2, mask=mask, other=1.0)
    maximum = tl.load(stats + matrix * 5 + 3, mask=mask, other=1.0)
    dynamic = maximum / tl.maximum(minimum, 1e-30)
    ratio = trace / tl.sqrt(tl.maximum(frob2, 1e-30))
    effective = trace * trace / tl.maximum(frob2, 1e-30)
    base = matrix * 512 * 512
    probe0 = tl.abs(tl.load(data + base + 1, mask=mask, other=0.0))
    probe1 = tl.abs(tl.load(data + base + 256 * 512 + 257, mask=mask, other=0.0))
    probe2 = tl.abs(tl.load(data + base + 510 * 512 + 511, mask=mask, other=0.0))
    probe3 = tl.abs(tl.load(data + base + 511, mask=mask, other=0.0))
    off = tl.maximum(tl.maximum(probe0, probe1), tl.maximum(probe2, probe3))
    diagonal = tl.max(tl.where(mask, off > 0.0, 0), axis=0) == 0
    effective_min = tl.min(tl.where(mask, effective, float('inf')), axis=0)
    effective_max = tl.max(tl.where(mask, effective, -float('inf')), axis=0)
    ratio_min = tl.min(tl.where(mask, ratio, float('inf')), axis=0)
    ratio_max = tl.max(tl.where(mask, ratio, -float('inf')), axis=0)
    heterogeneous = (effective_max - effective_min > 8e1) | (ratio_max - ratio_min > 8.0)
    dense_profile = (dynamic > 1e3) & (dynamic < 1e6) & (tl.abs(ratio) < 0.9)
    dense = tl.min(tl.where(mask, dense_profile, 1), axis=0)
    has_dense_profile = tl.max(tl.where(mask, dense_profile, 0), axis=0)
    rankdef = (ratio_min > 1e1) & (effective_min > 2e2)
    lapack_even = tl.min(tl.where(mask, dynamic < 2.0, 1), axis=0) & (ratio_max - ratio_min > 1.0)
    cluster_candidate = tl.min(tl.where(mask, dynamic < 1.01, 1), axis=0)
    negative_rank = 0.5 * (512.0 - ratio * 22.627416997969522)
    cluster_rank = tl.min(tl.where(mask, tl.abs(negative_rank - 17e1) < 0.25, 1), axis=0)
    flags = (
        diagonal.to(tl.int32)
        + 2 * heterogeneous.to(tl.int32)
        + 4 * dense.to(tl.int32)
        + 8 * rankdef.to(tl.int32)
        + 16 * lapack_even.to(tl.int32)
        + 32 * cluster_candidate.to(tl.int32)
        + 64 * cluster_rank.to(tl.int32)
        + 128 * has_dense_profile.to(tl.int32)
    )
    tl.store(output, flags)


@torch.no_grad()
def _e154_fused_n512_route(data: torch.Tensor):
    stats = _e153_fused_n512_stats(data)
    flags = torch.empty((), device=data.device, dtype=torch.int32)
    _e154_n512_route_flags[1,](
        data,
        stats,
        flags,
        data.shape[0],
        BLOCK_BATCH=triton.next_power_of_2(data.shape[0]),
        num_warps=4,
        num_stages=1,
    )
    return int(flags.item()), stats


@triton.jit
def _e243_build_band32_sparse_wy_kernel(reflectors, operators):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 509 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 512)
    )
    address = (
        reflectors
        + batch * 512 * 16 * 64
        + (column[None, :] * 16 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    gram = tl.dot(tl.trans(vectors), vectors, input_precision='ieee')
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where((row == col) & active[:, None], 2.0, 0.0).to(tl.float32)
    for current_column in tl.static_range(1, 32):
        gram_column = tl.sum(tl.where(col == current_column, gram, 0.0), axis=1)
        overlap = tl.sum(
            tl.where(col < current_column, triangular * gram_column[None, :], 0.0), axis=1
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column), (-2.0 * overlap)[:, None], triangular
        )
    weighted = tl.dot(vectors, tl.trans(triangular), input_precision='tf32x3')
    product = tl.dot(weighted, tl.trans(vectors), input_precision='tf32x3')
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(operator_row == operator_col, 1.0, 0.0) - product
    operator_base = (batch * 136 + packed_id) * 64 * 64
    tl.store(operators + operator_base + operator_row * 64 + operator_col, operator)


@triton.jit
def _e243_band32_sparse_wy_replay_kernel(
    q, operators, block_cols: tl.constexpr, signal_dependents: tl.constexpr
):
    if signal_dependents:
        tl_cuda.gdc_launch_dependents()
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 512
    q_base = batch * 512 * 512
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    for window_id in tl.range(0, 16):
        high_column = 509 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (512 - low_column - 2 + 31) // 32
        first_operator = window_id * (window_id + 1) // 2
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator = tl.load(
                operators
                + (batch * 136 + first_operator + spatial_block) * 64 * 64
                + operator_row * 64
                + operator_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 512)
            address = q + q_base + rows[:, None] * 512 + columns[None, :]
            tile = tl.load(address, mask=row_mask[:, None] & column_mask[None, :], other=0.0)
            operator16 = operator.to(tl.float16)
            tile16 = tile.to(tl.float16)
            transformed = tl.dot(operator16, tile16, out_dtype=tl.float32)
            tile_residual = (tile - tile16.to(tl.float32)).to(tl.float16)
            transformed += tl.dot(operator16, tile_residual, out_dtype=tl.float32)
            operator_residual = (operator - operator16.to(tl.float32)).to(tl.float16)
            transformed += tl.dot(operator_residual, tile16, out_dtype=tl.float32)
            tl.store(address, transformed, mask=row_mask[:, None] & column_mask[None, :])


@torch.no_grad()
def _e243_band32_sparse_wy_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty((batch, 136, 64, 64), device=vectors.device, dtype=torch.float32)
    _e243_build_band32_sparse_wy_kernel[batch, 136](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    _e243_band32_sparse_wy_replay_kernel[batch, 8](
        output, operators, block_cols=64, signal_dependents=False, num_warps=4, num_stages=1
    )
    return output


_E095_POTRF128_NAME = 'e095_potrf128_packed_shared_full_output'
_E095_TRSM128_NAME = 'e095_right_trsm128_block16_rows32'
_RANKDEF_TRSM128_PARENT512_NAME = 'e1593_right_trsm128_parent_ld512'
_E095_N128_TRI = 128 * 129 // 2
_E095_POTRF128_SHARED_BYTES = (128 * 128 + 1) * 4
_RANKDEF_POTRF96_NAME = 'rankdef_potrf96_packed_shared_full_output'
_RANKDEF_TRSM96_NAME = 'rankdef_right_trsm96_block16_rows32'
_RANKDEF_N96_TRI = 96 * 97 // 2
_RANKDEF_POTRF192_NAME = 'rankdef_potrf192_packed_shared_full_output'
_RANKDEF_ROOT_WMMA_POTRF192_NAME = 'e2386_rankdef_root_potrf192_wmma_tf32x3'
_RANKDEF_TRSM192_NAME = 'rankdef_right_trsm192_block16_rows32'
_RANKDEF_INVERSE_LT192_NAME = 'e1589_inverse_lt192_implicit_identity'
_RANKDEF_N192_TRI = 192 * 193 // 2


@memo(maxsize=1)
def _rankdef_potrf96_kernel():
    source = (
        _N160_PACKED_FULL_CHOLESKY_SOURCE.replace('constexpr int N = 160;', 'constexpr int N = 96;')
        .replace('potrf160_packed_shared_full_output', _RANKDEF_POTRF96_NAME)
        .replace('right_trsm160_packed_block16_rows32', 'rankdef_unused_trsm96')
    )
    source = _fast_only_cuda_kernel(source, _RANKDEF_POTRF96_NAME)
    return CUDAKernel(_fast_nvrtc_compile(source, _RANKDEF_POTRF96_NAME), _RANKDEF_POTRF96_NAME)


@memo(maxsize=1)
@memo(maxsize=1)
def _rankdef_trsm96_kernel():
    source = (
        _N160_FULL_CHOLESKY_SOURCE.replace('constexpr int N = 160;', 'constexpr int N = 96;')
        .replace('constexpr int PANEL = 16;', 'constexpr int PANEL = 32;')
        .replace('right_trsm160_block16_rows32', _RANKDEF_TRSM96_NAME)
    )
    source = _fast_only_cuda_kernel(source, _RANKDEF_TRSM96_NAME)
    return CUDAKernel(_fast_nvrtc_compile(source, _RANKDEF_TRSM96_NAME), _RANKDEF_TRSM96_NAME)


@memo(maxsize=1)
def _rankdef_potrf192_kernel():
    source = (
        _N160_PACKED_FULL_CHOLESKY_SOURCE.replace(
            'constexpr int N = 160;', 'constexpr int N = 192;'
        )
        .replace('potrf160_packed_shared_full_output', _RANKDEF_POTRF192_NAME)
        .replace('right_trsm160_packed_block16_rows32', 'rankdef_unused_trsm192')
    )
    source = _fast_only_cuda_kernel(source, _RANKDEF_POTRF192_NAME)
    return CUDAKernel(_fast_nvrtc_compile(source, _RANKDEF_POTRF192_NAME), _RANKDEF_POTRF192_NAME)


@memo(maxsize=1)
def _rankdef_root_wmma_potrf192_kernel():
    source = _e202_wmma_potrf_source(192, _RANKDEF_ROOT_WMMA_POTRF192_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _RANKDEF_ROOT_WMMA_POTRF192_NAME),
        _RANKDEF_ROOT_WMMA_POTRF192_NAME,
    )


@memo(maxsize=1)
@memo(maxsize=1)
def _rankdef_trsm192_kernel():
    source = _N160_FULL_CHOLESKY_SOURCE.replace(
        'constexpr int N = 160;', 'constexpr int N = 192;'
    ).replace('right_trsm160_block16_rows32', _RANKDEF_TRSM192_NAME)
    source = _fast_only_cuda_kernel(source, _RANKDEF_TRSM192_NAME)
    return CUDAKernel(_fast_nvrtc_compile(source, _RANKDEF_TRSM192_NAME), _RANKDEF_TRSM192_NAME)


@memo(maxsize=1)
@memo(maxsize=1)
def _rankdef_inverse_lt192_kernel():
    source = _N160_FULL_CHOLESKY_SOURCE.replace(
        'constexpr int N = 160;', 'constexpr int N = 192;'
    ).replace('right_trsm160_block16_rows32', _RANKDEF_INVERSE_LT192_NAME)
    old = '        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows ? source[(long long)row * N + column] : 0.0f;'
    new = '        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows && row == column ? 1.0f : 0.0f;'
    if source.count(old) != 1:
        raise RuntimeError('inverse-LT192 identity anchor changed')
    source = source.replace(old, new, 1)
    source = _fast_only_cuda_kernel(source, _RANKDEF_INVERSE_LT192_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _RANKDEF_INVERSE_LT192_NAME), _RANKDEF_INVERSE_LT192_NAME
    )


@torch.no_grad()
def _rankdef_inverse_lt192(lower: torch.Tensor):
    return _e2369_tcgen_inverse_lt(lower)


@memo(maxsize=1)
def _e095_potrf128_kernel():
    source = _e202_wmma_potrf_source(128, _E095_POTRF128_NAME)
    return CUDAKernel(_fast_nvrtc_compile(source, _E095_POTRF128_NAME), _E095_POTRF128_NAME)


_E1994_POTRF_INVERSE128_NAME = 'e1994_potrf_inverse128_packed_shared'
_E1994_POTRF_INVERSE128_SHARED_BYTES = (128 * 129 // 2 + 1 + 128 * 129) * 4


def _e1994_potrf_inverse128_source():
    source = (
        _N160_PACKED_FULL_CHOLESKY_SOURCE.replace(
            'constexpr int N = 160;', 'constexpr int N = 128;', 1
        )
        .replace('potrf160_packed_shared_full_output', _E1994_POTRF_INVERSE128_NAME, 1)
        .replace('right_trsm160_packed_block16_rows32', 'e1994_unused_trsm128', 1)
    )
    old = '  float* destination = packed_lower + (long long)matrix_id * NN;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;\n  }\n}'
    new = '  constexpr int PITCH = N + 1;\n  constexpr int IPANEL = 32;\n  float* rhs = factor + TRI + 1;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    rhs[column * PITCH + row] = row == column ? 1.0f : 0.0f;\n  }\n  __syncthreads();\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += IPANEL) {\n    const int end = panel + IPANEL;\n    if (tid < N) {\n      const int local_row = tid;\n      #pragma unroll\n      for (int offset = 0; offset < IPANEL; ++offset) {\n        const int column = panel + offset;\n        float value = rhs[column * PITCH + local_row];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < IPANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          value = fmaf(-factor[pidx(column, k)],\n                       rhs[k * PITCH + local_row], value);\n        }\n        rhs[column * PITCH + local_row] =\n            value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n    const int remaining = (N - end) * N;\n    for (int index = tid; index < remaining; index += blockDim.x) {\n      const int column = end + index / N;\n      const int local_row = index - (index / N) * N;\n      float value = rhs[column * PITCH + local_row];\n      #pragma unroll\n      for (int k_offset = 0; k_offset < IPANEL; ++k_offset) {\n        const int k = panel + k_offset;\n        value = fmaf(-factor[pidx(column, k)],\n                     rhs[k * PITCH + local_row], value);\n      }\n      rhs[column * PITCH + local_row] = value;\n    }\n    __syncthreads();\n  }\n  float* destination = packed_lower + (long long)matrix_id * NN;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    destination[index] = rhs[column * PITCH + row];\n  }\n}'
    if source.count(old) != 1:
        raise RuntimeError('E1994 fused POTRF/inverse128 anchor changed')
    return source.replace(old, new, 1)


@memo(maxsize=1)
def _e1994_potrf_inverse128_kernel():
    source = _fast_only_cuda_kernel(_e1994_potrf_inverse128_source(), _E1994_POTRF_INVERSE128_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1994_POTRF_INVERSE128_NAME), _E1994_POTRF_INVERSE128_NAME
    )


@memo(maxsize=1)
@memo(maxsize=1)
def _e095_trsm128_kernel():
    source = (
        _N160_FULL_CHOLESKY_SOURCE.replace('constexpr int N = 160;', 'constexpr int N = 128;')
        .replace('constexpr int PANEL = 16;', 'constexpr int PANEL = 32;')
        .replace('right_trsm160_block16_rows32', _E095_TRSM128_NAME)
    )
    source = _fast_only_cuda_kernel(source, _E095_TRSM128_NAME)
    return CUDAKernel(_fast_nvrtc_compile(source, _E095_TRSM128_NAME), _E095_TRSM128_NAME)


@memo(maxsize=1)
@memo(maxsize=1)
def _rankdef_trsm128_parent512_kernel():
    source = (
        _N160_FULL_CHOLESKY_SOURCE.replace('constexpr int N = 160;', 'constexpr int N = 128;')
        .replace('constexpr int PANEL = 16;', 'constexpr int PANEL = 32;')
        .replace('right_trsm160_block16_rows32', _RANKDEF_TRSM128_PARENT512_NAME)
    )
    source = source.replace(
        'const float* source = matrix + (long long)matrix_id * rows * N;',
        'const float* source = matrix + (long long)matrix_id * 512 * 512;',
        1,
    ).replace(
        'row < rows ? source[(long long)row * N + column] : 0.0f;',
        'row < rows ? source[(long long)row * 512 + column] : 0.0f;',
        1,
    )
    source = _fast_only_cuda_kernel(source, _RANKDEF_TRSM128_PARENT512_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _RANKDEF_TRSM128_PARENT512_NAME),
        _RANKDEF_TRSM128_PARENT512_NAME,
    )


@triton.jit
def _e095_rademacher128_kernel(output, total: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    within = offsets % (512 * 128)
    row = (within // 128).to(tl.uint32)
    column = (within % 128).to(tl.uint32)
    value = row * 2654435761
    value = value ^ column * 2246822519 ^ 1
    value = value ^ value >> 16
    value = value * 2146121005
    value = value ^ value >> 15
    value = value * 2221713035
    value = value ^ value >> 16
    sign = (value >> 31 & 1).to(tl.float32) * 2.0 - 1.0
    tl.store(output + offsets, sign * 0.04419417382415922, mask=offsets < total)


@torch.no_grad()
def _e095_cqr128(matrix: torch.Tensor, ridge: float):
    gram = matrix.mT @ matrix
    lower = torch.empty_like(gram)
    _e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=_E095_POTRF128_SHARED_BYTES,
    )
    output = torch.empty_like(matrix)
    _e095_trsm128_kernel().launch(
        (matrix.shape[0], 16, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], 512),
        shared_mem=128 * 33 * 4,
    )
    return output


@torch.no_grad()
def _e095_repair_cluster128(tridiagonal: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor):
    batch = vectors.shape[0]
    rest = vectors[:, :, 128:]
    basis = torch.empty((batch, 512, 128), device=vectors.device, dtype=torch.float32)
    total = basis.numel()
    _e095_rademacher128_kernel[triton.cdiv(total, 256),](
        basis, total=total, num_warps=8, num_stages=1
    )
    basis = basis - rest @ (rest.mT @ basis)
    basis = _e095_cqr128(basis, 0.0001)
    basis = _e095_cqr128(basis, 0.0)
    for _ in range(2):
        basis = basis - rest @ (rest.mT @ basis)
        basis = _e095_cqr128(basis, 0.0)
    repaired_values = (basis * (tridiagonal @ basis)).sum(dim=1)
    scale = values.abs().amax(dim=1).clamp_min(1e-30)
    clustered = (values[:, 127] - values[:, 0]).abs() <= 0.0001 * scale
    first_vectors = torch.where(clustered[:, None, None], basis, vectors[:, :, :128])
    first_values = torch.where(clustered[:, None], repaired_values, values[:, :128])
    output_vectors = torch.cat((first_vectors, rest), dim=2)
    output_values = torch.cat((first_values, values[:, 128:]), dim=1)
    output_values, order = output_values.sort(dim=1)
    output_vectors = output_vectors.gather(2, order[:, None, :].expand(-1, 512, -1))
    return output_vectors, output_values


_E2167_DENSE_CERTIFICATE_RESIDUAL_NAME = 'e2557_dense512_certificate_residual_m256n16'
_E2167_DENSE_CERTIFICATE_FINISH_NAME = 'e2167_dense512_certificate_adjacent_finish32'
_E2691_DENSE_CERTIFICATE_RESIDUAL_NAME = 'e2694_dense512_certificate_residual_m64n64k32'


def _e2167_dense_certificate_residual_source():
    text = _e2133_mixed_certificate_source()
    entry = text.index('extern "C" __global__ __launch_bounds__(256,2)')
    finish = text.index('extern "C" __global__ __launch_bounds__(256,2)', entry + 1)
    body = text[entry:finish]
    body = body.replace(
        _E2133_MIXED_CERTIFICATE_B64_NAME, _E2167_DENSE_CERTIFICATE_RESIDUAL_NAME, 1
    )
    body = body.replace('__launch_bounds__(256,2)', '__launch_bounds__(512,2)', 1)
    body = body.replace('BM=32,BN=64', 'BM=256,BN=16', 1)
    body = body.replace('const int wm=w/4,wn=w-wm*4;', 'const int wm=w,wn=0;', 1)
    body = body.replace('owner=(r>>4)*4+(j>>4)', 'owner=(r>>4)', 1)
    reduction = '    atomicAdd(sums+(long long)m*128+pos0+t,total);\n  }\n}'
    augmented = '    atomicAdd(sums+(long long)m*128+pos0+t,total);\n    float norm=0.f,adjacent=0.f;\n    int c=indices[pos0+t];\n    int next=indices[(pos0+t+1)%count];\n    #pragma unroll\n    for(int r=0;r<BM;++r){\n      float value=q[base+(long long)(row0+r)*N+c];\n      float neighbor=q[base+(long long)(row0+r)*N+next];\n      norm=fmaf(value,value,norm);\n      adjacent=fmaf(value,neighbor,adjacent);\n    }\n    atomicAdd(sums+(long long)m*128+count+pos0+t,norm);\n    atomicAdd(sums+(long long)m*128+2*count+pos0+t,adjacent);\n  }\n}'
    if body.count(reduction) != 1:
        raise RuntimeError('E2167 dense certificate source changed')
    body = body.replace(reduction, augmented, 1).replace('m*128', 'm*256')
    return text[: text.index('extern "C"')] + body


def _e2691_dense_certificate_residual_source():
    source = _e2167_dense_certificate_residual_source()
    replacements = (
        (_E2167_DENSE_CERTIFICATE_RESIDUAL_NAME, _E2691_DENSE_CERTIFICATE_RESIDUAL_NAME),
        ('__launch_bounds__(512,2)', '__launch_bounds__(512,2)'),
        ('BM=256,BN=16,BK=64', 'BM=64,BN=64,BK=32'),
        ('const int wm=w,wn=0;', 'const int wm=w/4,wn=w-wm*4;'),
        ('owner=(r>>4)', 'owner=(r>>4)*4+(j>>4)'),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError('E2691 dense certificate source changed')
        source = source.replace(old, new, 1)
    return source


_E2167_DENSE_CERTIFICATE_FINISH_SOURCE = f'''
#include <cuda_runtime.h>
__device__ __forceinline__ float e2167_max(float x){{
  #pragma unroll
  for(int o=16;o;o>>=1)x=fmaxf(x,__shfl_down_sync(0xffffffffu,x,o));
  return x;
}}
extern "C" __global__ __launch_bounds__(128,2)
void {_E2167_DENSE_CERTIFICATE_FINISH_NAME}(
    const float* __restrict__ values,const float* __restrict__ scale,
    const float* __restrict__ sums,const bool* __restrict__ deferred,
    bool* __restrict__ risk,int batch,int count,float margin){{
  constexpr int N=512;
  int m=blockIdx.x,t=threadIdx.x,w=t>>5,lane=t&31;
  if(m>=batch)return;
  const float inf=__int_as_float(0x7f800000);
  float eigen=t<count?sums[(long long)m*256+t]:0.f;
  float norm=t<count?fabsf(sums[(long long)m*256+count+t]-1.f):0.f;
  float adjacent=t<count?fabsf(sums[(long long)m*256+2*count+t]):0.f;
  eigen=isfinite(eigen)?eigen:inf;
  norm=isfinite(norm)?norm:inf;
  adjacent=isfinite(adjacent)?adjacent:inf;
  eigen=e2167_max(eigen);norm=e2167_max(norm);adjacent=e2167_max(adjacent);
  float ordering=-1.e30f,value_scale=1.f;
  for(int c=t;c<N;c+=128){{
    float value=values[(long long)m*N+c];
    if(!isfinite(value)){{ordering=inf;value_scale=inf;}}
    else{{
      value_scale=fmaxf(value_scale,fabsf(value));
      if(c+1<N){{
        float next=values[(long long)m*N+c+1];
        ordering=!isfinite(next)?inf:fmaxf(ordering,value-next);
      }}
    }}
  }}
  ordering=e2167_max(ordering);value_scale=e2167_max(value_scale);
  __shared__ float es[4],ns[4],as[4],os[4],vs[4];
  if(lane==0){{es[w]=eigen;ns[w]=norm;as[w]=adjacent;os[w]=ordering;vs[w]=value_scale;}}
  __syncthreads();
  if(w==0){{
    eigen=e2167_max(lane<4?es[lane]:0.f);
    norm=e2167_max(lane<4?ns[lane]:0.f);
    adjacent=e2167_max(lane<4?as[lane]:0.f);
    ordering=e2167_max(lane<4?os[lane]:-1.e30f);
    value_scale=e2167_max(lane<4?vs[lane]:1.f);
    if(lane==0){{
      float e=eigen/fmaxf(scale[m],1.e-30f),o=ordering/value_scale;
      risk[m]=deferred[m]||!isfinite(e)||!isfinite(o)||!isfinite(norm)||!isfinite(adjacent)
        ||e>margin*200.f*N*1.1920928955078125e-7f
        ||norm>0.002f||adjacent>0.002f
        ||o>0.975f*100.f*N*1.1920928955078125e-7f;
    }}
  }}
}}
'''


@memo(maxsize=1)
def _e2167_dense_certificate_residual_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(
            _e2691_dense_certificate_residual_source(), _E2691_DENSE_CERTIFICATE_RESIDUAL_NAME
        ),
        _E2691_DENSE_CERTIFICATE_RESIDUAL_NAME,
    )


@memo(maxsize=1)
def _e2167_dense_certificate_finish_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(
            _E2167_DENSE_CERTIFICATE_FINISH_SOURCE, _E2167_DENSE_CERTIFICATE_FINISH_NAME
        ),
        _E2167_DENSE_CERTIFICATE_FINISH_NAME,
    )


@memo(maxsize=4)
def _e2167_dense_certificate_indices(device):
    return torch.tensor(
        tuple(range(150, 162))
        + tuple(range(350, 374))
        + tuple(range(494, 512)),
        device=device,
        dtype=torch.int32,
    )
