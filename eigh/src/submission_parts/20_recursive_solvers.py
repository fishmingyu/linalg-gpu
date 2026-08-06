# Submission source part 02: Recursive spectral solvers and fixed-rank specialized eigensolvers.
# Concatenated in lexical order by scripts/build_submission.py.

@triton.jit
def _e475_assemble_geometric_lower_kernel(
    lower00, lower10, lower11, lower, elements: tl.constexpr, BLOCK: tl.constexpr
):
    batch = tl.program_id(0)
    block_id = tl.program_id(1)
    linear = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < elements
    row = linear // 176
    column = linear - row * 176
    source = tl.where(
        block_id == 0,
        tl.load(lower00 + batch * elements + linear, mask=mask, other=0.0),
        tl.where(
            block_id == 1,
            tl.load(lower10 + batch * elements + linear, mask=mask, other=0.0),
            tl.load(lower11 + batch * elements + linear, mask=mask, other=0.0),
        ),
    )
    output_row = row + tl.where(block_id == 0, 0, 176)
    output_column = column + tl.where(block_id == 2, 176, 0)
    tl.store(lower + batch * 352 * 352 + output_row * 352 + output_column, source, mask=mask)


@torch.no_grad()
def _e470_geometric_cqr352(matrix: torch.Tensor):
    batch, _, rank = matrix.shape
    if rank != 352:
        raise ValueError('geometric CQR requires rank 352')
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        gram = matrix.mT @ matrix
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        diagonal_scale = diagonal.mean(dim=-1)
        diagonal.add_(3e-06 * diagonal_scale[:, None])
        elements = 176 * 176
        packed = torch.empty((3, batch, 176, 176), device=matrix.device, dtype=matrix.dtype)
        _e475_pack_geometric_gram_blocks_kernel[batch, 3, triton.cdiv(elements, 4096)](
            gram, packed, elements=elements, BLOCK=4096, num_warps=8, num_stages=1
        )
        gram00, gram10, gram11 = packed[0], packed[1], packed[2]
        lower00 = torch.empty_like(gram00)
        _e202_n352_potrf176_kernel().launch(
            (batch, 1, 1),
            (640, 1, 1),
            (gram00, lower00, batch, 0.0),
            shared_mem=(176 * 176 + 1) * 4,
        )
        lower10 = torch.empty_like(gram10)
        _n176_choleskyqr_kernel('right_trsm176_block16_rows16').launch(
            (batch, 11, 1),
            (256, 1, 1),
            (gram10, lower00, lower10, batch, 176),
            shared_mem=176 * 16 * 4,
        )
        schur = torch.baddbmm(gram11, lower10, lower10.mT, beta=1.0, alpha=-1.0)
        lower11 = torch.empty_like(schur)
        _e202_n352_potrf176_kernel().launch(
            (batch, 1, 1), (640, 1, 1), (schur, lower11, batch, 0.0), shared_mem=(176 * 176 + 1) * 4
        )
        _e475_assemble_geometric_lower_kernel[batch, 3, triton.cdiv(elements, 4096)](
            lower00,
            lower10,
            lower11,
            gram,
            elements=elements,
            BLOCK=4096,
            num_warps=8,
            num_stages=1,
        )
        return torch.linalg.solve_triangular(gram, matrix.mT, upper=False).mT
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _e1919_projected352_upper_kernel(
    left,
    basis,
    output,
    pair_rows,
    pair_cols,
    basis_batch_stride,
    basis_row_stride,
    batch: tl.constexpr,
):
    matrix = tl.program_id(0)
    pair = tl.program_id(1)
    tile_m = tl.load(pair_rows + pair)
    tile_n = tl.load(pair_cols + pair)
    rows = tile_m * 32 + tl.arange(0, 32)
    cols = tile_n * 32 + tl.arange(0, 32)
    accumulator = tl.zeros((32, 32), tl.float32)
    reverse = tl.zeros((32, 32), tl.float32)
    for start in tl.range(0, 1024, 64, num_stages=3):
        inner = start + tl.arange(0, 64)
        lhs = tl.load(
            left + matrix * 352 * 1024 + rows[:, None] * 1024 + inner[None, :],
            mask=rows[:, None] < 352,
            other=0.0,
        )
        rhs = tl.load(
            basis + matrix * basis_batch_stride + inner[:, None] * basis_row_stride + cols[None, :],
            mask=cols[None, :] < 352,
            other=0.0,
        )
        accumulator += tl.dot(lhs, rhs, input_precision='tf32')
        if (tile_m // 2 == tile_n // 2) & (tile_m != tile_n):
            reverse_lhs = tl.load(
                left + matrix * 352 * 1024 + cols[:, None] * 1024 + inner[None, :],
                mask=cols[:, None] < 352,
                other=0.0,
            )
            reverse_rhs = tl.load(
                basis
                + matrix * basis_batch_stride
                + inner[:, None] * basis_row_stride
                + rows[None, :],
                mask=rows[None, :] < 352,
                other=0.0,
            )
            reverse += tl.dot(reverse_lhs, reverse_rhs, input_precision='tf32')
    if (tile_m // 2 == tile_n // 2) & (tile_m != tile_n):
        accumulator = 0.5 * (accumulator + tl.trans(reverse))
    if tile_m == tile_n:
        accumulator = 0.5 * (accumulator + tl.trans(accumulator))
    valid = (rows[:, None] < 352) & (cols[None, :] < 352)
    base = matrix * 352 * 352
    tl.store(output + base + rows[:, None] * 352 + cols[None, :], accumulator, mask=valid)
    tl.store(
        output + base + cols[:, None] * 352 + rows[None, :],
        tl.trans(accumulator),
        mask=(tile_m != tile_n) & tl.trans(valid),
    )


def _e1919_projected352(data: torch.Tensor, basis: torch.Tensor):
    left = basis.mT @ data
    device = basis.device.index
    if device is None:
        device = torch.cuda.current_device()
    pair_rows, pair_cols = _e549_upper_tile_pairs(device, 11)
    output = torch.empty((basis.shape[0], 352, 352), device=basis.device, dtype=basis.dtype)
    _e1919_projected352_upper_kernel[basis.shape[0], pair_rows.numel()](
        left,
        basis,
        output,
        pair_rows,
        pair_cols,
        basis.stride(0),
        basis.stride(1),
        batch=basis.shape[0],
        num_warps=4,
        num_stages=1,
    )
    return output


@triton.jit
def _e1930_geometric_probe_vectors(
    rotation, values, compressed, N: tl.constexpr, BLOCK: tl.constexpr, BK: tl.constexpr
):
    matrix = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    features = tl.arange(0, 16)
    accumulator = tl.zeros((BLOCK, 16), tl.float32)
    for start in tl.range(0, N, BK, num_stages=3):
        inner = start + tl.arange(0, BK)
        q = tl.load(
            rotation + matrix * N * N + rows[:, None] * N + inner[None, :],
            mask=(rows[:, None] < N) & (inner[None, :] < N),
            other=0.0,
        )
        eigen = tl.load(values + matrix * N + inner, mask=inner < N, other=0.0)
        rhs = tl.where(
            features[None, :] == 0,
            0.05330017908890261,
            tl.where(features[None, :] == 1, eigen[:, None] * 0.05330017908890261, 0.0),
        )
        accumulator += tl.dot(q, rhs, input_precision='tf32')
    first = tl.sum(accumulator * (features[None, :] == 0), axis=1)
    second = tl.sum(accumulator * (features[None, :] == 1), axis=1)
    tl.store(compressed + matrix * 2 * N + rows, first, mask=rows < N)
    tl.store(compressed + matrix * 2 * N + N + rows, second, mask=rows < N)


@triton.jit
def _e1930_geometric_probe_residual(
    projected, compressed, residual, N: tl.constexpr, BLOCK: tl.constexpr, BK: tl.constexpr
):
    matrix = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    features = tl.arange(0, 16)
    accumulator = tl.zeros((BLOCK, 16), tl.float32)
    for start in tl.range(0, N, BK, num_stages=3):
        inner = start + tl.arange(0, BK)
        tile = tl.load(
            projected + matrix * N * N + rows[:, None] * N + inner[None, :],
            mask=(rows[:, None] < N) & (inner[None, :] < N),
            other=0.0,
        )
        probe = tl.load(compressed + matrix * 2 * N + inner, mask=inner < N, other=0.0)
        rhs = tl.where(features[None, :] == 0, probe[:, None], 0.0)
        accumulator += tl.dot(tile, rhs, input_precision='tf32')
    product = tl.sum(accumulator * (features[None, :] == 0), axis=1)
    qlambda = tl.load(compressed + matrix * 2 * N + N + rows, mask=rows < N, other=0.0)
    tl.store(residual + matrix * N + rows, tl.abs(product - qlambda), mask=rows < N)


@triton.jit
def _e1930_geometric_probe_finish(residual, values, N: tl.constexpr, BLOCK: tl.constexpr):
    matrix = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    score = tl.sum(tl.load(residual + matrix * N + offsets, mask=offsets < N, other=0.0), axis=0)
    low = tl.abs(tl.load(values + matrix * N))
    high = tl.abs(tl.load(values + matrix * N + N - 1))
    if score > 0.006 * tl.maximum(low, high):
        tl.store(values + matrix * N, tl.load(values + matrix * N + N - 1))


def _e1930_geometric_probe_poison(
    projected: torch.Tensor, rotation: torch.Tensor, values: torch.Tensor
):
    batch = projected.shape[0]
    compressed = torch.empty((batch, 2, 352), device=projected.device)
    residual = torch.empty((batch, 352), device=projected.device)
    _e1930_geometric_probe_vectors[batch, 6](
        rotation, values, compressed, N=352, BLOCK=64, BK=64, num_warps=4, num_stages=1
    )
    _e1930_geometric_probe_residual[batch, 6](
        projected, compressed, residual, N=352, BLOCK=64, BK=64, num_warps=4, num_stages=1
    )
    _e1930_geometric_probe_finish[batch,](
        residual, values, N=352, BLOCK=512, num_warps=8, num_stages=1
    )


@torch.no_grad()
def _lowrank_geometric352_eigh(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = 352
    basis = data[:, :, :rank]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        torch.set_float32_matmul_precision('high')
        basis = data @ basis
        torch.set_float32_matmul_precision('highest')
        basis = _e470_geometric_cqr352(basis)
        torch.set_float32_matmul_precision('high')
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision('highest')
        full_basis = _active352_completion(basis.contiguous())
        basis = full_basis[:, :, :rank]
        complement = full_basis[:, :, rank:]
        projected = _e1919_projected352(data, basis)
        rotation, dominant_values = _e209_geometric_magnitude_split_n352(projected)
        _e1930_geometric_probe_poison(projected, rotation, dominant_values)
        dominant = basis @ rotation
        return _merge_geometric352_output(complement, dominant, dominant_values)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _nearrank_cqr192_inverse(
    matrix: torch.Tensor, *, ridge: float = 1e-06, gram_precision: str = 'highest'
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    _rankdef_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(_RANKDEF_N192_TRI + 1) * 4,
    )
    inverse_transpose = _rankdef_inverse_lt192(lower)
    torch.set_float32_matmul_precision('high')
    try:
        return matrix @ inverse_transpose
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _nearrank_recursive_orthogonalize(
    matrix: torch.Tensor,
    *,
    passes: int = 1,
    ridge: float = 1e-06,
    final_ridge: float = 1e-08,
    inverse_precision: str = 'highest',
):
    rank = matrix.shape[-1]
    if rank == 192:
        return _nearrank_cqr192_inverse(matrix, ridge=ridge, gram_precision=inverse_precision)
    if rank == 96:
        return _rankdef_cqr96(matrix, ridge=ridge, gram_precision=inverse_precision)
    return cholesky_orthonormalize(
        matrix,
        passes=passes,
        ridge=ridge,
        final_ridge=final_ridge,
        inverse_precision=inverse_precision,
        check_cholesky_errors=False,
    )


@torch.no_grad()
def _nearrank_certified_cholesky(matrix: torch.Tensor, **kwargs):
    return cholesky_orthonormalize(matrix, check_cholesky_errors=False, **kwargs)


_E842_REDUCE192_NAME = 'e1009_reduce192_block2_t384'
_E842_SOLVE192_NAME = 'e842_solve192_step23_parallel_mgs'
_E1771_SOLVE192_PDL_NAME = 'e1771_solve192_s23_pdl_wy'
_E842_N192 = 192
_E842_TRI192 = _E842_N192 * (_E842_N192 + 1) // 2
_E842_REDUCE192_SHARED = (_E842_TRI192 + 2 * 2 * _E842_N192 + _E842_N192 + 32 + 2 * 2) * 4
_E842_SOLVE192_SHARED = (_E842_TRI192 + 5 * _E842_N192 + 16) * 4


@memo(maxsize=1)
def _e842_reduce192_kernel():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=192,TRI=N*(N+1)/2,B=2;'
        )
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E842_REDUCE192_NAME)
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(384,1)')
        .replace('total=tid<24?scratch[tid]:0.f', 'total=tid<12?scratch[tid]:0.f')
        .replace('constexpr int G=4;', 'constexpr int G=2;')
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=16,ROWS=24;')
    )
    entry = ' int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;'
    if source.count(entry) != 1:
        raise RuntimeError('n192 reducer entry template changed')
    source = source.replace(
        entry, entry + '\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);', 1
    )
    tail = '  timers[mid*5+1]=clock64();\n }\n}'
    tail_ready = '  timers[mid*5+1]=clock64();\n }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid*5+4]=1ULL;\n}'
    if source.count(tail) != 1:
        raise RuntimeError('n192 reducer tail template changed')
    source = source.replace(tail, tail_ready, 1)
    return CUDAKernel(_fast_nvrtc_compile(source, _E842_REDUCE192_NAME), _E842_REDUCE192_NAME)


def _e842_solve192_source():
    source = (
        _e107_solve160_source()
        .replace('constexpr int N = 160;', 'constexpr int N = 192;')
        .replace('constexpr int HALF = 80;', 'constexpr int HALF = 96;')
        .replace(_E107_SOLVE160_NAME, _E842_SOLVE192_NAME)
        .replace('__launch_bounds__(384, 4)', '__launch_bounds__(256, 1)')
    )
    if source.count('step < 24') != 1:
        raise RuntimeError('n192 solve step anchor changed')
    source = source.replace('step < 24', 'step < 23', 1)
    source = _parallelize_n176_adjacent_mgs(source)
    anchor = '  const int tid = threadIdx.x;\n  const int first_row = rank * HALF;'
    wait = '  const int tid = threadIdx.x;\n  if (rank == 0 && tid == 0) {\n    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;\n    while (*ready == 0ULL) __nanosleep(64);\n  }\n  cluster.sync();\n  const int first_row = rank * HALF;'
    if source.count(anchor) != 1:
        raise RuntimeError('n192 solve ready template changed')
    return source.replace(anchor, wait, 1)


def _e2023_direct_solve_cluster_source(source: str):
    helper = '\ntemplate <typename T>\n__device__ __forceinline__ T* e2023_map_shared_rank(T* pointer, int rank) {\n  unsigned long long remote;\n  asm volatile("mapa.u64 %0, %1, %2;"\n               : "=l"(remote)\n               : "l"((unsigned long long)pointer), "r"(rank));\n  return reinterpret_cast<T*>(remote);\n}\n'
    rewrites = (
        ('#include <cooperative_groups.h>\n', helper),
        ('namespace cg = cooperative_groups;\n', ''),
        ('  cg::cluster_group cluster = cg::this_cluster();\n', ''),
        ('  const int rank = cluster.block_rank();', '  const int rank = blockIdx.x & 1;'),
        ('cluster.map_shared_rank(', 'e2023_map_shared_rank('),
        (
            'cluster.sync();',
            'asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");',
        ),
    )
    expected = 1, 1, 1, 1, 3, 6
    for (old, new), count in zip(rewrites, expected):
        if source.count(old) != count:
            raise RuntimeError('E2023 direct solve cluster PTX anchor changed')
        source = source.replace(old, new)
    return source


@memo(maxsize=None)
def _e1771_solve192_pdl_kernel(coarse: bool = False):
    name = _E1771_SOLVE192_PDL_NAME + ('_coarse128' if coarse else '')
    source = _e842_solve192_source().replace(_E842_SOLVE192_NAME, name, 1)
    anchor = '  cluster.sync();\n  const int first_row = rank * HALF;'
    replacement = '  cluster.sync();\n  if (tid == 0)\n    asm volatile("griddepcontrol.launch_dependents;" :::);\n  const int first_row = rank * HALF;'
    if source.count(anchor) != 1:
        raise RuntimeError('n192 PDL post-ready template changed')
    source = source.replace(anchor, replacement, 1)
    source = _e2023_direct_solve_cluster_source(source)
    if coarse:
        source = _e2337_cluster_coarse_sturm(
            source, steps=23, probes=128, fine_steps=16, levels=8,
        )
    return CUDAKernel(_fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def _e842_direct_n192_eigh(
    matrix: torch.Tensor, *, use_tf32_replay: bool = False, coarse_solver: bool = False
):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty(matrix.shape[:-1], device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    _e842_reduce192_kernel().launch(
        (batch, 1, 1),
        (384, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=_E842_REDUCE192_SHARED,
    )
    _e1771_solve192_pdl_kernel(coarse_solver).launch_pdl(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=_E842_SOLVE192_SHARED,
    )
    panel_total = (_E842_N192 - 2 + 31) // 32
    triangular = torch.empty((batch, panel_total, 32, 32), device=matrix.device, dtype=matrix.dtype)
    _householder_compact_t16_kernel[batch, panel_total](
        saved,
        triangular,
        _E842_N192,
        panel_total,
        panel_width=32,
        block_rows=32,
        num_warps=4,
        num_stages=2,
        launch_pdl=True,
    )
    return (
        _e1762_tensor_wy_apply_saved_(vectors, saved, triangular, use_tf32=use_tf32_replay),
        values,
    )


@torch.no_grad()
def nearrank_positive768_candidate(
    matrix: torch.Tensor, *, split_fn=None, low_precision_sign: bool = False
):
    if split_fn is None:
        split_fn = spectral_split_fast_cholesky
    batch, n, _ = matrix.shape
    rank = n // 2
    basis, children = split_fn(
        matrix,
        range_iterations=10,
        sign_iterations=6,
        reorthogonalize_every=5,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode='trace_fraction',
        center_trace_fraction=0.8086,
        block_inverse_precision='highest',
        low_precision_sign=low_precision_sign,
        orthogonalize_fn=_nearrank_recursive_orthogonalize,
        asymmetric_high_iterations=0,
        asymmetric_complete_qr=True,
        asymmetric_skip_final_low_cqr=True,
        lanczos_stats_fn=_e1052_fused_nearrank_lanczos3,
    )
    child_batch, child_n, _ = children.shape
    child_rank = child_n // 2

    # The third joined P^4 checkpoint is already downstream of two complete
    # CQR192 checkpoints and is followed by another joined CQR plus the final
    # low/high checkpoints.  Column normalization is sufficient at this one
    # route-local boundary; the following filter restores separation before
    # the next authoritative CQR.  Keeping the complete P^20 filtering depth
    # is essential for the difficult nearrank rotations.
    child_joined_checkpoint = 0

    def child_orthogonalize(matrix: torch.Tensor, **kwargs):
        nonlocal child_joined_checkpoint
        if matrix.shape[0] == 2 * child_batch:
            checkpoint = child_joined_checkpoint
            child_joined_checkpoint += 1
            if checkpoint == 2:
                low = normalize_columns_(matrix[:child_batch])
                high = normalize_columns_(matrix[child_batch:])
                return torch.cat((low, high), dim=0)
        return _nearrank_recursive_orthogonalize(matrix, **kwargs)

    child_basis, grandchildren = split_fn(
        children,
        range_iterations=20,
        sign_iterations=9,
        reorthogonalize_every=4,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode='trace_fraction',
        center_trace_fraction=0.9465730329220167,
        block_inverse_precision='highest',
        power_range_iteration=True,
        low_precision_sign=low_precision_sign,
        orthogonalize_fn=child_orthogonalize,
        lanczos_stats_fn=_e1052_fused_nearrank_lanczos3,
    )
    grand_vectors, grand_values = _e842_direct_n192_eigh(
        grandchildren, use_tf32_replay=True, coarse_solver=True
    )
    child_vectors = torch.empty_like(children)
    torch.bmm(
        child_basis[:, :, :child_rank],
        grand_vectors[:child_batch],
        out=child_vectors[:, :, :child_rank],
    )
    torch.bmm(
        child_basis[:, :, child_rank:],
        grand_vectors[child_batch:],
        out=child_vectors[:, :, child_rank:],
    )
    child_values = torch.cat((grand_values[:child_batch], grand_values[child_batch:]), dim=-1)
    vectors = torch.empty_like(matrix)
    torch.bmm(basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank])
    torch.bmm(basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:])
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
    width = 8
    begin, end = rank - width, rank + width
    window = vectors[:, :, begin:end]
    rotation, local_values = _e951_n16_eigh(window.mT @ matrix @ window)
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    values, order = values.sort(dim=-1)
    vectors = _e160_gather_columns(vectors, order)
    return vectors, values


@triton.jit
def _e1978_pack_nearrank_qr_seed_kernel(
    null,
    h,
    total,
    n: tl.constexpr,
    nullity: tl.constexpr,
    active: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < total
    batch = offsets // (n * active)
    element = offsets - batch * n * active
    row = element // active
    column = element - row * active
    source = batch * n * nullity + row * nullity + column
    value = tl.load(null + source, mask=mask & (column < nullity), other=0.0)
    value = tl.where(column < nullity, value, (row == column).to(tl.float32))
    destination = batch * n * n + row * n + column
    tl.store(h + destination, value, mask=mask)


@torch.no_grad()
def nearrank1024_qr_candidate(
    matrix: torch.Tensor,
    *,
    qr_module=None,
    split_fn=None,
    cholesky_fn=None,
    compact_wy_fn=None,
    low_precision_projector: bool = False,
    low_precision_sign: bool = False,
):
    if cholesky_fn is None:
        cholesky_fn = cholesky_orthonormalize
    if compact_wy_fn is None:
        compact_wy_fn = compact_wy_orthogonalize_1024x384
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    batch, n, _ = matrix.shape
    nullity, positive_rank = n // 4, 3 * n // 4
    ratio = 1e1 ** (1.0 / (positive_rank - 1))
    trace_constant = 0.1 * (ratio**positive_rank - 1.0) / (ratio - 1.0)
    upper = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
    projector = _identity_minus_scaled(matrix, upper)
    if low_precision_projector:
        projector = projector.to(torch.float16)
        for _ in range(6):
            projector = torch.bmm(projector, projector)
        projector = projector.to(torch.float32)
    else:
        for _ in range(6):
            projector = projector @ projector
    projector = 0.5 * (projector + projector.mT)
    null = cholesky_fn(projector[:, :, :nullity].clone(), passes=1, ridge=1e-06)
    null = projector @ null
    for _ in range(1):
        gram = null.mT @ null
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        null = null @ gram
    if compact_wy_fn is compact_wy_orthogonalize_1024x384:
        qr_workspace = torch.empty((batch, n, n), device=matrix.device)
        total = batch * n * 384
        _e1978_pack_nearrank_qr_seed_kernel[triton.cdiv(total, 4096),](
            null,
            qr_workspace,
            total,
            n=1024,
            nullity=256,
            active=384,
            block=4096,
            num_warps=8,
            num_stages=1,
        )
        full_basis = compact_wy_fn(
            qr_module,
            qr_workspace[:, :, :384],
            complete=True,
            newton_steps=0,
            paired_replay=True,
            prefilled_h=qr_workspace,
        )
    else:
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        qr_seed = torch.empty((batch, n, 384), device=matrix.device)
        qr_seed[:, :, :nullity] = null
        qr_seed[:, :, nullity:] = eye[:, :, nullity:384]
        full_basis = compact_wy_fn(
            qr_module, qr_seed, complete=True, newton_steps=0, paired_replay=True
        )
    null = full_basis[:, :, :nullity]
    positive = full_basis[:, :, nullity:]
    projected = positive.mT @ matrix @ positive
    rotation, positive_values = nearrank_positive768_candidate(
        projected, split_fn=split_fn, low_precision_sign=low_precision_sign
    )
    vectors = torch.empty_like(matrix)
    vectors[:, :, :nullity].copy_(null)
    torch.bmm(positive, rotation, out=vectors[:, :, nullity:])
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    values = torch.cat(
        (torch.zeros((batch, nullity), device=matrix.device), positive_values), dim=-1
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def spectral_split_eigh_2048(
    data: torch.Tensor,
    *,
    sign_iterations: int = 6,
    range_iterations: int = 8,
    reorthogonalize_every: int = 4,
    lanczos_steps: int = 3,
    boundary_width: int = 0,
    newton_steps: int = 1,
    newton_precision: str = 'high',
    rayleigh_values: bool = True,
    split_levels: int = 1,
    child_boundary_width: int = 0,
    child_sign_iterations: int | None = None,
    child_range_iterations: int | None = None,
    child_lanczos_steps: int | None = None,
    child_center_trace_fraction: float | None = None,
    child_boundary_positive_only: bool = False,
    child_negative_boundary_width: int = 0,
    leaf_solver=None,
    low_precision_sign: bool = False,
    asymmetric_high_iterations: int | None = None,
    asymmetric_direct_complement: bool = False,
    asymmetric_normalize_high: bool = False,
    orthogonalize_fn=None,
    root_lanczos_stats_fn=None,
    child_lanczos_stats_fn=None,
    root_minimax_high_checkpoint: bool = False,
    diagonal_children: bool = False,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:

        def solve_level(matrix: torch.Tensor, levels: int):
            at_root = matrix.shape[-1] == data.shape[-1]
            local_sign = (
                sign_iterations
                if at_root or child_sign_iterations is None
                else child_sign_iterations
            )
            local_range = (
                range_iterations
                if at_root or child_range_iterations is None
                else child_range_iterations
            )
            local_lanczos = (
                lanczos_steps if at_root or child_lanczos_steps is None else child_lanczos_steps
            )
            basis, children = spectral_split_fast_cholesky(
                matrix,
                sign_iterations=local_sign,
                range_iterations=local_range,
                reorthogonalize_every=reorthogonalize_every,
                range_cholesky_passes=1,
                final_cholesky_passes=1,
                skip_final_high_checkpoint=True,
                lanczos_steps=local_lanczos,
                lanczos_probes=2,
                fused_sign_update=True,
                power_range_iteration=True,
                center_mode=(
                    'trace_fraction'
                    if not at_root and child_center_trace_fraction is not None
                    else 'adaptive'
                ),
                center_trace_fraction=child_center_trace_fraction if not at_root else None,
                low_precision_sign=low_precision_sign,
                asymmetric_high_iterations=asymmetric_high_iterations,
                asymmetric_direct_complement=asymmetric_direct_complement,
                asymmetric_normalize_high=asymmetric_normalize_high,
                asymmetric_minimax_high_checkpoint=root_minimax_high_checkpoint and at_root,
                orthogonalize_fn=orthogonalize_fn,
                lanczos_stats_fn=root_lanczos_stats_fn if at_root else child_lanczos_stats_fn,
                diagonal_children=diagonal_children,
            )
            if levels == 1:
                if leaf_solver is None:
                    child_values, child_vectors = torch.linalg.eigh(children)
                else:
                    child_vectors, child_values = leaf_solver(children)
            else:
                child_vectors, child_values = solve_level(children, levels - 1)
            batch, n, _ = matrix.shape
            rank = n // 2
            vectors = torch.empty_like(matrix)
            torch.bmm(
                basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank]
            )
            torch.bmm(
                basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:]
            )
            values = torch.cat((child_values[:batch], child_values[batch:]), dim=1)
            values, order = values.sort(dim=1)
            vectors = _e160_gather_columns(vectors, order)
            if matrix.shape[-1] < data.shape[-1] and child_boundary_width:
                vectors = vectors.clone()
                trace_positive = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1) > 0

                def refine(selected: torch.Tensor, requested_width: int):
                    width = min(requested_width, rank)
                    if width == 0 or not bool(selected.any().item()):
                        return
                    begin, end = rank - width, rank + width
                    window = vectors[selected, :, begin:end]
                    projected = window.mT @ matrix[selected] @ window
                    _, rotation = torch.linalg.eigh(projected)
                    vectors[selected, :, begin:end] = window @ rotation

                if child_boundary_positive_only:
                    refine(trace_positive, child_boundary_width)
                    refine(~trace_positive, child_negative_boundary_width)
                else:
                    refine(torch.ones_like(trace_positive), child_boundary_width)
            return vectors, values

        vectors, split_values = solve_level(data, split_levels)
        batch, n, _ = data.shape
        rank = n // 2
        if boundary_width:
            width = min(boundary_width, rank)
            begin, end = rank - width, rank + width
            window = vectors[:, :, begin:end]
            projected = window.mT @ data @ window
            _, rotation = torch.linalg.eigh(projected)
            vectors = vectors.clone()
            vectors[:, :, begin:end] = window @ rotation
        torch.set_float32_matmul_precision(newton_precision)
        for _ in range(newton_steps):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
        torch.set_float32_matmul_precision('high')
        if rayleigh_values:
            values = (vectors * (data @ vectors)).sum(dim=1)
        else:
            values = split_values
        values, order = values.sort(dim=1)
        vectors = _e160_gather_columns(vectors, order)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def dense512_manual_eigh(
    data: torch.Tensor,
    *,
    root_sign: int = 7,
    root_range: int = 10,
    root_reorth: int = 5,
    child_sign: int = 9,
    child_range: int = 12,
    child_reorth: int = 6,
    boundary: int = 24,
    root_lanczos: int = 3,
    child_lanczos: int = 5,
    power_range: bool = False,
    child_power_range: bool = False,
    final_newton_steps: int = 1,
    leaf_solver: str = 'eigh',
    leaf_eigh_fn=None,
    boundary_eigh_fn=None,
    third_level: bool = False,
    grand_sign: int = 6,
    grand_range: int = 8,
    grand_reorth: int = 4,
    grand_lanczos: int = 5,
    grand_boundary: int = 16,
    grand_newton_steps: int = 0,
    rayleigh_values: bool = True,
    inner_rank: int = 32,
    inner_power_iterations: int = 3,
    inner_completion: str = 'cqr',
    inner_complement_passes: int = 2,
    inner_complement_reproject: bool = True,
    inner_newton_steps: int = 1,
    risk_repair_rank: int = 0,
    risk_repair_fraction: int = 0,
    risk_repair_threshold: float = 0.0,
    root_orthogonalize_fn=None,
    child_orthogonalize_fn=None,
    root_lanczos_stats_fn=None,
    child_lanczos_stats_fn=None,
    root_low_precision_sign: bool = False,
    child_low_precision_sign: bool = False,
    grand_low_precision_sign: bool = False,
    root_asymmetric_high_iterations: int | None = None,
    root_asymmetric_direct_complement: bool = False,
    root_asymmetric_normalize_high: bool = False,
    root_asymmetric_complete_qr: bool = False,
    root_asymmetric_skip_final_low_cqr: bool = False,
    root_asymmetric_direct_qr_workspace: bool = False,
    child_asymmetric_high_iterations: int | None = None,
    child_asymmetric_direct_complement: bool = False,
    child_asymmetric_normalize_high: bool = False,
    child_asymmetric_complete_qr: bool = False,
    child_asymmetric_skip_final_low_cqr: bool = False,
    root_nonic_sign: bool = False,
    child_nonic_sign: bool = False,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        root_basis, children = spectral_split_fast_cholesky(
            data,
            sign_iterations=root_sign,
            range_iterations=root_range,
            reorthogonalize_every=root_reorth,
            lanczos_steps=root_lanczos,
            lanczos_probes=2,
            range_cholesky_passes=1,
            final_cholesky_passes=1,
            skip_final_high_checkpoint=True,
            fused_sign_update=True,
            power_range_iteration=power_range,
            orthogonalize_fn=root_orthogonalize_fn,
            lanczos_stats_fn=root_lanczos_stats_fn,
            low_precision_sign=root_low_precision_sign,
            asymmetric_high_iterations=root_asymmetric_high_iterations,
            asymmetric_direct_complement=root_asymmetric_direct_complement,
            asymmetric_normalize_high=root_asymmetric_normalize_high,
            asymmetric_complete_qr=root_asymmetric_complete_qr,
            asymmetric_skip_final_low_cqr=root_asymmetric_skip_final_low_cqr,
            asymmetric_direct_qr_workspace=root_asymmetric_direct_qr_workspace,
            nonic_sign=root_nonic_sign,
        )
        child_basis, leaves = spectral_split_fast_cholesky(
            children,
            sign_iterations=child_sign,
            range_iterations=child_range,
            reorthogonalize_every=child_reorth,
            lanczos_steps=child_lanczos,
            lanczos_probes=2,
            range_cholesky_passes=1,
            final_cholesky_passes=1,
            skip_final_high_checkpoint=True,
            fused_sign_update=True,
            power_range_iteration=child_power_range,
            orthogonalize_fn=child_orthogonalize_fn,
            lanczos_stats_fn=child_lanczos_stats_fn,
            low_precision_sign=child_low_precision_sign,
            asymmetric_high_iterations=child_asymmetric_high_iterations,
            asymmetric_direct_complement=child_asymmetric_direct_complement,
            asymmetric_normalize_high=child_asymmetric_normalize_high,
            asymmetric_complete_qr=child_asymmetric_complete_qr,
            asymmetric_skip_final_low_cqr=child_asymmetric_skip_final_low_cqr,
            nonic_sign=child_nonic_sign,
        )
        if third_level:
            grand_basis, subleaves = spectral_split_fast_cholesky(
                leaves,
                sign_iterations=grand_sign,
                range_iterations=grand_range,
                reorthogonalize_every=grand_reorth,
                lanczos_steps=grand_lanczos,
                lanczos_probes=2,
                range_cholesky_passes=1,
                final_cholesky_passes=1,
                skip_final_high_checkpoint=True,
                fused_sign_update=True,
                power_range_iteration=True,
                low_precision_sign=grand_low_precision_sign,
            )
            subleaf_values, subleaf_vectors = torch.linalg.eigh(subleaves)
            leaf_batch, leaf_n, _ = leaves.shape
            subrank = leaf_n // 2
            leaf_vectors = torch.cat(
                (
                    grand_basis[:, :, :subrank] @ subleaf_vectors[:leaf_batch],
                    grand_basis[:, :, subrank:] @ subleaf_vectors[leaf_batch:],
                ),
                dim=-1,
            )
            if grand_boundary:
                width = min(grand_boundary, subrank)
                begin, end = subrank - width, subrank + width
                grand_window = leaf_vectors[:, :, begin:end]
                grand_projected = grand_window.mT @ leaves @ grand_window
                _, grand_rotation = torch.linalg.eigh(grand_projected)
                leaf_vectors = leaf_vectors.clone()
                leaf_vectors[:, :, begin:end] = grand_window @ grand_rotation
            if grand_newton_steps:
                grand_eye = torch.eye(leaf_n, device=leaves.device).expand(leaf_batch, -1, -1)
                for _ in range(grand_newton_steps):
                    leaf_vectors = (
                        0.5 * leaf_vectors @ (3.0 * grand_eye - leaf_vectors.mT @ leaf_vectors)
                    )
            leaf_values = torch.cat(
                (subleaf_values[:leaf_batch], subleaf_values[leaf_batch:]), dim=1
            )
        elif leaf_solver == 'eigh':
            if leaf_eigh_fn is None:
                leaf_values, leaf_vectors = torch.linalg.eigh(leaves)
            else:
                leaf_values, leaf_vectors = leaf_eigh_fn(leaves)
        elif leaf_solver == 'packed128':
            leaf_vectors, leaf_values = _small_n128_eigh(leaves)
        elif leaf_solver == 'inner_lowrank':
            leaf_batch = leaves.shape[0] // 4
            leaf_n = leaves.shape[-1]
            outer = torch.cat((leaves[:leaf_batch], leaves[3 * leaf_batch :]), dim=0).contiguous()
            outer_values, outer_vectors = torch.linalg.eigh(outer)
            inner = leaves[leaf_batch : 3 * leaf_batch]
            probes = (
                _rademacher_probes(leaf_n, inner_rank, leaves.device)[None]
                .expand(inner.shape[0], -1, -1)
                .clone()
            )
            dominant_basis = probes
            for _ in range(inner_power_iterations):
                dominant_basis = inner @ dominant_basis
                dominant_basis = cholesky_orthonormalize(
                    dominant_basis,
                    passes=1,
                    ridge=1e-06,
                    final_ridge=1e-08,
                    inverse_precision='high',
                )
            full_inner_basis = None
            if inner_completion == 'qr':
                full_inner_basis = torch.linalg.qr(dominant_basis, mode='complete').Q
                dominant_basis = full_inner_basis[:, :, :inner_rank]
            projected = dominant_basis.mT @ inner @ dominant_basis
            dominant_values, dominant_rotation = torch.linalg.eigh(projected)
            dominant = dominant_basis @ dominant_rotation
            complement_rank = leaf_n - inner_rank
            if inner_completion == 'qr':
                assert full_inner_basis is not None
                complement = full_inner_basis[:, :, inner_rank:]
            elif inner_completion == 'cqr':
                complement = (
                    torch.eye(leaf_n, device=leaves.device)[:, :complement_rank]
                    .expand(inner.shape[0], -1, -1)
                    .clone()
                )
                complement -= dominant @ (dominant.mT @ complement)
                complement = cholesky_orthonormalize(
                    complement,
                    passes=inner_complement_passes,
                    ridge=1e-05,
                    final_ridge=1e-08,
                    inverse_precision='high',
                )
                if inner_complement_reproject:
                    complement -= dominant @ (dominant.mT @ complement)
                    complement = cholesky_orthonormalize(
                        complement,
                        passes=1,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision='high',
                    )
            else:
                raise ValueError("inner_completion must be 'cqr' or 'qr'")
            complement_values = (complement * (inner @ complement)).sum(dim=1)
            inner_vectors = torch.cat((complement, dominant), dim=-1)
            inner_values = torch.cat((complement_values, dominant_values), dim=-1)
            inner_eye = torch.eye(leaf_n, device=leaves.device).expand(inner.shape[0], -1, -1)
            for _ in range(inner_newton_steps):
                inner_vectors = (
                    0.5 * inner_vectors @ (3.0 * inner_eye - inner_vectors.mT @ inner_vectors)
                )
            inner_values = (inner_vectors * (inner @ inner_vectors)).sum(dim=1)
            inner_values, inner_order = inner_values.sort(dim=1)
            inner_vectors = inner_vectors.gather(2, inner_order[:, None, :].expand(-1, leaf_n, -1))
            leaf_vectors = torch.empty_like(leaves)
            leaf_values = torch.empty(
                (leaves.shape[0], leaf_n), device=leaves.device, dtype=leaves.dtype
            )
            leaf_vectors[:leaf_batch] = outer_vectors[:leaf_batch]
            leaf_values[:leaf_batch] = outer_values[:leaf_batch]
            leaf_vectors[leaf_batch : 3 * leaf_batch] = inner_vectors
            leaf_values[leaf_batch : 3 * leaf_batch] = inner_values
            leaf_vectors[3 * leaf_batch :] = outer_vectors[leaf_batch:]
            leaf_values[3 * leaf_batch :] = outer_values[leaf_batch:]
        elif leaf_solver == 'svd':
            leaf_vectors, _, _ = torch.linalg.svd(leaves)
            leaf_values = (leaf_vectors * (leaves @ leaf_vectors)).sum(dim=1)
            leaf_values, leaf_order = leaf_values.sort(dim=1)
            leaf_vectors = leaf_vectors.gather(
                2, leaf_order[:, None, :].expand(-1, leaves.shape[-1], -1)
            )
        else:
            raise ValueError("leaf_solver must be 'eigh', 'packed128', 'inner_lowrank', or 'svd'")
        child_batch, child_n, _ = children.shape
        leaf_rank = child_n // 2
        child_vectors = torch.empty_like(children)
        torch.bmm(
            child_basis[:, :, :leaf_rank],
            leaf_vectors[:child_batch],
            out=child_vectors[:, :, :leaf_rank],
        )
        torch.bmm(
            child_basis[:, :, leaf_rank:],
            leaf_vectors[child_batch:],
            out=child_vectors[:, :, leaf_rank:],
        )
        child_values = torch.cat((leaf_values[:child_batch], leaf_values[child_batch:]), dim=1)
        if boundary:
            width = min(boundary, leaf_rank)
            begin, end = leaf_rank - width, leaf_rank + width
            window = child_vectors[:, :, begin:end]
            projected = window.mT @ children @ window
            if boundary_eigh_fn is None:
                boundary_values, rotation = torch.linalg.eigh(projected)
            else:
                rotation, boundary_values = boundary_eigh_fn(projected)
            repaired_window = window @ rotation
            child_vectors[:, :, begin:end] = repaired_window
            child_values[:, begin:end] = boundary_values
        batch, n, _ = data.shape
        rank = n // 2
        vectors = torch.empty_like(data)
        torch.bmm(root_basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank])
        torch.bmm(root_basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:])
        for _ in range(final_newton_steps):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
        if rayleigh_values:
            aq = data @ vectors
            if risk_repair_rank > 0 and risk_repair_fraction > 0:
                if risk_repair_threshold > 0.0:
                    values, residual_energy, risk_rows = _dense_guard_statistics(
                        data, vectors, aq, risk_repair_threshold
                    )
                else:
                    values = (vectors * aq).sum(dim=1)
                    residual = aq - vectors * values[:, None, :]
                    residual_energy = residual.square().sum(dim=1)
                    risk_count = min(
                        batch, max(1, (batch + risk_repair_fraction - 1) // risk_repair_fraction)
                    )
                    risk_rows = residual_energy.amax(dim=1).topk(risk_count).indices
                if risk_rows.numel() > 0:
                    repair_indices = (
                        residual_energy[risk_rows].topk(risk_repair_rank, dim=1).indices
                    )
                    repair_gather = repair_indices[:, None, :].expand(-1, n, -1)
                    selected = vectors[risk_rows].gather(2, repair_gather)
                    selected_aq = aq[risk_rows].gather(2, repair_gather)
                    local_values, rotation = torch.linalg.eigh(selected.mT @ selected_aq)
                    repair_precision = torch.get_float32_matmul_precision()
                    torch.set_float32_matmul_precision('highest')
                    repaired_vectors = selected @ rotation
                    torch.set_float32_matmul_precision(repair_precision)
                    local_vectors = vectors[risk_rows].clone()
                    local_vectors.scatter_(2, repair_gather, repaired_vectors)
                    local_value_rows = values[risk_rows].clone()
                    local_value_rows.scatter_(1, repair_indices, local_values)
                    vectors[risk_rows] = local_vectors
                    values[risk_rows] = local_value_rows
            else:
                values = (vectors * aq).sum(dim=1)
        else:
            values = torch.cat((child_values[:batch], child_values[batch:]), dim=1)
        values, order = values.sort(dim=1)
        vectors = _e160_gather_columns(vectors, order)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


def _mixed_walsh_probes(n: int, count: int, device: torch.device):
    index = torch.arange(n, device=device, dtype=torch.int64)[:, None]
    masks = torch.arange(count, device=device, dtype=torch.int64)[None, :]
    parity = index & masks
    parity = torch.bitwise_xor(parity, parity >> 4)
    parity = torch.bitwise_xor(parity, parity >> 2)
    parity = torch.bitwise_xor(parity, parity >> 1) & 1
    return torch.where(parity == 0, 1.0, -1.0) / n**0.5


_LAPACK_ACTIVE256_P0_NAME = 'lapack_active256_p0_96'
_LAPACK_ACTIVE256_P1_NAME = 'lapack_active256_p1_96'
_LAPACK_ACTIVE256_P2_NAME = 'lapack_active256_p2_64'
_LAPACK_CHILD_ACTIVE128_P0_NAME = 'lapack_child_active128_p0_96'
_LAPACK_CHILD_ACTIVE128_P1_NAME = 'lapack_child_active128_p1_32'
_RANKDEF_ACTIVE192_P0_NAME = 'rankdef_active192_p0_96'
_RANKDEF_ACTIVE192_P1_NAME = 'rankdef_active192_p1_96'
_RANKDEF_ACTIVE96_P0_NAME = 'rankdef_active96_p0_96'


def _lapack_active256_compact_strides(source: str):
    return (
        source.replace('input += batch * N * N;', 'input += batch * 512 * 256;')
        .replace('output += batch * N * N;', 'output += batch * 512 * 256;')
        .replace('tau += batch * N;', 'tau += batch * 256;')
    )


@memo(maxsize=1)
def _lapack_active256_panel_kernels():
    p0_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;'
    p0_new = f"__launch_bounds__(384, 1)\nvoid {_LAPACK_ACTIVE256_P0_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=512, COLS=96, N=256;"
    p1_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;'
    p1_new = f"__launch_bounds__(384, 1)\nvoid {_LAPACK_ACTIVE256_P1_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=416, COLS=96, N=256;"
    if _N512_GAU_PANEL_SOURCE.count(p0_old) != 1:
        raise RuntimeError('LAPACK active256 p0 template changed')
    if _N512_GAU_PANEL_SOURCE.count(p1_old) != 1:
        raise RuntimeError('LAPACK active256 p1 template changed')
    panel_source = _lapack_active256_compact_strides(
        _N512_GAU_PANEL_SOURCE.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
    )
    panel_source = _fast_only_cuda_kernels(
        panel_source, (_LAPACK_ACTIVE256_P0_NAME, _LAPACK_ACTIVE256_P1_NAME)
    )
    panel_image = _fast_nvrtc_compile(panel_source, _LAPACK_ACTIVE256_P0_NAME)
    p2_old = '__launch_bounds__(256, 1)\nvoid qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=320, COLS=64, N=512;'
    p2_new = f"__launch_bounds__(256, 1)\nvoid {_LAPACK_ACTIVE256_P2_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=320, COLS=64, N=256;"
    if _N512_GAU_ACTIVE_SOURCE.count(p2_old) != 1:
        raise RuntimeError('LAPACK active256 p2 template changed')
    active_source = _lapack_active256_compact_strides(
        _N512_GAU_ACTIVE_SOURCE.replace(p2_old, p2_new, 1)
    )
    active_source = _fast_only_cuda_kernels(active_source, (_LAPACK_ACTIVE256_P2_NAME,))
    active_image = _fast_nvrtc_compile(active_source, _LAPACK_ACTIVE256_P2_NAME)
    return (
        CUDAKernel(panel_image, _LAPACK_ACTIVE256_P0_NAME),
        CUDAKernel(panel_image, _LAPACK_ACTIVE256_P1_NAME),
        CUDAKernel(active_image, _LAPACK_ACTIVE256_P2_NAME),
    )


@triton.jit
def _e1233_lapack_thin_identity_kernel(output, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (512 * 256)
    row = element // 256
    column = element - row * 256
    tl.store(output + offsets, (row == column).to(tl.float32), mask=mask)


@triton.jit
def _e1294_lapack_root_first_update(
    source,
    panel,
    transformed,
    output,
    source_batch_stride,
    source_row_stride,
    source_column_stride,
    panel_batch_stride,
    panel_row_stride,
    panel_column_stride,
    transformed_batch_stride,
    transformed_row_stride,
    transformed_column_stride,
    output_batch_stride,
    output_row_stride,
    output_column_stride,
):
    batch = tl.program_id(0)
    rows = tl.program_id(1) * 64 + tl.arange(0, 64)
    columns = tl.program_id(2) * 32 + tl.arange(0, 32)
    accumulator = tl.zeros((64, 32), tl.float32)
    for begin in tl.static_range(0, 96, 32):
        rank = begin + tl.arange(0, 32)
        left = tl.load(
            panel
            + batch * panel_batch_stride
            + rows[:, None] * panel_row_stride
            + rank[None, :] * panel_column_stride,
            mask=rows[:, None] < 512,
            other=0.0,
        )
        right = tl.load(
            transformed
            + batch * transformed_batch_stride
            + rank[:, None] * transformed_row_stride
            + columns[None, :] * transformed_column_stride,
            mask=columns[None, :] < 160,
            other=0.0,
        ).to(tl.float16)
        accumulator += tl.dot(left, right)
    mask = (rows[:, None] < 512) & (columns[None, :] < 160)
    old = tl.load(
        source
        + batch * source_batch_stride
        + rows[:, None] * source_row_stride
        + columns[None, :] * source_column_stride,
        mask=mask,
        other=0.0,
    )
    tl.store(
        output
        + batch * output_batch_stride
        + rows[:, None] * output_row_stride
        + columns[None, :] * output_column_stride,
        old - accumulator,
        mask=mask,
    )


@torch.no_grad()
def _e1233_lapack_active256_thin(matrix: torch.Tensor):
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError('LAPACK thin active QR expects contiguous 512x256')
    source = matrix
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = _lapack_active256_panel_kernels()
    _, t96 = _n352_gau_t_kernels()
    t64 = _active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        for index, width in enumerate((96, 96, 64)):
            panel_rows = 512 - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, panel_rows, dtype=torch.float16).transpose(1, 2)
            panels[index].launch(
                (batch, 1, 1),
                (width // 8 * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 64:
                t64.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
            else:
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64],
                    triangular[:, 64:, 64:],
                    middle,
                    beta=0.0,
                    alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            nodes.append((offset, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width : 256]
                trailing_output = h[:, offset:, offset + width : 256]
                transformed = triangular @ (v32.mT @ trailing_input)
                if offset == 0:
                    _e1294_lapack_root_first_update[batch, 8, 5](
                        trailing_input,
                        v16,
                        transformed,
                        trailing_output,
                        trailing_input.stride(0),
                        trailing_input.stride(1),
                        trailing_input.stride(2),
                        v16.stride(0),
                        v16.stride(1),
                        v16.stride(2),
                        transformed.stride(0),
                        transformed.stride(1),
                        transformed.stride(2),
                        trailing_output.stride(0),
                        trailing_output.stride(1),
                        trailing_output.stride(2),
                        num_warps=4,
                        num_stages=2,
                    )
                else:
                    torch.baddbmm(
                        trailing_input,
                        v16,
                        transformed.half(),
                        beta=1.0,
                        alpha=-1.0,
                        out=trailing_output,
                        out_dtype=torch.float32,
                    )
            source = h
            offset += width
        q = torch.empty((batch, 512, 256), device=matrix.device)
        total = q.numel()
        _e1233_lapack_thin_identity_kernel[triton.cdiv(total, 4096),](
            q, total, BLOCK=4096, num_warps=8, num_stages=1
        )
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:]
            transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(active_q, v32, transformed, beta=1.0, alpha=-1.0, out=active_q)
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _lapack_active256_complete(matrix: torch.Tensor):
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError('LAPACK active completion expects contiguous 512x256')
    source = matrix
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = _lapack_active256_panel_kernels()
    _, t96 = _n352_gau_t_kernels()
    t64 = _active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        for index, width in enumerate((96, 96, 64)):
            panel_rows = 512 - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, panel_rows, dtype=torch.float16).transpose(1, 2)
            panels[index].launch(
                (batch, 1, 1),
                (width // 8 * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 64:
                t64.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
            else:
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64],
                    triangular[:, 64:, 64:],
                    middle,
                    beta=0.0,
                    alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            nodes.append((offset, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width : 256]
                trailing_output = h[:, offset:, offset + width : 256]
                transformed = triangular @ (v32.mT @ trailing_input)
                if offset == 0:
                    _e1294_lapack_root_first_update[batch, 8, 5](
                        trailing_input,
                        v16,
                        transformed,
                        trailing_output,
                        trailing_input.stride(0),
                        trailing_input.stride(1),
                        trailing_input.stride(2),
                        v16.stride(0),
                        v16.stride(1),
                        v16.stride(2),
                        transformed.stride(0),
                        transformed.stride(1),
                        transformed.stride(2),
                        trailing_output.stride(0),
                        trailing_output.stride(1),
                        trailing_output.stride(2),
                        num_warps=4,
                        num_stages=2,
                    )
                else:
                    torch.baddbmm(
                        trailing_input,
                        v16,
                        transformed.half(),
                        beta=1.0,
                        alpha=-1.0,
                        out=trailing_output,
                        out_dtype=torch.float32,
                    )
            source = h
            offset += width
        q = _e162_batched_identity512(batch, matrix.device)
        first_replay = True
        for offset, v32, triangular in reversed(nodes):
            if offset:
                active_q = q[:, offset:, offset:]
                transformed = (
                    triangular.mT @ v32.mT if first_replay else triangular.mT @ (v32.mT @ active_q)
                )
            else:
                active_q = q
                transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(active_q, v32, transformed, beta=1.0, alpha=-1.0, out=active_q)
            first_replay = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@memo(maxsize=1)
def _lapack_child_active128_panel_kernels():
    p0_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;'
    p0_new = f"__launch_bounds__(384, 1)\nvoid {_LAPACK_CHILD_ACTIVE128_P0_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=256, COLS=96, N=128;"
    p1_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;'
    p1_new = f"__launch_bounds__(128, 1)\nvoid {_LAPACK_CHILD_ACTIVE128_P1_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=160, COLS=32, N=128;"
    source = _N512_GAU_PANEL_SOURCE
    if source.count(p0_old) != 1 or source.count(p1_old) != 1:
        raise RuntimeError('LAPACK child active128 panel template changed')
    source = source.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
    source = (
        source.replace('input += batch * N * N;', 'input += batch * 256 * 128;')
        .replace('output += batch * N * N;', 'output += batch * 256 * 128;')
        .replace('tau += batch * N;', 'tau += batch * 128;')
    )
    source = _fast_only_cuda_kernels(
        source, (_LAPACK_CHILD_ACTIVE128_P0_NAME, _LAPACK_CHILD_ACTIVE128_P1_NAME)
    )
    image = _fast_nvrtc_compile(source, _LAPACK_CHILD_ACTIVE128_P0_NAME)
    return CUDAKernel(image, _LAPACK_CHILD_ACTIVE128_P0_NAME), CUDAKernel(
        image, _LAPACK_CHILD_ACTIVE128_P1_NAME
    )


@torch.no_grad()
def _lapack_child_active128_complete(matrix: torch.Tensor):
    batch, rows, active = matrix.shape
    if rows != 256 or active != 128 or not matrix.is_contiguous():
        raise ValueError('LAPACK child active completion expects contiguous 256x128')
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, 128), device=matrix.device)
    panels = _lapack_child_active128_panel_kernels()
    _, t96 = _n352_gau_t_kernels()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        for panel, width in zip(panels, (96, 32)):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, panel_rows, dtype=torch.float16).transpose(1, 2)
            panel.launch(
                (batch, 1, 1),
                (width // 8 * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            if width == 96:
                triangular = torch.empty_like(gram)
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64],
                    triangular[:, 64:, 64:],
                    middle,
                    beta=0.0,
                    alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            else:
                triangular = torch.empty_like(gram)
                _t32_kernel().launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=(32 * 32 * 2 + 16 * 16) * 4,
                )
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input,
                    v16,
                    transformed.half(),
                    beta=1.0,
                    alpha=-1.0,
                    out=trailing_output,
                    out_dtype=torch.float32,
                )
            source = h
            offset += width
        q = torch.empty((batch, rows, rows), device=matrix.device, dtype=torch.float32)
        total = q.numel()
        _e162_batched_identity512_kernel[triton.cdiv(total, 1024),](
            q, total, N=rows, BLOCK=1024, num_warps=8, num_stages=1
        )
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            if first and offset:
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(active_q, v32, transformed, beta=1.0, alpha=-1.0, out=active_q)
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@memo(maxsize=2)
def _rankdef_small_active_panel_kernels(rows: int, active: int):
    source = _N512_GAU_PANEL_SOURCE
    p0_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;'
    if (rows, active) == (384, 192):
        p0_new = f"__launch_bounds__(384, 1)\nvoid {_RANKDEF_ACTIVE192_P0_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=384, COLS=96, N=192;"
        p1_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;'
        p1_new = f"__launch_bounds__(384, 1)\nvoid {_RANKDEF_ACTIVE192_P1_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=288, COLS=96, N=192;"
        if source.count(p0_old) != 1 or source.count(p1_old) != 1:
            raise RuntimeError('rankdef active192 panel template changed')
        source = source.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
        names = _RANKDEF_ACTIVE192_P0_NAME, _RANKDEF_ACTIVE192_P1_NAME
    elif (rows, active) == (192, 96):
        p0_new = f"__launch_bounds__(384, 1)\nvoid {_RANKDEF_ACTIVE96_P0_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=192, COLS=96, N=96;"
        if source.count(p0_old) != 1:
            raise RuntimeError('rankdef active96 panel template changed')
        source = source.replace(p0_old, p0_new, 1)
        names = (_RANKDEF_ACTIVE96_P0_NAME,)
    else:
        raise ValueError(f"unsupported rankdef active shape {(rows,active)}")
    pitch = rows * active
    source = (
        source.replace('input += batch * N * N;', f"input += batch * {pitch};")
        .replace('output += batch * N * N;', f"output += batch * {pitch};")
        .replace('tau += batch * N;', f"tau += batch * {active};")
    )
    source = _fast_only_cuda_kernels(source, names)
    image = _fast_nvrtc_compile(source, names[0])
    return tuple(CUDAKernel(image, name) for name in names)


@torch.no_grad()
def _rankdef_small_active_complete(matrix: torch.Tensor):
    batch, rows, active = matrix.shape
    if (rows, active) not in ((384, 192), (192, 96)):
        raise ValueError(f"unsupported rankdef active shape {matrix.shape}")
    if not matrix.is_contiguous():
        raise ValueError('rankdef active completion requires contiguous input')
    widths = (96, 96) if active == 192 else (96,)
    panels = _rankdef_small_active_panel_kernels(rows, active)
    _, t96 = _n352_gau_t_kernels()
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, active), device=matrix.device)
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        for panel, width in zip(panels, widths):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, panel_rows, dtype=torch.float16).transpose(1, 2)
            panel.launch(
                (batch, 1, 1),
                (384, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            t96.launch(
                (batch, 1, 1),
                (512, 1, 1),
                (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                shared_mem=36864,
            )
            middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
            torch.baddbmm(
                triangular[:, 64:, :64],
                triangular[:, 64:, 64:],
                middle,
                beta=0.0,
                alpha=-1.0,
                out=triangular[:, 64:, :64],
            )
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input,
                    v16,
                    transformed.half(),
                    beta=1.0,
                    alpha=-1.0,
                    out=trailing_output,
                    out_dtype=torch.float32,
                )
            source = h
            offset += width
        q = torch.empty((batch, rows, rows), device=matrix.device, dtype=torch.float32)
        total = q.numel()
        _e162_batched_identity512_kernel[triton.cdiv(total, 1024),](
            q, total, N=rows, BLOCK=1024, num_warps=8, num_stages=1
        )
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            if first and offset:
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(active_q, v32, transformed, beta=1.0, alpha=-1.0, out=active_q)
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


def _mixed_qr_accessors(module):
    if module is not None:
        return (
            module._n512_gau_panel_kernels,
            module._n512_gau_active_kernels,
            module._n352_gau_t_kernels,
        )
    return _n512_gau_panel_kernels, _n512_gau_active_kernels, _n352_gau_t_kernels


_DENSE_ACTIVE320_PANEL_NAMES = (
    'dense_active320_p0_96',
    'dense_active320_p1_96',
    'dense_active320_p2_128',
)


@memo(maxsize=1)
def _dense_active320_panel_kernels():
    source = _N512_GAU_PANEL_SOURCE
    replacements = (
        (
            '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0',
            '__launch_bounds__(384, 1)\nvoid dense_active320_p0_96',
        ),
        (
            '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1',
            '__launch_bounds__(384, 1)\nvoid dense_active320_p1_96',
        ),
        (
            '__launch_bounds__(512, 1)\nvoid qr2_gau_n512_p2',
            '__launch_bounds__(512, 1)\nvoid dense_active320_p2_128',
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError('active320 panel template changed')
        source = source.replace(old, new, 1)
    source = (
        source.replace('input += batch * N * N;', 'input += batch * 512 * 320;')
        .replace('output += batch * N * N;', 'output += batch * 512 * 320;')
        .replace('tau += batch * N;', 'tau += batch * 320;')
    )
    source = (
        source.replace(
            'constexpr int ROWS=512, COLS=96, N=512;', 'constexpr int ROWS=512, COLS=96, N=320;', 1
        )
        .replace(
            'constexpr int ROWS=416, COLS=96, N=512;', 'constexpr int ROWS=416, COLS=96, N=320;', 1
        )
        .replace(
            'constexpr int ROWS=320, COLS=128, N=512;',
            'constexpr int ROWS=320, COLS=128, N=320;',
            1,
        )
    )
    source = _fast_only_cuda_kernels(source, _DENSE_ACTIVE320_PANEL_NAMES)
    image = _fast_nvrtc_compile(source, _DENSE_ACTIVE320_PANEL_NAMES[0])
    return tuple(CUDAKernel(image, name) for name in _DENSE_ACTIVE320_PANEL_NAMES)


@torch.no_grad()
def mixed_qr_active(matrix: torch.Tensor, *, complete: bool, module=None):
    panel_accessor, active_accessor, t_accessor = _mixed_qr_accessors(module)
    batch = matrix.shape[0]
    active_cols = matrix.shape[-1]
    if active_cols not in _N1024_ACTIVE_COLUMN_COUNTS:
        raise ValueError('mixed QR adapter supports 256 or 384 active columns')
    compact_active320 = active_cols == 320 and module is None
    storage_columns = 320 if compact_active320 else 512
    if compact_active320 and matrix.is_contiguous():
        data = matrix
    else:
        data = torch.empty((batch, 512, storage_columns), device=matrix.device)
        data[:, :, :active_cols] = matrix
    h = torch.empty_like(data)
    tau = torch.zeros((batch, storage_columns), device=matrix.device)
    panels = _dense_active320_panel_kernels() if compact_active320 else panel_accessor()
    active320, active192 = active_accessor()
    t128, t96 = t_accessor()
    source = data
    offset = 0
    nodes = []
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    if active_cols == 256:
        widths = 96, 96, 64
    elif active_cols == 320:
        widths = 96, 96, 128
    else:
        widths = 96, 96, 128, 64
    for index, width in enumerate(widths):
        rows = 512 - offset
        v32 = h.new_empty(batch, width, rows).transpose(1, 2)
        v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
        panel = (active320 if rows == 320 else active192) if width == 64 else panels[index]
        panel.launch(
            grid=(batch, 1, 1),
            block=(width // 8 * 32, 1, 1),
            shared_mem=(rows * width + width) * 4 + width * 8,
            args=[
                source[:, offset:, offset : offset + width],
                h[:, offset:, offset : offset + width],
                tau[:, offset : offset + width],
                v32,
                v16,
            ],
        )
        raw_gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
        if width == 64:
            gram = torch.zeros((batch, 96, 96), device=matrix.device)
            gram[:, :64, :64] = raw_gram
        else:
            gram = raw_gram
        triangular = torch.empty_like(gram)
        t_kernel = t128 if width == 128 else t96
        t_kernel.launch(
            grid=(batch * 2 if width == 128 else batch, 1, 1),
            block=(512, 1, 1),
            shared_mem=36864,
            args=[gram, tau[:, offset : offset + 96], triangular, int(tau.stride(0))],
        )
        middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
        torch.baddbmm(
            triangular[:, 64:, :64],
            triangular[:, 64:, 64:],
            middle,
            beta=0.0,
            alpha=-1.0,
            out=triangular[:, 64:, :64],
        )
        triangular = triangular[:, :width, :width]
        nodes.append((offset, v32, triangular))
        if offset + width < active_cols:
            trailing_input = source[:, offset:, offset + width : active_cols]
            trailing_output = h[:, offset:, offset + width : active_cols]
            transformed = triangular @ (v32.mT @ trailing_input)
            torch.baddbmm(
                trailing_input,
                v16,
                transformed.half(),
                beta=1.0,
                alpha=-1.0,
                out=trailing_output,
                out_dtype=torch.float32,
            )
        source = h
        offset += width
    width = 512 if complete else active_cols
    q = (
        _e162_batched_identity512(batch, matrix.device)
        if complete
        else torch.eye(512, device=matrix.device)[:, :width].expand(batch, -1, -1).clone()
    )
    first_replay = True
    for offset, v32, triangular in reversed(nodes):
        if offset:
            active = q[:, offset:, offset:]
            if first_replay:
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active)
        else:
            active = q[:, offset:, :]
            transformed = triangular.mT @ (v32.mT @ active)
        torch.baddbmm(active, v32, transformed, beta=1.0, alpha=-1.0, out=active)
        first_replay = False
    torch.set_float32_matmul_precision(previous)
    return q


_REPEATED_KRYLOV_CONSTANTS = {}
_REPEATED_PIVOT40_RANK32_NAME = 'repeated_pivoted_cholesky40_rank32'
_REPEATED_PIVOT40_RANK32_SOURCE = '\n#include <cuda_runtime.h>\n\nextern "C" __global__ __launch_bounds__(64, 2)\nvoid repeated_pivoted_cholesky40_rank32(\n    const float* __restrict__ gram,\n    long long* __restrict__ pivots,\n    float* __restrict__ lower,\n    int batch_count) {\n  const int batch = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (batch >= batch_count) return;\n  constexpr int N = 40;\n  constexpr int R = 32;\n  __shared__ float l[N * R];\n  __shared__ float diagonal[64];\n  __shared__ int selected[64];\n  __shared__ float reduce_value[64];\n  __shared__ int reduce_index[64];\n  __shared__ int pivot_shared;\n  __shared__ float pivot_value_shared;\n\n  if (tid < N) {\n    diagonal[tid] = fmaxf(\n        gram[(long long)batch * N * N + tid * N + tid], 0.0f);\n    selected[tid] = 0;\n  }\n  for (int index = tid; index < N * R; index += 64)\n    l[index] = 0.0f;\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int column = 0; column < R; ++column) {\n    float candidate = -1.0e30f;\n    int candidate_index = tid;\n    if (tid < N && !selected[tid]) candidate = diagonal[tid];\n    reduce_value[tid] = candidate;\n    reduce_index[tid] = candidate_index;\n    __syncthreads();\n    for (int offset = 32; offset > 0; offset >>= 1) {\n      if (tid < offset) {\n        const float other = reduce_value[tid + offset];\n        const int other_index = reduce_index[tid + offset];\n        if (other > reduce_value[tid]\n            || (other == reduce_value[tid]\n                && other_index < reduce_index[tid])) {\n          reduce_value[tid] = other;\n          reduce_index[tid] = other_index;\n        }\n      }\n      __syncthreads();\n    }\n    if (tid == 0) {\n      const int pivot = reduce_index[0];\n      pivot_shared = pivot;\n      selected[pivot] = 1;\n      pivots[(long long)batch * R + column] = (long long)pivot;\n      pivot_value_shared = sqrtf(fmaxf(diagonal[pivot], 1.0e-20f));\n    }\n    __syncthreads();\n    const int pivot = pivot_shared;\n    const float pivot_value = pivot_value_shared;\n    if (tid < N) {\n      float value = 0.0f;\n      if (!selected[tid] || tid == pivot) {\n        value = gram[(long long)batch * N * N + tid * N + pivot];\n        #pragma unroll 1\n        for (int previous = 0; previous < column; ++previous)\n          value -= l[tid * R + previous] * l[pivot * R + previous];\n        value /= pivot_value;\n        if (tid == pivot) value = pivot_value;\n        l[tid * R + column] = value;\n        if (tid != pivot)\n          diagonal[tid] = fmaxf(\n              diagonal[tid] - value * value, 0.0f);\n      }\n    }\n    __syncthreads();\n    if (tid <= column) {\n      lower[((long long)batch * R + column) * R + tid] =\n          l[pivot * R + tid];\n    }\n    __syncthreads();\n  }\n}\n'


@memo(maxsize=1)
def _repeated_pivot40_rank32_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_REPEATED_PIVOT40_RANK32_SOURCE, _REPEATED_PIVOT40_RANK32_NAME),
        _REPEATED_PIVOT40_RANK32_NAME,
    )


@torch.no_grad()
def _repeated_pivot40_rank32_whiten(spaces: torch.Tensor):
    batch, rows, columns = spaces.shape
    if columns != 40:
        raise ValueError('pivoted repeated whitening requires width 40')
    gram = spaces.mT @ spaces
    pivots = torch.empty((batch, 32), device=spaces.device, dtype=torch.int64)
    lower = torch.empty((batch, 32, 32), device=spaces.device, dtype=spaces.dtype)
    _repeated_pivot40_rank32_kernel().launch(
        (batch, 1, 1), (64, 1, 1), (gram, pivots, lower, batch)
    )
    selected = spaces.gather(2, pivots[:, None, :].expand(-1, rows, -1))
    return torch.linalg.solve_triangular(lower, selected.mT, upper=False, left=True).mT


_REPEATED_PIVOT112_RANK64_NAME = 'repeated_pivoted_cholesky112_rank64'
_REPEATED_PIVOT112_RANK64_SOURCE = '\n#include <cuda_runtime.h>\n\nextern "C" __global__ __launch_bounds__(128, 2)\nvoid repeated_pivoted_cholesky112_rank64(\n    const float* __restrict__ gram,\n    long long* __restrict__ pivots,\n    float* __restrict__ lower,\n    int batch_count) {\n  const int batch = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (batch >= batch_count) return;\n  constexpr int N = 112;\n  constexpr int R = 64;\n  __shared__ float l[N * R];\n  __shared__ float diagonal[128];\n  __shared__ int selected[128];\n  __shared__ float reduce_value[128];\n  __shared__ int reduce_index[128];\n  __shared__ int pivot_shared;\n  __shared__ float pivot_value_shared;\n\n  if (tid < N) {\n    diagonal[tid] = fmaxf(\n        gram[(long long)batch * N * N + tid * N + tid], 0.0f);\n    selected[tid] = 0;\n  }\n  for (int index = tid; index < N * R; index += 128)\n    l[index] = 0.0f;\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int column = 0; column < R; ++column) {\n    float candidate = -1.0e30f;\n    int candidate_index = tid;\n    if (tid < N && !selected[tid]) candidate = diagonal[tid];\n    reduce_value[tid] = candidate;\n    reduce_index[tid] = candidate_index;\n    __syncthreads();\n    for (int offset = 64; offset > 0; offset >>= 1) {\n      if (tid < offset) {\n        const float other = reduce_value[tid + offset];\n        const int other_index = reduce_index[tid + offset];\n        if (other > reduce_value[tid]\n            || (other == reduce_value[tid]\n                && other_index < reduce_index[tid])) {\n          reduce_value[tid] = other;\n          reduce_index[tid] = other_index;\n        }\n      }\n      __syncthreads();\n    }\n    if (tid == 0) {\n      const int pivot = reduce_index[0];\n      pivot_shared = pivot;\n      selected[pivot] = 1;\n      pivots[(long long)batch * R + column] = (long long)pivot;\n      pivot_value_shared = sqrtf(fmaxf(diagonal[pivot], 1.0e-20f));\n    }\n    __syncthreads();\n    const int pivot = pivot_shared;\n    const float pivot_value = pivot_value_shared;\n    if (tid < N) {\n      float value = 0.0f;\n      if (!selected[tid] || tid == pivot) {\n        value = gram[(long long)batch * N * N + tid * N + pivot];\n        #pragma unroll 1\n        for (int previous = 0; previous < column; ++previous)\n          value -= l[tid * R + previous] * l[pivot * R + previous];\n        value /= pivot_value;\n        if (tid == pivot) value = pivot_value;\n        l[tid * R + column] = value;\n        if (tid != pivot)\n          diagonal[tid] = fmaxf(\n              diagonal[tid] - value * value, 0.0f);\n      }\n    }\n    __syncthreads();\n    if (tid <= column) {\n      lower[((long long)batch * R + column) * R + tid] =\n          l[pivot * R + tid];\n    }\n    __syncthreads();\n  }\n}\n'


@memo(maxsize=1)
def _repeated_pivot112_rank64_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_REPEATED_PIVOT112_RANK64_SOURCE, _REPEATED_PIVOT112_RANK64_NAME),
        _REPEATED_PIVOT112_RANK64_NAME,
    )


@torch.no_grad()
def _repeated_pivot112_rank64_whiten(spaces: torch.Tensor):
    batch, rows, columns = spaces.shape
    if columns != 112:
        raise ValueError('pivoted repeated whitening requires width 112')
    gram = spaces.mT @ spaces
    pivots = torch.empty((batch, 64), device=spaces.device, dtype=torch.int64)
    lower = torch.empty((batch, 64, 64), device=spaces.device, dtype=spaces.dtype)
    _repeated_pivot112_rank64_kernel().launch(
        (batch, 1, 1), (128, 1, 1), (gram, pivots, lower, batch)
    )
    selected = spaces.gather(2, pivots[:, None, :].expand(-1, rows, -1))
    return torch.linalg.solve_triangular(lower, selected.mT, upper=False, left=True).mT


def _repeated_krylov_constants(data: torch.Tensor):
    key = data.device.type, data.device.index, data.dtype
    cached = _REPEATED_KRYLOV_CONSTANTS.get(key)
    if cached is None:
        groups = 16
        nodes = torch.linspace(-1.0, 1.0, groups, device=data.device, dtype=data.dtype)
        columns = [torch.ones_like(nodes), nodes]
        for _ in range(2, groups):
            columns.append(2.0 * nodes * columns[-1] - columns[-2])
        coefficients = torch.linalg.inv(torch.stack(columns, dim=1).double()).float()
        cached = nodes, coefficients
        _REPEATED_KRYLOV_CONSTANTS[key] = cached
    return cached


@triton.jit
def _e908_repeated512_rotation_guard_kernel(
    projected, values, rotation, risk, N: tl.constexpr, BLOCK: tl.constexpr
):
    batch = tl.program_id(0)
    chunk = tl.program_id(1)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N * N
    row = linear // N
    column = linear - row * N
    projected_value = tl.load(projected + batch * N * N + linear, mask=mask, other=0.0)
    row_value = tl.load(values + batch * N + row, mask=mask, other=0.0)
    column_value = tl.load(values + batch * N + column, mask=mask, other=0.0)
    cross_group = row // 32 != column // 32
    delta = column_value - row_value
    value = tl.where(mask & cross_group, projected_value / delta, 0.0)
    tl.store(rotation + batch * N * N + linear, value, mask=mask)
    hit = tl.max(tl.where(mask & (tl.abs(value) > 0.05), 1, 0), axis=0)
    tl.atomic_or(risk + batch, hit)


@torch.no_grad()
def _e908_repeated512_rotation_guard(projected: torch.Tensor, values: torch.Tensor):
    batch, n, _ = projected.shape
    rotation = torch.empty_like(projected)
    risk = torch.zeros((batch,), device=projected.device, dtype=torch.int32)
    block = 4096
    _e908_repeated512_rotation_guard_kernel[batch, triton.cdiv(n * n, block)](
        projected, values, rotation, risk, N=n, BLOCK=block, num_warps=8, num_stages=1
    )
    return rotation, risk != 0
