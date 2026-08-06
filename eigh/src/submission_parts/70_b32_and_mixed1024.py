# Submission source part 07: B32 bulge chase, exact1024 core, and mixed1024 routing/specialists.
# Concatenated in lexical order by scripts/build_submission.py.

@memo(maxsize=1)
def _e1760_tridiag1024_pdl_kernel():
    source = (
        _TRIDIAG_TWISTED512_SOURCE.replace('constexpr int N = 512;', 'constexpr int N = 1024;')
        .replace('__launch_bounds__(512, 1)', '__launch_bounds__(256, 1)')
        .replace('for (int step = 0; step < 30; ++step)', 'for (int step = 0; step < 42; ++step)')
        .replace('tridiag_twisted512', _E1760_TRIDIAG1024_PDL_NAME)
    )
    original = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();\n\n    if (eigen == 0) {'
    split = '    constexpr int SHARDS = 4;\n    constexpr int EIGEN_PER_SHARD = 256;\n    const int batch = blockIdx.x / SHARDS;\n    if (threadIdx.x == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);\n    const int shard = blockIdx.x - batch * SHARDS;\n    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    for (int item = threadIdx.x; item < N; item += blockDim.x) {\n        diagonal[item] = matrix[mb + (long long)item * N + item];\n        off[item] = item + 1 < N\n            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;\n    }\n    __syncthreads();\n\n    if (threadIdx.x == 0) {'
    if source.count(original) != 1:
        raise RuntimeError('E1760 tridiagonal split4 source anchor changed')
    source = source.replace(original, split, 1)
    source = source.replace(
        '    __shared__ float bounds[2];\n',
        '    __shared__ float bounds[2];\n    __shared__ int coarse_counts[EIGEN_PER_SHARD];\n',
        1,
    )
    old_bisection = '''    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 42; ++step) {'''
    coarse_bisection = '''    const float global_lower = bounds[0];
    const float global_upper = bounds[1];
    const float coarse_step =
        (global_upper - global_lower) * (1.0f / 257.0f);
    const float coarse_shift =
        global_lower + (threadIdx.x + 1) * coarse_step;
    float coarse_pivot = diagonal[0] - coarse_shift;
    int coarse_count = coarse_pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {
        if (fabsf(coarse_pivot) < 1.0e-12f)
            coarse_pivot = copysignf(
                1.0e-12f,
                coarse_pivot == 0.0f ? -1.0f : coarse_pivot);
        coarse_pivot = diagonal[row] - coarse_shift
            - off[row - 1] * off[row - 1] / coarse_pivot;
        coarse_count += coarse_pivot < 0.0f;
    }
    coarse_counts[threadIdx.x] = coarse_count;
    __syncthreads();

    int low_probe = -1;
    int high_probe = EIGEN_PER_SHARD;
    #pragma unroll
    for (int level = 0; level < 9; ++level) {
        if (high_probe - low_probe > 1) {
            const int middle = (low_probe + high_probe) >> 1;
            if (coarse_counts[middle] <= eigen) low_probe = middle;
            else high_probe = middle;
        }
    }
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= EIGEN_PER_SHARD ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll 1
    for (int step = 0; step < 31; ++step) {'''
    if source.count(old_bisection) != 1:
        raise RuntimeError('E2307 coarse Sturm anchor changed')
    source = source.replace(old_bisection, coarse_bisection, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1760_TRIDIAG1024_PDL_NAME), _E1760_TRIDIAG1024_PDL_NAME
    )


@triton.jit
def _e549_build_band32_sparse_wy1024(reflectors, operators):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    block_count = (1022 - column + 31) // 32
    reflector_mask = (
        active[None, :]
        & (spatial_block < block_count[None, :])
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    vectors16 = vectors.to(tl.float16)
    gram = tl.dot(tl.trans(vectors16), vectors16, out_dtype=tl.float32)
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
    weighted = tl.dot(vectors16, tl.trans(triangular.to(tl.float16)), out_dtype=tl.float32)
    product = tl.dot(weighted.to(tl.float16), tl.trans(vectors16), out_dtype=tl.float32)
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(operator_row == operator_col, 1.0, 0.0) - product
    operator_base = ((batch * 32 + window_id) * 32 + spatial_block) * 64 * 64
    tl.store(operators + operator_base + operator_row * 64 + operator_col, operator)


@triton.jit
def _e549_band32_sparse_wy1024_replay(
    q, operators, block_cols: tl.constexpr, signal_dependents: tl.constexpr
):
    if signal_dependents:
        tl_cuda.gdc_launch_dependents()
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator_base = ((batch * 32 + window_id) * 32 + spatial_block) * 64 * 64
            operator = tl.load(operators + operator_base + operator_row * 64 + operator_col).to(
                tl.float16
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 1024)
            tile = tl.load(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            ).to(tl.float16)
            tile = tl.dot(operator, tile, out_dtype=tl.float32)
            tl.store(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def _e1760_tridiag_solve_build1024(matrix: torch.Tensor, reflectors: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    operators = torch.empty((batch, 32, 32, 64, 64), device=matrix.device, dtype=torch.float16)
    _e1760_tridiag1024_pdl_kernel().launch(
        (batch * 4, 1, 1), (256, 1, 1), (matrix, vectors, values, workspace)
    )
    _e549_build_band32_sparse_wy1024[batch, _E549_ACTIVE_SPARSE_WY_OPERATORS](
        reflectors, operators, num_warps=2, num_stages=1, launch_pdl=True
    )
    return vectors, values, operators


@torch.no_grad()
def _e1760_sparse_wy1024_replay(
    vectors: torch.Tensor, operators: torch.Tensor, prefix_launcher=None
):
    _e549_band32_sparse_wy1024_replay[vectors.shape[0], 16](
        vectors,
        operators,
        block_cols=64,
        signal_dependents=prefix_launcher is not None,
        num_warps=4,
        num_stages=1,
    )
    if prefix_launcher is not None:
        prefix_launcher()
    return vectors


@torch.no_grad()
def _e549_clustered1024_impl(matrix: torch.Tensor, *, strong_range: bool):
    batch, n, _ = matrix.shape
    negative_rank = n // 3
    padded_rank = 384
    identity = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    projector = 0.5 * (identity - matrix)
    leverage = projector.diagonal(dim1=-2, dim2=-1)
    indices = leverage.topk(negative_rank, dim=-1).indices
    low = projector.gather(2, indices[:, None, :].expand(-1, n, -1)).contiguous()
    low = projector @ low
    low = cholesky_orthonormalize(
        low,
        passes=1,
        ridge=1e-05,
        final_ridge=1e-07,
        inverse_precision='highest',
        gram_precision='highest',
    )
    if strong_range:
        low = projector @ low
        low = cholesky_orthonormalize(
            low,
            passes=1,
            ridge=1e-06,
            final_ridge=1e-08,
            inverse_precision='highest',
            gram_precision='highest',
        )
    seed = torch.empty((batch, n, padded_rank), device=matrix.device, dtype=torch.float32)
    seed[:, :, :negative_rank] = low
    seed[:, :, negative_rank:] = identity[:, :, negative_rank:padded_rank]
    vectors = compact_wy_orthogonalize_1024x384(
        None, seed, complete=True, newton_steps=1, newton_precision='highest', paired_replay=True
    )
    product = matrix @ vectors
    values = (vectors * product).sum(1)
    eigen_l1 = (product - vectors * values[:, None, :]).abs().sum(dim=1).amax(dim=1)
    matrix_l1 = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    scaled_eigen = eigen_l1 / (1.1920928955078125e-07 * n * matrix_l1)
    risk = ~torch.isfinite(scaled_eigen) | (scaled_eigen > 64.0)
    values, order = values.sort(1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values, risk


@torch.no_grad()
def _e549_clustered1024(matrix: torch.Tensor):
    vectors, values, risk = _e549_clustered1024_impl(matrix, strong_range=False)
    if bool(risk.any().item()):
        repaired_vectors, repaired_values, _ = _e549_clustered1024_impl(
            matrix[risk].contiguous(), strong_range=True
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[risk] = repaired_vectors
        values[risk] = repaired_values
    return vectors, values


@triton.jit
def _e549_native_band32_flags_kernel(
    matrix,
    outside_nonzero,
    ring_nonzero,
    chunks_per_matrix: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    batch = program // chunks_per_matrix
    chunk = program - batch * chunks_per_matrix
    element = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = element < N * N
    row = element // N
    column = element - row * N
    distance = tl.abs(row - column)
    value = tl.load(matrix + batch * N * N + element, mask=valid, other=0.0)
    nonzero = value != 0.0
    outside_hit = tl.max(tl.where(valid & (distance > 32) & nonzero, 1, 0), axis=0)
    ring_hit = tl.max(tl.where(valid & (distance == 32) & nonzero, 1, 0), axis=0)
    tl.atomic_or(outside_nonzero + batch, outside_hit)
    tl.atomic_or(ring_nonzero + batch, ring_hit)


@torch.no_grad()
def _e549_native_band32_mask(matrix: torch.Tensor):
    batch = matrix.shape[0]
    outside = torch.zeros(batch, device=matrix.device, dtype=torch.int32)
    ring = torch.zeros_like(outside)
    block = 4096
    chunks = triton.cdiv(1024 * 1024, block)
    _e549_native_band32_flags_kernel[batch * chunks,](
        matrix,
        outside,
        ring,
        chunks_per_matrix=chunks,
        N=1024,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return (outside == 0) & (ring != 0)


@triton.jit
def _e1378_exact1024_gram_affine_risk_kernel(
    gram,
    risk,
    chunks_per_matrix: tl.constexpr,
    threshold: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    batch = program // chunks_per_matrix
    chunk = program - batch * chunks_per_matrix
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N * N
    row = linear // N
    column = linear - row * N
    value = tl.load(gram + batch * N * N + linear, mask=mask, other=0.0)
    hit = tl.max(tl.where(mask & (row != column) & (tl.abs(value) > threshold), 1, 0), axis=0)
    tl.atomic_or(risk + batch, hit)
    value = -0.5 * value + tl.where(row == column, 1.5, 0.0)
    tl.store(gram + batch * N * N + linear, value, mask=mask)


@torch.no_grad()
def _e1378_exact1024_gram_affine_risk(gram: torch.Tensor):
    batch, n, _ = gram.shape
    block = 4096
    chunks = triton.cdiv(n * n, block)
    risk = torch.zeros((batch,), device=gram.device, dtype=torch.int32)
    _e1378_exact1024_gram_affine_risk_kernel[batch * chunks,](
        gram,
        risk,
        chunks_per_matrix=chunks,
        threshold=0.03,
        N=n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return risk


@torch.no_grad()
def _e1853_finalize_owned_exact1024(state, holder=None):
    vectors, values, operators, dense_count, panels = state
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        if dense_count:
            dense_panel_backtransform(vectors[:dense_count], panels, precision='tf32')
        vectors16 = vectors.to(torch.float16)
        gram = torch.bmm(vectors16.mT, vectors16, out_dtype=torch.float32)
        risk = _e1378_exact1024_gram_affine_risk(gram)
        vectors = torch.bmm(vectors16, gram.to(torch.float16), out_dtype=torch.float32)
        if bool(risk.any().item()):
            repair = risk != 0
            repaired = vectors[repair].contiguous()
            for _ in range(3):
                repair_gram = repaired.mT @ repaired
                repair_gram.mul_(-0.5)
                repair_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
                repaired = repaired @ repair_gram
            vectors[repair] = repaired
        vectors = normalize_columns_(vectors)
    finally:
        torch.set_float32_matmul_precision(previous)
    if holder is not None:
        holder[0] = vectors
        holder[1] = values
        return holder
    return vectors, values


@torch.no_grad()
def _e549_owned_exact1024(
    matrix: torch.Tensor,
    *,
    dense_count: int | None = None,
    prefix_launcher=None,
    defer_finalize: bool = False,
):
    grouped = dense_count is not None
    if grouped:
        band = matrix
        if dense_count:
            _, panels = dense_to_band32(
                band[:dense_count],
                precision='tf32',
                save_panels=True,
                symmetric_update=True,
                cluster_gram=True,
            )
        else:
            panels = []
    else:
        native_band = _e549_native_band32_mask(matrix)
        dense_mask = ~native_band
        if not bool(native_band.any()):
            band, panels = dense_to_band32(
                matrix, precision='tf32', save_panels=True, symmetric_update=True, cluster_gram=True
            )
            dense_count = matrix.shape[0]
        else:
            dense_input = matrix[dense_mask].contiguous()
            band_input = matrix[native_band].contiguous()
            if dense_input.shape[0]:
                reduced, panels = dense_to_band32(
                    dense_input,
                    precision='tf32',
                    save_panels=True,
                    symmetric_update=True,
                    cluster_gram=True,
                )
            else:
                reduced, panels = dense_input, []
            band = torch.cat((reduced, band_input), dim=0)
            dense_count = dense_input.shape[0]
    tridiagonal, reflectors = _e549_band32_to_tridiagonal_n1024(band)
    vectors, values, operators = _e1760_tridiag_solve_build1024(tridiagonal, reflectors)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        vectors = _e1760_sparse_wy1024_replay(vectors, operators, prefix_launcher=prefix_launcher)
    finally:
        torch.set_float32_matmul_precision(previous)
    state = vectors, values, operators, dense_count, panels
    if defer_finalize:
        if not grouped:
            raise ValueError('deferred exact1024 finalize requires grouped input')
        holder = [vectors, values]
        return holder, state
    vectors, values = _e1853_finalize_owned_exact1024(state)
    dense_vectors = vectors[:dense_count]
    if grouped:
        return vectors, values
    if not bool(native_band.any()):
        return dense_vectors, values
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


@triton.jit
def _e992_mixed1024_route_scatter_kernel(
    q0,
    q1,
    q2,
    q3,
    l0,
    l1,
    l2,
    l3,
    order,
    counts,
    output_q,
    output_l,
    N: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed_matrix = tl.program_id(0)
    chunk = tl.program_id(1)
    c0 = tl.load(counts)
    c1 = tl.load(counts + 1)
    c2 = tl.load(counts + 2)
    s1 = c0
    s2 = c0 + c1
    s3 = s2 + c2
    route = (
        (packed_matrix >= s1).to(tl.int32)
        + (packed_matrix >= s2).to(tl.int32)
        + (packed_matrix >= s3).to(tl.int32)
    )
    start = tl.where(route == 0, 0, tl.where(route == 1, s1, tl.where(route == 2, s2, s3)))
    local_matrix = packed_matrix - start
    destination = tl.load(order + packed_matrix).to(tl.int64)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = linear < ELEMENTS
    source = local_matrix * ELEMENTS + linear
    value = tl.load(q0 + source, mask=valid & (route == 0), other=0.0)
    value += tl.load(q1 + source, mask=valid & (route == 1), other=0.0)
    value += tl.load(q2 + source, mask=valid & (route == 2), other=0.0)
    value += tl.load(q3 + source, mask=valid & (route == 3), other=0.0)
    tl.store(output_q + destination * ELEMENTS + linear, value, mask=valid)
    value_mask = (chunk == 0) & (linear < N)
    value_source = local_matrix * N + linear
    eigen = tl.load(l0 + value_source, mask=value_mask & (route == 0), other=0.0)
    eigen += tl.load(l1 + value_source, mask=value_mask & (route == 1), other=0.0)
    eigen += tl.load(l2 + value_source, mask=value_mask & (route == 2), other=0.0)
    eigen += tl.load(l3 + value_source, mask=value_mask & (route == 3), other=0.0)
    tl.store(output_l + destination * N + linear, eigen, mask=value_mask)


@torch.no_grad()
def _e992_mixed1024_route_scatter(
    outputs: tuple[output_t, ...], order: torch.Tensor, counts: torch.Tensor
):
    batch = order.shape[0]
    n = outputs[0][0].shape[-1]
    vectors = torch.empty((batch, n, n), device=order.device, dtype=outputs[0][0].dtype)
    values = torch.empty((batch, n), device=order.device, dtype=outputs[0][1].dtype)
    block = 4096
    _e992_mixed1024_route_scatter_kernel[batch, triton.cdiv(n * n, block)](
        *(output[0] for output in outputs),
        *(output[1] for output in outputs),
        order,
        counts,
        vectors,
        values,
        N=n,
        ELEMENTS=n * n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


@torch.no_grad()
def _mixed_1024_repeated_partitioned(
    data: torch.Tensor, repeated: torch.Tensor, stats: torch.Tensor, route_metadata
):
    batch = data.shape[0]
    refined_route, counts_device, counts, dense_exact_count, extreme_exact_count = route_metadata
    _, order = torch.sort(refined_route)
    packed = data.index_select(0, order)
    packed_stats = stats.index_select(0, order)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = tuple(packed[starts[index] : starts[index + 1]] for index in range(4))
    dense_input, repeated_input, clustered_input, exact_input = groups
    normal_exact_count = counts[3] - extreme_exact_count
    normal_exact_input = exact_input[:normal_exact_count]
    extreme_exact_input = exact_input[normal_exact_count:]
    n = data.shape[-1]
    empty_values = data.new_empty((0, n))
    root_lanczos_stats = None
    prefix_launched = False
    exact_finalize_state = None
    if counts[0] and counts[3]:
        median = torch.empty((counts[0],), device=data.device)
        lower = torch.empty_like(median)
        upper = torch.empty_like(median)
        dense_flags = torch.empty((counts[0],), device=data.device, dtype=torch.bool)
        root_lanczos_stats = median, lower, upper

        def launch_dense_lanczos():
            nonlocal prefix_launched
            _e189_n1024_lanczos3_kernel().launch_pdl(
                (counts[0], 1, 1), (512, 1, 1), (dense_input, median, lower, upper, dense_flags)
            )
            prefix_launched = True

    else:
        launch_dense_lanczos = None
    if normal_exact_count:
        if counts[0]:
            exact_output, exact_finalize_state = _e549_owned_exact1024(
                normal_exact_input,
                dense_count=dense_exact_count,
                prefix_launcher=launch_dense_lanczos,
                defer_finalize=True,
            )
        else:
            exact_output = _e549_owned_exact1024(
                normal_exact_input,
                dense_count=dense_exact_count,
                prefix_launcher=launch_dense_lanczos,
            )
    else:
        exact_output = normal_exact_input, empty_values
    if root_lanczos_stats is not None and not prefix_launched:
        root_lanczos_stats = None
    if counts[0]:
        try:
            dense_output = _dense_1024_specialized(
                dense_input,
                low_precision_sign=True,
                matrix_scale=packed_stats[: counts[0], 4],
                root_lanczos_stats=root_lanczos_stats,
            )
        except torch.linalg.LinAlgError:
            dense_output = _dense_1024_specialized(
                dense_input,
                low_precision_sign=False,
                matrix_scale=packed_stats[: counts[0], 4],
                certify_output=False,
            )
    else:
        dense_output = dense_input, empty_values
    if exact_finalize_state is not None:
        _e1853_finalize_owned_exact1024(exact_finalize_state, exact_output)
    if counts[1]:
        previous = torch.get_float32_matmul_precision()
        try:
            repeated_output = mixed_repeated_krylov_eigh(repeated_input, seed_width=112)
            torch.set_float32_matmul_precision(previous)
        except torch.linalg.LinAlgError:
            torch.set_float32_matmul_precision(previous)
            repeated_output = _e549_owned_exact1024(repeated_input, dense_count=counts[1])
    else:
        repeated_output = repeated_input, empty_values
    if counts[2]:
        try:
            clustered_output = _e549_clustered1024(clustered_input)
        except torch.linalg.LinAlgError:
            clustered_output = _e549_owned_exact1024(clustered_input, dense_count=counts[2])
    else:
        clustered_output = clustered_input, empty_values
    if extreme_exact_count:
        extreme_values, extreme_vectors = torch.linalg.eigh(extreme_exact_input)
        extreme_vectors = extreme_vectors.contiguous()
        if normal_exact_count:
            exact_output = torch.cat((exact_output[0], extreme_vectors), dim=0), torch.cat(
                (exact_output[1], extreme_values), dim=0
            )
        else:
            exact_output = extreme_vectors, extreme_values
    outputs = dense_output, repeated_output, clustered_output, exact_output
    return _e992_mixed1024_route_scatter(outputs, order, counts_device)


_N160_POTRF_SHARED_BYTES = (160 * 161 // 2 + 1) * 4


@memo(maxsize=None)
def _e083_n160_cholesky_kernel(name: str):
    source = (
        _N160_PACKED_FULL_CHOLESKY_SOURCE
        if name == 'potrf160_packed_shared_full_output'
        else _N160_FULL_CHOLESKY_SOURCE
    )
    if name == 'potrf160_packed_shared_full_output':
        source = source.replace(
            '__launch_bounds__(256, 1)\nvoid potrf160_packed_shared_full_output(',
            '__launch_bounds__(256, 4)\nvoid potrf160_packed_shared_full_output(',
        )
    source = _fast_only_cuda_kernel(source, name)
    image = _fast_nvrtc_compile(source, name)
    return CUDAKernel(image, name)


@torch.no_grad()
def _e083_potrf160(gram: torch.Tensor, ridge: float):
    lower = torch.empty_like(gram)
    _e083_n160_cholesky_kernel('potrf160_packed_shared_full_output').launch(
        (gram.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, gram.shape[0], float(ridge)),
        shared_mem=_N160_POTRF_SHARED_BYTES,
    )
    return lower


_E2409_POTRF160_WMMA_NAME = 'e2409_potrf160_wmma_tf32x3'


@memo(maxsize=1)
def _e2409_potrf160_wmma_kernel():
    source = _e202_wmma_potrf_source(160, _E2409_POTRF160_WMMA_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E2409_POTRF160_WMMA_NAME),
        _E2409_POTRF160_WMMA_NAME,
    )


@torch.no_grad()
def _e2409_potrf160_wmma(gram: torch.Tensor, ridge: float):
    lower = torch.empty_like(gram)
    _e2409_potrf160_wmma_kernel().launch(
        (gram.shape[0], 1, 1),
        (320, 1, 1),
        (gram, lower, gram.shape[0], float(ridge)),
        shared_mem=(160 * 160 + 1) * 4,
    )
    return lower


@torch.no_grad()
def _e083_trsm160(matrix: torch.Tensor, lower: torch.Tensor):
    output = torch.empty_like(matrix)
    _e083_n160_cholesky_kernel('right_trsm160_block16_rows32').launch(
        (matrix.shape[0], (matrix.shape[1] + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], matrix.shape[1]),
        shared_mem=160 * 33 * 4,
    )
    return output


_E106_TRSM160_HALF2_NAME = 'e106_right_trsm160_half2_panel16'
_E106_TRSM160_HALF2_SOURCE = '\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n\nextern "C" __global__ __launch_bounds__(256, 8)\nvoid e106_right_trsm160_half2_panel16(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows) {\n  constexpr int N = 160;\n  constexpr int ROWS = 32;\n  constexpr int PAIRS = 16;\n  constexpr int PANEL = 16;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int row_base = blockIdx.y * ROWS;\n  if (matrix_id >= batch) return;\n  extern __shared__ unsigned char storage[];\n  __half* rhs = reinterpret_cast<__half*>(storage);\n  __half* factor16 = rhs + N * ROWS;\n  const float* source = matrix + (long long)matrix_id * rows * N;\n  const float* factor = lower + (long long)matrix_id * N * N;\n  float* destination = output + (long long)matrix_id * rows * N;\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int local_row = index / N;\n    const int column = index - local_row * N;\n    const int row = row_base + local_row;\n    rhs[column * ROWS + local_row] = row < rows\n        ? __float2half_rn(source[(long long)row * N + column])\n        : __float2half_rn(0.0f);\n  }\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = min(panel + PANEL, N);\n    const int factor_count = (N - panel) * PANEL;\n    for (int index = tid; index < factor_count; index += blockDim.x) {\n      const int column = panel + index / PANEL;\n      const int k_offset = index & 15;\n      const int k = panel + k_offset;\n      factor16[column * PANEL + k_offset] = k <= column\n          ? __float2half_rn(factor[column * N + k])\n          : __float2half_rn(0.0f);\n    }\n    __syncthreads();\n\n    if (tid < PAIRS) {\n      const int pair = tid;\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        __half2 value = *reinterpret_cast<__half2*>(\n            rhs + column * ROWS + 2 * pair);\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          if (k_offset >= offset) break;\n          const __half factor_value = factor16[\n              column * PANEL + k_offset];\n          const __half2 coefficient = __halves2half2(\n              __hneg(factor_value), __hneg(factor_value));\n          const __half2 solved = *reinterpret_cast<__half2*>(\n              rhs + (panel + k_offset) * ROWS + 2 * pair);\n          value = __hfma2(coefficient, solved, value);\n        }\n        const float inverse = 1.0f / __half2float(\n            factor16[column * PANEL + offset]);\n        value = __floats2half2_rn(\n            __low2float(value) * inverse,\n            __high2float(value) * inverse);\n        *reinterpret_cast<__half2*>(\n            rhs + column * ROWS + 2 * pair) = value;\n      }\n    }\n    __syncthreads();\n\n    const int remaining = (N - end) * PAIRS;\n    for (int index = tid; index < remaining; index += blockDim.x) {\n      const int column = end + index / PAIRS;\n      const int pair = index - (index / PAIRS) * PAIRS;\n      __half2 value = *reinterpret_cast<__half2*>(\n          rhs + column * ROWS + 2 * pair);\n      #pragma unroll\n      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n        const __half factor_value = factor16[\n            column * PANEL + k_offset];\n        const __half2 coefficient = __halves2half2(\n            __hneg(factor_value), __hneg(factor_value));\n        const __half2 solved = *reinterpret_cast<__half2*>(\n            rhs + (panel + k_offset) * ROWS + 2 * pair);\n        value = __hfma2(coefficient, solved, value);\n      }\n      *reinterpret_cast<__half2*>(\n          rhs + column * ROWS + 2 * pair) = value;\n    }\n    __syncthreads();\n  }\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int local_row = index / N;\n    const int column = index - local_row * N;\n    const int row = row_base + local_row;\n    if (row < rows)\n      destination[(long long)row * N + column] =\n          __half2float(rhs[column * ROWS + local_row]);\n  }\n}\n'


@memo(maxsize=1)
def _e106_trsm160_half2_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E106_TRSM160_HALF2_SOURCE, _E106_TRSM160_HALF2_NAME),
        _E106_TRSM160_HALF2_NAME,
    )


@torch.no_grad()
def _e106_trsm160_half2(matrix: torch.Tensor, lower: torch.Tensor):
    batch, rows, n = matrix.shape
    output = torch.empty_like(matrix)
    _e106_trsm160_half2_kernel().launch(
        (batch, (rows + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=(n * 32 + n * 16) * 2,
    )
    return output


_E102_REDUCE160_NAME = 'e102_reduce160_singlecta'
_E102_SOLVE160_NAME = 'e102_solve160_cluster'
_E107_SOLVE160_NAME = 'e107_solve160_tridiagonal_cluster'
_E1008_REDUCE160_BLOCK2_NAME = 'e1008_reduce160_block2_t384'
_E1008_REDUCE160_BLOCK2_SHARED = (160 * 161 // 2 + 2 * 2 * 160 + 160 + 32 + 2 * 2) * 4


def _e102_solve160_source():
    preamble_end = _N160_EIGH_SOURCE.index('extern "C" __global__')
    solve_start = _N160_EIGH_SOURCE.index('  // Parallel Sturm bisection followed')
    preamble = _N160_EIGH_SOURCE[:preamble_end]
    tail = _N160_EIGH_SOURCE[solve_start:]
    header = f'''extern "C" __global__
__cluster_dims__(2, 1, 1)
__launch_bounds__(384, 4)
void {_E102_SOLVE160_NAME}(
    const float* __restrict__ saved_reflectors,
    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_diagonal_input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    unsigned long long* __restrict__ timers) {{
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 1;
  const int tid = threadIdx.x;
  const int first_row = rank * HALF;
  const float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;
  extern __shared__ __align__(16) unsigned char storage[];
  float* q = reinterpret_cast<float*>(storage);
  float* v = q + TRI;
  float* w = v + N;
  float* partial = w + N;
  float* scratch = partial + N;
  float* diagonal = scratch + 16;
  float* off_diagonal = diagonal + N;
  float* partial0 = cluster.map_shared_rank(partial, 0);
  if (tid < N) {{
    diagonal[tid] = diagonal_input[matrix_id * N + tid];
    off_diagonal[tid] = off_diagonal_input[matrix_id * N + tid];
  }}
  __syncthreads();
  if (rank == 0 && tid == 0) {{
    const unsigned long long now = clock64();
    timers[matrix_id * 5] = now;
    timers[matrix_id * 5 + 1] = now;
  }}
'''
    return preamble + header + tail


def _e107_solve160_source():
    source = _e102_solve160_source().replace(_E102_SOLVE160_NAME, _E107_SOLVE160_NAME)
    wy_start = source.index('  // Apply normalized reflectors in reverse blocks of WY_BLOCK.')
    store_start = source.index('  // Sturm bisection emits ascending eigenvalues.', wy_start)
    return source[:wy_start] + source[store_start:]


@memo(maxsize=1)
def _e107_solve160_kernel():
    source = _e107_solve160_source().replace('step < 24', 'step < 22')
    source = _parallelize_n176_adjacent_mgs(source)
    if source.count('local_eigen += 16') != 1:
        raise RuntimeError('n160 parallel MGS stride template changed')
    source = source.replace('local_eigen += 16', 'local_eigen += 24', 1)
    anchor = '  const int tid = threadIdx.x;\n  const int first_row = rank * HALF;'
    wait = '  const int tid = threadIdx.x;\n  if (rank == 0 && tid == 0) {\n    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;\n    while (*ready == 0ULL) __nanosleep(64);\n  }\n  cluster.sync();\n  const int first_row = rank * HALF;'
    if source.count(anchor) != 1:
        raise RuntimeError('n160 solve ready template changed')
    source = source.replace(anchor, wait, 1)
    source = _e2337_cluster_coarse_sturm(
        source, steps=22, probes=128, fine_steps=15, levels=8,
    )
    return CUDAKernel(_fast_nvrtc_compile(source, _E107_SOLVE160_NAME), _E107_SOLVE160_NAME)


@memo(maxsize=1)
def _e1008_reduce160_block2_kernel():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=160,TRI=N*(N+1)/2,B=2;'
        )
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E1008_REDUCE160_BLOCK2_NAME)
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(320,1)')
        .replace('total=tid<24?scratch[tid]:0.f', 'total=tid<10?scratch[tid]:0.f')
        .replace('constexpr int G=4;', 'constexpr int G=2;')
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=16,ROWS=20;')
    )
    entry = ' int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;'
    if source.count(entry) != 1:
        raise RuntimeError('n160 reducer entry template changed')
    source = source.replace(
        entry, entry + '\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);', 1
    )
    tail = '  timers[mid*5+1]=clock64();\n }\n}'
    ready = '  timers[mid*5+1]=clock64();\n }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid*5+4]=1ULL;\n}'
    if source.count(tail) != 1:
        raise RuntimeError('n160 reducer tail template changed')
    source = source.replace(tail, ready, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1008_REDUCE160_BLOCK2_NAME), _E1008_REDUCE160_BLOCK2_NAME
    )


@torch.no_grad()
def _e107_eigh160(data: torch.Tensor):
    batch, n, _ = data.shape
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    _e1008_reduce160_block2_kernel().launch(
        (batch, 1, 1),
        (320, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=_E1008_REDUCE160_BLOCK2_SHARED,
    )
    _e107_solve160_kernel().launch_pdl(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return _tensor_wy_backtransform_saved_(vectors, saved, use_tf32=True), values


def _e083_checkpoint_orthogonalizer160(start_checkpoint: int = 0):
    schedules = (3e-06,), (3e-07,), (1e-08,), (1e-08,)
    state = {'checkpoint': start_checkpoint}

    def orthogonalize(matrix: torch.Tensor):
        checkpoint = min(state['checkpoint'], 3)
        state['checkpoint'] += 1
        result = matrix
        solve = _e106_trsm160_half2 if checkpoint < 2 else _e083_trsm160
        for ridge in schedules[checkpoint]:
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision('highest')
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
            lower = (
                _e2409_potrf160_wmma(gram, ridge)
                if checkpoint >= 2
                else _e083_potrf160(gram, ridge)
            )
            result = solve(result, lower)
        return result

    return orthogonalize


_E188_N320_LANCZOS3_NAME = 'e188_n320_fused_lanczos3'


@memo(maxsize=1)
def _e188_n320_lanczos3_kernel():
    source = (
        _E096_LANCZOS3_SOURCE.replace(_E096_LANCZOS3_NAME, _E188_N320_LANCZOS3_NAME)
        .replace('constexpr int N = 352;', 'constexpr int N = 320;')
        .replace('0.05330017908890261f', '0.05590169943749474f')
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E188_N320_LANCZOS3_NAME), _E188_N320_LANCZOS3_NAME
    )


@torch.no_grad()
def _e188_fused_n320_lanczos3(matrix: torch.Tensor):
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    _e188_n320_lanczos3_kernel().launch(
        (batch, 1, 1), (512, 1, 1), (matrix, median, lower, upper, dense_flags)
    )
    return median, lower, upper


_E189_N1024_LANCZOS3_NAME = 'e189_n1024_fused_lanczos3'


@memo(maxsize=1)
def _e189_n1024_lanczos3_kernel():
    source = (
        _E096_LANCZOS3_SOURCE.replace(_E096_LANCZOS3_NAME, _E189_N1024_LANCZOS3_NAME)
        .replace('constexpr int N = 352;', 'constexpr int N = 1024;')
        .replace('0.05330017908890261f', '0.03125f')
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E189_N1024_LANCZOS3_NAME), _E189_N1024_LANCZOS3_NAME
    )


@torch.no_grad()
def _e189_fused_n1024_lanczos3(matrix: torch.Tensor, *, steps: int = 3, probes: int = 1):
    if matrix.shape[-1] != 1024 or steps != 3:
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    _e189_n1024_lanczos3_kernel().launch(
        (batch, 1, 1), (512, 1, 1), (matrix, median, lower, upper, dense_flags)
    )
    return median, lower, upper


_E192_N512_LANCZOS5_NAME = 'e942_n512_fused_lanczos5_sturm'


@memo(maxsize=1)
def _e192_n512_lanczos5_kernel():
    source = (
        _E096_LANCZOS3_SOURCE.replace(_E096_LANCZOS3_NAME, _E192_N512_LANCZOS5_NAME)
        .replace('constexpr int N = 352;', 'constexpr int N = 512;')
        .replace('0.05330017908890261f', '0.04419417382415922f')
        .replace('__shared__ float diagonal[3];', '__shared__ float diagonal[5];')
        .replace('__shared__ float off[2];', '__shared__ float off[4];')
        .replace('step < 3', 'step < 5')
        .replace('step < 2 && tid == 0', 'step < 4 && tid == 0')
    )
    marker = 'extern "C" __global__ __launch_bounds__(512, 1)\n'
    helpers = '\nstatic __device__ __forceinline__ int e942_sturm_count(\n    const float* diagonal, const float* off, double shift) {\n  double pivot = (double)diagonal[0] - shift;\n  if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;\n  int count = pivot < 0.0;\n  #pragma unroll\n  for (int index = 1; index < 5; ++index) {\n    const double coupling = (double)off[index - 1];\n    pivot = (double)diagonal[index] - shift\n        - coupling * coupling / pivot;\n    if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;\n    count += pivot < 0.0;\n  }\n  return count;\n}\n\nstatic __device__ __forceinline__ double e942_node(\n    const float* diagonal, const float* off, int order,\n    double global_lower, double global_upper) {\n  double lower = global_lower;\n  double upper = global_upper;\n  #pragma unroll 1\n  for (int iteration = 0; iteration < 48; ++iteration) {\n    const double middle = 0.5 * (lower + upper);\n    if (e942_sturm_count(diagonal, off, middle) <= order)\n      lower = middle;\n    else\n      upper = middle;\n  }\n  return 0.5 * (lower + upper);\n}\n\n'
    if source.count(marker) != 1:
        raise RuntimeError('E942 launch marker changed')
    source = source.replace(marker, helpers + marker, 1)
    analytic = source.index('  if (tid == 0) {\n    const float a = diagonal[0];')
    source = (
        source[:analytic]
        + '  if (tid == 0) {\n    double global_lower = 1.0e300;\n    double global_upper = -1.0e300;\n    #pragma unroll\n    for (int index = 0; index < 5; ++index) {\n      const double radius = (index > 0 ? fabs((double)off[index - 1]) : 0.0)\n          + (index < 4 ? fabs((double)off[index]) : 0.0);\n      global_lower = fmin(global_lower, (double)diagonal[index] - radius);\n      global_upper = fmax(global_upper, (double)diagonal[index] + radius);\n    }\n    const double padding = fmax(\n        1.0e-12, (global_upper - global_lower) * 1.0e-7);\n    global_lower -= padding;\n    global_upper += padding;\n\n    double nodes[5];\n    double weights[5];\n    double weight_sum = 0.0;\n    #pragma unroll\n    for (int order = 0; order < 5; ++order) {\n      const double node = e942_node(\n          diagonal, off, order, global_lower, global_upper);\n      nodes[order] = node;\n      double previous = 0.0;\n      double component = 1.0;\n      double norm = 1.0;\n      #pragma unroll\n      for (int row = 0; row < 4; ++row) {\n        double coupling = (double)off[row];\n        if (fabs(coupling) < 1.0e-30)\n          coupling = copysign(1.0e-30, coupling == 0.0 ? 1.0 : coupling);\n        const double next = ((node - (double)diagonal[row]) * component\n            - (row > 0 ? (double)off[row - 1] * previous : 0.0))\n            / coupling;\n        previous = component;\n        component = next;\n        norm = fma(component, component, norm);\n      }\n      weights[order] = 1.0 / norm;\n      weight_sum += weights[order];\n    }\n\n    double cumulative = 0.0;\n    double selected = nodes[4];\n    #pragma unroll\n    for (int index = 0; index < 5; ++index) {\n      cumulative += weights[index] / weight_sum;\n      if (cumulative >= 0.5) {\n        selected = nodes[index];\n        break;\n      }\n    }\n    median[batch] = (float)selected;\n    lower[batch] = (float)nodes[0];\n    upper[batch] = (float)nodes[4];\n  }\n}\n'
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E192_N512_LANCZOS5_NAME), _E192_N512_LANCZOS5_NAME
    )


@torch.no_grad()
def _e192_fused_n512_lanczos5(matrix: torch.Tensor, *, steps: int = 5, probes: int = 1):
    if matrix.shape[-1] != 512 or steps != 5:
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    _e192_n512_lanczos5_kernel().launch(
        (batch, 1, 1), (512, 1, 1), (matrix, median, lower, upper, dense_flags)
    )
    return median, lower, upper


_E924_N512_LANCZOS3_NAME = 'e924_n512_fused_lanczos3'


@memo(maxsize=1)
def _e924_n512_lanczos3_kernel():
    source = (
        _E096_LANCZOS3_SOURCE.replace(_E096_LANCZOS3_NAME, _E924_N512_LANCZOS3_NAME)
        .replace('constexpr int N = 352;', 'constexpr int N = 512;')
        .replace('0.05330017908890261f', '0.04419417382415922f')
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E924_N512_LANCZOS3_NAME), _E924_N512_LANCZOS3_NAME
    )


@torch.no_grad()
def _e924_fused_n512_lanczos3(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 512 or steps != 3:
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    _e924_n512_lanczos3_kernel().launch(
        (batch, 1, 1), (512, 1, 1), (matrix, median, lower, upper, dense_flags)
    )
    return median, lower, upper


_E931_N2048_LANCZOS3_NAME = 'e931_n2048_cluster8_lanczos3'
_E931_N2048_LANCZOS3_SOURCE = '\n#include <cuda_runtime.h>\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nstatic __device__ __forceinline__ float e931_warp_sum(float value) {\n  value += __shfl_down_sync(0xffffffffu, value, 16);\n  value += __shfl_down_sync(0xffffffffu, value, 8);\n  value += __shfl_down_sync(0xffffffffu, value, 4);\n  value += __shfl_down_sync(0xffffffffu, value, 2);\n  value += __shfl_down_sync(0xffffffffu, value, 1);\n  return value;\n}\n\nextern "C" __global__\n__cluster_dims__(8, 1, 1)\n__launch_bounds__(256, 1)\nvoid e931_n2048_cluster8_lanczos3(\n    const float* __restrict__ matrix,\n    float* __restrict__ median,\n    float* __restrict__ lower,\n    float* __restrict__ upper) {\n  constexpr int N = 2048;\n  constexpr int CLUSTER = 8;\n  constexpr int SLICE = N / CLUSTER;\n  constexpr int WARPS = 8;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int batch = blockIdx.x / CLUSTER;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long matrix_base = (long long)batch * N * N;\n\n  __shared__ float previous[SLICE];\n  __shared__ float current[SLICE];\n  __shared__ float product[SLICE];\n  __shared__ float warp_partial[WARPS];\n  __shared__ float cta_reduction[1];\n  __shared__ float root_scalar[1];\n  __shared__ float root_diagonal[3];\n  __shared__ float root_off[2];\n\n  previous[tid] = 0.0f;\n  current[tid] = 0.02209708691207961f;\n  cluster.sync();\n  float beta = 0.0f;\n\n  #pragma unroll\n  for (int step = 0; step < 3; ++step) {\n    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {\n      const int row = rank * SLICE + local_row;\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {\n        float* remote = cluster.map_shared_rank(current, source_rank);\n        const int column_base = source_rank * SLICE;\n        for (int local_column = lane; local_column < SLICE; local_column += 32) {\n          const float a = matrix[\n              matrix_base + (long long)row * N + column_base + local_column];\n          value = fmaf(a, remote[local_column], value);\n        }\n      }\n      value = e931_warp_sum(value);\n      if (lane == 0)\n        product[local_row] = value - beta * previous[local_row];\n    }\n    __syncthreads();\n\n    float partial = current[tid] * product[tid];\n    partial = e931_warp_sum(partial);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e931_warp_sum(value);\n      if (lane == 0) cta_reduction[0] = value;\n    }\n    cluster.sync();\n    if (rank == 0 && tid == 0) {\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];\n      root_scalar[0] = value;\n      root_diagonal[step] = value;\n    }\n    cluster.sync();\n    const float alpha = cluster.map_shared_rank(root_scalar, 0)[0];\n\n    const float residual = product[tid] - alpha * current[tid];\n    product[tid] = residual;\n    partial = e931_warp_sum(residual * residual);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e931_warp_sum(value);\n      if (lane == 0) cta_reduction[0] = value;\n    }\n    cluster.sync();\n    if (rank == 0 && tid == 0) {\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];\n      value = sqrtf(fmaxf(value, 1.0e-40f));\n      root_scalar[0] = value;\n      if (step < 2) root_off[step] = value;\n    }\n    cluster.sync();\n    const float next_beta = cluster.map_shared_rank(root_scalar, 0)[0];\n    previous[tid] = current[tid];\n    current[tid] = residual / next_beta;\n    beta = next_beta;\n    cluster.sync();\n  }\n\n  if (rank == 0 && tid == 0) {\n    const float a = root_diagonal[0];\n    const float d = root_diagonal[1];\n    const float f = root_diagonal[2];\n    const float b = root_off[0];\n    const float e = root_off[1];\n    const float q = (a + d + f) * (1.0f / 3.0f);\n    const float aa = a - q;\n    const float dd = d - q;\n    const float ff = f - q;\n    const float p = sqrtf(fmaxf(\n        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))\n            * (1.0f / 6.0f), 1.0e-30f));\n    const float ia = aa / p;\n    const float id = dd / p;\n    const float iff = ff / p;\n    const float ib = b / p;\n    const float ie = e / p;\n    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;\n    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));\n    const float phi = acosf(r) * (1.0f / 3.0f);\n    const float maximum = q + 2.0f * p * cosf(phi);\n    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);\n    lower[batch] = minimum;\n    upper[batch] = maximum;\n    median[batch] = 3.0f * q - minimum - maximum;\n  }\n}\n'


@memo(maxsize=1)
def _e931_n2048_lanczos3_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E931_N2048_LANCZOS3_SOURCE, _E931_N2048_LANCZOS3_NAME),
        _E931_N2048_LANCZOS3_NAME,
    )


@torch.no_grad()
def _e931_fused_n2048_lanczos3(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 2048 or steps != 3 or probes != 2:
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    _e931_n2048_lanczos3_kernel().launch(
        (batch * 8, 1, 1), (256, 1, 1), (matrix, median, lower, upper)
    )
    return median, lower, upper


_E940_N1024_LANCZOS3_NAME = 'e940_n1024_cluster4_fused_two_probe_lanczos3'
_E940_N1024_LANCZOS3_SOURCE = '\n#include <cuda_runtime.h>\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nstatic __device__ __forceinline__ float e940_warp_sum(float value) {\n  value += __shfl_down_sync(0xffffffffu, value, 16);\n  value += __shfl_down_sync(0xffffffffu, value, 8);\n  value += __shfl_down_sync(0xffffffffu, value, 4);\n  value += __shfl_down_sync(0xffffffffu, value, 2);\n  value += __shfl_down_sync(0xffffffffu, value, 1);\n  return value;\n}\n\nextern "C" __global__\n__cluster_dims__(4, 1, 1)\n__launch_bounds__(256, 1)\nvoid e940_n1024_cluster4_fused_two_probe_lanczos3(\n    const float* __restrict__ matrix,\n    float* __restrict__ median_out,\n    float* __restrict__ lower_out,\n    float* __restrict__ upper_out) {\n  constexpr int N = 1024;\n  constexpr int CLUSTER = 4;\n  constexpr int SLICE = N / CLUSTER;\n  constexpr int WARPS = 8;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int batch = blockIdx.x / CLUSTER;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long matrix_base = (long long)batch * N * N;\n\n  __shared__ float previous[2][SLICE];\n  __shared__ float current[2][SLICE];\n  __shared__ float product[2][SLICE];\n  __shared__ float warp_partial[2][WARPS];\n  __shared__ float cta_reduction[2];\n  __shared__ float root_scalar[2];\n  __shared__ float root_diagonal[2][3];\n  __shared__ float root_off[2][2];\n\n  const int global_index = rank * SLICE + tid;\n  previous[0][tid] = 0.0f;\n  previous[1][tid] = 0.0f;\n  current[0][tid] = 0.03125f;\n  current[1][tid] = (global_index & 1) ? -0.03125f : 0.03125f;\n  cluster.sync();\n  float beta0 = 0.0f;\n  float beta1 = 0.0f;\n\n  #pragma unroll\n  for (int step = 0; step < 3; ++step) {\n    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {\n      const int row = rank * SLICE + local_row;\n      float value0 = 0.0f;\n      float value1 = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {\n        float* remote0 = cluster.map_shared_rank(current[0], source_rank);\n        float* remote1 = cluster.map_shared_rank(current[1], source_rank);\n        const int column_base = source_rank * SLICE;\n        for (int local_column = lane; local_column < SLICE; local_column += 32) {\n          const float a = matrix[\n              matrix_base + (long long)row * N + column_base + local_column];\n          value0 = fmaf(a, remote0[local_column], value0);\n          value1 = fmaf(a, remote1[local_column], value1);\n        }\n      }\n      value0 = e940_warp_sum(value0);\n      value1 = e940_warp_sum(value1);\n      if (lane == 0) {\n        product[0][local_row] = value0 - beta0 * previous[0][local_row];\n        product[1][local_row] = value1 - beta1 * previous[1][local_row];\n      }\n    }\n    __syncthreads();\n\n    #pragma unroll\n    for (int probe = 0; probe < 2; ++probe) {\n      float partial = current[probe][tid] * product[probe][tid];\n      partial = e940_warp_sum(partial);\n      if (lane == 0) warp_partial[probe][warp] = partial;\n      __syncthreads();\n      if (warp == 0) {\n        float value = lane < WARPS ? warp_partial[probe][lane] : 0.0f;\n        value = e940_warp_sum(value);\n        if (lane == 0) cta_reduction[probe] = value;\n      }\n      __syncthreads();\n    }\n    cluster.sync();\n    if (rank == 0 && tid < 2) {\n      const int probe = tid;\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];\n      root_scalar[probe] = value;\n      root_diagonal[probe][step] = value;\n    }\n    cluster.sync();\n    const float alpha0 = cluster.map_shared_rank(root_scalar, 0)[0];\n    const float alpha1 = cluster.map_shared_rank(root_scalar, 0)[1];\n\n    const float residual0 = product[0][tid] - alpha0 * current[0][tid];\n    const float residual1 = product[1][tid] - alpha1 * current[1][tid];\n    product[0][tid] = residual0;\n    product[1][tid] = residual1;\n    float norm0 = e940_warp_sum(residual0 * residual0);\n    float norm1 = e940_warp_sum(residual1 * residual1);\n    if (lane == 0) {\n      warp_partial[0][warp] = norm0;\n      warp_partial[1][warp] = norm1;\n    }\n    __syncthreads();\n    if (warp == 0) {\n      float value0 = lane < WARPS ? warp_partial[0][lane] : 0.0f;\n      float value1 = lane < WARPS ? warp_partial[1][lane] : 0.0f;\n      value0 = e940_warp_sum(value0);\n      value1 = e940_warp_sum(value1);\n      if (lane == 0) {\n        cta_reduction[0] = value0;\n        cta_reduction[1] = value1;\n      }\n    }\n    cluster.sync();\n    if (rank == 0 && tid < 2) {\n      const int probe = tid;\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];\n      value = sqrtf(fmaxf(value, 1.0e-40f));\n      root_scalar[probe] = value;\n      if (step < 2) root_off[probe][step] = value;\n    }\n    cluster.sync();\n    const float next_beta0 = cluster.map_shared_rank(root_scalar, 0)[0];\n    const float next_beta1 = cluster.map_shared_rank(root_scalar, 0)[1];\n    previous[0][tid] = current[0][tid];\n    previous[1][tid] = current[1][tid];\n    current[0][tid] = residual0 / next_beta0;\n    current[1][tid] = residual1 / next_beta1;\n    beta0 = next_beta0;\n    beta1 = next_beta1;\n    cluster.sync();\n  }\n\n  if (rank == 0 && tid == 0) {\n    float nodes[6];\n    float weights[6];\n    #pragma unroll\n    for (int probe = 0; probe < 2; ++probe) {\n      const float a = root_diagonal[probe][0];\n      const float d = root_diagonal[probe][1];\n      const float f = root_diagonal[probe][2];\n      const float b = root_off[probe][0];\n      const float ee = root_off[probe][1];\n      const float q = (a + d + f) * (1.0f / 3.0f);\n      const float aa = a - q;\n      const float dd = d - q;\n      const float ff = f - q;\n      const float p = sqrtf(fmaxf(\n          (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + ee * ee))\n              * (1.0f / 6.0f), 1.0e-30f));\n      const float ia = aa / p;\n      const float id = dd / p;\n      const float iff = ff / p;\n      const float ib = b / p;\n      const float ie = ee / p;\n      const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;\n      const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));\n      const float phi = acosf(r) * (1.0f / 3.0f);\n      const float maximum = q + 2.0f * p * cosf(phi);\n      const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);\n      const float middle = 3.0f * q - minimum - maximum;\n      const int base = 3 * probe;\n      nodes[base + 0] = minimum;\n      nodes[base + 1] = middle;\n      nodes[base + 2] = maximum;\n      float local_weights[3];\n      #pragma unroll\n      for (int index = 0; index < 3; ++index) {\n        const float lambda = nodes[base + index];\n        const float other0 = nodes[base + ((index + 1) % 3)];\n        const float other1 = nodes[base + ((index + 2) % 3)];\n        const float numerator = (lambda - d) * (lambda - f) - ee * ee;\n        const float denominator = (lambda - other0) * (lambda - other1);\n        local_weights[index] = fmaxf(numerator / denominator, 0.0f);\n      }\n      const float inverse_weight = 0.5f / fmaxf(\n          local_weights[0] + local_weights[1] + local_weights[2], 1.0e-20f);\n      weights[base + 0] = local_weights[0] * inverse_weight;\n      weights[base + 1] = local_weights[1] * inverse_weight;\n      weights[base + 2] = local_weights[2] * inverse_weight;\n    }\n    #pragma unroll\n    for (int index = 1; index < 6; ++index) {\n      const float node = nodes[index];\n      const float weight = weights[index];\n      int position = index;\n      while (position > 0 && nodes[position - 1] > node) {\n        nodes[position] = nodes[position - 1];\n        weights[position] = weights[position - 1];\n        --position;\n      }\n      nodes[position] = node;\n      weights[position] = weight;\n    }\n    float cumulative = 0.0f;\n    float median = nodes[5];\n    #pragma unroll\n    for (int index = 0; index < 6; ++index) {\n      cumulative += weights[index];\n      if (cumulative >= 0.5f) {\n        median = nodes[index];\n        break;\n      }\n    }\n    median_out[batch] = median;\n    lower_out[batch] = nodes[0];\n    upper_out[batch] = nodes[5];\n  }\n}\n'


@memo(maxsize=1)
def _e940_n1024_lanczos3_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E940_N1024_LANCZOS3_SOURCE, _E940_N1024_LANCZOS3_NAME),
        _E940_N1024_LANCZOS3_NAME,
    )


@torch.no_grad()
def _e940_fused_n1024_lanczos3(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 1024 or steps != 3 or probes != 2:
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    _e940_n1024_lanczos3_kernel().launch(
        (batch * 4, 1, 1), (256, 1, 1), (matrix, median, lower, upper)
    )
    return median, lower, upper


_E1052_N768_LANCZOS3_NAME = 'e1052_n768_cluster3_fused_two_probe_lanczos3'
_E1052_N384_LANCZOS3_NAME = 'e1052_n384_cluster2_fused_two_probe_lanczos3'


def _e1052_nearrank_lanczos_source(
    n: int, cluster: int, threads: int, warps: int, name: str, inverse_sqrt: str
):
    source = _E940_N1024_LANCZOS3_SOURCE
    replacements = (
        (_E940_N1024_LANCZOS3_NAME, name),
        ('__cluster_dims__(4, 1, 1)', f"__cluster_dims__({cluster}, 1, 1)"),
        ('__launch_bounds__(256, 1)', f"__launch_bounds__({threads}, 1)"),
        ('constexpr int N = 1024;', f"constexpr int N = {n};"),
        ('constexpr int CLUSTER = 4;', f"constexpr int CLUSTER = {cluster};"),
        ('constexpr int WARPS = 8;', f"constexpr int WARPS = {warps};"),
        ('0.03125f', inverse_sqrt),
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"nearrank Lanczos source anchor changed: {old}")
        source = source.replace(old, new)
    return source


@memo(maxsize=1)
def _e1052_n768_lanczos3_kernel():
    source = _e1052_nearrank_lanczos_source(
        768, 3, 256, 8, _E1052_N768_LANCZOS3_NAME, '0.03608439182435161f'
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1052_N768_LANCZOS3_NAME), _E1052_N768_LANCZOS3_NAME
    )


@memo(maxsize=1)
def _e1052_n384_lanczos3_kernel():
    source = _e1052_nearrank_lanczos_source(
        384, 2, 192, 6, _E1052_N384_LANCZOS3_NAME, '0.05103103630798288f'
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1052_N384_LANCZOS3_NAME), _E1052_N384_LANCZOS3_NAME
    )


@torch.no_grad()
def _e1052_fused_nearrank_lanczos3(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    n = matrix.shape[-1]
    if steps != 3 or probes != 2 or n not in (384, 768):
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    if n == 768:
        _e1052_n768_lanczos3_kernel().launch(
            (batch * 3, 1, 1), (256, 1, 1), (matrix, median, lower, upper)
        )
    else:
        _e1052_n384_lanczos3_kernel().launch(
            (batch * 2, 1, 1), (192, 1, 1), (matrix, median, lower, upper)
        )
    return median, lower, upper


@torch.no_grad()
def _quintic_sign_corrected_step(sign: torch.Tensor, *, slope: float = 2.3):
    cubic_coefficient = 2.5 - 2.0 * slope
    quintic_coefficient = slope - 1.5
    square = torch.bmm(sign, sign)
    polynomial = torch.baddbmm(
        square, square, square, beta=cubic_coefficient, alpha=quintic_coefficient
    )
    polynomial.diagonal(dim1=-2, dim2=-1).add_(slope)
    return torch.bmm(sign, polynomial)


_E945_N8_JACOBI_NAME = 'e945_n8_warp_jacobi_s4'
_E945_N8_JACOBI_SOURCE = '\n#include <cuda_runtime.h>\n\nextern "C" __global__ __launch_bounds__(32, 8)\nvoid e945_n8_warp_jacobi_s4(\n    const float* __restrict__ input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    int batch) {\n  constexpr int N = 8;\n  constexpr int PAIRS = 4;\n  constexpr int SWEEPS = 4;\n  const int matrix = (int)blockIdx.x;\n  const int tid = (int)threadIdx.x;\n  if (matrix >= batch) return;\n  const long long base = (long long)matrix * N * N;\n  __shared__ double a[N * N];\n  __shared__ double q[N * N];\n  __shared__ double cosine[PAIRS];\n  __shared__ double sine[PAIRS];\n  __shared__ int order[N];\n  __shared__ int next_order[N];\n  __shared__ int sorted[N];\n\n  for (int index = tid; index < N * N; index += 32) {\n    const int row = index / N;\n    const int column = index - row * N;\n    // Match torch.linalg.eigh\'s default UPLO=\'L\' representation.\n    a[index] = (double)(row >= column\n        ? input[base + index]\n        : input[base + (long long)column * N + row]);\n    q[index] = row == column ? 1.0 : 0.0;\n  }\n  if (tid < N) order[tid] = tid;\n  __syncwarp();\n\n  #pragma unroll\n  for (int sweep = 0; sweep < SWEEPS; ++sweep) {\n    #pragma unroll\n    for (int round = 0; round < N - 1; ++round) {\n      if (tid < PAIRS) {\n        const int p = order[tid];\n        const int r = order[N - 1 - tid];\n        const double app = a[p * N + p];\n        const double arr = a[r * N + r];\n        const double apr = 0.5 * (a[p * N + r] + a[r * N + p]);\n        double c = 1.0;\n        double s = 0.0;\n        const double threshold = 1.0e-13\n            * sqrt(fmax(fabs(app * arr), 1.0e-300));\n        if (fabs(apr) > threshold) {\n          const double tau = (arr - app) / (2.0 * apr);\n          const double t = copysign(\n              1.0 / (fabs(tau) + sqrt(1.0 + tau * tau)), tau);\n          c = 1.0 / sqrt(1.0 + t * t);\n          s = t * c;\n        }\n        cosine[tid] = c;\n        sine[tid] = s;\n      }\n      __syncwarp();\n\n      const int row = tid / PAIRS;\n      const int pair = tid - row * PAIRS;\n      const int p = order[pair];\n      const int r = order[N - 1 - pair];\n      const double c = cosine[pair];\n      const double s = sine[pair];\n      double x = a[row * N + p];\n      double y = a[row * N + r];\n      a[row * N + p] = fma(-s, y, c * x);\n      a[row * N + r] = fma(s, x, c * y);\n      __syncwarp();\n\n      const int column = row;\n      x = a[p * N + column];\n      y = a[r * N + column];\n      a[p * N + column] = fma(-s, y, c * x);\n      a[r * N + column] = fma(s, x, c * y);\n      __syncwarp();\n\n      x = q[row * N + p];\n      y = q[row * N + r];\n      q[row * N + p] = fma(-s, y, c * x);\n      q[row * N + r] = fma(s, x, c * y);\n      __syncwarp();\n\n      if (tid < N) {\n        if (tid == 0) next_order[tid] = order[tid];\n        else if (tid == 1) next_order[tid] = order[N - 1];\n        else next_order[tid] = order[tid - 1];\n      }\n      __syncwarp();\n      if (tid < N) order[tid] = next_order[tid];\n      __syncwarp();\n    }\n  }\n\n  if (tid == 0) {\n    #pragma unroll\n    for (int index = 0; index < N; ++index) sorted[index] = index;\n    #pragma unroll\n    for (int index = 1; index < N; ++index) {\n      const int item = sorted[index];\n      const double value = a[item * N + item];\n      int position = index;\n      while (position > 0\n          && a[sorted[position - 1] * N + sorted[position - 1]] > value) {\n        sorted[position] = sorted[position - 1];\n        --position;\n      }\n      sorted[position] = item;\n    }\n  }\n  __syncwarp();\n  for (int index = tid; index < N * N; index += 32) {\n    const int row = index / N;\n    const int column = index - row * N;\n    vectors[base + index] = (float)q[row * N + sorted[column]];\n  }\n  if (tid < N)\n    values[matrix * N + tid] = (float)a[sorted[tid] * N + sorted[tid]];\n}\n'


@memo(maxsize=1)
def _e945_n8_jacobi_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E945_N8_JACOBI_SOURCE, _E945_N8_JACOBI_NAME), _E945_N8_JACOBI_NAME
    )


@torch.no_grad()
def _e945_n8_eigh(matrix: torch.Tensor):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    _e945_n8_jacobi_kernel().launch(
        (matrix.shape[0], 1, 1), (32, 1, 1), (matrix, vectors, values, matrix.shape[0])
    )
    return vectors, values


@triton.jit
def _e2695_nonic_tail_kernel(
    square,
    fourth,
    tail,
    total: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < total
    square_value = tl.load(square + offsets, mask=mask, other=0.0).to(tl.float32)
    fourth_value = tl.load(fourth + offsets, mask=mask, other=0.0).to(tl.float32)
    # Preserve the two FP16 round points of mul() followed by add_().
    scaled = (-10.7625 * square_value).to(tl.float16).to(tl.float32)
    tl.store(
        tail + offsets,
        scaled + 2.6125 * fourth_value,
        mask=mask,
    )


@triton.jit
def _e2695_nonic_finish_kernel(
    polynomial,
    square,
    fourth,
    total: tl.constexpr,
    n: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < total
    element = offsets % (n * n)
    row = element // n
    column = element - row * n
    value = tl.load(polynomial + offsets, mask=mask, other=0.0).to(tl.float32)
    square_value = tl.load(square + offsets, mask=mask, other=0.0).to(tl.float32)
    fourth_value = tl.load(fourth + offsets, mask=mask, other=0.0).to(tl.float32)
    # Match the original add_(square), add_(fourth), diagonal.add_ chain.
    value = (value - 12.6375 * square_value).to(tl.float16).to(tl.float32)
    value = (value + 16.9875 * fourth_value).to(tl.float16).to(tl.float32)
    value = tl.where(
        row == column,
        (value + 4.8).to(tl.float16).to(tl.float32),
        value,
    )
    tl.store(
        polynomial + offsets,
        value,
        mask=mask,
    )


@torch.no_grad()
def _e2695_nonic_sign_step320(sign: torch.Tensor):
    square = torch.bmm(sign, sign)
    fourth = torch.bmm(square, square)
    tail = torch.empty_like(square)
    total = square.numel()
    _e2695_nonic_tail_kernel[triton.cdiv(total, 4096),](
        square,
        fourth,
        tail,
        total=total,
        block=4096,
        num_warps=8,
        num_stages=1,
    )
    polynomial = torch.bmm(fourth, tail)
    _e2695_nonic_finish_kernel[triton.cdiv(total, 4096),](
        polynomial,
        square,
        fourth,
        total=total,
        n=sign.shape[-1],
        block=4096,
        num_warps=8,
        num_stages=1,
    )
    return torch.bmm(sign, polynomial)


@torch.no_grad()
def _e2695_nonic_precompile():
    # Merely taking a Triton JIT function's object does not compile it.  Run a
    # tiny representative call during the existing unmeasured precompile pass
    # so mixed512 cannot pay this NVRTC cost in its first timed iteration.
    sign = torch.empty((1, 320, 320), device='cuda', dtype=torch.float32)
    _e2695_nonic_sign_step320(sign)


@torch.no_grad()
def _e083_split320_impl(projected: torch.Tensor, *, skip_first_checkpoint: bool):
    global _E083_DEFERRED_INNER_FAILED
    batch, n, _ = projected.shape
    rank = 160
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lanczos_median, lower, upper = _e188_fused_n320_lanczos3(projected)
    spectral_scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1e-20)
    center = torch.where(
        (lower >= -0.01 * spectral_scale) | (upper <= 0.01 * spectral_scale),
        lanczos_median,
        trace_center,
    )
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1e-20) * 1.2
    sign = _shift_scale_symmetric_half(projected, center, radius)
    for _ in range(2):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = _e2695_nonic_sign_step320(sign)
    square = torch.bmm(sign, sign)
    sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_projector = _e483_half_sign_projector(sign)
    rows = torch.arange(n, device=projected.device)[:, None] + 0.5
    columns = torch.arange(n, device=projected.device)[None]
    dct = torch.cos(3.141592653589793 * rows * columns / n) * 0.07905694150420949
    dct[:, 0] *= 0.7071067811865476
    low = dct[:, :rank]
    low_operator = low_projector @ low_projector
    low_operator = low_operator @ low_operator
    orthogonalize = _e083_checkpoint_orthogonalizer160(
        start_checkpoint=1 if skip_first_checkpoint else 0
    )
    for checkpoint in range(3):
        low = low_operator @ low
        if checkpoint != 0 or not skip_first_checkpoint:
            low = orthogonalize(low)
    high = _rankdef_householder_complement(low, wmma160=True)
    low_product = projected @ low
    high_product = projected @ high
    children = torch.empty((2 * batch, rank, rank), device=projected.device, dtype=projected.dtype)
    torch.bmm(low.mT, low_product, out=children[:batch])
    torch.bmm(high.mT, high_product, out=children[batch:])
    cross_block = low.mT @ high_product
    child_vectors, child_values = _e107_eigh160(children)
    low_child = child_vectors[:batch]
    high_child = child_vectors[batch:]
    low_vectors = low @ low_child
    high_vectors = high @ high_child
    low_values = child_values[:batch]
    high_values = child_values[batch:]
    cross = low_child.mT @ cross_block @ high_child
    denominator = high_values[:, None, :] - low_values[:, :, None]
    signed_floor = torch.where(
        denominator >= 0.0,
        torch.full_like(denominator, 1e-08),
        torch.full_like(denominator, -1e-08),
    )
    denominator = torch.where(denominator.abs() >= 1e-08, denominator, signed_floor)
    correction = (cross / denominator).clamp(min=-0.05, max=0.05)
    original_low, original_high = low_vectors, high_vectors
    low_vectors = original_low - original_high @ correction.mT
    high_vectors = original_high + original_low @ correction
    vectors = torch.cat((low_vectors, high_vectors), dim=-1)
    values = torch.cat((low_values, high_values), dim=-1)
    begin, end = rank - 4, rank + 4
    window = vectors[:, :, begin:end]
    rotation, local_values = _e945_n8_eigh(window.mT @ projected @ window)
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    torch.set_float32_matmul_precision('high')
    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision('high')
    values = (vectors * (projected @ vectors)).sum(dim=1)
    values, order = values.sort(dim=-1)
    vectors = _e160_gather_columns320(vectors, order)
    if skip_first_checkpoint:
        _E083_DEFERRED_INNER_FAILED = ~_e083_finite_rows(vectors, values)
    else:
        _E083_DEFERRED_INNER_FAILED = torch.zeros(batch, device=vectors.device, dtype=torch.bool)
    return vectors, values


@torch.no_grad()
def _e083_split320(projected: torch.Tensor):
    return _e083_split320_impl(projected, skip_first_checkpoint=True)


@triton.jit
def _e159_dense512_merge_values(top_values, values, negative_counts):
    batch = tl.program_id(0)
    columns = tl.arange(0, 512)
    top = tl.load(top_values + batch * 320 + columns, mask=columns < 320, other=0.0)
    negative = tl.sum(tl.where(columns < 320, top < 0.0, 0).to(tl.int32), axis=0)
    tl.store(negative_counts + batch, negative)
    from_negative = columns < negative
    from_tail = (columns >= negative) & (columns < negative + 192)
    source_column = tl.where(from_negative, columns, columns - 192)
    source_value = tl.load(
        top_values + batch * 320 + source_column,
        mask=~from_tail & (source_column >= 0) & (source_column < 320),
        other=0.0,
    )
    tl.store(values + batch * 512 + columns, source_value)


@triton.jit
def _e159_dense512_merge_vectors(
    top,
    tail,
    negative_counts,
    output,
    total,
    tail_batch_stride,
    tail_row_stride,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (512 * 512)
    element = offsets - matrix * 512 * 512
    row = element // 512
    column = element - row * 512
    negative = tl.load(negative_counts + matrix, mask=mask, other=0)
    from_negative = column < negative
    from_tail = (column >= negative) & (column < negative + 192)
    top_column = tl.where(from_negative, column, column - 192)
    tail_column = column - negative
    top_value = tl.load(
        top + matrix * 512 * 320 + row * 320 + top_column,
        mask=mask & ~from_tail & (top_column >= 0) & (top_column < 320),
        other=0.0,
    )
    tail_value = tl.load(
        tail + matrix * tail_batch_stride + row * tail_row_stride + tail_column,
        mask=mask & from_tail,
        other=0.0,
    )
    tl.store(output + offsets, tl.where(from_tail, tail_value, top_value), mask=mask)


@triton.jit
def _e160_gather_columns_kernel(source, order, output, total, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (N * N)
    element = offsets - matrix * N * N
    row = element // N
    column = element - row * N
    source_column = tl.load(order + matrix * N + column, mask=mask, other=0)
    value = tl.load(source + matrix * N * N + row * N + source_column, mask=mask, other=0.0)
    tl.store(output + offsets, value, mask=mask)


@torch.no_grad()
def _e160_gather_columns320(vectors: torch.Tensor, order: torch.Tensor):
    return _e160_gather_columns(vectors, order)


@torch.no_grad()
def _e160_gather_columns(vectors: torch.Tensor, order: torch.Tensor):
    if not vectors.is_contiguous() or vectors.shape[-1] != vectors.shape[-2]:
        return vectors.gather(2, order[:, None, :].expand(-1, vectors.shape[-2], -1))
    output = torch.empty_like(vectors)
    total = output.numel()
    _e160_gather_columns_kernel[triton.cdiv(total, 4096),](
        vectors, order, output, total, N=vectors.shape[-1], BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def _e159_dense512_merge(top: torch.Tensor, tail: torch.Tensor, top_values: torch.Tensor):
    batch = top.shape[0]
    values = torch.empty((batch, 512), device=top.device)
    negative_counts = torch.empty((batch,), device=top.device, dtype=torch.int32)
    _e159_dense512_merge_values[batch,](
        top_values, values, negative_counts, num_warps=8, num_stages=1
    )
    vectors = torch.empty((batch, 512, 512), device=top.device, dtype=top.dtype)
    total = vectors.numel()
    _e159_dense512_merge_vectors[triton.cdiv(total, 1024),](
        top,
        tail,
        negative_counts,
        vectors,
        total,
        tail.stride(0),
        tail.stride(1),
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


@triton.jit
def _e2539_dense512_pregram_risk_kernel(
    gram, risk, threshold: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    matrix = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    values = tl.load(
        gram + matrix * N * N + offsets * N + offsets,
        mask=mask,
        other=1.0,
    )
    finite = (values <= 3.402823466e38) & (values >= -3.402823466e38)
    bad = tl.max(
        tl.where(mask & ((tl.abs(values - 1.0) > threshold) | ~finite), 1, 0),
        axis=0,
    )
    tl.store(risk + matrix, bad != 0)


def _e2539_dense512_pregram_risk(gram: torch.Tensor, threshold: float = 0.02):
    risk = torch.empty((gram.shape[0],), device=gram.device, dtype=torch.bool)
    _e2539_dense512_pregram_risk_kernel[gram.shape[0],](
        gram,
        risk,
        threshold=threshold,
        N=512,
        BLOCK=512,
        num_warps=8,
        num_stages=1,
    )
    return risk


_E2760_DENSE512_NEWTON_GUARD_NAME = 'e2760_dense512_fused_newton_guard'
_E2760_DENSE512_NEWTON_GUARD_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 2)
void e2760_dense512_fused_newton_guard(
    float* __restrict__ gram,
    int* __restrict__ risk,
    int batch, float threshold) {
  constexpr int N = 512;
  const int matrix = blockIdx.x;
  const int tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (matrix >= batch) return;
  float* source = gram + (long long)matrix * N * N;
  #pragma unroll
  for (int group = 0; group < 4; ++group) {
    const int row = tile * 32 + warp + group * 8;
    float total = 0.0f;
    int finite = 1;
    #pragma unroll
    for (int column = lane; column < N; column += 32) {
      const long long offset = (long long)row * N + column;
      const float value = source[offset];
      finite &= isfinite(value);
      total += fabsf(value - (row == column ? 1.0f : 0.0f));
      source[offset] = -0.5f * value
          + (row == column ? 1.5f : 0.0f);
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, delta);
      finite &= __shfl_down_sync(0xffffffffu, finite, delta);
    }
    if (lane == 0 && (!finite || total > threshold))
      atomicExch(risk + matrix, 1);
  }
}
'''


@memo(maxsize=1)
def _e2760_dense512_newton_guard_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(
            _E2760_DENSE512_NEWTON_GUARD_SOURCE,
            _E2760_DENSE512_NEWTON_GUARD_NAME,
        ),
        _E2760_DENSE512_NEWTON_GUARD_NAME,
    )


@torch.no_grad()
def _e2760_dense512_newton_guard_(gram: torch.Tensor):
    batch = gram.shape[0]
    risk = torch.zeros((batch,), device=gram.device, dtype=torch.int32)
    _e2760_dense512_newton_guard_kernel().launch(
        (batch, 16, 1),
        (256, 1, 1),
        (gram, risk, batch, 0.1),
    )
    return risk != 0


_E2860_DENSE512_STAGE_SELECT_PACK_NAME = 'e2860_dense512_stage_select_pack'
_E2860_DENSE512_STAGE_SELECT_PACK_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 2)
void e2860_dense512_stage_select_pack(
    const float* __restrict__ projected,
    const float* __restrict__ cross,
    const float* __restrict__ values,
    long long* __restrict__ indices,
    float* __restrict__ local,
    int current,
    int batch) {
  constexpr int MAX_N = 256;
  constexpr int KEEP = 64;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float energies[MAX_N];
  __shared__ int order[MAX_N];
  #pragma unroll 1
  for (int wave = 0; wave < 32; ++wave) {
    const int row = wave * 8 + warp;
    float energy = 0.0f;
    if (row < current) {
      const long long base = (long long)matrix * current * KEEP
          + (long long)row * KEEP;
      energy = cross[base + lane] * cross[base + lane]
          + cross[base + lane + 32] * cross[base + lane + 32];
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
      energy += __shfl_down_sync(0xffffffffu, energy, delta);
    if (lane == 0) {
      energies[row] = row < current
          ? energy : -__int_as_float(0x7f800000);
      order[row] = row;
    }
  }
  __syncthreads();
  for (int width = 2; width <= MAX_N; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      const int peer = tid ^ stride;
      if (peer > tid) {
        const float left_value = energies[tid];
        const float right_value = energies[peer];
        const int left_index = order[tid];
        const int right_index = order[peer];
        const bool ascending = (tid & width) == 0;
        const bool greater = left_value > right_value
            || (left_value == right_value && left_index > right_index);
        const bool swap = ascending ? greater : !greater;
        if (swap) {
          energies[tid] = right_value;
          energies[peer] = left_value;
          order[tid] = right_index;
          order[peer] = left_index;
        }
      }
      __syncthreads();
    }
  }
  if (tid < KEEP)
    indices[(long long)matrix * KEEP + tid] = order[MAX_N - 1 - tid];
  __syncthreads();
  const long long local_base = (long long)matrix * 128 * 128;
  const long long cross_base = (long long)matrix * current * KEEP;
  const long long projected_base = (long long)matrix * 320 * 320;
  for (int linear = tid; linear < 128 * 128; linear += blockDim.x) {
    const int row = linear >> 7;
    const int column = linear & 127;
    float value = 0.0f;
    if (row < KEEP && column < KEEP) {
      if (row == column) {
        const int source = order[MAX_N - 1 - row];
        value = values[(long long)matrix * current + source];
      }
    } else if (row < KEEP) {
      const int source = order[MAX_N - 1 - row];
      value = cross[cross_base + (long long)source * KEEP + column - KEEP];
    } else if (column < KEEP) {
      const int source = order[MAX_N - 1 - column];
      value = cross[cross_base + (long long)source * KEEP + row - KEEP];
    } else {
      value = projected[projected_base
          + (long long)(current + row - KEEP) * 320
          + current + column - KEEP];
    }
    local[local_base + linear] = value;
  }
}
'''


@memo(maxsize=1)
def _e2860_dense512_stage_select_pack_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(
            _E2860_DENSE512_STAGE_SELECT_PACK_SOURCE,
            _E2860_DENSE512_STAGE_SELECT_PACK_NAME,
        ),
        _E2860_DENSE512_STAGE_SELECT_PACK_NAME,
    )


@torch.no_grad()
def _e2860_dense512_stage_select_pack(
    projected: torch.Tensor,
    cross: torch.Tensor,
    values: torch.Tensor,
    current: int,
):
    batch = projected.shape[0]
    indices = torch.empty(
        (batch, 64), device=projected.device, dtype=torch.int64
    )
    local = torch.empty((batch, 128, 128), device=projected.device)
    _e2860_dense512_stage_select_pack_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (projected, cross, values, indices, local, current, batch),
    )
    return indices, local


@triton.jit
def _e2796_dense512_cross_energy_kernel(
    cross, energy, current: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    columns = tl.arange(0, BLOCK)
    values = tl.load(
        cross + batch * current * 64 + row * 64 + columns,
        mask=columns < 64,
        other=0.0,
    )
    tl.store(energy + batch * current + row, tl.sum(values * values, axis=0))


@triton.jit
def _e2796_dense512_pack_local128_kernel(
    projected,
    cross,
    values,
    indices,
    local,
    current: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < 128 * 128
    row = offsets // 128
    column = offsets - row * 128
    upper_row = tl.load(
        indices + batch * 64 + row, mask=mask & (row < 64), other=0
    )
    upper_column = tl.load(
        indices + batch * 64 + column, mask=mask & (column < 64), other=0
    )
    diagonal = tl.load(
        values + batch * current + upper_row,
        mask=mask & (row < 64) & (column < 64) & (row == column),
        other=0.0,
    )
    upper = tl.load(
        cross + batch * current * 64 + upper_row * 64 + column - 64,
        mask=mask & (row < 64) & (column >= 64),
        other=0.0,
    )
    lower = tl.load(
        cross + batch * current * 64 + upper_column * 64 + row - 64,
        mask=mask & (row >= 64) & (column < 64),
        other=0.0,
    )
    bottom = tl.load(
        projected
        + batch * 320 * 320
        + (current + row - 64) * 320
        + current
        + column
        - 64,
        mask=mask & (row >= 64) & (column >= 64),
        other=0.0,
    )
    value = tl.where(
        row < 64,
        tl.where(column < 64, diagonal, upper),
        tl.where(column < 64, lower, bottom),
    )
    tl.store(local + batch * 128 * 128 + offsets, value, mask=mask)


@triton.jit
def _e2796_dense512_expand_base_kernel(
    old,
    repaired_top,
    local_rotation,
    output,
    current: tl.constexpr,
    total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total * total
    row = offsets // total
    column = offsets - row * total
    old_value = tl.load(
        old + batch * current * current + row * current + column,
        mask=mask & (row < current) & (column < current),
        other=0.0,
    )
    new_column = column - current
    top_new = tl.load(
        repaired_top + batch * current * 128 + row * 128 + 64 + new_column,
        mask=mask & (row < current) & (column >= current),
        other=0.0,
    )
    new_row = row - current
    bottom_new = tl.load(
        local_rotation
        + batch * 128 * 128
        + (64 + new_row) * 128
        + 64
        + new_column,
        mask=mask & (row >= current) & (column >= current),
        other=0.0,
    )
    value = tl.where(
        column < current,
        old_value,
        tl.where(row < current, top_new, bottom_new),
    )
    tl.store(output + batch * total * total + offsets, value, mask=mask)


@triton.jit
def _e2796_dense512_expand_selected_kernel(
    indices,
    repaired_top,
    local_rotation,
    output,
    current: tl.constexpr,
    total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total * 64
    row = offsets // 64
    position = offsets - row * 64
    column = tl.load(indices + batch * 64 + position, mask=mask, other=0)
    top = tl.load(
        repaired_top + batch * current * 128 + row * 128 + position,
        mask=mask & (row < current),
        other=0.0,
    )
    new_row = row - current
    bottom = tl.load(
        local_rotation
        + batch * 128 * 128
        + (64 + new_row) * 128
        + position,
        mask=mask & (row >= current),
        other=0.0,
    )
    value = tl.where(row < current, top, bottom)
    tl.store(
        output + batch * total * total + row * total + column, value, mask=mask
    )


@triton.jit
def _e2796_dense512_values_base_kernel(
    old,
    local_values,
    output,
    current: tl.constexpr,
    total: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    old_value = tl.load(
        old + batch * current + columns, mask=columns < current, other=0.0
    )
    new_value = tl.load(
        local_values + batch * 128 + 64 + columns - current,
        mask=(columns >= current) & (columns < total),
        other=0.0,
    )
    tl.store(
        output + batch * total + columns,
        tl.where(columns < current, old_value, new_value),
        mask=columns < total,
    )


@triton.jit
def _e2796_dense512_values_selected_kernel(
    indices, local_values, output, total: tl.constexpr, BLOCK: tl.constexpr
):
    batch = tl.program_id(0)
    positions = tl.arange(0, BLOCK)
    mask = positions < 64
    columns = tl.load(indices + batch * 64 + positions, mask=mask, other=0)
    value = tl.load(
        local_values + batch * 128 + positions, mask=mask, other=0.0
    )
    tl.store(output + batch * total + columns, value, mask=mask)


def _e2796_dense512_expand_stage(
    rotation: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
    local_rotation: torch.Tensor,
    local_values: torch.Tensor,
    current: int,
):
    batch = rotation.shape[0]
    total = current + 64
    selected_rotation = rotation.gather(
        2, indices[:, None, :].expand(-1, current, -1)
    )
    repaired_top = selected_rotation @ local_rotation[:, :64, :]
    expanded = torch.empty((batch, total, total), device=rotation.device)
    block = 256
    _e2796_dense512_expand_base_kernel[
        batch, triton.cdiv(total * total, block)
    ](
        rotation,
        repaired_top,
        local_rotation,
        expanded,
        current=current,
        total=total,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    _e2796_dense512_expand_selected_kernel[
        batch, triton.cdiv(total * 64, block)
    ](
        indices,
        repaired_top,
        local_rotation,
        expanded,
        current=current,
        total=total,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    expanded_values = torch.empty((batch, total), device=rotation.device)
    _e2796_dense512_values_base_kernel[batch,](
        values,
        local_values,
        expanded_values,
        current=current,
        total=total,
        BLOCK=512,
        num_warps=8,
        num_stages=1,
    )
    _e2796_dense512_values_selected_kernel[batch,](
        indices,
        local_values,
        expanded_values,
        total=total,
        BLOCK=64,
        num_warps=2,
        num_stages=1,
    )
    return expanded, expanded_values


@triton.jit
def _e2796_dense512_rayleigh_energy_kernel(
    rayleigh, energy, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    columns = tl.arange(0, BLOCK)
    mask = columns < 320
    value = tl.load(
        rayleigh + batch * 320 * 320 + row * 320 + columns,
        mask=mask,
        other=0.0,
    )
    value = tl.where(columns == row, 0.0, value)
    tl.store(energy + batch * 320 + row, tl.sum(value * value, axis=0))


@triton.jit
def _e2796_dense512_pack_rayleigh128_kernel(
    rayleigh, indices, local, BLOCK: tl.constexpr
):
    batch = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < 128 * 128
    row = offsets // 128
    column = offsets - row * 128
    source_row = tl.load(
        indices + batch * 128 + row, mask=mask, other=0
    )
    source_column = tl.load(
        indices + batch * 128 + column, mask=mask, other=0
    )
    forward = tl.load(
        rayleigh + batch * 320 * 320 + source_row * 320 + source_column,
        mask=mask,
        other=0.0,
    )
    reverse = tl.load(
        rayleigh + batch * 320 * 320 + source_column * 320 + source_row,
        mask=mask,
        other=0.0,
    )
    tl.store(
        local + batch * 128 * 128 + offsets,
        0.5 * (forward + reverse),
        mask=mask,
    )


@torch.no_grad()
def _e2760_dense512_projected_eigh(projected: torch.Tensor):
    batch = projected.shape[0]
    rotation, values = _e196_lapack_n128_leaf_eigh(
        projected[:, :128, :128].contiguous(), fuse_mgs=True
    )
    for current in (128, 192, 256):
        cross = rotation.mT @ projected[:, :current, current : current + 64]
        indices, local = _e2860_dense512_stage_select_pack(
            projected, cross, values, current
        )
        local_rotation, local_values = _e196_lapack_n128_leaf_eigh(
            local,
            fuse_mgs=current == 128,
            compact_t_tf32=True,
        )
        rotation, values = _e2796_dense512_expand_stage(
            rotation,
            values,
            indices,
            local_rotation,
            local_values,
            current,
        )

    rayleigh = rotation.mT @ projected @ rotation
    diagonal = rayleigh.diagonal(dim1=1, dim2=2)
    energy = torch.empty((batch, 320), device=projected.device)
    _e2796_dense512_rayleigh_energy_kernel[320, batch](
        rayleigh,
        energy,
        BLOCK=512,
        num_warps=8,
        num_stages=1,
    )
    indices = energy.topk(128, dim=1).indices
    gather = indices[:, None, :].expand(-1, 320, -1)
    selected = rotation.gather(2, gather)
    local = torch.empty((batch, 128, 128), device=projected.device)
    _e2796_dense512_pack_rayleigh128_kernel[
        batch, triton.cdiv(128 * 128, 256)
    ](
        rayleigh,
        indices,
        local,
        BLOCK=256,
        num_warps=8,
        num_stages=1,
    )
    local_rotation, local_values = _e196_lapack_n128_leaf_eigh(
        local, fuse_mgs=True, compact_t_tf32=True
    )
    rotation = rotation.clone()
    rotation.scatter_(2, gather, selected @ local_rotation)
    values = diagonal.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    rotation = rotation.gather(
        2, order[:, None, :].expand(-1, 320, -1)
    )
    return rotation, values


@torch.no_grad()
def _e083_dense512_legacy_impl(data: torch.Tensor, *, safe_split: bool):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        basis = data @ data[:, :, :320]
        basis = normalize_columns_(basis)
        complete = mixed_qr_active(basis.contiguous(), complete=True, module=None)
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ data @ top
        if safe_split:
            rotation, top_values = _e083_split320_impl(projected, skip_first_checkpoint=False)
        else:
            rotation, top_values = _e083_split320(projected)
        top = top @ rotation
        vectors, values = _e159_dense512_merge(top, tail, top_values)
        gram = vectors.mT @ vectors
        norm_risk = _e2539_dense512_pregram_risk(gram)
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        return vectors, values, norm_risk
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _e083_dense512_impl(data: torch.Tensor, *, safe_split: bool):
    global _E083_DEFERRED_INNER_FAILED
    if safe_split:
        return _e083_dense512_legacy_impl(data, safe_split=True)
    batch = data.shape[0]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        basis = normalize_columns_(data @ data[:, :, :320])
        complete = mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        active_basis = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = active_basis.mT @ data @ active_basis
        rotation, active_values = _e2760_dense512_projected_eigh(projected)
        active = active_basis @ rotation
        vectors, values = _e159_dense512_merge(
            active, tail, active_values
        )
        gram = vectors.mT @ vectors
        risk = _e2760_dense512_newton_guard_(gram)
        vectors = vectors @ gram
        _E083_DEFERRED_INNER_FAILED = torch.zeros(
            batch, device=data.device, dtype=torch.bool
        )
        return vectors, values, risk
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _e083_nonfinite_row_flags_kernel(vectors, values, flags, N: tl.constexpr, BLOCK: tl.constexpr):
    matrix = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    q_elements = N * N
    total = N * N + N
    q_mask = offsets < q_elements
    l_mask = (offsets >= q_elements) & (offsets < total)
    q = tl.load(vectors + matrix * q_elements + offsets, mask=q_mask, other=0.0)
    l = tl.load(values + matrix * N + offsets - q_elements, mask=l_mask, other=0.0)
    value = tl.where(q_mask, q, l)
    valid = q_mask | l_mask
    finite = (value <= 3.402823466e38) & (value >= -3.402823466e38)
    bad = tl.max(tl.where(valid & ~finite, 1, 0), axis=0)
    tl.atomic_or(flags + matrix, bad)
