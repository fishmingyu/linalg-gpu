"""Production patch body for BW431; append-only audit source, not imported."""


@triton.jit
def _bw431_scatter_ordinary(
    dense_q,
    dense_l,
    repeated_q,
    repeated_l,
    permutation,
    output_q,
    output_l,
    dense_count: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    grouped_matrix = tl.program_id(0)
    tile = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    matrix_elements = N * N
    mask = offsets < matrix_elements
    original_matrix = tl.load(permutation + grouped_matrix).to(tl.int64)
    dense = grouped_matrix < dense_count
    local_matrix = tl.where(
        dense, grouped_matrix, grouped_matrix - dense_count
    ).to(tl.int64)
    dense_values = tl.load(
        dense_q + local_matrix * matrix_elements + offsets,
        mask=mask & dense,
        other=0.0,
    )
    repeated_values = tl.load(
        repeated_q + local_matrix * matrix_elements + offsets,
        mask=mask & ~dense,
        other=0.0,
    )
    tl.store(
        output_q + original_matrix * matrix_elements + offsets,
        tl.where(dense, dense_values, repeated_values),
        mask=mask,
    )
    eigen_mask = offsets < N
    dense_eigenvalues = tl.load(
        dense_l + local_matrix * N + offsets,
        mask=eigen_mask & dense,
        other=0.0,
    )
    repeated_eigenvalues = tl.load(
        repeated_l + local_matrix * N + offsets,
        mask=eigen_mask & ~dense,
        other=0.0,
    )
    tl.store(
        output_l + original_matrix * N + offsets,
        tl.where(dense, dense_eigenvalues, repeated_eigenvalues),
        mask=eigen_mask,
    )


@triton.jit
def _bw431_scatter_exact_transpose(
    exact_storage,
    exact_l,
    permutation,
    output_q,
    output_l,
    grouped_offset: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    local_matrix = tl.program_id(0)
    output_row_tile = tl.program_id(1)
    output_column_tile = tl.program_id(2)
    lane_i = tl.arange(0, TILE)[:, None]
    lane_j = tl.arange(0, TILE)[None, :]
    source_row = output_column_tile * TILE + lane_i
    source_column = output_row_tile * TILE + lane_j
    tile = tl.load(
        exact_storage
        + local_matrix * N * N
        + source_row * N
        + source_column
    )
    original_matrix = tl.load(
        permutation + grouped_offset + local_matrix
    ).to(tl.int64)
    output_row = output_row_tile * TILE + lane_i
    output_column = output_column_tile * TILE + lane_j
    tl.store(
        output_q
        + original_matrix * N * N
        + output_row * N
        + output_column,
        tl.trans(tile),
    )
    if output_column_tile == 0:
        eigen = output_row_tile * TILE + tl.arange(0, TILE)
        tl.store(
            output_l + original_matrix * N + eigen,
            tl.load(exact_l + local_matrix * N + eigen),
        )


@torch.no_grad()
def _mixed_1024_repeated_partitioned(
    data: torch.Tensor,
    repeated: torch.Tensor,
    stats: torch.Tensor,
) -> output_t:
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    group = torch.where(
        dense,
        torch.zeros_like(trace, dtype=torch.int64),
        torch.where(
            repeated,
            torch.ones_like(trace, dtype=torch.int64),
            torch.full_like(trace, 2, dtype=torch.int64),
        ),
    )
    counts = [
        int(value)
        for value in torch.bincount(group, minlength=3).cpu().tolist()
    ]
    permutation = torch.argsort(group, stable=True)
    packed = data[permutation]
    dense_count, repeated_count, exact_count = counts
    ordinary_count = dense_count + repeated_count
    dense_data = packed[:dense_count]
    repeated_data = packed[dense_count:ordinary_count]
    exact_data = packed[ordinary_count:]

    if dense_count:
        dense_q, dense_l = _dense_1024_specialized(
            dense_data, low_precision_sign=True
        )
    else:
        dense_q = dense_data
        dense_l = data.new_empty((0, 1024))
    if repeated_count:
        repeated_q, repeated_l = mixed_repeated_krylov_eigh(
            repeated_data, seed_width=112
        )
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        eye = torch.eye(1024, device=data.device).expand(
            repeated_count, -1, -1
        )
        repeated_q = 0.5 * repeated_q @ (
            3.0 * eye - repeated_q.mT @ repeated_q
        )
        torch.set_float32_matmul_precision(previous)
    else:
        repeated_q = repeated_data
        repeated_l = data.new_empty((0, 1024))
    if exact_count:
        _, exact_l = _xsyev_batched_inplace(exact_data)
    else:
        exact_l = data.new_empty((0, 1024))

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    if ordinary_count:
        _bw431_scatter_ordinary[
            (ordinary_count, triton.cdiv(1024 * 1024, 1024))
        ](
            dense_q,
            dense_l,
            repeated_q,
            repeated_l,
            permutation,
            vectors,
            values,
            dense_count=dense_count,
            N=1024,
            BLOCK=1024,
            num_warps=8,
            num_stages=1,
        )
    if exact_count:
        _bw431_scatter_exact_transpose[
            (exact_count, 1024 // 32, 1024 // 32)
        ](
            exact_data,
            exact_l,
            permutation,
            vectors,
            values,
            grouped_offset=ordinary_count,
            N=1024,
            TILE=32,
            num_warps=8,
            num_stages=1,
        )
    return vectors, values
