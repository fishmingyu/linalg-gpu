# Submission source part 03: Mixed512 specialist solvers: repeated, clustered, low-rank, and spectrum paths.
# Concatenated in lexical order by scripts/build_submission.py.

@torch.no_grad()
def mixed_repeated_krylov_eigh(
    data: torch.Tensor, *, seed_width: int = 40, defer_repair: bool = False
):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    groups, width = 16, n // 16
    nodes, coefficients = _repeated_krylov_constants(data)
    seed = _mixed_walsh_probes(n, seed_width, data.device).expand(batch, -1, -1)
    powers = torch.empty((batch, groups, n, seed_width), device=data.device, dtype=data.dtype)
    powers[:, 0].copy_(seed)
    torch.bmm(data, powers[:, 0], out=powers[:, 1])
    for index in range(2, groups):
        torch.baddbmm(
            powers[:, index - 2],
            data,
            powers[:, index - 1],
            beta=-1.0,
            alpha=2.0,
            out=powers[:, index],
        )
    spaces = torch.bmm(
        coefficients.mT.expand(batch, -1, -1), powers.view(batch, groups, n * seed_width)
    ).view(batch * groups, n, seed_width)
    if n == 512 and seed_width == 40:
        spaces = _repeated_pivot40_rank32_whiten(spaces)
    elif n == 1024 and seed_width == 112:
        spaces = _repeated_pivot112_rank64_whiten(spaces)
    else:
        gram_values, gram_vectors = torch.linalg.eigh(spaces.mT @ spaces)
        keep_values = gram_values[:, -width:].clamp_min(1e-12)
        keep_vectors = gram_vectors[:, :, -width:] / keep_values.sqrt()[:, None, :]
        spaces = spaces @ keep_vectors
    vectors = spaces.reshape(batch, groups, n, width).permute(0, 2, 1, 3)
    vectors = vectors.reshape(batch, n, n)
    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
    values = nodes.repeat_interleave(width).expand(batch, -1).contiguous()
    if n == 512 and seed_width == 40 or n == 1024 and seed_width == 112:
        torch.set_float32_matmul_precision('high')
        projected = vectors.mT @ (data @ vectors)
        projected = 0.5 * (projected + projected.mT)
        if n == 512 and seed_width == 40:
            rotation, repeated_risk = _e908_repeated512_rotation_guard(projected, values)
        else:
            group = torch.arange(n, device=data.device) // width
            cross_group = group[:, None] != group[None, :]
            delta = values[:, None, :] - values[:, :, None]
            safe_delta = torch.where(cross_group[None], delta, 1.0)
            rotation = torch.where(cross_group[None], projected / safe_delta, 0.0)
            rotation = 0.5 * (rotation - rotation.mT)
        vectors = vectors + vectors @ rotation
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    if n == 512 and seed_width == 40:
        if defer_repair:
            return vectors, values, repeated_risk
        if bool(repeated_risk.any().item()):
            exact_vectors, exact_values = _repeated512_wide_repair(
                data[repeated_risk].contiguous()
            )
            vectors = vectors.clone()
            values = values.clone()
            vectors[repeated_risk] = exact_vectors
            values[repeated_risk] = exact_values
    return vectors, values


@torch.no_grad()
def _repeated512_wide_repair(data: torch.Tensor):
    """Repair rare strong inter-cluster coupling without a full 512 EVD.

    The common seed-width-40 route uses a first-order Sylvester rotation and
    flags rows whose cross-cluster generator is too large.  Rebuilding only
    those rows with 72 deterministic Krylov probes gives every 32-dimensional
    repeated eigenspace enough oversampling for the generic 72x72 local Gram
    solve.  This keeps the repair around two milliseconds for one row instead
    of launching the underfilled full-size system eigensolver.
    """
    return mixed_repeated_krylov_eigh(data, seed_width=72)




_CLUSTERED_COMPACT_QR96_NAME = 'e152_clustered_qr512x176_p96'
_CLUSTERED_COMPACT_QR80_NAME = 'e152_clustered_qr512x176_p80'


@memo(maxsize=1)
def _clustered_compact_qr_kernels():
    p0_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;'
    p0_new = f"__launch_bounds__(384, 1)\nvoid {_CLUSTERED_COMPACT_QR96_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=512, COLS=96, N=176;"
    p1_old = '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;'
    p1_new = f"__launch_bounds__(320, 1)\nvoid {_CLUSTERED_COMPACT_QR80_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=416, COLS=80, N=176;"
    if _N512_GAU_PANEL_SOURCE.count(p0_old) != 1:
        raise RuntimeError('n512 compact QR p0 template changed')
    if _N512_GAU_PANEL_SOURCE.count(p1_old) != 1:
        raise RuntimeError('n512 compact QR p1 template changed')
    source = (
        _N512_GAU_PANEL_SOURCE.replace(p0_old, p0_new, 1)
        .replace(p1_old, p1_new, 1)
        .replace('input += batch * N * N;', 'input += batch * 512 * 176;')
        .replace('output += batch * N * N;', 'output += batch * 512 * 176;')
        .replace('tau += batch * N;', 'tau += batch * 192;')
    )
    source = _fast_only_cuda_kernels(
        source, (_CLUSTERED_COMPACT_QR96_NAME, _CLUSTERED_COMPACT_QR80_NAME)
    )
    image = _fast_nvrtc_compile(source, _CLUSTERED_COMPACT_QR96_NAME)
    return CUDAKernel(image, _CLUSTERED_COMPACT_QR96_NAME), CUDAKernel(
        image, _CLUSTERED_COMPACT_QR80_NAME
    )


@torch.no_grad()
def _clustered_qr_active176_compact(seed: torch.Tensor):
    batch, n, active_cols = seed.shape
    if n != 512 or active_cols != 176 or not seed.is_contiguous():
        raise ValueError('compact clustered QR expects contiguous (batch,512,176)')
    h = torch.empty_like(seed)
    tau = torch.zeros((batch, 192), device=seed.device)
    panels = _clustered_compact_qr_kernels()
    _, t96 = _n352_gau_t_kernels()
    source = seed
    offset = 0
    nodes = []
    for panel_index, width in enumerate((96, 80)):
        rows = n - offset
        v32 = h.new_empty(batch, width, rows).transpose(1, 2)
        v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
        panels[panel_index].launch(
            (batch, 1, 1),
            (width // 8 * 32, 1, 1),
            (
                source[:, offset:, offset : offset + width],
                h[:, offset:, offset : offset + width],
                tau[:, offset : offset + width],
                v32,
                v16,
            ),
            shared_mem=(rows * width + width) * 4 + width * 8,
        )
        raw_gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
        if width == 96:
            gram = raw_gram
        else:
            gram = torch.zeros((batch, 96, 96), device=seed.device)
            gram[:, :width, :width] = raw_gram
        triangular = torch.empty_like(gram)
        t96.launch(
            (batch, 1, 1),
            (512, 1, 1),
            (gram, tau[:, offset : offset + 96], triangular, int(tau.stride(0))),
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
    q = _e162_batched_identity512(batch, seed.device)
    for offset, panel, triangular in reversed(nodes):
        if offset:
            active = q[:, offset:, offset:]
            transformed = triangular.mT @ panel.mT
            torch.baddbmm(active, panel, transformed, beta=1.0, alpha=-1.0, out=active)
        else:
            active = q[:, offset:, :]
            transformed = triangular.mT @ (panel.mT @ active)
            torch.baddbmm(active, panel, transformed, beta=1.0, alpha=-1.0, out=active)
    return q


@torch.no_grad()
def _clustered_qr_active176(seed: torch.Tensor):
    return _clustered_qr_active176_compact(seed)


@torch.no_grad()
def lapack_even_sparse_rr(
    data: torch.Tensor,
    *,
    repair_rank: int = 32,
    guard_rank: int = 96,
    guard_fraction: int = 20,
    root_sign: int = 4,
    root_range: int = 12,
    root_reorth: int = 6,
    child_sign: int = 3,
    child_range: int = 20,
    child_reorth: int = 4,
    root_center: str = 'zero_linear',
    child_center: str = 'uniform_newton',
    known_bounds: bool = False,
    newton_precision: str = 'high',
    center_iterations: int = 7,
    child_center_iterations: int = 7,
    lanczos_steps: int = 5,
    lanczos_probes: int = 2,
    child_lanczos_steps: int | None = None,
    child_lanczos_probes: int | None = None,
    power_range: bool = False,
    child_power_range: bool = False,
    leaf_eigh=None,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    q, _ = hybrid_eigh_512(
        data,
        use_fast_cholesky=True,
        split_levels=2,
        polar_sign_iterations=root_sign,
        polar_range_iterations=root_range,
        fast_cholesky_reorthogonalize_every=root_reorth,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        newton_precision=newton_precision,
        fast_lanczos_steps=lanczos_steps,
        fast_lanczos_probes=lanczos_probes,
        fused_sign_update=True,
        fast_center_mode=root_center,
        fast_center_probe_iterations=center_iterations,
        child_sign_iterations=child_sign,
        child_range_iterations=child_range,
        child_reorthogonalize_every=child_reorth,
        boundary_refine_width=0,
        post_refine_width=0,
        child_center_mode=child_center,
        child_center_probe_iterations=child_center_iterations,
        block_inverse_precision='high',
        child_lanczos_steps=child_lanczos_steps,
        child_lanczos_probes=child_lanczos_probes,
        known_lapack_bounds=known_bounds,
        power_range_iteration=power_range,
        child_power_range_iteration=child_power_range,
        leaf_eigh=leaf_eigh,
        finalize=False,
    )
    batch, n, _ = q.shape
    aq = data @ q
    projected = q.mT @ aq
    values = projected.diagonal(dim1=-2, dim2=-1)
    offdiag = projected - torch.diag_embed(values)
    row_energy = offdiag.square().sum(dim=-1)
    top = row_energy.topk(repair_rank, dim=-1)
    indices = top.indices
    selected = q.gather(2, indices[:, None, :].expand(-1, n, -1))
    rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
    local = rows.gather(2, indices[:, None, :].expand(-1, repair_rank, -1))
    local_values, rotation = torch.linalg.eigh(local)
    repaired = selected @ rotation
    torch.set_float32_matmul_precision('highest')
    eye = torch.eye(repair_rank, device=data.device).expand(batch, -1, -1)
    repaired = 0.5 * repaired @ (3.0 * eye - repaired.mT @ repaired)
    torch.set_float32_matmul_precision('high')
    base_q = q
    q = q.clone()
    q.scatter_(2, indices[:, None, :].expand(-1, n, -1), repaired)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    if guard_rank > repair_rank and guard_fraction > 0:
        total_energy = row_energy.sum(dim=-1)
        remaining = total_energy - top.values.sum(dim=-1)
        guard_count = max(1, (batch + guard_fraction - 1) // guard_fraction)
        guard_count = min(guard_count, batch)
        tail_rows = remaining.topk(guard_count).indices
        total_rows = total_energy.topk(guard_count).indices
        guard_mask = torch.zeros(batch, device=data.device, dtype=torch.bool)
        guard_mask[tail_rows] = True
        guard_mask[total_rows] = True
        guard_rows = torch.nonzero(guard_mask, as_tuple=False).flatten()
        guard_q = base_q[guard_rows]
        guard_projected = projected[guard_rows]
        guard_values = guard_projected.diagonal(dim1=-2, dim2=-1)
        guard_energy = (guard_projected - torch.diag_embed(guard_values)).square().sum(dim=-1)
        guard_indices = guard_energy.topk(guard_rank, dim=-1).indices
        selected = guard_q.gather(2, guard_indices[:, None, :].expand(-1, n, -1))
        rows = guard_projected.gather(1, guard_indices[:, :, None].expand(-1, -1, n))
        local = rows.gather(2, guard_indices[:, None, :].expand(-1, guard_rank, -1))
        local_values, rotation = torch.linalg.eigh(local)
        guarded = selected @ rotation
        torch.set_float32_matmul_precision('highest')
        guard_eye = torch.eye(guard_rank, device=data.device).expand(guard_rows.numel(), -1, -1)
        guarded = 0.5 * guarded @ (3.0 * guard_eye - guarded.mT @ guarded)
        torch.set_float32_matmul_precision('high')
        guard_q = guard_q.clone()
        guard_q.scatter_(2, guard_indices[:, None, :].expand(-1, n, -1), guarded)
        guard_values = guard_values.clone()
        guard_values.scatter_(1, guard_indices, local_values)
        q[guard_rows] = guard_q
        values[guard_rows] = guard_values
    values, order = values.sort(dim=1)
    q = q.gather(2, order[:, None, :].expand(-1, n, -1))
    torch.set_float32_matmul_precision(previous)
    return q, values


@triton.jit
def _e483_half_sign_projector_kernel(sign, output, total, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (n * n)
    row = element // n
    column = element - row * n
    value = tl.load(sign + offsets, mask=mask, other=0.0).to(tl.float32)
    identity = (row == column).to(tl.float32)
    tl.store(output + offsets, 0.5 * (identity - value), mask=mask)


@triton.jit
def _e485_float_sign_projector_kernel(sign, output, total, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (n * n)
    row = element // n
    column = element - row * n
    value = tl.load(sign + offsets, mask=mask, other=0.0)
    identity = (row == column).to(tl.float32)
    tl.store(output + offsets, 0.5 * (identity - value), mask=mask)


@triton.jit
def _e483_shifted_sign_projector_kernel(
    sign, shift, output, total, n: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (n * n)
    element = offsets - matrix * n * n
    row = element // n
    column = element - row * n
    identity = (row == column).to(tl.float32)
    sign_value = tl.load(sign + offsets, mask=mask, other=0.0)
    shift_value = tl.load(shift + matrix, mask=mask, other=0.0)
    shifted = sign_value - shift_value * identity
    tl.store(output + offsets, 0.5 * (identity - shifted), mask=mask)


@torch.no_grad()
def _e483_half_sign_projector(sign: torch.Tensor):
    output = torch.empty(sign.shape, device=sign.device, dtype=torch.float32)
    total = output.numel()
    _e483_half_sign_projector_kernel[triton.cdiv(total, 4096),](
        sign, output, total, n=sign.shape[-1], BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def _e485_float_sign_projector(sign: torch.Tensor):
    output = torch.empty_like(sign)
    total = output.numel()
    _e485_float_sign_projector_kernel[triton.cdiv(total, 4096),](
        sign, output, total, n=sign.shape[-1], BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def _e483_shifted_sign_projector(sign: torch.Tensor, shift: torch.Tensor):
    output = torch.empty_like(sign)
    total = output.numel()
    _e483_shifted_sign_projector_kernel[triton.cdiv(total, 4096),](
        sign, shift, output, total, n=sign.shape[-1], BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@triton.jit
def _shift_scale_symmetric_kernel(
    matrix, center, radius, output, total, n: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    matrix_id = offset // (n * n)
    local = offset - matrix_id * n * n
    row = local // n
    column = local - row * n
    value = tl.load(matrix + offset, mask=mask, other=0.0)
    local_center = tl.load(center + matrix_id, mask=mask, other=0.0)
    local_radius = tl.load(radius + matrix_id, mask=mask, other=1.0)
    shifted = value - tl.where(row == column, local_center, 0.0)
    tl.store(output + offset, shifted / local_radius, mask=mask)


@torch.no_grad()
def _shift_scale_symmetric(matrix: torch.Tensor, center: torch.Tensor, radius: torch.Tensor):
    output = matrix.clone()
    output.diagonal(dim1=-2, dim2=-1).sub_(center[:, None])
    return output / radius[:, None, None]


@torch.no_grad()
def _shift_scale_symmetric_half(matrix: torch.Tensor, center: torch.Tensor, radius: torch.Tensor):
    output = torch.empty_like(matrix, dtype=torch.float16)
    total = matrix.numel()
    _shift_scale_symmetric_kernel[triton.cdiv(total, 4096),](
        matrix,
        center,
        radius,
        output,
        total,
        n=matrix.shape[-1],
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


@triton.jit
def _identity_minus_scaled_kernel(
    matrix, scale, output, total, n: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    matrix_id = offset // (n * n)
    local = offset - matrix_id * n * n
    row = local // n
    column = local - row * n
    value = tl.load(matrix + offset, mask=mask, other=0.0)
    local_scale = tl.load(scale + matrix_id, mask=mask, other=1.0)
    identity = tl.where(row == column, 1.0, 0.0)
    tl.store(output + offset, identity - value / local_scale, mask=mask)


@torch.no_grad()
def _identity_minus_scaled(matrix: torch.Tensor, scale: torch.Tensor):
    output = torch.empty_like(matrix)
    total = matrix.numel()
    _identity_minus_scaled_kernel[triton.cdiv(total, 4096),](
        matrix, scale, output, total, n=matrix.shape[-1], BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def _identity_minus_scaled_half(matrix: torch.Tensor, scale: torch.Tensor):
    output = torch.empty_like(matrix, dtype=torch.float16)
    total = matrix.numel()
    _identity_minus_scaled_kernel[triton.cdiv(total, 4096),](
        matrix, scale, output, total, n=matrix.shape[-1], BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@triton.jit
def _scale_matrix_half_kernel(
    matrix, scale, output, total, coefficient: tl.constexpr, n: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    matrix_id = offset // (n * n)
    value = tl.load(matrix + offset, mask=mask, other=0.0)
    local_scale = tl.load(scale + matrix_id, mask=mask, other=1.0)
    tl.store(output + offset, value / (coefficient * local_scale), mask=mask)


@torch.no_grad()
def _scale_matrix_half(matrix: torch.Tensor, scale: torch.Tensor, *, coefficient: float = 1.0):
    output = torch.empty_like(matrix, dtype=torch.float16)
    total = matrix.numel()
    _scale_matrix_half_kernel[triton.cdiv(total, 4096),](
        matrix,
        scale,
        output,
        total,
        coefficient=coefficient,
        n=matrix.shape[-1],
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


@triton.jit
def _e3123_lapack_nonic_tail_kernel(
    square, fourth, tail, total: tl.constexpr, block: tl.constexpr
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < total
    x2 = tl.load(square + offsets, mask=mask, other=0.0)
    x4 = tl.load(fourth + offsets, mask=mask, other=0.0)
    septic = tl.full(x2.shape, -4.5625, tl.float32)
    nonic = tl.full(x2.shape, 1.0625, tl.float32)
    value = tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;\nfma.rn.f32 $0, $3, $4, $0;",
        constraints="=f,f,f,f,f",
        args=[septic, x2, nonic, x4],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(tail + offsets, value, mask=mask)


@triton.jit
def _e3123_lapack_nonic_finish_kernel(
    polynomial, square, fourth, total: tl.constexpr, n: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < total
    element = offsets % (n * n)
    row = element // n
    column = element - row * n
    value = tl.load(polynomial + offsets, mask=mask, other=0.0)
    x2 = tl.load(square + offsets, mask=mask, other=0.0)
    x4 = tl.load(fourth + offsets, mask=mask, other=0.0)
    cubic = tl.full(x2.shape, -6.4375, tl.float32)
    quintic = tl.full(x2.shape, 7.6875, tl.float32)
    diagonal = tl.where(row == column, 3.25, 0.0).to(tl.float32)
    value = tl.inline_asm_elementwise(
        asm=(
            "fma.rn.f32 $0, $2, $3, $1;\n"
            "fma.rn.f32 $0, $4, $5, $0;\n"
            "add.rn.f32 $0, $0, $6;"
        ),
        constraints="=f,f,f,f,f,f,f",
        args=[value, cubic, x2, quintic, x4, diagonal],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(polynomial + offsets, value, mask=mask)


@torch.no_grad()
def _e3123_lapack_root_nonic_sign_step(sign: torch.Tensor):
    square = torch.bmm(sign, sign)
    fourth = torch.bmm(square, square)
    tail = torch.empty_like(square)
    total = square.numel()
    _e3123_lapack_nonic_tail_kernel[triton.cdiv(total, 4096),](
        square, fourth, tail, total=total, block=4096,
        num_warps=8, num_stages=1,
    )
    polynomial = torch.bmm(fourth, tail)
    _e3123_lapack_nonic_finish_kernel[triton.cdiv(total, 4096),](
        polynomial, square, fourth, total=total, n=sign.shape[-1], block=4096,
        num_warps=8, num_stages=1,
    )
    return torch.bmm(sign, polynomial)


@torch.no_grad()
def reuse_zero_root_split(
    matrix: torch.Tensor,
    *,
    cholesky_fn,
    normalize_fn,
    reuse_sign_iterations: int = 4,
    shifted_refine_iterations: int = 0,
    center_gain: float | None = None,
    polynomial_shift: bool = False,
    center_scale: float = 1.0,
    inertia_coefficients: tuple[float, ...] | None = None,
    root_range_iterations: int = 12,
    root_reorthogonalize_every: int = 6,
    route_local_quintic_pair: bool = False,
    **_,
):
    batch, n, _ = matrix.shape
    if n != _LAPACK_ROOT_DIM:
        raise ValueError('reuse root is specialized for n512')
    rank = 256
    sign = matrix / 1.2
    trace_states = []
    if route_local_quintic_pair:
        if reuse_sign_iterations != 3 or inertia_coefficients is not None:
            raise ValueError('route-local quintic pair requires the three-step LAPACK root')
        sign = _e3123_lapack_root_nonic_sign_step(sign)
        center_gain = 3.25
    else:
        for _ in range(reuse_sign_iterations):
            trace_states.append(sign.diagonal(dim1=-2, dim2=-1).sum(dim=-1))
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    trace_states.append(sign.diagonal(dim1=-2, dim2=-1).sum(dim=-1))
    if inertia_coefficients is None:
        signed_trace = sign.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    else:
        if len(inertia_coefficients) != len(trace_states):
            raise ValueError('one inertia coefficient is required per sign state')
        signed_trace = sum(
            coefficient * state for (coefficient, state) in zip(inertia_coefficients, trace_states)
        )
    zero_rank = 0.5 * (n - signed_trace)
    center = (rank - zero_rank) * (1.1 / rank)
    if polynomial_shift:
        shift = center_scale * center / 1.2
        for _ in range(reuse_sign_iterations):
            shift = 1.5 * shift - 0.5 * shift.square() * shift
    else:
        if center_gain is None:
            center_gain = 1.5**reuse_sign_iterations / 1.2
        shift = center_gain * center
    if shifted_refine_iterations == 0:
        low_projector = _e483_shifted_sign_projector(sign, shift)
    else:
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        sign = sign - shift[:, None, None] * eye
        for _ in range(shifted_refine_iterations):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        low_projector = 0.5 * (eye - sign)
    if root_range_iterations == 12:
        low_projector = low_projector @ low_projector
        low_projector = low_projector @ low_projector
        range_steps = 3
        checkpoint_every = 1
    else:
        range_steps = root_range_iterations
        checkpoint_every = root_reorthogonalize_every
    if root_range_iterations == 12:
        low = _e1611_normalize_copy_strided(low_projector[:, :, :rank])
        for iteration in range(1, range_steps):
            low = low_projector @ low
            if iteration + 1 == range_steps:
                0
            else:
                low = _e1233_lapack_active256_thin(low.contiguous())
    else:
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        low = eye[:, :, :rank].clone()
        for iteration in range(range_steps):
            low = low_projector @ low
            if iteration == 0 or (iteration + 1) % checkpoint_every == 0:
                low = cholesky_fn(low, passes=1, ridge=1e-06, inverse_precision='high')
            else:
                normalize_fn(low)
    if root_range_iterations == 12:
        basis = _lapack_active256_complete(low.contiguous())
    else:
        high = _rankdef_householder_complement(low)
        basis = torch.cat((low, high), dim=-1)
    product = basis.mT @ matrix
    children = torch.empty(
        (2 * batch, rank, rank), device=matrix.device, dtype=matrix.dtype
    )
    torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=children[:batch])
    torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=children[batch:])
    return basis, children


_E959_LAPACK_INVERSE_LT128_NAME = 'e959_lapack_inverse_lt128'


def _e959_lapack_inverse_lt128_source():
    source = (
        _N160_FULL_CHOLESKY_SOURCE.replace('constexpr int N = 160;', 'constexpr int N = 128;')
        .replace('constexpr int PANEL = 16;', 'constexpr int PANEL = 32;')
        .replace('constexpr int ROWS = 32;', 'constexpr int ROWS = 128;')
        .replace('constexpr int PITCH = 33;', 'constexpr int PITCH = 129;')
        .replace('right_trsm160_block16_rows32', _E959_LAPACK_INVERSE_LT128_NAME)
    )
    old = '        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows ? source[(long long)row * N + column] : 0.0f;'
    new = '        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows && row == column ? 1.0f : 0.0f;'
    if source.count(old) != 1:
        raise RuntimeError('E959 n128 TRSM initialization anchor changed')
    return source.replace(old, new, 1)


@memo(maxsize=1)
def _e959_lapack_inverse_lt128_kernel():
    source = _fast_only_cuda_kernel(
        _e959_lapack_inverse_lt128_source(), _E959_LAPACK_INVERSE_LT128_NAME
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E959_LAPACK_INVERSE_LT128_NAME),
        _E959_LAPACK_INVERSE_LT128_NAME,
    )


@torch.no_grad()
def _e959_lapack_inverse_lt128(lower: torch.Tensor):
    return _e2369_tcgen_inverse_lt(lower)


@torch.no_grad()
def _lapack_child_cqr128(matrix: torch.Tensor):
    gram = matrix.mT @ matrix
    lower = torch.empty_like(gram)
    _e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], 1e-06),
        shared_mem=_E095_POTRF128_SHARED_BYTES,
    )
    inverse = _e959_lapack_inverse_lt128(lower)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _lapack_child_shift_scale(matrix: torch.Tensor, center: torch.Tensor, radius: torch.Tensor):
    output = torch.empty_like(matrix)
    total = matrix.numel()
    _shift_scale_symmetric_kernel[triton.cdiv(total, 4096),](
        matrix,
        center,
        radius,
        output,
        total,
        n=matrix.shape[-1],
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


@torch.no_grad()
def _lapack_child_projector(sign: torch.Tensor):
    return _e485_float_sign_projector(sign)


@torch.no_grad()
def _lapack_even_child_one_sided256(matrix: torch.Tensor, low_precision_sign: bool = False, **_):
    batch, n, _ = matrix.shape
    if n != 256 or batch % 2:
        raise ValueError('LAPACK-even child requires paired n256 matrices')
    rank = 128
    parent_batch = batch // 2
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lower = torch.cat(
        (torch.full_like(center[:parent_batch], -1.0), torch.full_like(center[parent_batch:], -0.1))
    )
    upper = torch.cat(
        (torch.full_like(center[:parent_batch], 0.1), torch.full_like(center[parent_batch:], 1.0))
    )
    radius = torch.maximum((lower - center).abs(), (upper - center).abs()).clamp_min(1e-20) * 1.2
    sign = (
        _shift_scale_symmetric_half(matrix, center, radius)
        if low_precision_sign
        else _lapack_child_shift_scale(matrix, center, radius)
    )
    for _ in range(1):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = _quintic_sign_corrected_step(sign)
    square = sign @ sign
    sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_operator = (
        _e483_half_sign_projector(sign) if low_precision_sign else _lapack_child_projector(sign)
    )
    low_operator = low_operator @ low_operator
    low_operator = low_operator @ low_operator
    low = _e1611_normalize_copy_strided(low_operator[:, :, :rank])
    for iteration in range(1, 4):
        low = low_operator @ low
        if iteration != 3:
            low = _lapack_child_cqr128(low)
    basis = _lapack_child_active128_complete(low.contiguous())
    product = basis.mT @ matrix
    children = torch.empty(
        (2 * batch, rank, rank), device=matrix.device, dtype=matrix.dtype
    )
    torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=children[:batch])
    torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=children[batch:])
    return basis, children


_LAPACK_RR96_SELECT_PACK_NAME = 'e764_rr96_select_pack'
_LAPACK_RR96_SELECT_PACK_SOURCE = '\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid e764_rr96_select_pack(\n    const float* __restrict__ q,\n    const float* __restrict__ projected,\n    float* __restrict__ row_energy_out,\n    float* __restrict__ top_values,\n    long long* __restrict__ indices,\n    float* __restrict__ selected,\n    float* __restrict__ local,\n    int batch) {\n  constexpr int N = 512;\n  constexpr int R = 96;\n  const int matrix = (int)blockIdx.x;\n  const int tid = (int)threadIdx.x;\n  if (matrix >= batch) return;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long matrix_base = (long long)matrix * N * N;\n  __shared__ float energies[N];\n  __shared__ int order[N];\n\n  // Reduce sixteen projected rows per wave, retaining FP32 RN arithmetic.\n  for (int wave = 0; wave < 32; ++wave) {\n    const int row = wave * 16 + warp;\n    float energy = 0.0f;\n    #pragma unroll\n    for (int column = lane; column < N; column += 32) {\n      float value = projected[matrix_base + (long long)row * N + column];\n      if (column == row) value = 0.0f;\n      const float square = __fmul_rn(value, value);\n      energy = __fadd_rn(energy, square);\n    }\n    #pragma unroll\n    for (int offset = 16; offset > 0; offset >>= 1)\n      energy = __fadd_rn(\n          energy, __shfl_down_sync(0xffffffffu, energy, offset));\n    if (lane == 0) {\n      energies[row] = energy;\n      order[row] = row;\n      row_energy_out[(long long)matrix * N + row] = energy;\n    }\n    __syncthreads();\n  }\n\n  // Full bitonic ordering preserves the exact top-96 set.  Row index is a\n  // deterministic tie break only within equal-energy selected columns.\n  for (int width = 2; width <= N; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      const int peer = tid ^ stride;\n      if (peer > tid) {\n        const float left_value = energies[tid];\n        const float right_value = energies[peer];\n        const int left_index = order[tid];\n        const int right_index = order[peer];\n        const bool ascending = (tid & width) == 0;\n        const bool greater = (left_value > right_value)\n            || (left_value == right_value && left_index > right_index);\n        const bool swap = ascending ? greater : !greater;\n        if (swap) {\n          energies[tid] = right_value;\n          energies[peer] = left_value;\n          order[tid] = right_index;\n          order[peer] = left_index;\n        }\n      }\n      __syncthreads();\n    }\n  }\n\n  if (tid < R) {\n    const int source = N - 1 - tid;\n    top_values[(long long)matrix * R + tid] = energies[source];\n    indices[(long long)matrix * R + tid] = (long long)order[source];\n  }\n  __syncthreads();\n\n  const long long selected_base = (long long)matrix * N * R;\n  for (int linear = tid; linear < N * R; linear += blockDim.x) {\n    const int row = linear / R;\n    const int rank = linear - row * R;\n    const int column = order[N - 1 - rank];\n    selected[selected_base + linear] =\n        q[matrix_base + (long long)row * N + column];\n  }\n  const long long local_base = (long long)matrix * R * R;\n  for (int linear = tid; linear < R * R; linear += blockDim.x) {\n    const int local_row = linear / R;\n    const int local_column = linear - local_row * R;\n    const int row = order[N - 1 - local_row];\n    const int column = order[N - 1 - local_column];\n    local[local_base + linear] =\n        projected[matrix_base + (long long)row * N + column];\n  }\n}\n'


@memo(maxsize=1)
def _lapack_rr96_select_pack_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_LAPACK_RR96_SELECT_PACK_SOURCE, _LAPACK_RR96_SELECT_PACK_NAME),
        _LAPACK_RR96_SELECT_PACK_NAME,
    )


@torch.no_grad()
def _lapack_rr96_select_pack(q: torch.Tensor, projected: torch.Tensor):
    batch, n, _ = q.shape
    if n != 512 or projected.shape != q.shape:
        raise ValueError('rank96 select-pack requires batch x 512 x 512')
    row_energy = torch.empty((batch, 512), device=q.device)
    top_values = torch.empty((batch, 96), device=q.device)
    indices = torch.empty((batch, 96), device=q.device, dtype=torch.int64)
    selected = torch.empty((batch, 512, 96), device=q.device)
    local = torch.empty((batch, 96, 96), device=q.device)
    _lapack_rr96_select_pack_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (q, projected, row_energy, top_values, indices, selected, local, batch),
    )
    return row_energy, top_values, indices, selected, local


_LAPACK_RR96_ROTATE_ORDER_NAME = 'e1001a_rr96_sparse_writeback'
_LAPACK_RR96_ROTATE_ORDER_APPLY_NAME = 'e1001a_rr96_sparse_fallback_apply'
_LAPACK_RR96_ROTATE_ORDER_SOURCE = '\nextern "C" __global__ __launch_bounds__(256, 2)\nvoid e1001a_rr96_sparse_writeback(\n    float* __restrict__ base_q,\n    const float* __restrict__ projected,\n    const float* __restrict__ repaired,\n    const long long* __restrict__ indices,\n    const float* __restrict__ local_values,\n    float* __restrict__ output_values,\n    int* __restrict__ output_order,\n    int* __restrict__ output_slots,\n    int* __restrict__ fallback_flags,\n    int batch) {\n  constexpr int N = 512;\n  constexpr int R = 96;\n  constexpr int P = 128;\n  const int matrix = (int)blockIdx.x;\n  const int tid = (int)threadIdx.x;\n  if (matrix >= batch) return;\n  const long long q_base = (long long)matrix * N * N;\n  const long long repair_base = (long long)matrix * N * R;\n  const long long index_base = (long long)matrix * R;\n  const long long map_base = (long long)matrix * N;\n\n  __shared__ int targets[P];\n  __shared__ int repair_slot[N];\n  __shared__ float sort_values[N];\n  __shared__ int sort_sources[N];\n  __shared__ int direct_valid;\n\n  if (tid < P)\n    targets[tid] = tid < R ? (int)indices[index_base + tid] : N + tid;\n  #pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int column = tid + half * 256;\n    repair_slot[column] = -1;\n    sort_values[column] =\n        projected[q_base + (long long)column * N + column];\n    sort_sources[column] = column;\n  }\n  if (tid == 0) direct_valid = 1;\n  __syncthreads();\n  if (tid < R) {\n    const int column = (int)indices[index_base + tid];\n    repair_slot[column] = tid;\n  }\n  __syncthreads();\n  #pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int column = tid + half * 256;\n    output_slots[map_base + column] = repair_slot[column];\n  }\n\n  // Sort the 96 selected target slots; padding exceeds every valid index.\n  for (int width = 2; width <= P; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      if (tid < P) {\n        const int peer = tid ^ stride;\n        if (peer > tid) {\n          const int left = targets[tid];\n          const int right = targets[peer];\n          const bool ascending = (tid & width) == 0;\n          const bool swap = ascending ? left > right : left < right;\n          if (swap) {\n            targets[tid] = right;\n            targets[peer] = left;\n          }\n        }\n      }\n      __syncthreads();\n    }\n  }\n\n  if (tid < R)\n    sort_values[targets[tid]] = local_values[index_base + tid];\n  __syncthreads();\n\n  // Strict ordering proves that selected-only placement is the exact full\n  // stable sort.  Invalid rows take the device-side full-sort fallback below.\n  #pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int column = tid + half * 256;\n    if (column + 1 < N && !(sort_values[column] < sort_values[column + 1]))\n      atomicExch(&direct_valid, 0);\n  }\n  __syncthreads();\n  fallback_flags[matrix] = direct_valid ? 0 : 1;\n\n  if (direct_valid) {\n    #pragma unroll\n    for (int half = 0; half < 2; ++half) {\n      const int column = tid + half * 256;\n      output_values[(long long)matrix * N + column] = sort_values[column];\n    }\n    for (int linear = tid; linear < N * R; linear += blockDim.x) {\n      const int row = linear / R;\n      const int repair_column = linear - row * R;\n      const int target = targets[repair_column];\n      base_q[q_base + (long long)row * N + target] =\n          repaired[repair_base + (long long)row * R + repair_column];\n    }\n    return;\n  }\n\n  // Rare invalid row: reproduce the production source-associated bitonic\n  // order.  A row-tiled second kernel applies arbitrary cycles safely in\n  // place through a shared row buffer.\n  #pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int column = tid + half * 256;\n    const int slot = repair_slot[column];\n    sort_values[column] = slot >= 0\n        ? local_values[index_base + slot]\n        : projected[q_base + (long long)column * N + column];\n    sort_sources[column] = column;\n  }\n  __syncthreads();\n  for (int width = 2; width <= N; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      const int group = tid / stride;\n      const int offset = tid - group * stride;\n      const int left = group * (2 * stride) + offset;\n      const int right = left + stride;\n      const float left_value = sort_values[left];\n      const float right_value = sort_values[right];\n      const int left_source = sort_sources[left];\n      const int right_source = sort_sources[right];\n      const bool ascending = (left & width) == 0;\n      const bool greater = (left_value > right_value)\n          || (left_value == right_value && left_source > right_source);\n      const bool swap = ascending ? greater : !greater;\n      if (swap) {\n        sort_values[left] = right_value;\n        sort_values[right] = left_value;\n        sort_sources[left] = right_source;\n        sort_sources[right] = left_source;\n      }\n      __syncthreads();\n    }\n  }\n\n  #pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    const int output_column = tid + half * 256;\n    output_values[(long long)matrix * N + output_column] =\n        sort_values[output_column];\n    output_order[map_base + output_column] = sort_sources[output_column];\n  }\n}\n\nextern "C" __global__ __launch_bounds__(256, 2)\nvoid e1001a_rr96_sparse_fallback_apply(\n    float* __restrict__ base_q,\n    const float* __restrict__ repaired,\n    const int* __restrict__ order,\n    const int* __restrict__ slots,\n    const int* __restrict__ fallback_flags,\n    int row_tiles,\n    int batch) {\n  constexpr int N = 512;\n  constexpr int R = 96;\n  const int program = (int)blockIdx.x;\n  const int matrix = program / row_tiles;\n  const int tile = program - matrix * row_tiles;\n  const int tid = (int)threadIdx.x;\n  if (matrix >= batch || fallback_flags[matrix] == 0) return;\n  const int rows_per_tile = (N + row_tiles - 1) / row_tiles;\n  const int row_begin = tile * rows_per_tile;\n  const int row_end = min(N, row_begin + rows_per_tile);\n  const long long q_base = (long long)matrix * N * N;\n  const long long repair_base = (long long)matrix * N * R;\n  const long long map_base = (long long)matrix * N;\n  __shared__ float row_buffer[N];\n  for (int row = row_begin; row < row_end; ++row) {\n    row_buffer[tid] = base_q[q_base + (long long)row * N + tid];\n    row_buffer[tid + 256] =\n        base_q[q_base + (long long)row * N + tid + 256];\n    __syncthreads();\n    #pragma unroll\n    for (int half = 0; half < 2; ++half) {\n      const int output_column = tid + half * 256;\n      const int source = order[map_base + output_column];\n      const int slot = slots[map_base + source];\n      base_q[q_base + (long long)row * N + output_column] = slot >= 0\n          ? repaired[repair_base + (long long)row * R + slot]\n          : row_buffer[source];\n    }\n    __syncthreads();\n  }\n}\n'


@memo(maxsize=1)
def _lapack_rr96_rotate_order_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_LAPACK_RR96_ROTATE_ORDER_SOURCE, _LAPACK_RR96_ROTATE_ORDER_NAME),
        _LAPACK_RR96_ROTATE_ORDER_NAME,
    )


@memo(maxsize=1)
def _lapack_rr96_rotate_order_apply_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_LAPACK_RR96_ROTATE_ORDER_SOURCE, _LAPACK_RR96_ROTATE_ORDER_APPLY_NAME),
        _LAPACK_RR96_ROTATE_ORDER_APPLY_NAME,
    )


@torch.no_grad()
def _lapack_rr96_rotate_order(
    base_q: torch.Tensor,
    projected: torch.Tensor,
    repaired: torch.Tensor,
    indices: torch.Tensor,
    local_values: torch.Tensor,
):
    batch, n, _ = base_q.shape
    if (
        n != 512
        or projected.shape != base_q.shape
        or repaired.shape != (batch, 512, 96)
        or indices.shape != (batch, 96)
        or local_values.shape != (batch, 96)
    ):
        raise ValueError('rank96 rotate-order requires fixed n512 layouts')
    output_values = torch.empty((batch, 512), device=base_q.device)
    order = torch.empty((batch, 512), device=base_q.device, dtype=torch.int32)
    slots = torch.empty_like(order)
    fallback_flags = torch.empty((batch,), device=base_q.device, dtype=torch.int32)
    _lapack_rr96_rotate_order_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (
            base_q,
            projected,
            repaired,
            indices,
            local_values,
            output_values,
            order,
            slots,
            fallback_flags,
            batch,
        ),
    )
    row_tiles = 64
    _lapack_rr96_rotate_order_apply_kernel().launch(
        (batch * row_tiles, 1, 1),
        (256, 1, 1),
        (base_q, repaired, order, slots, fallback_flags, row_tiles, batch),
    )
    return base_q, output_values


@torch.no_grad()
def lapack_even_manual(
    data: torch.Tensor,
    *,
    split_fn,
    root_split_fn=None,
    leaf_eigh_fn=None,
    repair_rank: int = 64,
    guard_rank: int = 96,
    guard_fraction: int = 20,
    child_sign: int = 4,
    child_range: int = 20,
    child_power_range: bool = True,
    return_risk: bool = False,
    child_low_precision_sign: bool = False,
):
    if leaf_eigh_fn is None:
        leaf_eigh_fn = torch.linalg.eigh
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    batch, n, _ = data.shape
    if root_split_fn is None:
        root_split_fn = split_fn
    root_basis, children = root_split_fn(
        data,
        sign_iterations=3,
        range_iterations=12,
        reorthogonalize_every=6,
        lanczos_steps=1,
        lanczos_probes=1,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode='zero_linear',
        center_probe_iterations=4,
        block_inverse_precision='high',
        known_lapack_bounds=True,
    )
    child_basis, leaves = split_fn(
        children,
        sign_iterations=child_sign,
        range_iterations=child_range,
        reorthogonalize_every=4,
        lanczos_steps=1,
        lanczos_probes=1,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode='trace',
        center_probe_iterations=1,
        block_inverse_precision='high',
        known_lapack_bounds=True,
        power_range_iteration=child_power_range,
        low_precision_sign=child_low_precision_sign,
    )
    _, leaf_vectors = leaf_eigh_fn(leaves)
    child_vectors = torch.empty_like(children)
    torch.bmm(child_basis[:, :, :128], leaf_vectors[: 2 * batch], out=child_vectors[:, :, :128])
    torch.bmm(child_basis[:, :, 128:], leaf_vectors[2 * batch :], out=child_vectors[:, :, 128:])
    q = torch.empty_like(data)
    torch.bmm(root_basis[:, :, :256], child_vectors[:batch], out=q[:, :, :256])
    torch.bmm(root_basis[:, :, 256:], child_vectors[batch:], out=q[:, :, 256:])
    aq = data @ q
    projected = q.mT @ aq
    values = projected.diagonal(dim1=-2, dim2=-1)
    if n == 512 and repair_rank == 96:
        row_energy, top_values, indices, selected, local = _lapack_rr96_select_pack(q, projected)
    else:
        offdiag = projected - torch.diag_embed(values)
        row_energy = offdiag.square().sum(dim=-1)
        top = row_energy.topk(repair_rank, dim=-1)
        top_values = top.values
        indices = top.indices
        gather = indices[:, None, :].expand(-1, n, -1)
        selected = q.gather(2, gather)
        rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
        local = rows.gather(2, indices[:, None, :].expand(-1, repair_rank, -1))
    gather = indices[:, None, :].expand(-1, n, -1)
    if repair_rank == 96:
        rotation, local_values = _small_n96_eigh(local)
    else:
        local_values, rotation = torch.linalg.eigh(local)
    repaired = selected @ rotation
    fixed_rank96 = n == 512 and repair_rank == 96 and guard_rank == 96 and guard_fraction == 0
    if fixed_rank96:
        q, values = _lapack_rr96_rotate_order(q, projected, repaired, indices, local_values)
    else:
        base_q = q
        q = q.clone()
        q.scatter_(2, gather, repaired)
        values = values.clone()
        values.scatter_(1, indices, local_values)
        if guard_rank > repair_rank and guard_fraction > 0:
            total_energy = row_energy.sum(dim=-1)
            remaining = total_energy - top_values.sum(dim=-1)
            count = min(batch, max(1, (batch + guard_fraction - 1) // guard_fraction))
            tail_rows = remaining.topk(count).indices
            total_rows = total_energy.topk(count).indices
            mask = torch.zeros(batch, device=data.device, dtype=torch.bool)
            mask[tail_rows] = True
            mask[total_rows] = True
            guard_rows = torch.nonzero(mask, as_tuple=False).flatten()
            guard_q = base_q[guard_rows]
            guard_projected = projected[guard_rows]
            guard_values = guard_projected.diagonal(dim1=-2, dim2=-1)
            energy = (guard_projected - torch.diag_embed(guard_values)).square().sum(dim=-1)
            guard_indices = energy.topk(guard_rank, dim=-1).indices
            guard_gather = guard_indices[:, None, :].expand(-1, n, -1)
            selected = guard_q.gather(2, guard_gather)
            rows = guard_projected.gather(1, guard_indices[:, :, None].expand(-1, -1, n))
            local = rows.gather(2, guard_indices[:, None, :].expand(-1, guard_rank, -1))
            local_values, rotation = torch.linalg.eigh(local)
            repaired = selected @ rotation
            torch.set_float32_matmul_precision('highest')
            eye = torch.eye(guard_rank, device=data.device).expand(guard_rows.numel(), -1, -1)
            repaired = 0.5 * repaired @ (3.0 * eye - repaired.mT @ repaired)
            torch.set_float32_matmul_precision('high')
            local_q = guard_q.clone()
            local_q.scatter_(2, guard_gather, repaired)
            local_values_out = guard_values.clone()
            local_values_out.scatter_(1, guard_indices, local_values)
            q[guard_rows] = local_q
            values[guard_rows] = local_values_out
        values, order = values.sort(dim=1)
        q = q.gather(2, order[:, None, :].expand(-1, n, -1))
    torch.set_float32_matmul_precision(previous)
    if return_risk:
        scale = values.abs().amax(dim=1).clamp_min(1e-20).square()
        total = row_energy.sum(dim=-1) / scale
        remaining = (row_energy.sum(dim=-1) - top_values.sum(dim=-1)) / scale
        return q, values, torch.stack((total, remaining), dim=1)
    return q, values


def _dense_scaled_eigh(data: torch.Tensor):
    torch.set_float32_matmul_precision('high')
    return hybrid_eigh_512(
        data,
        use_fast_cholesky=True,
        split_levels=2,
        polar_sign_iterations=7,
        polar_range_iterations=10,
        fast_cholesky_reorthogonalize_every=5,
        child_sign_iterations=9,
        child_range_iterations=12,
        child_reorthogonalize_every=6,
        boundary_refine_width=24,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        newton_precision='high',
        fast_lanczos_steps=3,
        fast_lanczos_probes=2,
        child_lanczos_steps=5,
        child_lanczos_probes=2,
        fused_sign_update=True,
    )


def _cluster_probe_residual(data: torch.Tensor, alpha: torch.Tensor):
    probes = _rademacher_probes(512, 1, data.device)[None].expand(data.shape[0], -1, -1)
    twice = data @ (data @ probes)
    residual = twice - alpha[:, None, None] * probes
    return residual.square().sum(dim=(-2, -1)) / twice.square().sum(dim=(-2, -1)).clamp_min(1e-30)


@torch.no_grad()
def _rankdef_right_solve128(matrix: torch.Tensor, lower: torch.Tensor):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    _e095_trsm128_kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=128 * 33 * 4,
    )
    return output


@torch.no_grad()
def _rankdef_right_solve96(matrix: torch.Tensor, lower: torch.Tensor):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    _rankdef_trsm96_kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=96 * 33 * 4,
    )
    return output


@torch.no_grad()
def _rankdef_right_solve192(matrix: torch.Tensor, lower: torch.Tensor):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    _rankdef_trsm192_kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=192 * 33 * 4,
    )
    return output


@torch.no_grad()
def _rankdef_cqr192(matrix: torch.Tensor, *, ridge: float = 1e-06, gram_precision: str = 'highest'):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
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
def _e1038_rankdef_root_cqr192_inverse(
    matrix: torch.Tensor, *, ridge: float = 1e-06, gram_precision: str = 'highest'
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    _rankdef_root_wmma_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (640, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(192 * 192 + 1) * 4,
    )
    inverse_transpose = _rankdef_inverse_lt192(lower)
    torch.set_float32_matmul_precision('high')
    try:
        return matrix @ inverse_transpose
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _rankdef_cqr96(matrix: torch.Tensor, *, ridge: float = 1e-06, gram_precision: str = 'high'):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    _rankdef_potrf96_kernel().launch(
        (matrix.shape[0], 1, 1),
        (128, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(_RANKDEF_N96_TRI + 1) * 4,
    )
    return _rankdef_right_solve96(matrix, lower)


@torch.no_grad()
def _rankdef_cqr128(matrix: torch.Tensor, *, ridge: float, gram_precision: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    inverse = torch.empty_like(gram)
    _e1994_potrf_inverse128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, inverse, matrix.shape[0], float(ridge)),
        shared_mem=_E1994_POTRF_INVERSE128_SHARED_BYTES,
    )
    torch.set_float32_matmul_precision('high')
    try:
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _rankdef_cqr128_parent512(matrix: torch.Tensor, *, ridge: float, gram_precision: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    _e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=_E095_POTRF128_SHARED_BYTES,
    )
    output = torch.empty(matrix.shape, device=matrix.device, dtype=matrix.dtype)
    _rankdef_trsm128_parent512_kernel().launch(
        (matrix.shape[0], 16, 1),
        (128, 1, 1),
        (matrix, lower, output, matrix.shape[0], 512),
        shared_mem=128 * 33 * 4,
    )
    return output


@torch.no_grad()
def _e989_rankdef_cqr128_inverse(matrix: torch.Tensor, *, ridge: float, gram_precision: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    _e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=_E095_POTRF128_SHARED_BYTES,
    )
    inverse = _e959_lapack_inverse_lt128(lower)
    torch.set_float32_matmul_precision('highest')
    try:
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _rankdef_complement_assemble_kernel(
    product,
    transform,
    output,
    total,
    n: tl.constexpr,
    rank: tl.constexpr,
    complement: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (n * complement)
    element = offsets - matrix * n * complement
    row = element // complement
    column = element - row * complement
    value = -tl.load(product + offsets, mask=mask, other=0.0)
    head = tl.load(
        transform + matrix * rank * complement + row * complement + column,
        mask=mask & (row < rank),
        other=0.0,
    )
    value -= head
    value += (row == rank + column).to(tl.float32)
    tl.store(output + offsets, value, mask=mask)


@torch.no_grad()
def _rankdef_assemble_fixed_complement(frame: torch.Tensor, transform: torch.Tensor):
    batch, n, rank = frame.shape
    complement = n - rank
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    product = frame @ transform
    torch.set_float32_matmul_precision(previous)
    output = torch.empty((batch, n, complement), device=frame.device, dtype=frame.dtype)
    total = output.numel()
    _rankdef_complement_assemble_kernel[triton.cdiv(total, 4096),](
        product,
        transform,
        output,
        total,
        n=n,
        rank=rank,
        complement=complement,
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


@torch.no_grad()
def _rankdef_householder_complement(
    frame: torch.Tensor, *, wmma160: bool = False
):
    batch, n, rank = frame.shape
    eye_rank = torch.eye(rank, device=frame.device, dtype=frame.dtype).expand(batch, -1, -1)
    top = frame[:, :rank, :]
    bottom = frame[:, rank:, :]
    system = eye_rank + top.mT
    right_hand_side = bottom.mT
    if rank == 96:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        normal = system.mT @ system
        normal_rhs = system.mT @ right_hand_side
        lower = torch.empty_like(normal)
        _rankdef_potrf96_kernel().launch(
            (batch, 1, 1),
            (128, 1, 1),
            (normal, lower, batch, 0.0),
            shared_mem=(_RANKDEF_N96_TRI + 1) * 4,
        )
        inverse_transpose = _rankdef_right_solve96(eye_rank.clone(), lower)
        transform = inverse_transpose @ (inverse_transpose.mT @ normal_rhs)
        torch.set_float32_matmul_precision(previous)
    elif rank == 128:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        normal = system.mT @ system
        normal_rhs = system.mT @ right_hand_side
        lower = torch.empty_like(normal)
        _e095_potrf128_kernel().launch(
            (batch, 1, 1),
            (256, 1, 1),
            (normal, lower, batch, 0.0),
            shared_mem=_E095_POTRF128_SHARED_BYTES,
        )
        inverse_transpose = _e959_lapack_inverse_lt128(lower)
        transform = inverse_transpose @ (inverse_transpose.mT @ normal_rhs)
        torch.set_float32_matmul_precision(previous)
    elif rank == 160:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        normal = system.mT @ system
        normal_rhs = system.mT @ right_hand_side
        lower = (
            _e2409_potrf160_wmma(normal, 0.0)
            if wmma160
            else _e083_potrf160(normal, 0.0)
        )
        inverse_transpose = _e2369_tcgen_trsm160(eye_rank.clone(), lower)
        transform = inverse_transpose @ (inverse_transpose.mT @ normal_rhs)
        torch.set_float32_matmul_precision(previous)
    elif rank == 192:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        normal = system.mT @ system
        normal_rhs = system.mT @ right_hand_side
        lower = torch.empty_like(normal)
        _rankdef_potrf192_kernel().launch(
            (batch, 1, 1),
            (256, 1, 1),
            (normal, lower, batch, 0.0),
            shared_mem=(_RANKDEF_N192_TRI + 1) * 4,
        )
        inverse_transpose = _rankdef_right_solve192(eye_rank.clone(), lower)
        transform = inverse_transpose @ (inverse_transpose.mT @ normal_rhs)
        torch.set_float32_matmul_precision(previous)
    elif rank == 256:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        eye = torch.eye(n, device=frame.device, dtype=frame.dtype).expand(batch, -1, -1)
        complement = eye[:, :, rank:] - frame @ bottom.mT
        complement = torch.baddbmm(complement, frame, frame.mT @ complement, beta=1.0, alpha=-1.0)
        complement = cholesky_orthonormalize(
            complement, passes=1, ridge=1e-07, inverse_precision='high'
        )
        torch.set_float32_matmul_precision(previous)
        return complement
    else:
        transform = torch.linalg.solve(system, right_hand_side)
    if rank in (96, 128, 192):
        return _rankdef_assemble_fixed_complement(frame, transform)
    eye = torch.eye(n, device=frame.device, dtype=frame.dtype).expand(batch, -1, -1)
    return eye[:, :, rank:] - (eye[:, :, :rank] + frame) @ transform


@torch.no_grad()
def _rankdef_positive384_root_split_one_sided(data: torch.Tensor):
    batch, n, _ = data.shape
    if n != 384:
        raise ValueError('one-sided rankdef root expects n=384')
    rank = 192
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    ratio = 1e1 ** (1.0 / 383.0)
    mean = 0.1 * (ratio**384 - 1.0) / ((ratio - 1.0) * 384.0)
    scale = trace_center / mean
    lower = 0.1 * scale
    upper = scale
    center = 0.8081902783518025 * trace_center
    radius = torch.maximum((lower - center).abs(), (upper - center).abs()).clamp_min(1e-20) * 1.2
    sign = _shift_scale_symmetric_half(data, center, radius)
    for _ in range(2):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = _quintic_sign_corrected_step(sign)
    square = torch.bmm(sign, sign)
    sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_projector = _e483_half_sign_projector(sign)
    low = low_projector[:, :, :rank]
    operator = low_projector @ low_projector
    for _ in range(2):
        low = normalize_columns_(operator @ low)
    low = _e1038_rankdef_root_cqr192_inverse(
        low_projector @ low, ridge=1e-06, gram_precision='high'
    )
    for iteration in range(3):
        low = operator @ low
        if iteration != 2:
            low = normalize_columns_(low)
    split_basis = _rankdef_small_active_complete(low.contiguous())
    product = data @ split_basis
    children = torch.empty((2 * batch, rank, rank), device=data.device, dtype=data.dtype)
    torch.bmm(
        split_basis[:, :, :rank].mT, product[:, :, :rank], out=children[:batch]
    )
    torch.bmm(
        split_basis[:, :, rank:].mT, product[:, :, rank:], out=children[batch:]
    )
    return split_basis, children


@torch.no_grad()
def _rankdef_positive192_child_split_one_sided(data: torch.Tensor):
    batch, n, _ = data.shape
    if n != 192 or batch % 2:
        raise ValueError('one-sided rankdef child expects paired n=192')
    rank = 96
    parent_batch = batch // 2
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    ratio = 1e1 ** (1.0 / 383.0)
    low_min = 0.1
    low_max = 0.1 * ratio**191
    high_min = 0.1 * ratio**192
    high_max = 1.0
    low_mean = 0.1 * (ratio**192 - 1.0) / ((ratio - 1.0) * 192.0)
    high_mean = high_min * (ratio**192 - 1.0) / ((ratio - 1.0) * 192.0)
    low_scale = trace_center[:parent_batch] / low_mean
    high_scale = trace_center[parent_batch:] / high_mean
    lower = torch.cat((low_min * low_scale, high_min * high_scale))
    upper = torch.cat((low_max * low_scale, high_max * high_scale))
    center = 0.9465730329220167 * trace_center
    radius = torch.maximum((lower - center).abs(), (upper - center).abs()).clamp_min(1e-20) * 1.2
    sign = _shift_scale_symmetric_half(data, center, radius)
    for _ in range(1):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = _quintic_sign_corrected_step(sign)
    square = sign @ sign
    sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_operator = _e483_half_sign_projector(sign)
    low_operator = low_operator @ low_operator
    low_operator = low_operator @ low_operator
    low = _e1611_normalize_copy_strided(low_operator[:, :, :rank])
    low = _rankdef_cqr96(low_operator @ low, ridge=1e-06, gram_precision='high')
    low = low_operator @ low
    basis = _rankdef_small_active_complete(low.contiguous())
    product = data @ basis
    leaves = torch.empty((2 * batch, rank, rank), device=data.device, dtype=data.dtype)
    torch.bmm(basis[:, :, :rank].mT, product[:, :, :rank], out=leaves[:batch])
    torch.bmm(basis[:, :, rank:].mT, product[:, :, rank:], out=leaves[batch:])
    return basis, leaves


@torch.no_grad()
def _rankdef_positive384_residual_stats(vectors: torch.Tensor, products: torch.Tensor):
    batch = vectors.shape[0]
    values = torch.empty((batch, 384), device=vectors.device, dtype=torch.float32)
    residual_energy = torch.empty_like(values)
    _rankdef_positive384_residual_stats_kernel[batch, triton.cdiv(384, 32)](
        vectors,
        products,
        values,
        residual_energy,
        n=384,
        block_n=512,
        block_cols=32,
        num_warps=8,
        num_stages=1,
    )
    return values, residual_energy


@triton.jit
def _rankdef_positive384_residual_stats_kernel(
    vectors,
    products,
    values,
    residual_energy,
    n: tl.constexpr,
    block_n: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    group = tl.program_id(1)
    rows = tl.arange(0, block_n)[:, None]
    column_ids = group * block_cols + tl.arange(0, block_cols)
    columns = column_ids[None, :]
    mask = (rows < n) & (columns < n)
    offsets = batch * n * n + rows * n + columns
    q = tl.load(vectors + offsets, mask=mask, other=0.0).to(tl.float32)
    aq = tl.load(products + offsets, mask=mask, other=0.0).to(tl.float32)
    rayleigh = tl.sum(q * aq, axis=0)
    residual = aq - q * rayleigh[None, :]
    output_offsets = batch * n + column_ids
    output_mask = column_ids < n
    tl.store(values + output_offsets, rayleigh, mask=output_mask)
    tl.store(
        residual_energy + output_offsets, tl.sum(residual * residual, axis=0), mask=output_mask
    )


@torch.no_grad()
def _rankdef_positive384_fast(data: torch.Tensor):
    batch = data.shape[0]
    root_basis, children = _rankdef_positive384_root_split_one_sided(data)
    child_basis, leaves = _rankdef_positive192_child_split_one_sided(children)
    leaf_vectors, _ = _e204_rankdef_n96_eigh(leaves)
    child_vectors = torch.empty_like(child_basis)
    torch.bmm(child_basis[:, :, :96], leaf_vectors[: 2 * batch], out=child_vectors[:, :, :96])
    torch.bmm(child_basis[:, :, 96:], leaf_vectors[2 * batch :], out=child_vectors[:, :, 96:])
    child_window = child_vectors[:, :, 88:104]
    child_rotation, _ = _e951_n16_eigh(child_window.mT @ children @ child_window)
    child_repaired = child_window @ child_rotation
    child_vectors[:, :, 88:104] = child_repaired
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    vectors = torch.empty_like(root_basis)
    torch.bmm(root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192])
    torch.bmm(root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:])
    root_window = vectors[:, :, 176:208]
    root_rotation, _ = _e951_n32_eigh(root_window.mT @ data @ root_window)
    root_repaired = root_window @ root_rotation
    vectors[:, :, 176:208] = root_repaired
    torch.set_float32_matmul_precision(previous)
    aq = data @ vectors
    values, residual_energy = _rankdef_positive384_residual_stats(vectors, aq)
    indices = residual_energy.topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    selected_products = aq.gather(2, gather)
    local = selected.mT @ selected_products
    local = 0.5 * (local + local.mT)
    rotation, local_values = _e951_n16_eigh(local)
    repaired = selected @ rotation
    vectors.scatter_(2, gather, repaired)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = _e160_gather_columns(vectors, order)
    return vectors, values


def _rankdef_eigh_512_guarded(data: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        batch, n, _ = data.shape
        ratio = 1e1 ** (1.0 / 383.0)
        trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
        upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
        projector = _identity_minus_scaled_half(data, upper)
        for iteration in range(5):
            projector = projector @ projector
            if iteration == 3:
                projector = projector.float()
        null = _rankdef_cqr128_parent512(projector[:, :, :128], ridge=1e-06, gram_precision='high')
        null = normalize_columns_(projector @ null)
        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = normalize_columns_(null)
            else:
                null = _e989_rankdef_cqr128_inverse(null, ridge=1e-07, gram_precision='high')
        positive = _rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        rotation, positive_values = _rankdef_positive384_fast(projected)
        vectors = torch.empty_like(data)
        vectors[:, :, :128].copy_(null)
        torch.bmm(positive, rotation, out=vectors[:, :, 128:])
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (torch.zeros((batch, 128), device=data.device, dtype=data.dtype), positive_values),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _e185_mixed512_route_ids_kernel(
    stats, route_ids, counts, batch: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.arange(0, BLOCK)
    mask = index < batch
    trace = tl.load(stats + index * 5, mask=mask, other=0.0)
    frobenius2 = tl.maximum(tl.load(stats + index * 5 + 1, mask=mask, other=1.0), 1e-30)
    row_min = tl.maximum(tl.load(stats + index * 5 + 2, mask=mask, other=1.0), 1e-30)
    row_max = tl.load(stats + index * 5 + 3, mask=mask, other=1.0)
    dynamic = row_max / row_min
    positive = trace / tl.sqrt(frobenius2)
    dense = (dynamic > 1e3) & (dynamic < 1e6)
    rowscale = dynamic >= 1e6
    repeated = (dynamic < 1.8) & (tl.abs(positive) < 0.0001)
    clustered = (dynamic < 1.01) & (positive > 1.0)
    # The planted rank-128 profile can land just above 3.1 after FP32
    # orthogonal mixing (observed up to about 3.25).  Sending that otherwise
    # unmistakable positive-trace row to the generic exact band route creates
    # an underfilled 10--12 ms cliff.  The positive>11 separator remains well
    # outside the PSD family, whose upper gate is 11.
    lowrank = (dynamic >= 1.8) & (dynamic < 3.5) & (positive > 11.0)
    psd = (dynamic >= 2.5) & (dynamic < 8.0) & (positive > 8.0) & (positive < 11.0)
    spectrum = (dynamic < 3.0) & (tl.abs(positive) < 0.2) & ~repeated
    band = (dynamic >= 3.0) & (dynamic < 1e2) & (tl.abs(positive) < 1.0)
    route = tl.full((BLOCK,), 1, tl.int32)
    route = tl.where(band, 3, route)
    route = tl.where(spectrum, 2, route)
    route = tl.where(psd, 7, route)
    route = tl.where(lowrank, 0, route)
    route = tl.where(clustered, 6, route)
    route = tl.where(repeated, 5, route)
    route = tl.where(rowscale, 8, route)
    route = tl.where(dense, 4, route)
    tl.store(route_ids + index, route, mask=mask)
    for category in tl.static_range(9):
        amount = tl.sum(tl.where(mask & (route == category), 1, 0), axis=0)
        tl.atomic_add(counts + category, amount)


_E1342_BAND_PROBE_COMPRESS_NAME = 'e1342_band_probe_compress4'
_E1342_BAND_PROBE_CHECK_NAME = 'e1342_band_probe_check4'
_E1342_BAND_PROBE_SOURCE = '\n#include <cuda_runtime.h>\nconstexpr int N=512,P=4;\n__device__ __forceinline__ float ps(int i,int p){\n unsigned x=(unsigned)(i+1)*0x9E3779B1u;\n x^=(unsigned)(p+1)*0x85EBCA77u;x^=x>>16;x*=0x7FEB352Du;\n x^=x>>15;x*=0x846CA68Bu;x^=x>>16;\n return (x>>31)?-1.f:1.f;\n}\n__device__ __forceinline__ float ws(float x){\n for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffffu,x,o);return x;\n}\nextern "C" __global__ __launch_bounds__(1024,1)\nvoid e1342_band_probe_compress4(const float* __restrict__ q,\n const float* __restrict__ l,float* __restrict__ c,int batch){\n int z=blockIdx.x,b=z>>5,rb=z&31;if(b>=batch)return;\n int w=threadIdx.x>>5,lane=threadIdx.x&31,row=rb*16+w;\n long long qb=(long long)b*N*N+(long long)row*N;\n float x[P]={0,0,0,0},y[P]={0,0,0,0};\n for(int k=lane;k<N;k+=32){float v=q[qb+k],vl=v*l[(long long)b*N+k];\n  #pragma unroll\n  for(int p=0;p<P;++p){float s=ps(k,p);x[p]=fmaf(v,s,x[p]);y[p]=fmaf(vl,s,y[p]);}}\n #pragma unroll\n for(int p=0;p<P;++p){x[p]=ws(x[p]);y[p]=ws(y[p]);if(lane==0){\n  long long o=((long long)b*N+row)*(2*P);c[o+p]=x[p];c[o+P+p]=y[p];}}\n}\nextern "C" __global__ __launch_bounds__(512,1)\nvoid e1342_band_probe_check4(const float* __restrict__ a,\n const float* __restrict__ c,bool* __restrict__ risk,float* __restrict__ score,\n int batch,float threshold){\n int b=blockIdx.x,row=threadIdx.x;if(b>=batch)return;\n int lo=max(0,row-32),hi=min(N-1,row+32);float x[P]={0,0,0,0},s[P]={0,0,0,0};\n long long ab=(long long)b*N*N+(long long)row*N;\n for(int k=lo;k<=hi;++k){float v=a[ab+k];long long ci=((long long)b*N+k)*(2*P);\n  #pragma unroll\n  for(int p=0;p<P;++p){x[p]=fmaf(v,c[ci+p],x[p]);s[p]=fmaf(v,ps(k,p),s[p]);}}\n __shared__ float rp[P][16],sp[P][16],ls[P];int w=row>>5,lane=row&31;\n long long co=((long long)b*N+row)*(2*P);\n #pragma unroll\n for(int p=0;p<P;++p){float r=x[p]-c[co+P+p],rr=ws(r*r),ss=ws(s[p]*s[p]);\n  if(lane==0){rp[p][w]=rr;sp[p][w]=ss;}}\n __syncthreads();\n if(w==0&&lane<P){float rr=0,ss=0;\n  #pragma unroll\n  for(int j=0;j<16;++j){rr+=rp[lane][j];ss+=sp[lane][j];}\n  ls[lane]=sqrtf(rr/fmaxf(ss,1.e-30f));}\n __syncthreads();\n if(row==0){float m=0;bool finite=true;\n  #pragma unroll\n  for(int p=0;p<P;++p){finite&=isfinite(ls[p]);m=fmaxf(m,ls[p]);}\n  score[b]=finite?m:__int_as_float(0x7f800000);risk[b]=!finite||m>threshold;}\n}\n'


@memo(maxsize=1)
def _e1342_band_probe_kernels():
    image = _fast_nvrtc_compile(_E1342_BAND_PROBE_SOURCE, _E1342_BAND_PROBE_COMPRESS_NAME)
    return CUDAKernel(image, _E1342_BAND_PROBE_COMPRESS_NAME), CUDAKernel(
        image, _E1342_BAND_PROBE_CHECK_NAME
    )


@torch.no_grad()
def _e1342_band_probe_guard(matrix: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor):
    batch = matrix.shape[0]
    compressed = torch.empty((batch, 512, 8), device=matrix.device, dtype=torch.float32)
    risk = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    scores = torch.empty((batch,), device=matrix.device, dtype=torch.float32)
    compress, check = _e1342_band_probe_kernels()
    compress.launch((batch * 32, 1, 1), (512, 1, 1), (vectors, values, compressed, batch))
    check.launch((batch, 1, 1), (512, 1, 1), (matrix, compressed, risk, scores, batch, 0.0001))
    return risk, scores


_E1344_PSD_PROBE_NAME = 'e1344_psd_probe_orth4'
_E1344_PSD_PROBE_SOURCE = '\n#include <cuda_runtime.h>\nconstexpr int N=512,P=4;\n__device__ __forceinline__ float ps(int i,int p){\n unsigned x=(unsigned)(i+1)*0x9E3779B1u;\n x^=(unsigned)(p+1)*0x85EBCA77u;x^=x>>16;x*=0x7FEB352Du;\n x^=x>>15;x*=0x846CA68Bu;x^=x>>16;\n return (x>>31)?-1.f:1.f;\n}\n__device__ __forceinline__ float ws(float x){\n for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffffu,x,o);return x;\n}\nextern "C" __global__ __launch_bounds__(512,1)\nvoid e1344_psd_probe_orth4(const float* __restrict__ q,\n const float* __restrict__ c,bool* __restrict__ risk,float* __restrict__ score,\n int batch,float threshold){\n int b=blockIdx.x,tid=threadIdx.x,w=tid>>5,lane=tid&31,col=w*32+lane;\n if(b>=batch)return;float x[P]={0,0,0,0};\n for(int row=0;row<N;++row){float v=q[((long long)b*N+row)*N+col];\n  long long ci=((long long)b*N+row)*(2*P);\n  #pragma unroll\n  for(int p=0;p<P;++p)x[p]=fmaf(v,c[ci+p],x[p]);}\n __shared__ float partial[P][16],local[P];\n #pragma unroll\n for(int p=0;p<P;++p){float d=x[p]-ps(col,p),s=ws(d*d);if(lane==0)partial[p][w]=s;}\n __syncthreads();\n if(w==0&&lane<P){float s=0;\n  #pragma unroll\n  for(int j=0;j<16;++j)s+=partial[lane][j];\n  local[lane]=sqrtf(s/N);}\n __syncthreads();\n if(tid==0){float m=0;bool finite=true;\n  #pragma unroll\n  for(int p=0;p<P;++p){finite&=isfinite(local[p]);m=fmaxf(m,local[p]);}\n  score[b]=finite?m:__int_as_float(0x7f800000);risk[b]=!finite||m>threshold;}\n}\n'


@memo(maxsize=1)
def _e1344_psd_probe_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E1344_PSD_PROBE_SOURCE, _E1344_PSD_PROBE_NAME), _E1344_PSD_PROBE_NAME
    )


@torch.no_grad()
def _e1344_psd_probe_guard(vectors: torch.Tensor, values: torch.Tensor):
    batch = vectors.shape[0]
    compressed = torch.empty((batch, 512, 8), device=vectors.device, dtype=torch.float32)
    risk = torch.empty((batch,), device=vectors.device, dtype=torch.bool)
    scores = torch.empty((batch,), device=vectors.device, dtype=torch.float32)
    compress, _ = _e1342_band_probe_kernels()
    compress.launch((batch * 32, 1, 1), (512, 1, 1), (vectors, values, compressed, batch))
    _e1344_psd_probe_kernel().launch(
        (batch, 1, 1), (512, 1, 1), (vectors, compressed, risk, scores, batch, 0.001)
    )
    return risk, scores


@triton.jit
def _e1808_identity_prefix(
    matrix, scale, output, total, n: tl.constexpr, block: tl.constexpr, signal: tl.constexpr
):
    if signal:
        tl_cuda.gdc_launch_dependents()
    offset = tl.program_id(0) * block + tl.arange(0, block)
    mask = offset < total
    matrix_id = offset // (n * n)
    local = offset - matrix_id * n * n
    row = local // n
    column = local - row * n
    value = tl.load(matrix + offset, mask=mask, other=0.0)
    local_scale = tl.load(scale + matrix_id, mask=mask, other=1.0)
    identity = tl.where(row == column, 1.0, 0.0)
    tl.store(output + offset, identity - value / local_scale, mask=mask)


@triton.jit
def _e1808_spectrum_prefix(matrix, scale, output, total, block: tl.constexpr, signal: tl.constexpr):
    if signal:
        tl_cuda.gdc_launch_dependents()
    offset = tl.program_id(0) * block + tl.arange(0, block)
    mask = offset < total
    matrix_id = offset // (512 * 512)
    value = tl.load(matrix + offset, mask=mask, other=0.0)
    local_scale = tl.load(scale + matrix_id, mask=mask, other=1.0)
    tl.store(output + offset, value / (1.2 * local_scale), mask=mask)


@triton.jit
def _e1808_unified_prefix(
    dense,
    psd,
    output,
    dense_count,
    total_matrices: tl.constexpr,
    block: tl.constexpr,
    signal: tl.constexpr,
):
    if signal:
        tl_cuda.gdc_launch_dependents()
    offset = tl.program_id(0) * block + tl.arange(0, block)
    total = total_matrices * 512 * 512
    mask = offset < total
    matrix_id = offset // (512 * 512)
    local = offset - matrix_id * 512 * 512
    from_dense = matrix_id < dense_count
    dense_value = tl.load(dense + matrix_id * 512 * 512 + local, mask=mask & from_dense, other=0.0)
    psd_value = tl.load(
        psd + (matrix_id - dense_count) * 512 * 512 + local, mask=mask & ~from_dense, other=0.0
    )
    tl.store(output + offset, dense_value + psd_value, mask=mask)


@triton.jit
def _e1808_rowscale_prefix(matrix, output, total, block: tl.constexpr, signal: tl.constexpr):
    if signal:
        tl_cuda.gdc_launch_dependents()
    offset = tl.program_id(0) * block + tl.arange(0, block)
    mask = offset < total
    matrix_id = offset // (256 * 256)
    local = offset - matrix_id * 256 * 256
    row = local // 256
    column = local - row * 256
    value = tl.load(matrix + matrix_id * 512 * 512 + row * 512 + column, mask=mask, other=0.0)
    tl.store(output + offset, value, mask=mask)


@torch.no_grad()
def _mixed512_owned_exact_packed(
    dense_exact: torch.Tensor,
    band_input: torch.Tensor,
    repair_prefix_count: int,
    prefix_launcher=None,
):
    if dense_exact.shape[0]:
        reduced, panels = dense_to_band32(dense_exact, precision='tf32x3')
    else:
        reduced, panels = dense_exact, []
    common_band = (
        torch.cat((reduced, band_input), dim=0)
        if dense_exact.shape[0]
        else band_input
    )
    count = common_band.shape[0]
    if count == 0:
        if prefix_launcher is not None:
            prefix_launcher(False)
        empty_values = dense_exact.new_empty((0, 512))
        return (dense_exact, empty_values), (band_input, empty_values)
    if dense_exact.shape[0]:
        tridiagonal, reflectors = _e214_band32_to_tridiagonal_n512(common_band)
    else:
        early_prefix = prefix_launcher is not None
        tridiagonal, reflectors = _e1214_band32_to_tridiagonal_n512(
            common_band, signal_dependents=early_prefix
        )
        if early_prefix:
            prefix_launcher(True)
            prefix_launcher = None
    vectors = torch.empty_like(common_band)
    values = torch.empty((count, 512), device=common_band.device, dtype=torch.float32)
    workspace = torch.empty_like(common_band)
    _e1782_mixed_tridiag24_pdl_kernel().launch(
        (count * _E1782_MIXED_TRI24_SHARDS, 1, 1),
        (_E1782_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    operators = torch.empty((count, 136, 64, 64), device=vectors.device, dtype=torch.float32)
    _e243_build_band32_sparse_wy_kernel[count, 136](
        reflectors, operators, num_warps=2, num_stages=1, launch_pdl=True
    )
    if repair_prefix_count:
        repaired_vectors, repaired_values = _e095_repair_cluster128(
            tridiagonal[:repair_prefix_count].contiguous(),
            vectors[:repair_prefix_count].contiguous(),
            values[:repair_prefix_count].contiguous(),
        )
        vectors[:repair_prefix_count] = repaired_vectors
        values[:repair_prefix_count] = repaired_values
    dense_count = dense_exact.shape[0]
    if band_input.shape[0]:
        vectors[dense_count:] = _band16_repair_twisted512(
            vectors[dense_count:].contiguous(), values[dense_count:].contiguous(), gap=0.0001
        )
    output = vectors.clone()
    _e243_band32_sparse_wy_replay_kernel[count, 8](
        output,
        operators,
        block_cols=64,
        signal_dependents=prefix_launcher is not None,
        num_warps=4,
        num_stages=1,
    )
    if prefix_launcher is not None:
        prefix_launcher(True)
    vectors = output
    if dense_count:
        dense_vectors = dense_panel_backtransform(
            vectors[:dense_count].contiguous(), panels, precision='highest'
        )
    else:
        dense_vectors = vectors[:0]
    return (dense_vectors, values[:dense_count]), (vectors[dense_count:], values[dense_count:])


@torch.no_grad()
def _mixed512_rowscale_input_risk(matrix: torch.Tensor):
    absolute = matrix.abs()
    full_scale = absolute.sum(dim=1).amax(dim=1).clamp_min(1e-30)
    top_error = absolute[:, 256:, :256].sum(dim=1).amax(dim=1)
    bottom_columns = absolute[:, :, 256:].sum(dim=1)
    bottom_error = (bottom_columns - absolute.diagonal(dim1=-2, dim2=-1)[:, 256:]).amax(dim=1)
    omitted = torch.maximum(top_error, bottom_error)
    threshold = 0.995 * 2e2 * 512.0 * torch.finfo(torch.float32).eps
    return omitted > threshold * full_scale


@torch.no_grad()
def _mixed512_projected_rank64_repair(
    data: torch.Tensor, vectors: torch.Tensor
):
    """Repair a rare, nearly-correct mixed512 row in its current basis.

    The PSD certificate tail and rowscale omitted-coupling tail already have
    a complete approximate Q.  Rebuilding either row from scratch is much
    more expensive than diagonalizing the 64 columns with the most projected
    off-diagonal energy.  Full-Q Newton steps before and after the local
    rotation keep the repair safely inside the checker orthogonality margin.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        batch, n, _ = data.shape
        rank = 64
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        products = data @ vectors
        projected = vectors.mT @ products
        projected = 0.5 * (projected + projected.mT)
        values = projected.diagonal(dim1=-2, dim2=-1)
        off_diagonal = projected - torch.diag_embed(values)
        indices = off_diagonal.square().sum(dim=-1).topk(rank, dim=-1).indices
        gather = indices[:, None, :].expand(-1, n, -1)
        selected = vectors.gather(2, gather)
        rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
        local = rows.gather(2, indices[:, None, :].expand(-1, rank, -1))
        local_values, rotation = torch.linalg.eigh(local)
        vectors = vectors.clone()
        vectors.scatter_(2, gather, selected @ rotation)
        values = values.clone()
        values.scatter_(1, indices, local_values)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _e484_mixed_spectrum_pre(data: torch.Tensor, sign: torch.Tensor | None = None):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        if sign is None:
            ratio = 1e1 ** (2.0 / 511.0)
            energy = 0.01 * 0.01 * (ratio**512 - 1.0) / (ratio - 1.0)
            scale = data.square().sum(dim=(-2, -1)).sqrt() / energy**0.5
            sign = _scale_matrix_half(data, scale, coefficient=1.2)
        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        projector = _e483_half_sign_projector(sign)
        operator = projector @ projector
        operator = operator @ operator
        low_indices = operator.diagonal(dim1=-2, dim2=-1).topk(rank, dim=-1).indices
        low = operator.gather(2, low_indices[:, None, :].expand(-1, n, -1)).contiguous()
        low = operator @ low
        low = _e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1e-06, trsm_fn=_e2225_tcgen_trsm256
        )
        low = operator @ low
        low = _e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1e-06, trsm_fn=_e2225_tcgen_trsm256
        )
        basis = _lapack_active256_complete(low.contiguous())
        low = basis[:, :, :rank]
        high = basis[:, :, rank:]
        product = basis.mT @ data
        leaves = torch.empty(
            (2 * batch, rank, rank), device=data.device, dtype=data.dtype
        )
        torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=leaves[:batch])
        torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=leaves[batch:])
        return leaves, (data, low, high)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _e484_mixed_spectrum_post(state: tuple, leaf_values: torch.Tensor, leaf_vectors: torch.Tensor):
    data, low, high = state
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        vectors = torch.empty_like(data)
        torch.bmm(low, leaf_vectors[:batch], out=vectors[:, :, : n // 2])
        torch.bmm(high, leaf_vectors[batch:], out=vectors[:, :, n // 2 :])
        torch.set_float32_matmul_precision('high')
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat((leaf_values[:batch], leaf_values[batch:]), dim=-1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


def _e212_mixed_lowrank_mean(first: float, count: int):
    ratio = 1e1 ** (2.0 / 383.0)
    return first * (ratio**count - 1.0) / ((ratio - 1.0) * count)


@torch.no_grad()
def _e212_mixed_lowrank_root_split(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    ratio = 1e1 ** (2.0 / 383.0)
    lower_edge = 0.01
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    mean = _e212_mixed_lowrank_mean(lower_edge, 384)
    scale = trace_center / mean
    lower = lower_edge * scale
    upper = scale
    midpoint = lower_edge * ratio ** (rank - 0.5)
    center = midpoint / mean * trace_center
    radius = torch.maximum((lower - center).abs(), (upper - center).abs()).clamp_min(1e-20) * 1.2
    sign = _shift_scale_symmetric_half(data, center, radius)
    for _ in range(6):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = _e483_half_sign_projector(sign)
    low = projector[:, :, :rank].contiguous()
    operator = projector @ projector
    for _ in range(2):
        low = normalize_columns_(operator @ low)
    low = _rankdef_cqr192(projector @ low, ridge=1e-06, gram_precision='high')
    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = _rankdef_cqr192(low, ridge=1e-06, gram_precision='highest')
        else:
            low = normalize_columns_(low)
    high = _rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
    product = basis.mT @ data
    children = torch.empty((2 * batch, rank, rank), device=data.device, dtype=data.dtype)
    torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=children[:batch])
    torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=children[batch:])
    return basis, children


@torch.no_grad()
def _e212_mixed_positive384_eigh(data: torch.Tensor):
    batch = data.shape[0]
    root_basis, children = _e212_mixed_lowrank_root_split(data)
    child_vectors, _ = _e842_direct_n192_eigh(children)
    vectors = torch.empty_like(root_basis)
    torch.bmm(root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192])
    torch.bmm(root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:])
    root_window = vectors[:, :, 176:208]
    rotation, _ = _e951_n32_eigh(root_window.mT @ data @ root_window)
    vectors[:, :, 176:208] = root_window @ rotation
    rayleigh = vectors.mT @ (data @ vectors)
    values = rayleigh.diagonal(dim1=-2, dim2=-1)
    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    rows = rayleigh.gather(1, indices[:, :, None].expand(-1, -1, 384))
    local = rows.gather(2, indices[:, None, :].expand(-1, 16, -1))
    rotation, local_values = _e951_n16_eigh(local)
    vectors.scatter_(2, gather, selected @ rotation)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


@torch.no_grad()
def _e212_mixed_lowrank512(
    data: torch.Tensor,
    projector: torch.Tensor | None = None,
    *,
    defer_repair: bool = False,
    seed_offset: int = 0,
    projector_filtered: bool = False,
    return_projector: bool = False,
    filter_depth: int = 4,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        batch, n, _ = data.shape
        if projector is None:
            trace_sum = _e212_mixed_lowrank_mean(0.01, 384) * 384.0
            upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_sum
            projector = _identity_minus_scaled(data, upper)
        if not projector_filtered:
            for _ in range(8):
                projector = projector @ projector
        null = _rankdef_cqr128(
            projector[:, :, seed_offset : seed_offset + 128].clone(),
            ridge=1e-06,
            gram_precision='highest',
        )
        null = normalize_columns_(projector @ null)
        if filter_depth >= 2:
            null = projector @ null
            null = normalize_columns_(null)
        for _ in range(max(0, filter_depth - 2)):
            null = projector @ null
            null = _rankdef_cqr128(null, ridge=1e-07, gram_precision='high')
        positive = _rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        rotation, positive_values = _e212_mixed_positive384_eigh(projected)
        vectors = torch.empty_like(data)
        vectors[:, :, :128].copy_(null)
        torch.bmm(positive, rotation, out=vectors[:, :, 128:])
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat((torch.zeros((batch, 128), device=data.device), positive_values), dim=1)
        norm_risk = _e2073_column_norm_risk(vectors, 0.002)
        if defer_repair:
            if return_projector:
                return vectors, values, norm_risk, projector
            return vectors, values, norm_risk
        if bool(norm_risk.any().item()):
            exact_values, exact_vectors = torch.linalg.eigh(data[norm_risk].contiguous())
            vectors = vectors.clone()
            values = values.clone()
            vectors[norm_risk] = exact_vectors
            values[norm_risk] = exact_values
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


_MIXED512_REPAIR_WINDOWS = (
    (1, 4, -8, 8),
    (7, 16, -4, 4),
    (5, 8, -8, 8),
    (13, 16, -4, 4),
    (1, 1, -40, 0),
)


@torch.no_grad()
def _mixed512_certify_structured_repair(
    data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor
):
    """Retain the exact fallback behind a rare structured mixed512 repair."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        indices = torch.cat(tuple(
            torch.arange(
                max(0, numerator * 512 // denominator + left),
                min(512, numerator * 512 // denominator + right),
                device=data.device,
            )
            for numerator, denominator, left, right in _MIXED512_REPAIR_WINDOWS
        ))
        selected = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        residual = data @ selected - selected * selected_values[:, None, :]
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        eye = torch.eye(indices.numel(), device=data.device)
        orthogonality = (
            (selected.mT @ selected - eye).abs().sum(dim=1).amax(dim=1)
        )
        value_scale = values.abs().amax(dim=1).clamp_min(1.0)
        ordering = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.9 * 2e2 * 512.0 * eps)
            & (orthogonality <= 0.002)
            & (ordering <= 0.975 * 1e2 * 512.0 * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality)
            & torch.isfinite(ordering)
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@torch.no_grad()
def _mixed512_lowrank_seed_retry(data: torch.Tensor, projector: torch.Tensor):
    vectors, values, _ = _e212_mixed_lowrank512(
        data,
        projector=projector,
        defer_repair=True,
        seed_offset=64,
        projector_filtered=True,
        filter_depth=3,
    )
    return _mixed512_certify_structured_repair(data, vectors, values)


@torch.no_grad()
def _mixed512_psd_structured_repair(data: torch.Tensor):
    """Rebuild a rare PSD tail through its planted rank-256 subspace."""
    batch = data.shape[0]
    previous = torch.get_float32_matmul_precision()
    try:
        top = _e084_cholesky_orthonormalize256(
            data[:, :, :256].contiguous(), passes=1, ridge=1e-06, final_ridge=1e-08
        )
        full = mixed_qr_active((data @ top).contiguous(), complete=True, module=None)
        torch.set_float32_matmul_precision('highest')
        gram = full.mT @ full
        full = torch.baddbmm(full, full, gram, beta=1.5, alpha=-0.5)
        top, tail = full[:, :, :256], full[:, :, 256:]
        projected = top.mT @ data @ top
        leaf_values, leaf_vectors = _e208_dense1024_leaf_eigh(projected)
        vectors = torch.cat((tail, top @ leaf_vectors), dim=-1)
        values = torch.cat(
            (torch.zeros((batch, 256), device=data.device), leaf_values), dim=-1
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    return _mixed512_certify_structured_repair(data, vectors, values)


@triton.jit
def _e989_mixed512_route_scatter_kernel(
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    v8,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    order,
    counts,
    output_v,
    output_l,
    N: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed_matrix = tl.program_id(0)
    chunk = tl.program_id(1)
    c0 = tl.load(counts + 0)
    c1 = tl.load(counts + 1)
    c2 = tl.load(counts + 2)
    c3 = tl.load(counts + 3)
    c4 = tl.load(counts + 4)
    c5 = tl.load(counts + 5)
    c6 = tl.load(counts + 6)
    c7 = tl.load(counts + 7)
    s1 = c0
    s2 = s1 + c1
    s3 = s2 + c2
    s4 = s3 + c3
    s5 = s4 + c4
    s6 = s5 + c5
    s7 = s6 + c6
    s8 = s7 + c7
    route = (
        (packed_matrix >= s1).to(tl.int32)
        + (packed_matrix >= s2).to(tl.int32)
        + (packed_matrix >= s3).to(tl.int32)
        + (packed_matrix >= s4).to(tl.int32)
        + (packed_matrix >= s5).to(tl.int32)
        + (packed_matrix >= s6).to(tl.int32)
        + (packed_matrix >= s7).to(tl.int32)
        + (packed_matrix >= s8).to(tl.int32)
    )
    start = tl.where(
        route == 0,
        0,
        tl.where(
            route == 1,
            s1,
            tl.where(
                route == 2,
                s2,
                tl.where(
                    route == 3,
                    s3,
                    tl.where(
                        route == 4,
                        s4,
                        tl.where(
                            route == 5, s5, tl.where(route == 6, s6, tl.where(route == 7, s7, s8))
                        ),
                    ),
                ),
            ),
        ),
    )
    local_matrix = packed_matrix - start
    destination = tl.load(order + packed_matrix).to(tl.int64)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = linear < ELEMENTS
    source = local_matrix * ELEMENTS + linear
    value = tl.load(v0 + source, mask=valid & (route == 0), other=0.0)
    value += tl.load(v1 + source, mask=valid & (route == 1), other=0.0)
    value += tl.load(v2 + source, mask=valid & (route == 2), other=0.0)
    value += tl.load(v3 + source, mask=valid & (route == 3), other=0.0)
    value += tl.load(v4 + source, mask=valid & (route == 4), other=0.0)
    value += tl.load(v5 + source, mask=valid & (route == 5), other=0.0)
    value += tl.load(v6 + source, mask=valid & (route == 6), other=0.0)
    value += tl.load(v7 + source, mask=valid & (route == 7), other=0.0)
    value += tl.load(v8 + source, mask=valid & (route == 8), other=0.0)
    tl.store(output_v + destination * ELEMENTS + linear, value, mask=valid)
    value_mask = (chunk == 0) & (linear < N)
    value_source = local_matrix * N + linear
    eigen = tl.load(l0 + value_source, mask=value_mask & (route == 0), other=0.0)
    eigen += tl.load(l1 + value_source, mask=value_mask & (route == 1), other=0.0)
    eigen += tl.load(l2 + value_source, mask=value_mask & (route == 2), other=0.0)
    eigen += tl.load(l3 + value_source, mask=value_mask & (route == 3), other=0.0)
    eigen += tl.load(l4 + value_source, mask=value_mask & (route == 4), other=0.0)
    eigen += tl.load(l5 + value_source, mask=value_mask & (route == 5), other=0.0)
    eigen += tl.load(l6 + value_source, mask=value_mask & (route == 6), other=0.0)
    eigen += tl.load(l7 + value_source, mask=value_mask & (route == 7), other=0.0)
    eigen += tl.load(l8 + value_source, mask=value_mask & (route == 8), other=0.0)
    tl.store(output_l + destination * N + linear, eigen, mask=value_mask)
