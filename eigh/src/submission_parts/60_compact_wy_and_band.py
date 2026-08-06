# Submission source part 06: Compact-WY, dense-to-band, and tensor replay/update implementations.
# Concatenated in lexical order by scripts/build_submission.py.

@triton.jit
def _compact_companion_apply_kernel(
    product,
    panel,
    triangular,
    control,
    output,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block_m: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    rank = tl.arange(0, 32)
    correction = tl.load(control + batch * 32 * 32 + rank[:, None] * 32 + rank[None, :])
    t = tl.load(triangular + batch * 32 * 32 + rank[:, None] * 32 + rank[None, :])
    p_rows = tl.load(
        product + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        mask=rows[:, None] < n,
        other=0.0,
    )
    y = tl.dot(p_rows, tl.trans(t), input_precision='ieee')
    local_rows = rows - active_start
    v_rows = tl.load(
        panel + batch * panel_rows * 32 + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    companion = y - 0.5 * tl.dot(v_rows, correction, input_precision='ieee')
    tl.store(
        output + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        companion,
        mask=rows[:, None] < n,
    )


@triton.jit
def _compact_symmetric_update_kernel(
    matrix,
    panel,
    companion,
    output,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    rank = tl.arange(0, 32)
    row_mask = rows < n
    col_mask = cols < n
    a = tl.load(
        matrix + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    )
    local_rows = rows - active_start
    local_cols = cols - active_start
    vr = tl.load(
        panel + batch * panel_rows * 32 + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    vc = tl.load(
        panel + batch * panel_rows * 32 + local_cols[:, None] + rank[None, :] * panel_rows,
        mask=(local_cols[:, None] >= 0) & (local_cols[:, None] < panel_rows),
        other=0.0,
    )
    wr = tl.load(
        companion + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    wc = tl.load(
        companion + batch * n * 32 + cols[:, None] * 32 + rank[None, :],
        mask=col_mask[:, None],
        other=0.0,
    )
    if use_tf32x3:
        update = tl.dot(vr, tl.trans(wc), input_precision='tf32x3')
        update += tl.dot(wr, tl.trans(vc), input_precision='tf32x3')
    else:
        update = tl.dot(vr, tl.trans(wc), input_precision='tf32')
        update += tl.dot(wr, tl.trans(vc), input_precision='tf32')
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :],
        a - update,
        mask=row_mask[:, None] & col_mask[None, :],
    )


def _compact_block_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    triangular: torch.Tensor,
    *,
    active_start: int,
    precision: str,
):
    batch = matrix.shape[0]
    n = matrix.shape[-1]
    panel_rows = n - active_start
    tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, BLOCK), device=matrix.device)
    _compact_matrix_panel_kernel[batch, tiles](
        matrix,
        panel,
        product,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        use_tf32x3=precision == 'tf32x3',
        num_warps=8,
        num_stages=3,
    )
    control = torch.empty((batch, 32, 32), device=matrix.device, dtype=torch.float32)
    _compact_control_once_kernel[batch,](
        product,
        panel,
        triangular,
        control,
        n,
        active_start,
        panel_rows,
        block_k=64,
        num_warps=8,
        num_stages=2,
    )
    companion = torch.empty_like(product)
    _compact_companion_apply_kernel[batch, tiles](
        product,
        panel,
        triangular,
        control,
        companion,
        n,
        active_start,
        panel_rows,
        block_m=64,
        num_warps=8,
        num_stages=2,
    )
    output = torch.empty_like(matrix)
    _compact_symmetric_update_kernel[batch, tiles, tiles](
        matrix,
        panel,
        companion,
        output,
        n,
        active_start,
        panel_rows,
        block=64,
        use_tf32x3=precision == 'tf32x3',
        num_warps=8,
        num_stages=2,
    )
    return output


def _panel_source(n: int = N):
    names = []
    wrappers = []
    for active_start in range(BLOCK, n, BLOCK):
        rows = n - active_start
        name = f"blocked_qr_n{n}_r{rows}_b32"
        names.append(name)
        wrappers.append(f'''
extern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__(128, 1)
void {name}(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16) {{
  qr2_gau_panel_body<{rows}, 32, {n}, 4>(
      input, output, tau, v_fp32, v_fp16);
}}
''')
    names_tuple = tuple(names)
    source = _N1024_GAU_PANEL_SOURCE + ''.join(wrappers)
    return _fast_only_cuda_kernels(source, names_tuple), names_tuple


@memo(maxsize=3)
def _panel_kernels(n: int = N):
    source, names = _panel_source(n)
    image = _fast_nvrtc_compile(source, names[0])
    return tuple(CUDAKernel(image, name) for name in names)


@triton.jit
def _e1332_reconstruct_final_panel(factored, panel, n: tl.constexpr):
    program = tl.program_id(0)
    batch = program // 4
    item = (program - batch * 4) * 256 + tl.arange(0, 256)
    row = item // 32
    column = item - row * 32
    value = tl.load(factored + batch * n * n + row * n + column, mask=item < 1024, other=0.0)
    value = tl.where(row > column, value, tl.where(row == column, 1.0, 0.0))
    tl.store(panel + batch * 1024 + row + column * 32, value, mask=item < 1024)


@torch.no_grad()
def _e1332_dense_to_band32(matrix: torch.Tensor, *, precision: str, save_panels: bool):
    batch, n, _ = matrix.shape
    row_counts = tuple(range(n - BLOCK, 0, -BLOCK))
    offsets = []
    total = 0
    for rows in row_counts:
        offsets.append(total)
        total += batch * rows * BLOCK
    vectors = torch.empty(total, device=matrix.device, dtype=torch.float32)
    half_scratch = torch.empty(
        batch * row_counts[0] * BLOCK, device=matrix.device, dtype=torch.float16
    )
    triangulars = torch.empty(
        (len(row_counts), batch, BLOCK, BLOCK), device=matrix.device, dtype=torch.float32
    )
    product = torch.empty((batch, n, BLOCK), device=matrix.device, dtype=torch.float32)
    companion = torch.empty_like(product)
    reduced = matrix
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device, dtype=torch.float32)
    panels = []
    tiles = triton.cdiv(n, 64)
    device_index = matrix.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    for panel_id, panel_start in enumerate(range(0, n - BLOCK, BLOCK)):
        active_start = panel_start + BLOCK
        rows = n - active_start
        v32 = torch.as_strided(
            vectors, (batch, rows, BLOCK), (rows * BLOCK, 1, rows), offsets[panel_id]
        )
        v16 = torch.as_strided(half_scratch, (batch, rows, BLOCK), (rows * BLOCK, 1, rows), 0)
        _panel_kernels(n)[panel_id].launch(
            grid=(batch * 2, 1, 1),
            block=(128, 1, 1),
            shared_mem=(rows * (BLOCK // 2) + BLOCK) * 4 + BLOCK * 8,
            args=(
                reduced[:, active_start:, panel_start : panel_start + BLOCK],
                qr_output[:, active_start:, panel_start : panel_start + BLOCK],
                tau[:, panel_start : panel_start + BLOCK],
                v32,
                v16,
            ),
        )
        if rows == BLOCK:
            _e1332_reconstruct_final_panel[batch * 4,](
                qr_output[:, active_start:, panel_start : panel_start + BLOCK],
                v32,
                n,
                num_warps=4,
                num_stages=1,
            )
        triangular = triangulars[panel_id]
        _e834_entry_sharded_gram_t32_kernel().launch(
            grid=(batch * 4, 1, 1),
            block=(512, 1, 1),
            shared_mem=(BLOCK * (BLOCK - 1) // 2 + 2 * BLOCK * BLOCK + 16 * 16) * 4,
            args=(v32, tau[:, panel_start : panel_start + BLOCK], triangular, rows, n),
        )
        _compact_matrix_panel_kernel[batch, tiles](
            reduced,
            v32,
            product,
            n,
            active_start,
            rows,
            block_m=64,
            block_k=64,
            use_tf32x3=precision == 'tf32x3',
            num_warps=8,
            num_stages=3,
        )
        _compact_companion_kernel[batch, tiles](
            product,
            v32,
            triangular,
            companion,
            n,
            active_start,
            rows,
            block_m=64,
            block_k=64,
            num_warps=8,
            num_stages=2,
        )
        pair_rows, pair_columns = _e549_upper_tile_pairs(device_index, tiles, active_start // 64)
        _e549_symmetric_update_upper_kernel[batch, pair_rows.numel()](
            reduced,
            v32,
            companion,
            reduced,
            pair_rows,
            pair_columns,
            n,
            active_start,
            rows,
            block=64,
            use_tf32x3=precision == 'tf32x3',
            num_warps=8,
            num_stages=2,
        )
        if save_panels:
            panels.append((active_start, v32, triangular))
    return reduced, panels


@torch.no_grad()
def dense_to_band32(
    matrix: torch.Tensor,
    *,
    precision: str = 'tf32x3',
    save_panels: bool = True,
    symmetric_update: bool = False,
    cluster_gram: bool = False,
):
    if matrix.ndim != 3 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError('expected batched square matrices')
    if matrix.dtype != torch.float32 or not matrix.is_cuda:
        raise ValueError('expected CUDA FP32 input')
    if not matrix.is_contiguous():
        matrix = matrix.contiguous()
    batch, n, _ = matrix.shape
    if n % BLOCK:
        raise ValueError('band32 reduction requires a multiple-of-32 dimension')
    if symmetric_update and cluster_gram and n == 1024:
        return _e1332_dense_to_band32(matrix, precision=precision, save_panels=save_panels)
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device, dtype=torch.float32)
    panels = []
    for panel_id, panel_start in enumerate(range(0, n - BLOCK, BLOCK)):
        active_start = panel_start + BLOCK
        rows = n - active_start
        v32 = torch.empty(
            (batch, BLOCK, rows), device=matrix.device, dtype=torch.float32
        ).transpose(1, 2)
        v16 = torch.empty(
            (batch, BLOCK, rows), device=matrix.device, dtype=torch.float16
        ).transpose(1, 2)
        _panel_kernels(n)[panel_id].launch(
            grid=(batch * 2, 1, 1),
            block=(128, 1, 1),
            shared_mem=(rows * (BLOCK // 2) + BLOCK) * 4 + BLOCK * 8,
            args=(
                reduced[:, active_start:, panel_start : panel_start + BLOCK],
                qr_output[:, active_start:, panel_start : panel_start + BLOCK],
                tau[:, panel_start : panel_start + BLOCK],
                v32,
                v16,
            ),
        )
        if rows == BLOCK:
            factored = qr_output[:, active_start:, panel_start : panel_start + BLOCK]
            identity = torch.eye(BLOCK, device=matrix.device).expand(batch, -1, -1)
            reconstructed = torch.tril(factored, diagonal=-1) + identity
            v32 = reconstructed.mT.contiguous().mT
        triangular = torch.empty((batch, BLOCK, BLOCK), device=matrix.device, dtype=torch.float32)
        gram_kernel = (
            _e834_entry_sharded_gram_t32_kernel() if cluster_gram else _e197_fused_gram_t32_kernel()
        )
        gram_kernel.launch(
            grid=(batch * 4 if cluster_gram else batch, 1, 1),
            block=(512, 1, 1),
            shared_mem=(
                (BLOCK * (BLOCK - 1) // 2 + 2 * BLOCK * BLOCK + 16 * 16) * 4
                if cluster_gram
                else (2 * BLOCK * BLOCK + 16 * 16) * 4
            ),
            args=(v32, tau[:, panel_start : panel_start + BLOCK], triangular, rows, n),
        )
        update_fn = (
            _e549_symmetric_compact_block_update if symmetric_update else _compact_block_update
        )
        reduced = update_fn(
            reduced, v32, triangular, active_start=active_start, precision=precision
        )
        if save_panels:
            panels.append((active_start, v32, triangular))
    return reduced, panels


REPAIR_NAME_320 = 'repair_twisted320_adjacent'
REPAIR_SOURCE_320 = (
    REPAIR_SOURCE.replace('repair_twisted256_adjacent', REPAIR_NAME_320)
    .replace('constexpr int N = 256;', 'constexpr int N = 320;')
    .replace('constexpr int PITCH = 257;', 'constexpr int PITCH = 321;')
    .replace('__cluster_dims__(4, 1, 1)', '__cluster_dims__(5, 1, 1)')
    .replace('const int matrix = blockIdx.x >> 2;', 'const int matrix = blockIdx.x / 5;')
    .replace('owner < 4', 'owner < 5')
)
REPAIR_SOURCE_320 = REPAIR_SOURCE_320.replace(
    '      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < ROWS; ++row)\n          dot += q[row * PITCH + column - 1]\n              * q[row * PITCH + column];\n        partial[0] = dot;\n      }',
    '      if (tid < 32) {\n        float dot = q[tid * PITCH + column - 1]\n            * q[tid * PITCH + column]\n            + q[(tid + 32) * PITCH + column - 1]\n            * q[(tid + 32) * PITCH + column];\n        dot += __shfl_down_sync(0xffffffffu, dot, 16);\n        dot += __shfl_down_sync(0xffffffffu, dot, 8);\n        dot += __shfl_down_sync(0xffffffffu, dot, 4);\n        dot += __shfl_down_sync(0xffffffffu, dot, 2);\n        dot += __shfl_down_sync(0xffffffffu, dot, 1);\n        if (tid == 0) partial[0] = dot;\n      }',
).replace(
    '      if (tid < ROWS)\n        q[tid * PITCH + column] =\n            (q[tid * PITCH + column]\n             - dot * q[tid * PITCH + column - 1]) * inverse;\n      cluster.sync();',
    '      if (tid < ROWS)\n        q[tid * PITCH + column] =\n            (q[tid * PITCH + column]\n             - dot * q[tid * PITCH + column - 1]) * inverse;\n      __syncthreads();',
)
REPAIR_SOURCE_320 = (
    REPAIR_SOURCE_320.replace(
        '  float* partial = q + ROWS * PITCH;\n  float* partial0 = cluster.map_shared_rank(partial, 0);',
        '  float* partial = q + ROWS * PITCH;\n  float* repair_flags = partial + 1;\n  float* partial0 = cluster.map_shared_rank(partial, 0);',
    )
    .replace(
        '  }\n  cluster.sync();\n\n  // Ordered adjacent MGS repairs',
        '  }\n  const float spectrum_span = values[(long long)matrix * N + N - 1]\n      - values[(long long)matrix * N];\n  for (int column = tid + 1; column < N; column += blockDim.x) {\n    const float gap = values[(long long)matrix * N + column]\n        - values[(long long)matrix * N + column - 1];\n    repair_flags[column] =\n        gap < gap_threshold * fmaxf(spectrum_span, 1.0e-30f);\n  }\n  cluster.sync();\n\n  // Ordered adjacent MGS repairs',
    )
    .replace(
        '    const float gap = values[(long long)matrix * N + column]\n        - values[(long long)matrix * N + column - 1];\n    const float span = values[(long long)matrix * N + N - 1]\n        - values[(long long)matrix * N];\n    if (gap < gap_threshold * fmaxf(span, 1.0e-30f)) {',
        '    if (repair_flags[column] != 0.0f) {',
    )
)
_BAND16_REPAIR512_NAME = 'band16_repair_twisted512_cluster8'
_BAND16_REPAIR512_SOURCE = (
    REPAIR_SOURCE_320.replace(REPAIR_NAME_320, _BAND16_REPAIR512_NAME)
    .replace('constexpr int N = 320;', 'constexpr int N = 512;')
    .replace('constexpr int PITCH = 321;', 'constexpr int PITCH = 513;')
    .replace('__cluster_dims__(5, 1, 1)', '__cluster_dims__(8, 1, 1)')
    .replace('const int matrix = blockIdx.x / 5;', 'const int matrix = blockIdx.x >> 3;')
    .replace('owner < 5', 'owner < 8')
    .replace('float* repair_flags = partial + 1;', 'float* repair_flags = partial + 2;')
    .replace('        partial[0] = dot;', '        partial[1] = dot;')
    .replace('      const float dot = partial0[0];', '      const float dot = partial0[1];')
)
_BAND16_REPAIR512_SHARED_BYTES = (64 * 513 + 2 + 512) * 4


@memo(maxsize=1)
def _band16_repair512_kernel():
    source = _e2021_direct_repair_cluster_source(_BAND16_REPAIR512_SOURCE, 7, 3)
    return CUDAKernel(_fast_nvrtc_compile(source, _BAND16_REPAIR512_NAME), _BAND16_REPAIR512_NAME)


@torch.no_grad()
def _band16_repair_twisted512(vectors: torch.Tensor, values: torch.Tensor, *, gap: float):
    output = torch.empty_like(vectors)
    _band16_repair512_kernel().launch(
        (vectors.shape[0] * 8, 1, 1),
        (128, 1, 1),
        (vectors, values, output, vectors.shape[0], float(gap)),
        shared_mem=_BAND16_REPAIR512_SHARED_BYTES,
    )
    return output


_E146_DIRECT320_N = 320
_E146_DIRECT320_TRI = _E146_DIRECT320_N * (_E146_DIRECT320_N + 1) // 2
_E147_REDUCE320_NAME = 'e147_reduce320_singlecta'
_E147_SOLVE320_NAME = 'e147_solve320_cluster2'
_E1769_SOLVE320_PDL_NAME = 'e1769_solve320_cluster2_pdl_wy'
_E147_REDUCE320_SHARED_BYTES = (
    _E146_DIRECT320_TRI + 2 * 8 * _E146_DIRECT320_N + _E146_DIRECT320_N + 32
) * 4
_E147_SOLVE320_SHARED_BYTES = (_E146_DIRECT320_TRI + 5 * _E146_DIRECT320_N + 16) * 4


def _e147_reduce320_source():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=320,TRI=N*(N+1)/2,B=8;'
        )
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(640,1)')
        .replace(_E102_REDUCE160_NAME, _E147_REDUCE320_NAME)
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E147_REDUCE320_NAME)
        .replace('float total=tid<24?scratch[tid]:0.f;', 'float total=tid<20?scratch[tid]:0.f;')
        .replace('total=tid<24?scratch[tid]:0.f;', 'total=tid<20?scratch[tid]:0.f;')
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=16,ROWS=40;')
        .replace('constexpr int G=4;', 'constexpr int G=2;')
        .replace(
            'float*coeff_a=scratch+32,*coeff_b=coeff_a+B;', 'float*coeff_a=xvec,*coeff_b=coeff_a+B;'
        )
    )
    entry = ' int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;'
    if source.count(entry) != 1:
        raise RuntimeError('n320 reducer entry template changed')
    source = source.replace(
        entry, entry + '\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);', 1
    )
    tail = '  timers[mid*5+1]=clock64();\n }\n}'
    tail_ready = '  timers[mid*5+1]=clock64();\n }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid*5+4]=1ULL;\n}'
    if source.count(tail) != 1:
        raise RuntimeError('n320 reducer tail template changed')
    return source.replace(tail, tail_ready, 1)


def _e147_solve320_source():
    source = (
        _e107_solve160_source()
        .replace('constexpr int N = 160;', 'constexpr int N = 320;')
        .replace('constexpr int HALF = 80;', 'constexpr int HALF = 160;')
        .replace('constexpr int SORT_N = 256;', 'constexpr int SORT_N = 512;')
        .replace('__launch_bounds__(384, 4)', '__launch_bounds__(512, 1)')
        .replace(_E107_SOLVE160_NAME, _E147_SOLVE320_NAME)
        .replace('step < 24', 'step < 23')
    )
    anchor = '  const int tid = threadIdx.x;\n  const int first_row = rank * HALF;'
    wait = '  const int tid = threadIdx.x;\n  if (rank == 0 && tid == 0) {\n    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;\n    while (*ready == 0ULL) __nanosleep(64);\n  }\n  cluster.sync();\n  const int first_row = rank * HALF;'
    if source.count(anchor) != 1:
        raise RuntimeError('n320 solve ready template changed')
    return source.replace(anchor, wait, 1)


@memo(maxsize=1)
def _e147_reduce320_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e147_reduce320_source(), _E147_REDUCE320_NAME), _E147_REDUCE320_NAME
    )


@memo(maxsize=1)
def _e1769_solve320_pdl_kernel():
    source = _parallelize_n176_adjacent_mgs(_e147_solve320_source())
    if source.count('local_eigen += 16') != 1:
        raise RuntimeError('n320 PDL parallel MGS stride template changed')
    source = source.replace('local_eigen += 16', 'local_eigen += 32', 1)
    anchor = '  cluster.sync();\n  const int first_row = rank * HALF;'
    replacement = '  cluster.sync();\n  if (tid == 0)\n    asm volatile("griddepcontrol.launch_dependents;" :::);\n  const int first_row = rank * HALF;'
    if source.count(anchor) != 1:
        raise RuntimeError('n320 PDL post-ready template changed')
    source = source.replace(anchor, replacement, 1).replace(
        _E147_SOLVE320_NAME, _E1769_SOLVE320_PDL_NAME, 1
    )
    source = _e2023_direct_solve_cluster_source(source)
    source = _e2337_cluster_coarse_sturm(
        source, steps=23, probes=128, fine_steps=16, levels=8,
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1769_SOLVE320_PDL_NAME), _E1769_SOLVE320_PDL_NAME
    )


@torch.no_grad()
def _e146_direct_eigh320(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, _E146_DIRECT320_N), device=matrix.device, dtype=torch.float32)
    saved_reflectors = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    _e147_reduce320_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (matrix, saved_reflectors, diagonal, off_diagonal, timers),
        shared_mem=_E147_REDUCE320_SHARED_BYTES,
    )
    _e1769_solve320_pdl_kernel().launch_pdl(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved_reflectors, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=_E147_SOLVE320_SHARED_BYTES,
    )
    panel_total = (_E146_DIRECT320_N - 2 + 31) // 32
    triangular = torch.empty((batch, panel_total, 32, 32), device=matrix.device, dtype=matrix.dtype)
    _householder_compact_t16_kernel[batch, panel_total](
        saved_reflectors,
        triangular,
        _E146_DIRECT320_N,
        panel_total,
        panel_width=32,
        block_rows=32,
        num_warps=4,
        num_stages=2,
        launch_pdl=True,
    )
    return _e1762_tensor_wy_apply_saved_(vectors, saved_reflectors, triangular), values


@torch.no_grad()
def owned_eigh_n320(matrix: torch.Tensor):
    return _e146_direct_eigh320(matrix)


@torch.no_grad()
def truncated_range_eigh(
    matrix: torch.Tensor,
    *,
    rank: int = 320,
    power_steps: int = 2,
    range_passes: int = 1,
    tail_values: str = 'rayleigh',
    projected_solver: str = 'exact',
    split_sign: int = 5,
    split_range: int = 8,
    final_newton: bool = True,
    newton_precision: str = 'highest',
    range_orthogonalization: str = 'cqr',
):
    batch, n, _ = matrix.shape
    if n != 512 or rank != 320:
        raise ValueError('prototype currently supports n=512, rank=320')
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        if power_steps:
            basis = matrix @ matrix[:, :, :rank]
            if range_orthogonalization == 'normalize':
                basis = normalize_columns_(basis)
            elif range_orthogonalization == 'cqr':
                basis = cholesky_orthonormalize(
                    basis,
                    passes=range_passes,
                    ridge=1e-06,
                    final_ridge=1e-08,
                    inverse_precision='high',
                )
            else:
                raise ValueError("range_orthogonalization must be 'cqr' or 'normalize'")
            for _ in range(1, power_steps):
                basis = matrix @ (matrix @ basis)
                if range_orthogonalization == 'normalize':
                    basis = normalize_columns_(basis)
                else:
                    basis = cholesky_orthonormalize(
                        basis,
                        passes=range_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision='high',
                    )
        else:
            basis = eye[:, :, :rank].clone()
        complete = mixed_qr_active(basis.contiguous(), complete=True, module=None)
        top = complete[:, :, :rank]
        tail = complete[:, :, rank:]
        projected = top.mT @ matrix @ top
        if projected_solver == 'exact':
            top_values, rotation = torch.linalg.eigh(projected)
        elif projected_solver == 'owned320':
            rotation, top_values = owned_eigh_n320(projected)
        elif projected_solver == 'split160':
            rotation, top_values = spectral_split_eigh_2048(
                projected,
                sign_iterations=split_sign,
                range_iterations=split_range,
                reorthogonalize_every=4,
                lanczos_steps=3,
                boundary_width=16,
                newton_steps=1,
                newton_precision='highest',
                rayleigh_values=True,
                split_levels=1,
            )
        elif projected_solver == 'manual80':
            rotation, top_values = dense512_manual_eigh(
                projected,
                root_sign=split_sign,
                root_range=split_range,
                root_reorth=3,
                child_sign=split_sign + 2,
                child_range=split_range + 2,
                child_reorth=4,
                boundary=20,
                root_lanczos=3,
                child_lanczos=5,
                power_range=False,
                child_power_range=False,
                final_newton_steps=1,
                leaf_solver='eigh',
            )
        else:
            raise ValueError(projected_solver)
        top = top @ rotation
        if tail_values == 'rayleigh':
            rest_values = (tail * (matrix @ tail)).sum(dim=1)
            vectors = torch.cat((top, tail), dim=-1)
            values = torch.cat((top_values, rest_values), dim=-1)
        elif tail_values == 'zero':
            vectors, values = _e159_dense512_merge(top, tail, top_values)
        else:
            raise ValueError(tail_values)
        if final_newton:
            torch.set_float32_matmul_precision(newton_precision)
            gram = vectors.mT @ vectors
            gram.mul_(-0.505)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.505)
            vectors = vectors @ gram
            torch.set_float32_matmul_precision('high')
        if tail_values != 'zero':
            values, order = values.sort(dim=-1)
            vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def mixed_dense_fast(data: torch.Tensor, *, hybrid_solver=None):
    return truncated_range_eigh(
        data,
        power_steps=1,
        projected_solver='owned320',
        tail_values='zero',
        final_newton=True,
        newton_precision='high',
        range_orthogonalization='normalize',
    )


_E208_REDUCE256_NAME = 'e208_dense1024_reduce256_block4'
_E208_SOLVE256_NAME = 'e208_dense1024_twisted256_diagonal_s26'
_E208_REDUCE256_SHARED_BYTES = (256 * 257 // 2 + 2 * 4 * 256 + 256 + 32 + 2 * 4) * 4


@memo(maxsize=1)
def _e208_reduce256_kernel():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=256,TRI=N*(N+1)/2,B=4;'
        )
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(1024,1)')
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E208_REDUCE256_NAME)
        .replace('float total=tid<24?scratch[tid]:0.f;', 'float total=tid<32?scratch[tid]:0.f;')
        .replace('total=tid<24?scratch[tid]:0.f;', 'total=tid<32?scratch[tid]:0.f;')
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=16,ROWS=64;')
    )
    return CUDAKernel(_fast_nvrtc_compile(source, _E208_REDUCE256_NAME), _E208_REDUCE256_NAME)


_E1521_REDUCE256_NAME = 'e1521_dense1024_reduce256_halfstore_b4'
_E1521_REDUCE256_SHARED_BYTES = 256 * 257 // 2 * 2 + (2 * 8 * 256 + 256 + 32 + 2 * 8) * 4


@memo(maxsize=1)
def _e1521_reduce256_kernel():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            '#include <cuda_runtime.h>', '#include <cuda_runtime.h>\n#include <cuda_fp16.h>', 1
        )
        .replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=256,TRI=N*(N+1)/2,B=8;', 1
        )
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(512,2)', 1)
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E1521_REDUCE256_NAME, 1)
        .replace('float total=tid<24?scratch[tid]:0.f;', 'float total=tid<16?scratch[tid]:0.f;', 1)
        .replace('total=tid<24?scratch[tid]:0.f;', 'total=tid<16?scratch[tid]:0.f;', 1)
        .replace('constexpr int G=4;', 'constexpr int G=2;', 1)
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=16,ROWS=32;', 1)
        .replace(
            ' extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;',
            ' extern __shared__ __align__(16) unsigned char sm[];\n __half*a=(__half*)sm;\n float*V=(float*)(a+TRI),*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;',
            1,
        )
    )
    for old, new in (
        (
            'a[row*(row+1)/2+tid]=src[row*N+tid];',
            'a[row*(row+1)/2+tid]=__float2half_rn(src[row*N+tid]);',
        ),
        ('float value=a[row*(row+1)/2+col];', 'float value=__half2float(a[row*(row+1)/2+col]);'),
        ('float dv=a[col*(col+1)/2+col];', 'float dv=__half2float(a[col*(col+1)/2+col]);'),
        (
            'product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);',
            'product=fmaf(__half2float(a[rr*(rr+1)/2+cc]),V[p*N+gc],product);',
        ),
        ('float value0=a[packed];', 'float value0=__half2float(a[packed]);'),
        (
            'float value1=paired?a[packed+1]:0.f;',
            'float value1=paired?__half2float(a[packed+1]):0.f;',
        ),
        ('a[packed]=value0;', 'a[packed]=__float2half_rn(value0);'),
        ('if(paired)a[packed+1]=value1;', 'if(paired)a[packed+1]=__float2half_rn(value1);'),
        ('eout[mid*N+N-2]=a[(N-1)*N/2+N-2];', 'eout[mid*N+N-2]=__half2float(a[(N-1)*N/2+N-2]);'),
        (
            'dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];',
            'dout[mid*N+N-2]=__half2float(a[(N-2)*(N-1)/2+N-2]);',
        ),
        ('dout[mid*N+N-1]=a[(N-1)*N/2+N-1];', 'dout[mid*N+N-1]=__half2float(a[(N-1)*N/2+N-1]);'),
    ):
        source = source.replace(old, new, 1)
    return CUDAKernel(_fast_nvrtc_compile(source, _E1521_REDUCE256_NAME), _E1521_REDUCE256_NAME)


def _e208_solve256_source():
    source = TRIDIAG_SOURCE.replace(TRIDIAG_NAME, _E208_SOLVE256_NAME).replace(
        'step < 30', 'step < 26'
    )
    source = source.replace(
        '    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {',
        '    const float* __restrict__ diagonal_input,\n    const float* __restrict__ off_input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {',
        1,
    )
    return source.replace(
        '    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;',
        '    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];',
        1,
    )


@memo(maxsize=1)
def _e208_solve256_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e208_solve256_source(), _E208_SOLVE256_NAME), _E208_SOLVE256_NAME
    )


_E1773_DENSE1024_SOLVE256_PDL_NAME = 'e1773_dense1024_twisted256_s20_fused_repair_pdl_wy'
_E1789_DENSE2048_SOLVE256_PDL_NAME = 'e1789_twisted256_s26_fused_repair_pdl_wy'


def _e1773_fused_repair256_source(name: str, steps: int):
    source = (
        _e208_solve256_source()
        .replace(_E208_SOLVE256_NAME, name)
        .replace('step < 26', f"step < {steps}")
    )
    anchor = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;'
    replacement = '    const int batch = blockIdx.x;\n    if (threadIdx.x == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);\n    const int eigen = threadIdx.x;'
    if source.count(anchor) != 1:
        raise RuntimeError('E1773 n256 solve entry changed')
    source = source.replace(anchor, replacement, 1)
    tail = '    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n}'
    fused = '    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n    __syncthreads();\n    int* repair_columns = reinterpret_cast<int*>(diagonal);\n    if (eigen == 0) {\n        const float span = values[(long long)batch * N + N - 1]\n            - values[(long long)batch * N];\n        int count = 0;\n        for (int column = 1; column < N; ++column) {\n            const float gap = values[(long long)batch * N + column]\n                - values[(long long)batch * N + column - 1];\n            if (gap < 1.0e-4f * fmaxf(span, 1.0e-30f))\n                repair_columns[count++] = column;\n        }\n        bounds[0] = __int_as_float(count);\n    }\n    __syncthreads();\n    const int repair_count = __float_as_int(bounds[0]);\n    for (int item = 0; item < repair_count; ++item) {\n        const int column = repair_columns[item];\n        if (eigen < 4) {\n            float dot = 0.0f;\n            const int begin = eigen * 64;\n            #pragma unroll 1\n            for (int row = begin; row < begin + 64; ++row)\n                dot += vectors[mb + (long long)row * N + column - 1]\n                    * vectors[mb + (long long)row * N + column];\n            off[eigen] = dot;\n        }\n        __syncthreads();\n        if (eigen == 0) {\n            float dot = 0.0f;\n            #pragma unroll\n            for (int owner = 0; owner < 4; ++owner) dot += off[owner];\n            bounds[1] = dot;\n        }\n        __syncthreads();\n        const float dot = bounds[1];\n        const float inverse_norm = rsqrtf(\n            fmaxf(1.0f - dot * dot, 1.0e-12f));\n        vectors[mb + (long long)eigen * N + column] =\n            (vectors[mb + (long long)eigen * N + column]\n             - dot * vectors[mb + (long long)eigen * N + column - 1])\n            * inverse_norm;\n        __syncthreads();\n    }\n}'
    if source.count(tail) != 1:
        raise RuntimeError('E1773 n256 solve tail changed')
    source = source.replace(tail, fused, 1)
    return source


@memo(maxsize=1)
def _e1773_dense1024_solve256_pdl_kernel():
    source = _e1773_fused_repair256_source(_E1773_DENSE1024_SOLVE256_PDL_NAME, 20)
    source = source.replace(
        '    __shared__ float bounds[2];\n',
        '    __shared__ float bounds[2];\n'
        '    __shared__ int coarse_counts[64];\n',
        1,
    )
    old_bisection = '''    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 20; ++step) {'''
    coarse_bisection = '''    const float global_lower = bounds[0];
    const float global_upper = bounds[1];
    const float coarse_step =
        (global_upper - global_lower) * (1.0f / 65.0f);
    if (eigen < 64) {
        const float coarse_shift =
            global_lower + (eigen + 1) * coarse_step;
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
        coarse_counts[eigen] = coarse_count;
    }
    __syncthreads();
    int low_probe = -1;
    int high_probe = 64;
    #pragma unroll
    for (int level = 0; level < 7; ++level) {
        if (high_probe - low_probe > 1) {
            const int middle = (low_probe + high_probe) >> 1;
            if (coarse_counts[middle] <= eigen) low_probe = middle;
            else high_probe = middle;
        }
    }
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= 64 ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll 1
    for (int step = 0; step < 14; ++step) {'''
    if source.count(old_bisection) != 1:
        raise RuntimeError('E2327 dense1024 coarse Sturm anchor changed')
    source = source.replace(old_bisection, coarse_bisection, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1773_DENSE1024_SOLVE256_PDL_NAME),
        _E1773_DENSE1024_SOLVE256_PDL_NAME,
    )


@memo(maxsize=1)
def _e1789_dense2048_solve256_pdl_kernel():
    source = _e1773_fused_repair256_source(_E1789_DENSE2048_SOLVE256_PDL_NAME, 26)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1789_DENSE2048_SOLVE256_PDL_NAME),
        _E1789_DENSE2048_SOLVE256_PDL_NAME,
    )


@torch.no_grad()
def _e208_dense1024_leaf_eigh(
    leaves: torch.Tensor, *, final_newton: bool = True, newton_precision: str = 'highest'
):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, 256), device=leaves.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    _e208_reduce256_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (leaves, saved, diagonal, off_diagonal, timers),
        shared_mem=_E208_REDUCE256_SHARED_BYTES,
    )
    vectors = torch.empty_like(leaves)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(leaves)
    if final_newton:
        _e208_solve256_kernel().launch(
            (batch, 1, 1), (256, 1, 1), (diagonal, off_diagonal, vectors, values, workspace)
        )
        vectors = repair_twisted256_adjacent(vectors, values, gap_threshold=0.0001)
        vectors = _tensor_wy_backtransform_saved_(vectors, saved)
    else:
        panel_total = (256 - 2 + 31) // 32
        triangular = torch.empty(
            (batch, panel_total, 32, 32), device=leaves.device, dtype=torch.float32
        )
        _e1789_dense2048_solve256_pdl_kernel().launch(
            (batch, 1, 1), (256, 1, 1), (diagonal, off_diagonal, vectors, values, workspace)
        )
        _householder_compact_t16_kernel[batch, panel_total](
            saved,
            triangular,
            256,
            panel_total,
            panel_width=32,
            block_rows=32,
            num_warps=4,
            num_stages=2,
            launch_pdl=True,
        )
        vectors = _e1762_tensor_wy_apply_saved_(vectors, saved, triangular)
    if final_newton:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(newton_precision)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    return values, vectors


@torch.no_grad()
def _dense1024_leaf_eigh(leaves: torch.Tensor):
    return _e208_dense1024_leaf_eigh(leaves)


@torch.no_grad()
def _e507_dense1024_leaf_eigh_skip_newton(leaves: torch.Tensor):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, 256), device=leaves.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    _e1521_reduce256_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (leaves, saved, diagonal, off_diagonal, timers),
        shared_mem=_E1521_REDUCE256_SHARED_BYTES,
    )
    vectors = torch.empty_like(leaves)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(leaves)
    panel_total = (256 - 2 + 31) // 32
    triangular = torch.empty(
        (batch, panel_total, 32, 32), device=leaves.device, dtype=torch.float32
    )
    _e1773_dense1024_solve256_pdl_kernel().launch(
        (batch, 1, 1), (256, 1, 1), (diagonal, off_diagonal, vectors, values, workspace)
    )
    _householder_compact_t16_kernel[batch, panel_total](
        saved,
        triangular,
        256,
        panel_total,
        panel_width=32,
        block_rows=32,
        num_warps=4,
        num_stages=2,
        launch_pdl=True,
    )
    vectors = _e1762_tensor_wy_apply_saved_(vectors, saved, triangular, use_tf32=True)
    return values, vectors


@torch.no_grad()
def _dense_1024_specialized(
    data: torch.Tensor,
    *,
    low_precision_sign: bool = False,
    matrix_scale: torch.Tensor | None = None,
    leaf_eigh_fn=None,
    child_complete_qr: bool = False,
    root_lanczos_stats=None,
    certify_output: bool = True,
    nonic_sign: bool = False,
):
    previous_precision = torch.get_float32_matmul_precision()
    try:
        if leaf_eigh_fn is None:
            leaf_eigh_fn = _dense1024_leaf_eigh
        pure_dense_route = leaf_eigh_fn is _e507_dense1024_leaf_eigh_skip_newton
        root_cqr_call = 0
        child_cqr_call = 0

        def root_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal root_cqr_call
            kwargs['gram_precision'] = 'highest' if root_cqr_call == 0 else 'high'
            root_cqr_call += 1
            if pure_dense_route:
                return _e1074_cholesky_orthonormalize512_pdl(
                    matrix, trsm_fn=_e2225_tcgen_trsm256, **kwargs
                )
            return _e084_cholesky_orthonormalize512(
                matrix, trsm_fn=_e2225_tcgen_trsm256, **kwargs
            )

        def child_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal child_cqr_call
            kwargs['gram_precision'] = 'highest' if child_cqr_call == 0 else 'high'
            child_cqr_call += 1
            return _e084_cholesky_orthonormalize256(
                matrix, trsm_fn=_e2225_tcgen_trsm256, **kwargs
            )

        root_stats_fn = _e189_fused_n1024_lanczos3
        if root_lanczos_stats is not None:

            def root_stats_fn(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
                return root_lanczos_stats

        vectors, values = dense512_manual_eigh(
            data,
            root_sign=6,
            root_range=6,
            root_reorth=3,
            child_sign=8,
            child_range=8,
            child_reorth=8,
            boundary=48,
            root_lanczos=3,
            child_lanczos=5,
            power_range=False,
            child_power_range=False,
            final_newton_steps=1,
            leaf_eigh_fn=leaf_eigh_fn,
            boundary_eigh_fn=_e204_rankdef_n96_eigh,
            root_orthogonalize_fn=root_orthogonalize,
            child_orthogonalize_fn=child_orthogonalize,
            root_lanczos_stats_fn=root_stats_fn,
            child_lanczos_stats_fn=_e192_fused_n512_lanczos5,
            root_low_precision_sign=low_precision_sign,
            child_low_precision_sign=low_precision_sign,
            root_asymmetric_high_iterations=1,
            root_asymmetric_direct_complement=False,
            root_asymmetric_normalize_high=True,
            root_asymmetric_complete_qr=True,
            root_asymmetric_skip_final_low_cqr=pure_dense_route,
            root_asymmetric_direct_qr_workspace=pure_dense_route,
            child_asymmetric_high_iterations=0,
            child_asymmetric_direct_complement=True,
            child_asymmetric_normalize_high=False,
            child_asymmetric_complete_qr=child_complete_qr,
            child_asymmetric_skip_final_low_cqr=pure_dense_route,
            root_nonic_sign=nonic_sign,
            child_nonic_sign=nonic_sign,
        )
        certificate_windows = (1, 4, -16, 17), (1, 2, -16, 17), (3, 4, -16, 17)
        if pure_dense_route:
            certificate_windows += ((7, 8, -4, 5),)
        if certify_output:
            return _certify_eigh_output(
                data, vectors, values, certificate_windows, matrix_scale=matrix_scale
            )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous_precision)


def _e1055_apply_b32_diamond(source: str):
    shared = '    __shared__ float chain_tile[2][32][32];\n'
    shared_new = (
        shared
        + '    __shared__ volatile int ready[32];\n    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(\n        (int*)ready, 0);\n    if (tid < 32) ready[tid] = 0;\n    cluster.sync();\n'
    )
    if source.count(shared) != 1:
        raise RuntimeError('B32 diamond shared anchor changed')
    source = source.replace(shared, shared_new, 1)
    column_header = '        const int remaining = n - output_column - 2;\n        const int block_count = (remaining + bandwidth - 1) / bandwidth;\n        const int first_support = output_column + 1;\n'
    column_header_new = (
        column_header
        + '        const bool diamond_first =\n            output_column < 1021\n            && output_column + 1 < n - 2\n            && block_count >= 3;\n        const int previous_blocks =\n            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;\n        const bool diamond_second =\n            output_column > 0\n            && output_column < 1022\n            && previous_blocks >= 3;\n        const int epoch = output_column;\n'
    )
    if source.count(column_header) != 1:
        raise RuntimeError('B32 diamond column anchor changed')
    source = source.replace(column_header, column_header_new, 1)
    chain_begin = source.index('        // Generate v_0 directly from the target band column.\n')
    chain_edge = '        cluster.sync();\n\n        // Only rank 0 owns the prefix row/column.\n'
    chain_end = source.index(chain_edge, chain_begin)
    chain = source[chain_begin:chain_end]
    block_loop = '        for (int block = 1; block < block_count; ++block) {'
    waited_loop = (
        block_loop
        + '\n            const int dependency = min(block + 1, previous_blocks - 1);\n            if (tid == 0) {\n                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)\n                    __nanosleep(64);\n            }\n            __syncthreads();'
    )
    if chain.count(block_loop) != 1:
        raise RuntimeError('B32 diamond chain anchor changed')
    waited_chain = chain.replace(block_loop, waited_loop, 1)
    chain_replacement = (
        '        if (!diamond_second) {\n'
        + chain
        + '            cluster.sync();\n        } else {\n            if (rank == 0) {\n                if (tid == 0) {\n                    while (atomicAdd((int*)&ready0[1], 0) < epoch)\n                        __nanosleep(64);\n                }\n                __syncthreads();\n'
        + waited_chain
        + '            }\n            cluster.sync();\n            for (int index = tid; index < block_count * storage_band;\n                 index += blockDim.x) {\n                const int block = index / storage_band;\n                const int item = index - block * storage_band;\n                vectors[block][item] = reflectors[\n                    reflector_base\n                    + ((long long)output_column * max_blocks + block)\n                        * storage_band + item];\n            }\n            __syncthreads();\n        }\n\n        // Only rank 0 owns the prefix row/column.\n'
    )
    source = source[:chain_begin] + chain_replacement + source[chain_end + len(chain_edge) :]
    old_header = '        for (int block_wave = rank; block_wave < block_count; block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n            const bool quad = block_wave + 13 < block_count;\n            const int subgroup = quad ? (warp >> 3) : 0;\n            const int local_warp = quad ? (warp & 7) : warp;\n            const int local_warps = quad ? 8 : warps;\n            const int block = block_wave + subgroup * 4;'
    new_header = '        const int full_groups = (block_count - 1) >> 2;\n        const int tail_count = block_count - (full_groups << 2);\n        const int consumer_groups = full_groups - 2;\n        const bool tail_diamond_first =\n            diamond_first && block_count < 17;\n        for (int phase = 0; phase < 6; ++phase) {\n            bool active = false;\n            bool quad = false;\n            bool pair = false;\n            bool strided = false;\n            int block_base = 0;\n            if (tail_diamond_first) {\n                const int interior_quads = (block_count - 1) >> 2;\n                const int scalar_tail =\n                    block_count - (interior_quads << 2);\n                if (rank > 0 && phase == 0) {\n                    const int group = rank - 1;\n                    active = group < interior_quads;\n                    quad = active;\n                    block_base = group << 2;\n                } else if (rank > 0 && phase == 1) {\n                    const int item = rank - 1;\n                    active = item < scalar_tail;\n                    block_base = (interior_quads << 2) + item;\n                } else if (rank == 1 && phase == 2) {\n                    active = scalar_tail == 4;\n                    block_base = (interior_quads << 2) + 3;\n                }\n            } else if (diamond_first) {\n                if (phase == 0) {\n                    active = true;\n                    pair = true;\n                    strided = true;\n                    block_base = rank;\n                } else if (rank > 0) {\n                    if (phase <= 2) {\n                        const int group =\n                            2 + (phase - 1) * 3 + (rank - 1);\n                        active = group < full_groups;\n                        quad = active;\n                        block_base = group << 2;\n                    }\n                    if (!active) {\n                        int item = -1;\n                        if (consumer_groups == 5 && rank == 3)\n                            item = phase - 2;\n                        else if (consumer_groups == 4 && rank >= 2)\n                            item = 2 * (phase - 2) + (rank - 2);\n                        else if (consumer_groups == 3)\n                            item = 3 * (phase - 2) + (rank - 1);\n                        else if (consumer_groups == 2 && rank == 3)\n                            item = phase - 1;\n                        active = item >= 0 && item < tail_count;\n                        block_base = (full_groups << 2) + item;\n                    }\n                }\n            } else {\n                int production_wave = rank;\n                #pragma unroll\n                for (int prior = 0; prior < phase; ++prior) {\n                    if (production_wave < block_count)\n                        production_wave +=\n                            production_wave + 13 < block_count ? 16 : 4;\n                }\n                active = production_wave < block_count;\n                quad = active && production_wave + 13 < block_count;\n                strided = quad;\n                block_base = production_wave;\n            }\n            if (!active) continue;\n            const int subgroup =\n                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);\n            const int local_warp =\n                quad ? (warp & 7) : (pair ? (warp & 15) : warp);\n            const int local_warps = quad ? 8 : (pair ? 16 : warps);\n            const int tile_copies = quad ? 4 : (pair ? 2 : 1);\n            const int block = strided\n                ? block_base + subgroup * 4\n                : (quad ? block_base + subgroup : block_base);'
    if source.count(old_header) != 1:
        raise RuntimeError('B32 diamond schedule anchor changed')
    source = source.replace(old_header, new_header, 1)
    source = source.replace('(quad ? 4 : 1)', 'tile_copies')
    publish_tail = '                if (diamond_first) {\n                    __syncthreads();\n                    __threadfence();\n                    __syncthreads();\n                    if (local_warp == 0 && lane == 0)\n                        atomicExch((int*)&ready0[block], epoch + 1);\n                    __syncthreads();\n                }\n'
    tail_continue = '                continue;\n            }\n            const int next_start'
    if source.count(tail_continue) != 1:
        raise RuntimeError('B32 diamond tail anchor changed')
    source = source.replace(
        tail_continue,
        publish_tail + '                continue;\n            }\n            const int next_start',
        1,
    )
    loop_end = '            __syncthreads();\n        }\n        cluster.sync();\n    }\n}'
    loop_end_new = '            __syncthreads();\n            if (diamond_first) {\n                __threadfence();\n                __syncthreads();\n                if (local_warp == 0 && lane == 0)\n                    atomicExch((int*)&ready0[block], epoch + 1);\n                __syncthreads();\n            }\n        }\n        if (!diamond_first) cluster.sync();\n    }\n}'
    if source.count(loop_end) != 1:
        raise RuntimeError('B32 diamond convergence anchor changed')
    return source.replace(loop_end, loop_end_new, 1)


_E549_BAND32_N1024_CLUSTER4_NAME = 'e1073_band32_n1024_cluster4_frontier8_balanced'
_E1760_TRIDIAG1024_PDL_NAME = 'e1760_tridiag1024_pdl_operator_builder'
_E549_ACTIVE_SPARSE_WY_OPERATORS = 32 * 33 // 2


@memo(maxsize=1)
def _e549_band32_n1024_cluster4_source():
    source = (
        _e184_n512_cluster2_source()
        .replace('constexpr int n = 512;', 'constexpr int n = 1024;')
        .replace('constexpr int max_blocks = 16;', 'constexpr int max_blocks = 32;')
        .replace('__cluster_dims__(2, 1, 1)', '__cluster_dims__(4, 1, 1)')
        .replace('const int batch = blockIdx.x >> 1;', 'const int batch = blockIdx.x / 4;')
        .replace('block += 2', 'block += 4')
        .replace(_E184_N512_CLUSTER2_NAME, _E549_BAND32_N1024_CLUSTER4_NAME)
    )
    marker = '        // Only rank 0 owns the prefix row/column.\n'
    if source.count(marker) != 1:
        raise RuntimeError('E549 reflector-chain/update boundary changed')
    source = source.replace(marker, '        cluster.sync();\n\n' + marker, 1)
    source = (
        source.replace(
            '__shared__ float left_projection[storage_band];',
            '__shared__ float left_projection[4][storage_band];',
        )
        .replace(
            '__shared__ float right_projection[storage_band];',
            '__shared__ float right_projection[4][storage_band];',
        )
        .replace(
            '__shared__ float scalar;',
            '__shared__ float scalar[4];\n    __shared__ float diagonal_tile[4][32][32];\n    __shared__ float upper_tile[4][32][32];\n    __shared__ float lower_tile[4][32][32];\n    __shared__ float chain_tile[2][32][32];',
        )
    )
    header = '        for (int block = rank; block < block_count; block += 4) {'
    if source.count(header) != 1:
        raise RuntimeError('E549 owned-block loop changed')
    start = source.index(header)
    end = source.rindex('        cluster.sync();')
    segment = source[start:end]
    segment = segment.replace(
        header,
        '        for (int block_wave = rank; block_wave < block_count; block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n            const bool quad = block_wave + 13 < block_count;\n            const int subgroup = quad ? (warp >> 3) : 0;\n            const int local_warp = quad ? (warp & 7) : warp;\n            const int local_warps = quad ? 8 : warps;\n            const int block = block_wave + subgroup * 4;',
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
    diagonal_marker = '            // Diagonal tile H_k A_kk H_k.\n            for (int row = local_warp; row < length; row += local_warps) {'
    diagonal_prefetch = '            {\n                #pragma unroll\n                for (int q = 0; q < (quad ? 4 : 1); ++q) {\n                    const int row = local_warp + q * local_warps;\n                    if (row < length && lane < length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &diagonal_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(support_start + row) * n\n                            + support_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n                }\n                asm volatile("cp.async.commit_group;");\n            }\n\n            // The neighboring cross tile is independent of the diagonal\n            // update.  Launch its copies now and consume them only after the\n            // diagonal math, hiding their long-scoreboard latency.\n            if (block + 1 < block_count) {\n                const int prefetch_next_start = support_start + bandwidth;\n                const int prefetch_next_length =\n                    min(bandwidth, n - prefetch_next_start);\n                #pragma unroll\n                for (int q = 0; q < (quad ? 4 : 1); ++q) {\n                    const int row = local_warp + q * local_warps;\n                    if (row < length && lane < prefetch_next_length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &upper_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(support_start + row) * n\n                            + prefetch_next_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n                    if (row < prefetch_next_length && lane < length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &lower_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(prefetch_next_start + row) * n\n                            + support_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n                }\n                asm volatile("cp.async.commit_group;");\n            }\n            if (block + 1 < block_count) {\n                asm volatile("cp.async.wait_group 1;" ::: "memory");\n            } else {\n                asm volatile("cp.async.wait_group 0;" ::: "memory");\n            }\n            __syncwarp();\n\n            // Diagonal tile H_k A_kk H_k.\n            for (int row = local_warp; row < length; row += local_warps) {'
    if segment.count(diagonal_marker) != 1:
        raise RuntimeError('E836 diagonal prefetch anchor changed')
    segment = segment.replace(diagonal_marker, diagonal_prefetch, 1)
    diagonal_projection = '                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j] * vectors[block][j];'
    diagonal_projection_staged = '                    const float tile_value =\n                        diagonal_tile[subgroup][row][j];\n                    dot += tile_value * vectors[block][j];'
    if segment.count(diagonal_projection) != 1:
        raise RuntimeError('E836 diagonal projection anchor changed')
    segment = segment.replace(diagonal_projection, diagonal_projection_staged, 1)
    diagonal_update = '                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j]\n                        -= w_row * vectors[block][j] + u_row * w_j;'
    diagonal_update_staged = '                    const float tile_value =\n                        diagonal_tile[subgroup][row][j];\n                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j]\n                        = tile_value\n                        - (w_row * vectors[block][j] + u_row * w_j);'
    if segment.count(diagonal_update) != 1:
        raise RuntimeError('E836 diagonal update anchor changed')
    segment = segment.replace(diagonal_update, diagonal_update_staged, 1)
    cross_marker = '            // Both projections of the neighboring off-diagonal tile.  Read\n            // upper and lower copies row-wise so every transaction coalesces.\n            for (int row = local_warp; row < length; row += local_warps) {'
    cross_prefetch = '            asm volatile(\n                "cp.async.wait_group 0;" ::: "memory");\n            __syncwarp();\n\n            // Both projections of the neighboring off-diagonal tile.  Read\n            // upper and lower copies row-wise so every transaction coalesces.\n            for (int row = local_warp; row < length; row += local_warps) {'
    if segment.count(cross_marker) != 1:
        raise RuntimeError('E836 cross prefetch anchor changed')
    segment = segment.replace(cross_marker, cross_prefetch, 1)
    upper_projection = '                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j] * vectors[block + 1][j];'
    upper_projection_staged = '                    const float tile_value =\n                        upper_tile[subgroup][row][j];\n                    dot += tile_value * vectors[block + 1][j];'
    if segment.count(upper_projection) != 1:
        raise RuntimeError('E836 upper projection anchor changed')
    segment = segment.replace(upper_projection, upper_projection_staged, 1)
    lower_projection = '                    dot += matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j] * vectors[block][j];'
    lower_projection_staged = '                    const float tile_value =\n                        lower_tile[subgroup][row][j];\n                    dot += tile_value * vectors[block][j];'
    if segment.count(lower_projection) != 1:
        raise RuntimeError('E836 lower projection anchor changed')
    segment = segment.replace(lower_projection, lower_projection_staged, 1)
    upper_update = '                    const float updated = matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j]\n                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]'
    upper_update_staged = '                    const float updated =\n                        upper_tile[subgroup][row][j]\n                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]'
    if segment.count(upper_update) != 1:
        raise RuntimeError('E836 upper update anchor changed')
    segment = segment.replace(upper_update, upper_update_staged, 1)
    lower_update = '                    const float updated = matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j]\n                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]'
    lower_update_staged = '                    const float updated =\n                        lower_tile[subgroup][row][j]\n                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]'
    if segment.count(lower_update) != 1:
        raise RuntimeError('E836 lower update anchor changed')
    segment = segment.replace(lower_update, lower_update_staged, 1)
    source = source[:start] + segment + source[end:]
    old_chain = '        // The first column of H_k is all that is needed to create the next\n        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.\n        for (int block = 1; block < block_count; ++block) {\n            const int previous_start = first_support + (block - 1) * bandwidth;\n            const int support_start = previous_start + bandwidth;\n            const int length = min(bandwidth, n - support_start);\n            for (int row = warp; row < length; row += warps) {\n                float dot = 0.0f;\n                for (int j = lane; j < bandwidth; j += 32) {\n                    const float h_column = (j == 0 ? 1.0f : 0.0f)\n                        - 2.0f * vectors[block - 1][j]\n                            * vectors[block - 1][0];\n                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + previous_start + j] * h_column;\n                }\n                dot = warp_sum(dot);\n                if (lane == 0) vectors[block][row] = dot;\n            }\n            __syncthreads();\n            if (warp == 0) {\n                const int i0 = lane;\n                const int i1 = lane + 32;\n                float x0 = i0 < length ? vectors[block][i0] : 0.0f;\n                float x1 = i1 < length ? vectors[block][i1] : 0.0f;\n                float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                    ? rsqrtf(norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);\n                x0 *= inverse_norm;\n                x1 *= inverse_norm;\n                vectors[block][i0] = x0;\n                vectors[block][i1] = x1;\n                const long long destination = reflector_base\n                    + ((long long)output_column * max_blocks + block)\n                        * storage_band;\n                reflectors[destination + i0] = x0;\n                reflectors[destination + i1] = x1;\n            }\n            __syncthreads();\n        }\n'
    new_chain = '        // The first column of H_k is all that is needed to create the next\n        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.  Stage block 1, then\n        // overlap every following tile with the current reflector reduction.\n        if (block_count > 1) {\n            const int support_start = first_support + bandwidth;\n            const int length = min(bandwidth, n - support_start);\n            {\n                const int load_row = (warp << 1) + (lane >> 4);\n                const int load_col = lane & 15;\n                if (load_row < length) {\n                    const int dst0 = __cvta_generic_to_shared(\n                        &chain_tile[1][load_row][load_col]);\n                    const int dst1 = __cvta_generic_to_shared(\n                        &chain_tile[1][load_row][load_col + 16]);\n                    const float* src = matrices + matrix_base\n                        + (long long)(support_start + load_row) * n\n                        + first_support + load_col;\n                    asm volatile(\n                        "cp.async.ca.shared.global [%0], [%1], 4;"\n                        :: "r"(dst0), "l"(src));\n                    asm volatile(\n                        "cp.async.ca.shared.global [%0], [%1], 4;"\n                        :: "r"(dst1), "l"(src + 16));\n                }\n            }\n            asm volatile("cp.async.commit_group;");\n        }\n        for (int block = 1; block < block_count; ++block) {\n            const int previous_start = first_support + (block - 1) * bandwidth;\n            const int support_start = previous_start + bandwidth;\n            const int length = min(bandwidth, n - support_start);\n            if (block + 1 < block_count) {\n                const int next_previous = first_support + block * bandwidth;\n                const int next_support = next_previous + bandwidth;\n                const int next_length = min(bandwidth, n - next_support);\n                {\n                    const int load_row = (warp << 1) + (lane >> 4);\n                    const int load_col = lane & 15;\n                    if (load_row < next_length) {\n                        const int dst0 = __cvta_generic_to_shared(\n                            &chain_tile[(block + 1) & 1][load_row][load_col]);\n                        const int dst1 = __cvta_generic_to_shared(\n                            &chain_tile[(block + 1) & 1][load_row][load_col + 16]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(next_support + load_row) * n\n                            + next_previous + load_col;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst0), "l"(src));\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst1), "l"(src + 16));\n                    }\n                }\n                asm volatile("cp.async.commit_group;");\n                asm volatile("cp.async.wait_group 1;" ::: "memory");\n            } else {\n                asm volatile("cp.async.wait_group 0;" ::: "memory");\n            }\n            __syncwarp();\n            {\n                const int half_lane = lane & 15;\n                const int row = (warp << 1) + (lane >> 4);\n                if (row < length) {\n                    const int j0 = half_lane;\n                    const int j1 = half_lane + 16;\n                    const float v0 = vectors[block - 1][0];\n                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)\n                        - 2.0f * vectors[block - 1][j0] * v0;\n                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;\n                    const float term0 = __fmul_rn(\n                        chain_tile[block & 1][row][j0], h0);\n                    const float term1 = __fmul_rn(\n                        chain_tile[block & 1][row][j1], h1);\n                    float dot = __fadd_rn(term0, term1);\n                    const unsigned mask = lane < 16\n                        ? 0x0000ffffu : 0xffff0000u;\n                    dot += __shfl_down_sync(mask, dot, 8, 16);\n                    dot += __shfl_down_sync(mask, dot, 4, 16);\n                    dot += __shfl_down_sync(mask, dot, 2, 16);\n                    dot += __shfl_down_sync(mask, dot, 1, 16);\n                    if (half_lane == 0) vectors[block][row] = dot;\n                }\n            }\n            __syncthreads();\n            if (warp == 0) {\n                const int i0 = lane;\n                const int i1 = lane + 32;\n                float x0 = i0 < length ? vectors[block][i0] : 0.0f;\n                float x1 = i1 < length ? vectors[block][i1] : 0.0f;\n                float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                    ? rsqrtf(norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);\n                x0 *= inverse_norm;\n                x1 *= inverse_norm;\n                vectors[block][i0] = x0;\n                vectors[block][i1] = x1;\n                const long long destination = reflector_base\n                    + ((long long)output_column * max_blocks + block)\n                        * storage_band;\n                reflectors[destination + i0] = x0;\n                reflectors[destination + i1] = x1;\n            }\n            __syncthreads();\n        }\n'
    if source.count(old_chain) != 1:
        raise RuntimeError('E843 reflector-chain anchor changed')
    source = source.replace(old_chain, new_chain, 1)
    source = _e1055_apply_b32_diamond(source)
    chain_shared = '    __shared__ float chain_tile[2][32][32];'
    if source.count(chain_shared) != 1:
        raise RuntimeError('B32 hoisted h-column shared anchor changed')
    source = source.replace(chain_shared, chain_shared + '\n    __shared__ float chain_h[32];', 1)
    initial_vector = '            vectors[0][i0] = x0;\n            vectors[0][i1] = x1;'
    initial_h = (
        initial_vector
        + '\n            const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);\n            chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)\n                - 2.0f * x0 * h_v0;'
    )
    if source.count(initial_vector) != 2:
        raise RuntimeError('B32 initial hoisted h-column anchor changed')
    source = source.replace(initial_vector, initial_h)
    following_vector = (
        '                vectors[block][i0] = x0;\n                vectors[block][i1] = x1;'
    )
    following_h = (
        following_vector
        + '\n                const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);\n                chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)\n                    - 2.0f * x0 * h_v0;'
    )
    if source.count(following_vector) != 2:
        raise RuntimeError('B32 following hoisted h-column anchor changed')
    source = source.replace(following_vector, following_h)
    repeated_h = '                    const float v0 = vectors[block - 1][0];\n                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)\n                        - 2.0f * vectors[block - 1][j0] * v0;\n                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;'
    hoisted_h = '                    const float h0 = chain_h[j0];\n                    const float h1 = chain_h[j1];'
    if source.count(repeated_h) != 2:
        raise RuntimeError('B32 repeated h-column anchor changed')
    source = source.replace(repeated_h, hoisted_h)
    chain_marker = '        // Generate v_0 directly from the target band column.'
    half_barrier = 'if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");'
    cursor = 0
    for expected_barriers in (3, 4):
        chain_start = source.find(chain_marker, cursor)
        chain_end = source.find('        cluster.sync();', chain_start)
        if chain_start < 0 or chain_end < 0:
            raise RuntimeError('B32 half-CTA chain section changed')
        chain_section = source[chain_start:chain_end]
        if chain_section.count('__syncthreads();') != expected_barriers:
            raise RuntimeError('B32 half-CTA barrier count changed')
        chain_section = chain_section.replace('__syncthreads();', half_barrier)
        source = source[:chain_start] + chain_section + source[chain_end:]
        cursor = chain_start + len(chain_section)
    if source.count(half_barrier) != 7:
        raise RuntimeError('B32 half-CTA barrier rewrite changed')
    return source


_E1208_B32_MAIN_NAME = 'e1208_b32_lower_main'
_E1208_B32_TAIL_NAME = 'e1208_b32_production_tail'
_E1208_B32_BOUNDARY = 958


def _e1661_b32_prefix_overlap_source(source: str):
    prefix_begin = source.index('        // Only rank 0 owns the prefix row/column.\n')
    prefix_end_marker = '        const int full_groups = (block_count - 1) >> 2;'
    prefix_end = source.index(prefix_end_marker, prefix_begin)
    prefix = source[prefix_begin:prefix_end]
    old_owner = '        if (rank == 0 && warp == 0) {'
    if prefix.count(old_owner) != 1 or not prefix.endswith('        __syncthreads();\n\n'):
        raise RuntimeError('B32 prefix overlap anchor changed')
    prefix = prefix.replace(
        '        // Only rank 0 owns the prefix row/column.\n',
        '        // Prefix update overlaps the following reflector producer.\n',
        1,
    ).replace(
        old_owner,
        '        if (rank == 0 && warp == 16) {\n            if (lane == 0) {\n                while (atomicAdd((int*)&prefix_ready, 0) < epoch + 1)\n                    __nanosleep(64);\n            }\n            __syncwarp();',
        1,
    )
    prefix = prefix[: -len('        __syncthreads();\n\n')]
    ready = '    __shared__ volatile int ready[32];\n    volatile int* ready0'
    ready_new = '    __shared__ volatile int ready[32];\n    __shared__ volatile int prefix_ready;\n    volatile int* ready0'
    initialize = '    if (tid < 32) ready[tid] = 0;\n    cluster.sync();'
    initialize_new = '    if (tid < 32) ready[tid] = 0;\n    if (tid == 0) prefix_ready = 0;\n    cluster.sync();'
    if source.count(ready) != 1 or source.count(initialize) != 1:
        raise RuntimeError('B32 prefix readiness anchor changed')
    source = source.replace(ready, ready_new, 1).replace(initialize, initialize_new, 1)
    marker = '        // Generate v_0 directly from the target band column.\n'
    chain = '        // The first column of H_k is all that is needed to create the next\n'
    publish_anchor = (
        '            chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)\n                - 2.0f * x0 * h_v0;'
    )
    publish = (
        publish_anchor
        + '\n            if (rank == 0 && lane == 0) {\n                __threadfence_block();\n                atomicExch((int*)&prefix_ready, epoch + 1);\n            }'
    )
    barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    cursor = 0
    for _ in range(2):
        begin = source.find(marker, cursor)
        end = source.find(chain, begin)
        if begin < 0 or end < 0:
            raise RuntimeError('B32 v0 overlap section changed')
        section = source[begin:end]
        if section.count(publish_anchor) != 1 or section.count(barrier) != 1:
            raise RuntimeError('B32 v0 publication anchor changed')
        section = section.replace(publish_anchor, publish, 1).replace(barrier, prefix + barrier, 1)
        source = source[:begin] + section + source[end:]
        cursor = begin + len(section) + len(chain)
    if source.find(marker, cursor) >= 0:
        raise RuntimeError('B32 unexpected v0 overlap section')
    prefix_begin = source.index('        // Only rank 0 owns the prefix row/column.\n')
    prefix_end = source.index(prefix_end_marker, prefix_begin)
    return (
        source[:prefix_begin]
        + '        // Prefix update completed concurrently in rank0 warp16.\n'
        + source[prefix_end:]
    )


def _e1669_b32_dedicated_producer_quad_source(source: str):
    declaration = '    __shared__ volatile int ready[32];\n    __shared__ volatile int prefix_ready;\n    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(\n        (int*)ready, 0);\n    if (tid < 32) ready[tid] = 0;\n    if (tid == 0) prefix_ready = 0;\n    cluster.sync();\n'
    replacement = '    __shared__ volatile int ready[32];\n    __shared__ volatile int produced[32];\n    __shared__ volatile int prefix_ready;\n    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(\n        (int*)ready, 0);\n    volatile int* produced0 = (volatile int*)cluster.map_shared_rank(\n        (int*)produced, 0);\n    float* vectors0 = cluster.map_shared_rank(&vectors[0][0], 0);\n    if (tid < 32) {\n        ready[tid] = 0;\n        produced[tid] = 0;\n    }\n    if (tid == 0) prefix_ready = 0;\n    cluster.sync();\n'
    if source.count(declaration) != 1:
        raise RuntimeError('E1669 shared publication anchor changed')
    source = source.replace(declaration, replacement, 1)
    begin = source.index('        } else {\n            if (rank == 0) {')
    end_marker = '\n        // Prefix update completed concurrently in rank0 warp16.'
    end = source.index(end_marker, begin)
    producer = source[begin:end]
    barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    first_publish = barrier + '        if (tid == 0) atomicExch((int*)&produced0[0], epoch + 1);\n'
    if producer.count(barrier) != 4:
        raise RuntimeError(f"E1669 producer barrier count {producer.count(barrier)}")
    producer = producer.replace(barrier, first_publish, 1)
    tail = '            }\n            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n        }\n\n            }\n            cluster.sync();\n            for (int index = tid; index < block_count * storage_band;\n                 index += blockDim.x) {\n                const int block = index / storage_band;\n                const int item = index - block * storage_band;\n                vectors[block][item] = reflectors[\n                    reflector_base\n                    + ((long long)output_column * max_blocks + block)\n                        * storage_band + item];\n            }\n            __syncthreads();\n        }\n'
    tail_new = '            }\n            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n            if (tid == 0)\n                atomicExch((int*)&produced0[block], epoch + 1);\n        }\n\n            __syncthreads();\n\n            }\n        }\n'
    if producer.count(tail) != 1:
        raise RuntimeError('E1669 producer tail changed')
    producer = producer.replace(tail, tail_new, 1)
    source = source[:begin] + producer + source[end:]
    phase_start = source.index('        for (int phase = 0; phase < 6; ++phase)')
    anchor = '            const int support_start = first_support + block * bandwidth;\n            const int length = min(bandwidth, n - support_start);\n\n            {\n'
    location = source.find(anchor, phase_start)
    if location < 0 or source.find(anchor, location + 1) >= 0:
        raise RuntimeError('E1669 phase staging anchor changed')
    staged = '            const int support_start = first_support + block * bandwidth;\n            const int length = min(bandwidth, n - support_start);\n\n            if (diamond_second) {\n                const bool load_next = block + 1 < block_count\n                    && (strided || !quad || subgroup == 3);\n                const int required = load_next ? block + 1 : block;\n                if (local_warp == 0 && lane == 0) {\n                    while (atomicAdd((int*)&produced0[required], 0)\n                           < epoch + 1)\n                        __nanosleep(64);\n                }\n                __syncthreads();\n                for (int item = local_warp * 32 + lane;\n                     item < storage_band;\n                     item += local_warps * 32) {\n                    vectors[block][item] =\n                        vectors0[block * storage_band + item];\n                    if (load_next)\n                        vectors[block + 1][item] =\n                            vectors0[(block + 1) * storage_band + item];\n                }\n                __syncthreads();\n            }\n\n            {\n'
    source = source[:location] + source[location:].replace(anchor, staged, 1)
    mapping_end = '            if (!active) continue;\n            const int subgroup =\n'
    mapping_new = '            if (diamond_second) {\n                active = false;\n                quad = false;\n                pair = false;\n                strided = false;\n                if (rank > 0) {\n                    const int full_quads = (block_count - 1) >> 2;\n                    const int quad_phases = (full_quads + 2) / 3;\n                    const int group = phase * 3 + rank - 1;\n                    if (phase < quad_phases && group < full_quads) {\n                        active = true;\n                        quad = true;\n                        block_base = group << 2;\n                    } else if (phase >= quad_phases) {\n                        const int item = (phase - quad_phases) * 3 + rank - 1;\n                        const int remainder = block_count - (full_quads << 2);\n                        active = item < remainder;\n                        block_base = (full_quads << 2) + item;\n                    }\n                }\n            }\n            if (!active) continue;\n            const int subgroup =\n'
    if source.count(mapping_end) != 1:
        raise RuntimeError('E1669 schedule override anchor changed')
    source = source.replace(mapping_end, mapping_new, 1)
    waits = (
        (
            '                if (tid == 0) {\n                    while (atomicAdd((int*)&ready0[1], 0) < epoch)\n                        __nanosleep(64);\n                }\n                __syncthreads();',
            '                if (tid == 0) {\n                    while (atomicAdd((int*)&ready0[1], 0) < epoch)\n                        __nanosleep(64);\n                }\n                if (warp == 0)\n                    asm volatile("fence.acquire.gpu;" ::: "memory");\n                __syncthreads();',
        ),
        (
            '            if (tid == 0) {\n                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)\n                    __nanosleep(64);\n            }\n            if (warp < 16)',
            '            if (tid == 0) {\n                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)\n                    __nanosleep(64);\n            }\n            if (warp < 16)\n                asm volatile("fence.acquire.gpu;" ::: "memory");\n            if (warp < 16)',
        ),
        (
            '                if (local_warp == 0 && lane == 0) {\n                    while (atomicAdd((int*)&produced0[required], 0)\n                           < epoch + 1)\n                        __nanosleep(64);\n                }\n                __syncthreads();',
            '                if (local_warp == 0 && lane == 0) {\n                    while (atomicAdd((int*)&produced0[required], 0)\n                           < epoch + 1)\n                        __nanosleep(64);\n                }\n                if (local_warp < 2)\n                    asm volatile("fence.acquire.cluster;" ::: "memory");\n                __syncthreads();',
        ),
    )
    for old, new in waits:
        if source.count(old) != 1:
            raise RuntimeError('E1669 acquire-fence anchor changed')
        source = source.replace(old, new, 1)
    return source


def _e1677_b32_selected_barrier_source(source: str):
    transforms = (
        (
            '            }\n            __syncthreads();\n\n            if (block + 1 >= block_count) {',
            '            }\n\n            if (block + 1 >= block_count) {',
        ),
        (
            '                    if (local_warp == 0 && lane == 0)\n                        atomicExch((int*)&ready0[block], epoch + 1);\n                    __syncthreads();\n                }\n                continue;',
            '                    if (local_warp == 0 && lane == 0)\n                        atomicExch((int*)&ready0[block], epoch + 1);\n                }\n                continue;',
        ),
        (
            '                if (local_warp == 0 && lane == 0)\n                    atomicExch((int*)&ready0[block], epoch + 1);\n                __syncthreads();\n            }\n        }\n        if (!diamond_first)',
            '                if (local_warp == 0 && lane == 0)\n                    atomicExch((int*)&ready0[block], epoch + 1);\n            }\n        }\n        if (!diamond_first)',
        ),
    )
    for old, new in transforms:
        if source.count(old) != 1:
            raise RuntimeError('E1677 barrier-prune anchor changed')
        source = source.replace(old, new, 1)
    return source


def _e1208_b32_main_source():
    source = _e549_band32_n1024_cluster4_source().replace(
        _E549_BAND32_N1024_CLUSTER4_NAME, _E1208_B32_MAIN_NAME, 1
    )
    source = (
        source.replace(
            '    __shared__ float diagonal_tile[4][32][32];',
            '    __shared__ float diagonal_tile[4][32][33];',
            1,
        )
        .replace(
            '    __shared__ float lower_tile[4][32][32];',
            '    __shared__ float lower_tile[4][32][33];',
            1,
        )
        .replace('    __shared__ float upper_tile[4][32][32];\n', '', 1)
    )
    old = 'for (int output_column = 0; output_column < n - 2; ++output_column)'
    source = source.replace(
        old,
        f"for (int output_column = 0; output_column < {_E1208_B32_BOUNDARY}; ++output_column)",
        1,
    )
    predicate = '            && block_count >= 3;'
    source = source.replace(
        predicate,
        predicate[:-1] + f"\n            && output_column + 1 < {_E1208_B32_BOUNDARY};",
        1,
    )
    upper_copy = '                    if (row < length && lane < prefetch_next_length) {\n                        const int dst = __cvta_generic_to_shared(\n                            &upper_tile[subgroup][row][lane]);\n                        const float* src = matrices + matrix_base\n                            + (long long)(support_start + row) * n\n                            + prefetch_next_start + lane;\n                        asm volatile(\n                            "cp.async.ca.shared.global [%0], [%1], 4;"\n                            :: "r"(dst), "l"(src));\n                    }\n'
    source = source.replace(upper_copy, '', 1)
    first_wait = '            if (block + 1 < block_count) {\n                asm volatile("cp.async.wait_group 1;" ::: "memory");\n            } else {\n                asm volatile("cp.async.wait_group 0;" ::: "memory");\n            }\n            __syncwarp();\n\n            // Diagonal tile H_k A_kk H_k.'
    first_publish = first_wait.replace('            __syncwarp();', '            __syncthreads();')
    source = source.replace(first_wait, first_publish, 1)
    cross_wait = '            asm volatile(\n                "cp.async.wait_group 0;" ::: "memory");\n            __syncwarp();\n\n            // Both projections of the neighboring off-diagonal tile.'
    cross_publish = cross_wait.replace('            __syncwarp();', '            __syncthreads();')
    if source.count(cross_wait) != 1:
        raise RuntimeError('E1208 lower cross publish anchor changed')
    source = source.replace(cross_wait, cross_publish, 1)
    diagonal = 'diagonal_tile[subgroup][row][j]'
    source = source.replace(
        diagonal, 'diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row]'
    )
    prefix = '            for (int j = lane; j < first_length; j += 32) {\n                dot += matrices[matrix_base + (long long)prefix_row * n\n                                + first_support + j] * vectors[0][j];\n            }\n            dot = warp_sum(dot);\n            dot = __shfl_sync(0xffffffffu, dot, 0);\n            for (int j = lane; j < first_length; j += 32) {\n                const float updated = matrices[\n                    matrix_base + (long long)prefix_row * n\n                    + first_support + j] - 2.0f * dot * vectors[0][j];\n                matrices[matrix_base + (long long)prefix_row * n\n                         + first_support + j] = updated;\n                matrices[matrix_base + (long long)(first_support + j) * n\n                         + prefix_row] = updated;\n            }'
    lower_prefix = '            for (int j = lane; j < first_length; j += 32) {\n                dot += matrices[matrix_base\n                                + (long long)(first_support + j) * n\n                                + prefix_row] * vectors[0][j];\n            }\n            dot = warp_sum(dot);\n            dot = __shfl_sync(0xffffffffu, dot, 0);\n            for (int j = lane; j < first_length; j += 32) {\n                const long long lower = matrix_base\n                    + (long long)(first_support + j) * n + prefix_row;\n                matrices[lower] -= 2.0f * dot * vectors[0][j];\n            }'
    source = source.replace(prefix, lower_prefix, 1)
    source = source.replace('upper_tile[subgroup][row][j]', 'lower_tile[subgroup][j][row]', 1)
    upper_update = '            for (int row = local_warp; row < length; row += local_warps) {\n                for (int j = lane; j < next_length; j += 32) {\n                    const float updated =\n                        upper_tile[subgroup][row][j]\n                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]\n                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]\n                        + 4.0f * vectors[block][row] * cross_scalar\n                            * vectors[block + 1][j];\n                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j] = updated;\n                }\n            }\n'
    source = source.replace(upper_update, '', 1)
    tail_upper = '                            matrices[matrix_base\n                                + (long long)(support_start + j) * n\n                                + tail_start] = updated;\n'
    source = source.replace(tail_upper, '', 1)
    if 'upper_tile' in source or source.count(diagonal) != 0:
        raise RuntimeError('E1208 lower-main source rewrite changed')
    source = _e1677_b32_selected_barrier_source(
        _e1669_b32_dedicated_producer_quad_source(_e1661_b32_prefix_overlap_source(source))
    )
    initial_old = '            float norm2 = warp_sum(x0 * x0 + x1 * x1);\n            float alpha = lane == 0\n                ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n            alpha = __shfl_sync(0xffffffffu, alpha, 0);\n            if (lane == 0) x0 -= alpha;\n            norm2 = warp_sum(x0 * x0 + x1 * x1);\n            float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                ? rsqrtf(norm2) : 0.0f;\n            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    initial_new = '            const float norm2 = warp_sum(x0 * x0 + x1 * x1);\n            const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;\n            float alpha = lane == 0\n                ? (x0 >= 0.0f ? -norm : norm) : 0.0f;\n            const float reflector_norm2 = lane == 0\n                ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;\n            alpha = __shfl_sync(0xffffffffu, alpha, 0);\n            if (lane == 0) x0 -= alpha;\n            float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f\n                ? rsqrtf(reflector_norm2) : 0.0f;\n            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    following_old = '                float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                    ? rsqrtf(norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    following_new = '                const float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -norm : norm) : 0.0f;\n                const float reflector_norm2 = lane == 0\n                    ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f\n                    ? rsqrtf(reflector_norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'
    if source.count(initial_old) != 2 or source.count(following_old) != 2:
        raise RuntimeError('E1712 B32 analytic-norm anchor changed')
    return source.replace(initial_old, initial_new).replace(following_old, following_new)


_e1828_b32_main_base_source = _e1208_b32_main_source


def _e1828_b32_dual_warp_source(source: str):
    pointers = '    volatile int* produced0 = (volatile int*)cluster.map_shared_rank(\n        (int*)produced, 0);\n    float* vectors0 = cluster.map_shared_rank(&vectors[0][0], 0);\n'
    pointers_new = (
        pointers
        + '    volatile int* produced1 = (volatile int*)cluster.map_shared_rank(\n        (int*)produced, 1);\n    float* vectors1 = cluster.map_shared_rank(&vectors[0][0], 1);\n'
    )
    if source.count(pointers) != 1:
        raise RuntimeError('E1828 pointer anchor changed')
    source = source.replace(pointers, pointers_new, 1)
    vectors_decl = '    __shared__ float vectors[max_blocks][storage_band];\n'
    if source.count(vectors_decl) != 1:
        raise RuntimeError('E1828 helper-vector anchor changed')
    source = source.replace(
        vectors_decl,
        vectors_decl + '    __shared__ float helper_vectors[max_blocks][storage_band];\n',
        1,
    )
    loop = f"    for (int output_column = 0; output_column < {_E1208_B32_BOUNDARY}; ++output_column) {{\n        const int remaining = n - output_column - 2;\n"
    loop_new = f"""    for (int local_step = 0; ; ++local_step) {{
        const int producer_column = rank < 2
            ? rank + 2 * local_step : -1;
        int output_column = rank < 2 ? producer_column : local_step;
        if ((rank < 2 && producer_column > {_E1208_B32_BOUNDARY})
            || (rank >= 2 && output_column >= {_E1208_B32_BOUNDARY})) break;
        const bool producer_active =
            rank < 2 && producer_column < {_E1208_B32_BOUNDARY};
        bool consumer_active = rank >= 2;
        volatile int* produced_owner = (output_column & 1)
            ? produced1 : produced0;
        float* vectors_owner = (output_column & 1) ? vectors1 : vectors0;
        int remaining = n - output_column - 2;
"""
    if source.count(loop) != 1:
        raise RuntimeError('E1828 loop anchor changed')
    source = source.replace(loop, loop_new, 1)
    dimensions = '        const int block_count = (remaining + bandwidth - 1) / bandwidth;\n        const int first_support = output_column + 1;'
    if source.count(dimensions) != 1:
        raise RuntimeError('E1828 dimension anchor changed')
    source = source.replace(
        dimensions,
        '        int block_count = (remaining + bandwidth - 1) / bandwidth;\n        int first_support = output_column + 1;',
        1,
    )
    predicates = f"""        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 3
            && output_column + 1 < {_E1208_B32_BOUNDARY};
        const int previous_blocks =
            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;
        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 3;
        const int epoch = output_column;
"""
    predicates_new = '        bool diamond_first = true;\n        int previous_blocks =\n            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;\n        bool diamond_second = true;\n        int epoch = output_column;\n'
    if source.count(predicates) != 1:
        raise RuntimeError('E1828 predicate anchor changed')
    source = source.replace(predicates, predicates_new, 1)
    dedicated = '        } else {\n            if (rank == 0) {'
    if source.count(dedicated) != 1:
        raise RuntimeError('E1828 producer anchor changed')
    source = source.replace(dedicated, '        } else {\n            if (producer_active) {', 1)
    source = (
        source.replace('if (rank == 0 && warp == 16)', 'if (rank < 2 && warp == 15)')
        .replace('if (rank == 0 && lane == 0)', 'if (rank < 2 && lane == 0)')
        .replace('if (rank == 0) {', 'if (rank < 2) {')
        .replace('produced0[', 'produced_owner[')
        .replace('vectors0[', 'vectors_owner[')
    )
    producer_begin = source.index('        } else {\n            if (producer_active) {')
    producer_end = source.index(
        '\n        // Prefix update completed concurrently in rank0 warp16.', producer_begin
    )
    producer = source[producer_begin:producer_end]
    producer = producer.replace(
        '                __syncthreads();',
        '                if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");',
    ).replace(
        '            __syncthreads();',
        '            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");',
    )
    source = source[:producer_begin] + producer + source[producer_end:]
    handoff = '        // Prefix update completed concurrently in rank0 warp16.\n'
    handoff_new = '        // Warps16--31 update the preceding column while warps0--15\n        // produce the current odd/even column.\n        if (rank < 2 && warp >= 16) {\n            output_column = producer_column - 1;\n            consumer_active = output_column >= 0;\n            produced_owner = (output_column & 1) ? produced1 : produced0;\n            vectors_owner = (output_column & 1) ? vectors1 : vectors0;\n            remaining = n - output_column - 2;\n            block_count = (remaining + bandwidth - 1) / bandwidth;\n            first_support = output_column + 1;\n            previous_blocks =\n                (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;\n            diamond_first = true;\n            diamond_second = true;\n            epoch = output_column;\n        }\n\n        // Prefix update completed concurrently in the producing CTA.\n'
    if source.count(handoff) != 1:
        raise RuntimeError('E1828 handoff anchor changed')
    source = source.replace(handoff, handoff_new, 1)
    mapping = '                if (rank > 0) {\n                    const int full_quads = (block_count - 1) >> 2;\n                    const int quad_phases = (full_quads + 2) / 3;\n                    const int group = phase * 3 + rank - 1;\n                    if (phase < quad_phases && group < full_quads) {\n                        active = true;\n                        quad = true;\n                        block_base = group << 2;\n                    } else if (phase >= quad_phases) {\n                        const int item = (phase - quad_phases) * 3 + rank - 1;\n                        const int remainder = block_count - (full_quads << 2);\n                        active = item < remainder;\n                        block_base = (full_quads << 2) + item;\n                    }\n                }\n'
    mapping_new = '                if (consumer_active && (rank >= 2 || warp >= 16)) {\n                    const int full_quads = (block_count - 1) >> 2;\n                    const int consumer_slot = rank >= 2 ? rank - 1 : 0;\n                    const int quad_phases = (full_quads + 2) / 3;\n                    const int group = phase * 3 + consumer_slot;\n                    if (phase < quad_phases && group < full_quads) {\n                        active = true;\n                        quad = true;\n                        block_base = group << 2;\n                    } else if (phase >= quad_phases) {\n                        const int item =\n                            (phase - quad_phases) * 3 + consumer_slot;\n                        const int remainder = block_count - (full_quads << 2);\n                        active = item < remainder;\n                        block_base = (full_quads << 2) + item;\n                    }\n                }\n'
    if source.count(mapping) != 1:
        raise RuntimeError('E1828 consumer-map anchor changed')
    source = source.replace(mapping, mapping_new, 1)
    subgroup = '            const int subgroup =\n                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);\n            const int local_warp =\n                quad ? (warp & 7) : (pair ? (warp & 15) : warp);\n            const int local_warps = quad ? 8 : (pair ? 16 : warps);\n            const int tile_copies = quad ? 4 : (pair ? 2 : 1);\n'
    subgroup_new = '            const bool helper = rank < 2;\n            const bool helper_quad = helper && quad;\n            const int subgroup = helper_quad\n                ? ((warp - 16) >> 2)\n                : (helper ? 0\n                    : (quad ? (warp >> 3) : (pair ? (warp >> 4) : 0)));\n            const int local_warp = helper_quad\n                ? ((warp - 16) & 3)\n                : (helper ? warp - 16\n                    : (quad ? (warp & 7) : (pair ? (warp & 15) : warp)));\n            const int local_warps = helper_quad\n                ? 4 : (helper ? 16 : (quad ? 8 : (pair ? 16 : warps)));\n            const int tile_copies = helper_quad\n                ? 8 : (helper ? 2 : (quad ? 4 : (pair ? 2 : 1)));\n'
    if source.count(subgroup) != 1:
        raise RuntimeError('E1828 subgroup anchor changed')
    source = source.replace(subgroup, subgroup_new, 1)
    phase_anchor = '        for (int phase = 0; phase < 6; ++phase)'
    phase_pointer = '        float (*consumer_vectors)[storage_band] =\n            rank < 2 ? helper_vectors : vectors;\n        for (int phase = 0; phase < 6; ++phase)'
    if source.count(phase_anchor) != 1:
        raise RuntimeError('E1828 consumer-vector anchor changed')
    source = source.replace(phase_anchor, phase_pointer, 1)
    phase_begin = source.index(phase_pointer)
    phase_end = source.index('        if (!diamond_first) cluster.sync();', phase_begin)
    phase = (
        source[phase_begin:phase_end]
        .replace('vectors[', 'consumer_vectors[')
        .replace(
            '            __syncthreads();',
            '            if (rank < 2)\n                asm volatile("bar.sync 2, 512;" ::: "memory");\n            else\n                __syncthreads();',
        )
    )
    source = source[:phase_begin] + phase + source[phase_end:]
    finish = '        if (!diamond_first) cluster.sync();\n    }\n}\n'
    if source.count(finish) != 1:
        raise RuntimeError('E1828 final anchor changed')
    return source.replace(
        finish, '        if (!diamond_first) cluster.sync();\n    }\n    cluster.sync();\n}\n', 1
    )


def _e1208_b32_main_source():
    return _e1828_b32_dual_warp_source(_e1828_b32_main_base_source())


def _e1208_b32_tail_source():
    source = _e549_band32_n1024_cluster4_source().replace(
        _E549_BAND32_N1024_CLUSTER4_NAME, _E1208_B32_TAIL_NAME, 1
    )
    old = 'for (int output_column = 0; output_column < n - 2; ++output_column)'
    source = source.replace(
        old,
        f"for (int output_column = {_E1208_B32_BOUNDARY}; output_column < n - 2; ++output_column)",
        1,
    )
    source = source.replace(
        '            output_column > 0', f"            output_column > {_E1208_B32_BOUNDARY}", 1
    )
    return _e1661_b32_prefix_overlap_source(source)


_e1831_b32_main_base_source = _e1208_b32_main_source
_e1831_b32_tail_base_source = _e1208_b32_tail_source


def _e1831_add_ready_argument(source: str):
    old = '    float* __restrict__ matrices,\n    float* __restrict__ reflectors\n) {'
    new = '    float* __restrict__ matrices,\n    float* __restrict__ reflectors,\n    int* __restrict__ matrix_ready\n) {'
    if source.count(old) != 1:
        raise RuntimeError('E1831 signature anchor changed')
    return source.replace(old, new, 1)


def _e1208_b32_main_source():
    source = _e1831_add_ready_argument(_e1831_b32_main_base_source())
    end = '    cluster.sync();\n}\n'
    replacement = '    __threadfence();\n    cluster.sync();\n    if (rank == 0 && tid == 0) {\n        atomicExch(matrix_ready + batch, 1);\n    }\n    cluster.sync();\n    if (tid == 0)\n        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n}\n'
    if source.count(end) != 1:
        raise RuntimeError('E1831 main completion anchor changed')
    return source.replace(end, replacement, 1)


_e1950_b32_main_base_source = _e1208_b32_main_source


def _e2008_redundant_b32_scalar_source(source: str, sync: str, vectors: str):
    diagonal_old = f"""            {sync}
            if (local_warp == 0) {{
                float projection = 0.0f;
                if (lane < length) {{
                    projection += {vectors}[block][lane]
                        * right_projection[subgroup][lane];
                }}
                if (lane + 32 < length) {{
                    projection += {vectors}[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }}
                projection = warp_sum(projection);
                if (lane == 0) scalar[subgroup] = projection;
            }}
            {sync}
            const float diagonal_scalar = scalar[subgroup];"""
    diagonal_new = f"""            {sync}
            float diagonal_scalar = 0.0f;
            if (lane < length) {{
                diagonal_scalar += {vectors}[block][lane]
                    * right_projection[subgroup][lane];
            }}
            if (lane + 32 < length) {{
                diagonal_scalar += {vectors}[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }}
            diagonal_scalar = warp_sum(diagonal_scalar);
            diagonal_scalar = __shfl_sync(
                0xffffffffu, diagonal_scalar, 0);"""
    cross_old = f"""            {sync}
            if (local_warp == 0) {{
                float cross = 0.0f;
                if (lane < length) {{
                    cross += {vectors}[block][lane] * right_projection[subgroup][lane];
                }}
                if (lane + 32 < length) {{
                    cross += {vectors}[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }}
                cross = warp_sum(cross);
                if (lane == 0) scalar[subgroup] = cross;
            }}
            {sync}
            const float cross_scalar = scalar[subgroup];"""
    cross_new = f"""            {sync}
            float cross_scalar = 0.0f;
            if (lane < length) {{
                cross_scalar += {vectors}[block][lane]
                    * right_projection[subgroup][lane];
            }}
            if (lane + 32 < length) {{
                cross_scalar += {vectors}[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }}
            cross_scalar = warp_sum(cross_scalar);
            cross_scalar = __shfl_sync(0xffffffffu, cross_scalar, 0);"""
    for old, new, label in (
        (diagonal_old, diagonal_new, 'diagonal'),
        (cross_old, cross_new, 'cross'),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"E2008 B32 {label} scalar anchor changed")
        source = source.replace(old, new, 1)
    return source


def _e1208_b32_main_source():
    source = _e1950_b32_main_base_source()
    marker = 'extern "C" __global__ __cluster_dims__(4, 1, 1)'
    helper = 'static __device__ __forceinline__ void e1950_phase_sync(\n    bool helper, bool quad, int subgroup) {\n  const int barrier = quad ? 3 + subgroup : (helper ? 2 : 0);\n  const int arrivals = quad ? (helper ? 128 : 256)\n                            : (helper ? 512 : 1024);\n  asm volatile("bar.sync %0, %1;"\n      :: "r"(barrier), "r"(arrivals) : "memory");\n}\n\n'
    if source.count(marker) != 1:
        raise RuntimeError('E1950 B32 kernel marker changed')
    source = source.replace(marker, helper + marker, 1)
    phase_begin = source.index('        for (int phase = 0; phase < 6; ++phase)')
    phase_end = source.index('        if (!diamond_first) cluster.sync();', phase_begin)
    phase = source[phase_begin:phase_end]
    shared_next = 'const bool load_next = block + 1 < block_count\n                    && (strided || !quad || subgroup == 3);'
    private_next = 'const bool load_next = block + 1 < block_count;'
    if phase.count(shared_next) != 1:
        raise RuntimeError('E1950 next-vector sharing anchor changed')
    phase = phase.replace(shared_next, private_next, 1)
    barrier = '            if (rank < 2)\n                asm volatile("bar.sync 2, 512;" ::: "memory");\n            else\n                __syncthreads();'
    if phase.count(barrier) != 13:
        raise RuntimeError('E1950 phase barrier count changed')
    pieces = phase.split(barrier)
    sync = '            e1950_phase_sync(rank < 2, quad, subgroup);'
    phase = pieces[0]
    for index, piece in enumerate(pieces[1:]):
        if index != 1:
            phase += sync
        phase += piece
    source = source[:phase_begin] + phase + source[phase_end:]
    source = _e2008_redundant_b32_scalar_source(
        source, 'e1950_phase_sync(rank < 2, quad, subgroup);', 'consumer_vectors'
    )

    # All reflector and matrix dependencies inside the main chase remain in
    # one four-CTA cluster.  GPU-scope fences here forced an L1 invalidation
    # and a system membar on every block publication; cluster release/acquire
    # is the sufficient scope.  The final publication to the dependent tail
    # kernel deliberately retains its GPU-scope __threadfence below.
    acquire = 'asm volatile("fence.acquire.gpu;" ::: "memory");'
    if source.count(acquire) != 2:
        raise RuntimeError('B32 in-cluster acquire anchor changed')
    source = source.replace(
        acquire, 'asm volatile("fence.acquire.cluster;" ::: "memory");'
    )
    phase_begin = source.index('        for (int phase = 0; phase < 6; ++phase)')
    phase_end = source.index('        if (!diamond_first) cluster.sync();', phase_begin)
    phase = source[phase_begin:phase_end]
    if phase.count('__threadfence();') != 2:
        raise RuntimeError('B32 in-cluster release anchor changed')
    phase = phase.replace(
        '__threadfence();',
        'asm volatile("fence.release.cluster;" ::: "memory");',
    )
    source = source[:phase_begin] + phase + source[phase_end:]
    if source.count('__threadfence();') != 1:
        raise RuntimeError('B32 final GPU release anchor changed')

    # Two 64-float reflector vectors used to be copied serially by only two
    # warps while the remainder of each subgroup waited at phase_sync.  Give
    # each half-vector to one of four warps; the arithmetic and stored values
    # are unchanged bit-for-bit.
    handoff = '''                for (int item = local_warp * 32 + lane;
                     item < storage_band;
                     item += local_warps * 32) {
                    consumer_vectors[block][item] =
                        vectors_owner[block * storage_band + item];
                    if (load_next)
                        consumer_vectors[block + 1][item] =
                            vectors_owner[(block + 1) * storage_band + item];
                }
    '''
    handoff_four_warp = '''                if (local_warp < 4) {
                    const int item = (local_warp & 1) * 32 + lane;
                    if (local_warp < 2) {
                        consumer_vectors[block][item] =
                            vectors_owner[block * storage_band + item];
                    } else if (load_next) {
                        consumer_vectors[block + 1][item] =
                            vectors_owner[(block + 1) * storage_band + item];
                    }
                }
    '''
    if source.count(handoff) != 1:
        raise RuntimeError('B32 DSM handoff anchor changed')
    source = source.replace(handoff, handoff_four_warp, 1)
    phase_loop = 'for (int phase = 0; phase < 6; ++phase)'
    if source.count(phase_loop) != 1:
        raise RuntimeError('B32 dead-phase anchor changed')
    return source.replace(phase_loop, 'for (int phase = 0; phase < 5; ++phase)', 1)


def _e1208_b32_tail_source():
    source = _e1831_add_ready_argument(_e1831_b32_tail_base_source())
    start = f"    if (tid < 32) ready[tid] = 0;\n    if (tid == 0) prefix_ready = 0;\n    cluster.sync();\n\n    for (int output_column = {_E1208_B32_BOUNDARY}; output_column < n - 2; ++output_column) {{"
    replacement = f'''    if (tid < 32) ready[tid] = 0;
    if (tid == 0) prefix_ready = 0;
    if (rank == 0 && tid == 0) {{
        while (atomicAdd(matrix_ready + batch, 0) == 0)
            __nanosleep(64);
        asm volatile("fence.acquire.gpu;" ::: "memory");
    }}
    cluster.sync();

    constexpr int mirror_begin = {_E1208_B32_BOUNDARY};
    constexpr int mirror_width = n - mirror_begin;
    for (int item = rank * blockDim.x + tid;
         item < mirror_width * mirror_width;
         item += 4 * blockDim.x) {{
        const int row = item / mirror_width;
        const int column = item - row * mirror_width;
        if (row > column)
            matrices[matrix_base
                + (long long)(mirror_begin + column) * n
                + mirror_begin + row] = matrices[matrix_base
                    + (long long)(mirror_begin + row) * n
                    + mirror_begin + column];
    }}
    cluster.sync();

    for (int output_column = {_E1208_B32_BOUNDARY}; output_column < n - 2; ++output_column) {{'''
    if source.count(start) != 1:
        raise RuntimeError('E1831 tail startup anchor changed')
    source = source.replace(start, replacement, 1)
    return _e2008_redundant_b32_scalar_source(source, '__syncthreads();', 'vectors')


def _e2024_direct_b32_cluster_source(source: str):
    helper = '\ntemplate <typename T>\n__device__ __forceinline__ T* e2024_map_shared_rank(T* pointer, int rank) {\n  unsigned long long remote;\n  asm volatile("mapa.u64 %0, %1, %2;"\n               : "=l"(remote)\n               : "l"((unsigned long long)pointer), "r"(rank));\n  return reinterpret_cast<T*>(remote);\n}\n'
    rewrites = (
        ('#include <cooperative_groups.h>\n', helper),
        ('namespace cg = cooperative_groups;\n', ''),
        ('    cg::cluster_group cluster = cg::this_cluster();\n', ''),
        ('    const int rank = cluster.block_rank();', '    const int rank = blockIdx.x & 3;'),
    )
    for old, new in rewrites:
        if source.count(old) != 1:
            raise RuntimeError('E2024 direct B32 cluster PTX anchor changed')
        source = source.replace(old, new)
    if source.count('cluster.map_shared_rank(') < 1 or source.count('cluster.sync();') < 1:
        raise RuntimeError('E2024 direct B32 DSM anchor changed')
    source = source.replace('cluster.map_shared_rank(', 'e2024_map_shared_rank(')
    return source.replace(
        'cluster.sync();',
        'asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");',
    )


@memo(maxsize=1)
def _e1208_b32_main_kernel():
    source = _e2024_direct_b32_cluster_source(_e1208_b32_main_source())
    return CUDAKernel(_fast_nvrtc_compile(source, _E1208_B32_MAIN_NAME), _E1208_B32_MAIN_NAME)


@memo(maxsize=1)
def _e1208_b32_tail_kernel():
    source = _e2024_direct_b32_cluster_source(_e1208_b32_tail_source())
    return CUDAKernel(_fast_nvrtc_compile(source, _E1208_B32_TAIL_NAME), _E1208_B32_TAIL_NAME)


@torch.no_grad()
def _e549_band32_to_tridiagonal_n1024(matrix: torch.Tensor):
    batch = matrix.shape[0]
    output = matrix
    reflectors = torch.empty((batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32)
    matrix_ready = torch.zeros((batch,), device=matrix.device, dtype=torch.int32)
    _e1208_b32_main_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors, matrix_ready)
    )
    _e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors, matrix_ready)
    )
    return output, reflectors
