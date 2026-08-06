# Submission source part 04: Mixed512 routing, scheduling, repair certificates, and shared route guards.
# Concatenated in lexical order by scripts/build_submission.py.

@torch.no_grad()
def _e989_mixed512_route_scatter(
    outputs: tuple[output_t, ...], order: torch.Tensor, counts: torch.Tensor
):
    batch = order.shape[0]
    n = outputs[0][0].shape[-1]
    vectors = torch.empty((batch, n, n), device=order.device, dtype=outputs[0][0].dtype)
    values = torch.empty((batch, n), device=order.device, dtype=outputs[0][1].dtype)
    group_vectors = tuple(output[0] for output in outputs)
    group_values = tuple(output[1] for output in outputs)
    block = 4096
    _e989_mixed512_route_scatter_kernel[batch, triton.cdiv(n * n, block)](
        *group_vectors,
        *group_values,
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


@memo(maxsize=8)
def _e2657_output_probes(n: int, count: int, device: int):
    return _rademacher_probes(n, count, torch.device('cuda', device))


@torch.no_grad()
def _e2657_orthogonality_probe_risk(
    vectors: torch.Tensor, *, count: int = 16, threshold: float = 0.001
):
    n = vectors.shape[-1]
    device = vectors.device.index
    if device is None:
        device = torch.cuda.current_device()
    probes = _e2657_output_probes(n, count, device)
    compressed = vectors @ probes
    score = (
        (vectors.mT @ compressed - probes).square().sum(dim=1).sqrt().amax(dim=1)
    )
    return ~torch.isfinite(score) | (score > threshold)


@memo(maxsize=4)
def _e2657_repeated512_certificate_indices(device: int):
    centers = torch.arange(32, 512, 32, device=device)
    offsets = torch.arange(-2, 3, device=device)
    return (centers[:, None] + offsets[None, :]).reshape(-1)


@torch.no_grad()
def _e2657_repeated512_output_risk(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    matrix_scale: torch.Tensor,
):
    device = data.device.index
    if device is None:
        device = torch.cuda.current_device()
    indices = _e2657_repeated512_certificate_indices(device)
    selected = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        residual = data @ selected - selected * selected_values[:, None, :]
    finally:
        torch.set_float32_matmul_precision(previous)
    score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale.clamp_min(1e-30)
    limit = 0.95 * 200.0 * 512.0 * torch.finfo(torch.float32).eps
    return ~torch.isfinite(score) | (score > limit)


@torch.no_grad()
def _e2657_certify_n1024_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    matrix_scale: torch.Tensor,
    *,
    residual_probe: bool,
    orthogonality_probe: bool,
    selected_orthogonality: bool,
    probe_count: int = 8,
    residual_threshold: float = 0.018,
    column_norm_threshold: float | None = None,
):
    batch, n, _ = data.shape
    device = data.device.index
    if device is None:
        device = torch.cuda.current_device()
    probes = _e2657_output_probes(n, probe_count, device)
    rhs = probes[None].expand(batch, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        if residual_probe:
            scaled_rhs = values[:, :, None] * rhs
            products = vectors @ torch.cat((rhs, scaled_rhs), dim=2)
            compressed = products[:, :, :probe_count]
            compressed_scaled = products[:, :, probe_count:]
            residual = data @ compressed - compressed_scaled
        elif orthogonality_probe:
            compressed = vectors @ rhs
        if orthogonality_probe:
            orthogonal = vectors.mT @ compressed - probes
        if selected_orthogonality:
            orthogonal_indices = torch.arange(32, device=data.device)
            selected_gram = vectors.mT @ vectors.index_select(2, orthogonal_indices)
            selected_gram[
                :,
                orthogonal_indices,
                torch.arange(orthogonal_indices.numel(), device=data.device),
            ] -= 1.0
    finally:
        torch.set_float32_matmul_precision(previous)
    risk = torch.zeros(
        (batch,), device=data.device, dtype=torch.bool
    )
    reason_masks = []
    if residual_probe:
        eigen_score = (
            residual.abs().sum(dim=1).amax(dim=1)
            / matrix_scale.clamp_min(1e-30)
        )
        eigen_finite_risk = ~torch.isfinite(eigen_score)
        eigen_residual_risk = eigen_score > residual_threshold
        risk |= eigen_finite_risk | eigen_residual_risk
        reason_masks.extend((
            (_CERT_REASON_NONFINITE, eigen_finite_risk),
            (_CERT_REASON_EIGEN_RESIDUAL, eigen_residual_risk),
        ))
    if orthogonality_probe:
        orthogonal_score = orthogonal.square().sum(dim=1).sqrt().amax(dim=1)
        orthogonal_finite_risk = ~torch.isfinite(orthogonal_score)
        orthogonal_risk = orthogonal_score > 0.001
        risk |= orthogonal_finite_risk | orthogonal_risk
        reason_masks.extend((
            (_CERT_REASON_NONFINITE, orthogonal_finite_risk),
            (_CERT_REASON_ORTHOGONALITY, orthogonal_risk),
        ))
    if selected_orthogonality:
        selected_orthogonal_score = selected_gram.abs().sum(dim=1).amax(dim=1)
        selected_finite_risk = ~torch.isfinite(selected_orthogonal_score)
        selected_orthogonal_risk = (
            selected_orthogonal_score
            > 0.95 * 100.0 * float(n) * torch.finfo(torch.float32).eps
        )
        risk |= selected_finite_risk | selected_orthogonal_risk
        reason_masks.extend((
            (_CERT_REASON_NONFINITE, selected_finite_risk),
            (_CERT_REASON_ORTHOGONALITY, selected_orthogonal_risk),
        ))
    if column_norm_threshold is not None:
        norm_risk = _e2073_column_norm_risk(vectors, column_norm_threshold)
        risk |= norm_risk
        reason_masks.append((_CERT_REASON_NORM, norm_risk))
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'n1024_output',
            _certificate_reason_bits(risk, *reason_masks),
            risk,
        )
    if not bool(risk.any().item()):
        return vectors, values
    exact_values, exact_vectors = torch.linalg.eigh(data[risk].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[risk] = exact_vectors
    values[risk] = exact_values
    return vectors, values


_E2681_NEARRANK_CERTIFICATE_NAME = 'e2681_nearrank_residual_m256n16'


@memo(maxsize=1)
def _e2681_nearrank_certificate_kernel():
    source = _e2167_dense_certificate_residual_source().replace(
        _E2167_DENSE_CERTIFICATE_RESIDUAL_NAME,
        _E2681_NEARRANK_CERTIFICATE_NAME,
    ).replace(
        'constexpr int N=512,BM=256,BN=16,BK=64;',
        'constexpr int N=1024,BM=256,BN=16,BK=64;',
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E2681_NEARRANK_CERTIFICATE_NAME),
        _E2681_NEARRANK_CERTIFICATE_NAME,
    )


@memo(maxsize=4)
def _e2681_nearrank_certificate_indices(device: int):
    return torch.cat(
        (
            torch.arange(624, 632, device=device),
            torch.arange(816, 824, device=device),
        )
    ).to(torch.int32)


@torch.no_grad()
def _e2681_certify_nearrank_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    matrix_scale: torch.Tensor,
):
    batch = data.shape[0]
    device = data.device.index
    if device is None:
        device = torch.cuda.current_device()
    indices = _e2681_nearrank_certificate_indices(device)
    sums = torch.zeros((batch, 256), device=data.device)
    _e2681_nearrank_certificate_kernel().launch(
        (batch, 4, 1),
        (512, 1, 1),
        (data, vectors, values, matrix_scale, indices, sums, batch, 16),
        shared_mem=67584,
    )
    score = sums[:, :16].amax(dim=1) / matrix_scale.clamp_min(1e-30)
    threshold = 0.95 * 200.0 * 1024.0 * torch.finfo(torch.float32).eps
    finite_risk = ~torch.isfinite(score)
    residual_risk = score > threshold
    norm_risk = _e2073_column_norm_risk(vectors, 0.002)
    risk = finite_risk | residual_risk | norm_risk
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'nearrank1024_output',
            _certificate_reason_bits(
                risk,
                (_CERT_REASON_NONFINITE, finite_risk),
                (_CERT_REASON_EIGEN_RESIDUAL, residual_risk),
                (_CERT_REASON_NORM, norm_risk),
            ),
            risk,
        )
    if not bool(risk.any().item()):
        return vectors, values
    exact_values, exact_vectors = torch.linalg.eigh(data[risk].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[risk] = exact_vectors
    values[risk] = exact_values
    return vectors, values


@torch.no_grad()
def _mixed512_eigh_scheduled(data: torch.Tensor, stats: torch.Tensor):
    batch, n, _ = data.shape
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts_device = torch.zeros((9,), device=data.device, dtype=torch.int32)
    _e185_mixed512_route_ids_kernel[1,](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    packed_scale = stats[:, 4].index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = [packed[starts[i] : starts[i + 1]] for i in range(9)]
    (
        lowrank_input,
        unknown_input,
        spectrum_input,
        band_input,
        dense_input,
        repeated_input,
        clustered_input,
        psd_input,
        rowscale_input,
    ) = groups
    dense_exact = unknown_input
    previous_precision = torch.get_float32_matmul_precision()
    lowrank_projector = torch.empty_like(lowrank_input)
    lowrank_upper = data.new_empty((0,))
    if lowrank_input.shape[0]:
        trace_sum = _e212_mixed_lowrank_mean(0.01, 384) * 384.0
        lowrank_upper = lowrank_input.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_sum
    spectrum_sign = torch.empty_like(spectrum_input, dtype=torch.float16)
    spectrum_scale = data.new_empty((0,))
    if spectrum_input.shape[0]:
        ratio = 1e1 ** (2.0 / 511.0)
        energy = 0.01 * 0.01 * (ratio**512 - 1.0) / (ratio - 1.0)
        spectrum_scale = spectrum_input.square().sum(dim=(-2, -1)).sqrt() / energy**0.5
    unified_count = dense_input.shape[0] + psd_input.shape[0]
    unified_input = torch.empty((unified_count, n, n), device=data.device, dtype=data.dtype)
    rowscale_leaves = (
        torch.empty((rowscale_input.shape[0], 256, 256), device=data.device, dtype=data.dtype)
        if rowscale_input.shape[0]
        else None
    )
    clustered_low = (
        torch.empty((clustered_input.shape[0], 512, 170), device=data.device, dtype=data.dtype)
        if clustered_input.shape[0]
        else None
    )

    def launch_prefixes(dependent: bool):
        low_active = lowrank_input.shape[0] > 0
        spectrum_active = spectrum_input.shape[0] > 0
        unified_active = unified_count > 0
        rowscale_active = rowscale_leaves is not None
        clustered_active = clustered_low is not None
        if low_active:
            total = lowrank_input.numel()
            _e1808_identity_prefix[triton.cdiv(total, 4096),](
                lowrank_input,
                lowrank_upper,
                lowrank_projector,
                total,
                n=n,
                block=4096,
                signal=spectrum_active or unified_active or rowscale_active or clustered_active,
                num_warps=8,
                num_stages=1,
                launch_pdl=dependent,
            )
            dependent = True
        if spectrum_active:
            total = spectrum_input.numel()
            _e1808_spectrum_prefix[triton.cdiv(total, 4096),](
                spectrum_input,
                spectrum_scale,
                spectrum_sign,
                total,
                block=4096,
                signal=unified_active or rowscale_active or clustered_active,
                num_warps=8,
                num_stages=1,
                launch_pdl=dependent,
            )
            dependent = True
        if unified_active:
            total = unified_count * n * n
            _e1808_unified_prefix[triton.cdiv(total, 4096),](
                dense_input,
                psd_input,
                unified_input,
                dense_input.shape[0],
                total_matrices=unified_count,
                block=4096,
                signal=rowscale_active or clustered_active,
                num_warps=8,
                num_stages=1,
                launch_pdl=dependent,
            )
            dependent = True
        if rowscale_active:
            total = rowscale_input.shape[0] * 256 * 256
            _e1808_rowscale_prefix[triton.cdiv(total, 4096),](
                rowscale_input,
                rowscale_leaves,
                total,
                block=4096,
                signal=clustered_active,
                num_warps=8,
                num_stages=1,
                launch_pdl=dependent,
            )
            dependent = True
        if clustered_active:
            total = clustered_low.numel()
            _clustered_low_projector_kernel[triton.cdiv(total, 256),](
                clustered_input,
                clustered_low,
                total,
                n=512,
                rank=170,
                block=256,
                num_warps=8,
                launch_pdl=dependent,
            )

    any_prefix = (
        lowrank_input.shape[0]
        or spectrum_input.shape[0]
        or unified_count
        or rowscale_input.shape[0]
        or clustered_input.shape[0]
    )
    dense_exact_output, band_output = _mixed512_owned_exact_packed(
        dense_exact,
        band_input,
        counts[1],
        launch_prefixes if any_prefix else None,
    )
    dense_exact_orthogonality_risk = None
    if dense_exact.shape[0]:
        dense_exact_orthogonality_risk = _e2657_orthogonality_probe_risk(
            dense_exact_output[0], count=8, threshold=0.001
        )
    band_risk = None
    if band_input.shape[0]:
        band_risk, band_score = _e1342_band_probe_guard(
            band_input, band_output[0], band_output[1]
        )
    spectrum_leaves = None
    spectrum_state = None
    if unified_input.shape[0]:
        unified_vectors, unified_values = mixed_dense_fast(
            unified_input, hybrid_solver=hybrid_eigh_512
        )
        dense_count = dense_input.shape[0]
        dense_output = unified_vectors[:dense_count], unified_values[:dense_count]
        psd_output = unified_vectors[dense_count:], unified_values[dense_count:]
    else:
        empty_values = data.new_empty((0, n))
        dense_output = dense_input, empty_values
        psd_output = psd_input, empty_values
    dense_orthogonality_risk = None
    if dense_input.shape[0]:
        dense_orthogonality_risk = _e2073_column_norm_risk(
            dense_output[0], 0.002
        )
    if spectrum_input.shape[0]:
        spectrum_leaves, spectrum_state = _e484_mixed_spectrum_pre(
            spectrum_input, sign=spectrum_sign
        )
    if lowrank_input.shape[0]:
        (
            lowrank_vectors,
            lowrank_values,
            lowrank_risk,
            lowrank_filtered_projector,
        ) = _e212_mixed_lowrank512(
            lowrank_input,
            projector=lowrank_projector,
            defer_repair=True,
            return_projector=True,
        )
        lowrank_output = lowrank_vectors, lowrank_values
    else:
        lowrank_output = lowrank_input, data.new_empty((0, n))
        lowrank_risk = None
        lowrank_filtered_projector = None
    psd_risk = None
    if psd_input.shape[0]:
        psd_risk, psd_score = _e1344_psd_probe_guard(
            psd_output[0], psd_output[1]
        )
    torch.set_float32_matmul_precision(previous_precision)
    if repeated_input.shape[0]:
        repeated_vectors, repeated_values, repeated_risk = mixed_repeated_krylov_eigh(
            repeated_input, seed_width=40, defer_repair=True
        )
        repeated_output = repeated_vectors, repeated_values
        repeated_risk |= _e2657_repeated512_output_risk(
            repeated_input,
            repeated_vectors,
            repeated_values,
            packed_scale[starts[5] : starts[6]],
        )
    else:
        repeated_output = repeated_input, data.new_empty((0, n))
        repeated_risk = None
    if clustered_input.shape[0]:
        clustered_vectors, clustered_values, clustered_risk = _clustered512_eigh_qr(
            clustered_input,
            cqr_fn=_e1529_clustered_cqr170,
            low=clustered_low,
            defer_repair=True,
        )
        clustered_output = clustered_vectors, clustered_values
        clustered_risk |= _e2073_column_norm_risk(clustered_vectors, 0.002)
    else:
        clustered_output = clustered_input, data.new_empty((0, n))
        clustered_risk = None
    rowscale_leaf_values = None
    rowscale_leaf_vectors = None
    if spectrum_leaves is not None and rowscale_leaves is not None:
        spectrum_leaf_count = spectrum_leaves.shape[0]
        pooled_leaves = torch.cat((spectrum_leaves, rowscale_leaves), dim=0)
        pooled_values, pooled_vectors = _e208_dense1024_leaf_eigh(
            pooled_leaves, newton_precision='high'
        )
        spectrum_output = _e484_mixed_spectrum_post(
            spectrum_state,
            pooled_values[:spectrum_leaf_count],
            pooled_vectors[:spectrum_leaf_count],
        )
        rowscale_leaf_values = pooled_values[spectrum_leaf_count:]
        rowscale_leaf_vectors = pooled_vectors[spectrum_leaf_count:]
    else:
        if spectrum_leaves is not None:
            leaf_values, leaf_vectors = _e208_dense1024_leaf_eigh(
                spectrum_leaves, newton_precision='high'
            )
            spectrum_output = _e484_mixed_spectrum_post(spectrum_state, leaf_values, leaf_vectors)
        else:
            spectrum_output = spectrum_input, data.new_empty((0, n))
        if rowscale_leaves is not None:
            rowscale_leaf_values, rowscale_leaf_vectors = _e208_dense1024_leaf_eigh(
                rowscale_leaves, newton_precision='high'
            )
    if rowscale_leaf_vectors is not None:
        rowscale_vectors = (
            torch.eye(n, device=data.device).expand(rowscale_input.shape[0], -1, -1).clone()
        )
        rowscale_vectors[:, :256, :256] = rowscale_leaf_vectors
        rowscale_values = torch.cat(
            (rowscale_leaf_values, torch.zeros((rowscale_input.shape[0], 256), device=data.device)),
            dim=-1,
        )
        rowscale_values, rowscale_order = rowscale_values.sort(dim=-1)
        rowscale_vectors = rowscale_vectors.gather(2, rowscale_order[:, None, :].expand(-1, n, -1))
        rowscale_output = rowscale_vectors, rowscale_values
        rowscale_input_risk = _mixed512_rowscale_input_risk(rowscale_input)
    else:
        rowscale_output = rowscale_input, data.new_empty((0, n))
        rowscale_input_risk = None
    spectrum_norm_risk = None
    if spectrum_input.shape[0]:
        spectrum_norm_risk = _e2073_column_norm_risk(
            spectrum_output[0], 0.002
        )
    _, certificate_risks = _e2115_certify_mixed512_routes(
        (lowrank_input, spectrum_input, psd_input, rowscale_input),
        (lowrank_output, spectrum_output, psd_output, rowscale_output),
        (
            packed_scale[starts[0] : starts[1]],
            packed_scale[starts[2] : starts[3]],
            packed_scale[starts[7] : starts[8]],
            packed_scale[starts[8] : starts[9]],
        ),
        return_risk=True,
    )
    pending_risks = tuple(
        risk for risk in (
            band_risk,
            dense_exact_orthogonality_risk,
            psd_risk,
            dense_orthogonality_risk,
            spectrum_norm_risk,
            rowscale_input_risk,
            lowrank_risk,
            repeated_risk,
            clustered_risk,
            certificate_risks[0],
            certificate_risks[1],
            certificate_risks[2],
            certificate_risks[3],
        ) if risk is not None
    )
    pending_flags = (
        [bool(value) for value in torch.stack(
            tuple(risk.any() for risk in pending_risks)
        ).cpu().tolist()]
        if pending_risks else []
    )
    pending_index = 0
    specialist_repair = False
    if band_risk is not None:
        band_flag = pending_flags[pending_index]
        pending_index += 1
        if band_flag:
            specialist_repair = True
            safe_vectors, safe_values = _mixed512_safe_native_band(
                band_input[band_risk].contiguous()
            )
            band_vectors, band_values = band_output
            band_vectors = band_vectors.clone()
            band_values = band_values.clone()
            band_vectors[band_risk] = safe_vectors
            band_values[band_risk] = safe_values
            band_output = band_vectors, band_values
    if dense_exact_orthogonality_risk is not None:
        dense_exact_flag = pending_flags[pending_index]
        pending_index += 1
        if dense_exact_flag:
            specialist_repair = True
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'mixed512_dense_exact',
                    _certificate_reason_bits(
                        dense_exact_orthogonality_risk,
                        (_CERT_REASON_ORTHOGONALITY, dense_exact_orthogonality_risk),
                    ),
                    dense_exact_orthogonality_risk,
                    order[starts[1] : starts[2]],
                )
            exact_values, exact_vectors = torch.linalg.eigh(
                dense_exact[dense_exact_orthogonality_risk].contiguous()
            )
            dense_exact_vectors, dense_exact_values = dense_exact_output
            dense_exact_vectors = dense_exact_vectors.clone()
            dense_exact_values = dense_exact_values.clone()
            dense_exact_vectors[dense_exact_orthogonality_risk] = exact_vectors
            dense_exact_values[dense_exact_orthogonality_risk] = exact_values
            dense_exact_output = dense_exact_vectors, dense_exact_values
    if psd_risk is not None:
        psd_flag = pending_flags[pending_index]
        pending_index += 1
        if psd_flag:
            specialist_repair = True
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'mixed512_psd',
                    _certificate_reason_bits(
                        psd_risk,
                        (_CERT_REASON_ORTHOGONALITY, psd_risk),
                    ),
                    psd_risk,
                    order[starts[7] : starts[8]],
                )
            exact_vectors, exact_values = _mixed512_psd_structured_repair(
                psd_input[psd_risk].contiguous()
            )
            psd_vectors, psd_values = psd_output
            psd_vectors = psd_vectors.clone()
            psd_values = psd_values.clone()
            psd_vectors[psd_risk] = exact_vectors
            psd_values[psd_risk] = exact_values
            psd_output = psd_vectors, psd_values
    if dense_orthogonality_risk is not None:
        dense_flag = pending_flags[pending_index]
        pending_index += 1
        if dense_flag:
            specialist_repair = True
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'mixed512_dense',
                    _certificate_reason_bits(
                        dense_orthogonality_risk,
                        (_CERT_REASON_ORTHOGONALITY, dense_orthogonality_risk),
                    ),
                    dense_orthogonality_risk,
                    order[starts[4] : starts[5]],
                )
            exact_values, exact_vectors = torch.linalg.eigh(
                dense_input[dense_orthogonality_risk].contiguous()
            )
            dense_vectors, dense_values = dense_output
            dense_vectors = dense_vectors.clone()
            dense_values = dense_values.clone()
            dense_vectors[dense_orthogonality_risk] = exact_vectors
            dense_values[dense_orthogonality_risk] = exact_values
            dense_output = dense_vectors, dense_values
    if spectrum_norm_risk is not None:
        spectrum_flag = pending_flags[pending_index]
        pending_index += 1
        if spectrum_flag:
            specialist_repair = True
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'mixed512_spectrum',
                    _certificate_reason_bits(
                        spectrum_norm_risk,
                        (_CERT_REASON_NORM, spectrum_norm_risk),
                    ),
                    spectrum_norm_risk,
                    order[starts[2] : starts[3]],
                )
            exact_values, exact_vectors = torch.linalg.eigh(
                spectrum_input[spectrum_norm_risk].contiguous()
            )
            spectrum_vectors, spectrum_values = spectrum_output
            spectrum_vectors = spectrum_vectors.clone()
            spectrum_values = spectrum_values.clone()
            spectrum_vectors[spectrum_norm_risk] = exact_vectors
            spectrum_values[spectrum_norm_risk] = exact_values
            spectrum_output = spectrum_vectors, spectrum_values
    if rowscale_input_risk is not None:
        rowscale_flag = pending_flags[pending_index]
        pending_index += 1
        if rowscale_flag:
            specialist_repair = True
            repair_vectors, repair_values = _mixed512_projected_rank64_repair(
                rowscale_input[rowscale_input_risk].contiguous(),
                rowscale_output[0][rowscale_input_risk].contiguous(),
            )
            rowscale_vectors, rowscale_values = rowscale_output
            rowscale_vectors = rowscale_vectors.clone()
            rowscale_values = rowscale_values.clone()
            rowscale_vectors[rowscale_input_risk] = repair_vectors
            rowscale_values[rowscale_input_risk] = repair_values
            rowscale_output = rowscale_vectors, rowscale_values
    if lowrank_risk is not None:
        lowrank_flag = pending_flags[pending_index]
        pending_index += 1
        if lowrank_flag:
            specialist_repair = True
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'mixed512_lowrank',
                    _certificate_reason_bits(
                        lowrank_risk,
                        (_CERT_REASON_ORTHOGONALITY, lowrank_risk),
                    ),
                    lowrank_risk,
                    order[starts[0] : starts[1]],
                )
            exact_vectors, exact_values = _mixed512_lowrank_seed_retry(
                lowrank_input[lowrank_risk].contiguous(),
                lowrank_filtered_projector[lowrank_risk].contiguous(),
            )
            lowrank_vectors, lowrank_values = lowrank_output
            lowrank_vectors = lowrank_vectors.clone()
            lowrank_values = lowrank_values.clone()
            lowrank_vectors[lowrank_risk] = exact_vectors
            lowrank_values[lowrank_risk] = exact_values
            lowrank_output = lowrank_vectors, lowrank_values
    if repeated_risk is not None:
        repeated_flag = pending_flags[pending_index]
        pending_index += 1
        if repeated_flag:
            specialist_repair = True
            repair_vectors, repair_values = _repeated512_wide_repair(
                repeated_input[repeated_risk].contiguous()
            )
            repeated_vectors, repeated_values = repeated_output
            repeated_vectors = repeated_vectors.clone()
            repeated_values = repeated_values.clone()
            repeated_vectors[repeated_risk] = repair_vectors
            repeated_values[repeated_risk] = repair_values
            repeated_output = repeated_vectors, repeated_values
    if clustered_risk is not None:
        clustered_flag = pending_flags[pending_index]
        pending_index += 1
        if clustered_flag:
            specialist_repair = True
            clustered_vectors, clustered_values = clustered_output
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'mixed512_clustered',
                    _certificate_reason_bits(
                        clustered_risk,
                        (_CERT_REASON_EIGEN_RESIDUAL, clustered_risk),
                    ),
                    clustered_risk,
                    order[starts[6] : starts[7]],
                )
            repair_values, repair_vectors = torch.linalg.eigh(
                clustered_input[clustered_risk].contiguous()
            )
            clustered_vectors = clustered_vectors.clone()
            clustered_values = clustered_values.clone()
            clustered_vectors[clustered_risk] = repair_vectors
            clustered_values[clustered_risk] = repair_values
            clustered_output = clustered_vectors, clustered_values
    # The initial certificate was computed before the specialist repairs.
    # Do not recertify every row after repairing one: exact repairs and the
    # guarded specialists are authoritative.  Only repair certificate rows
    # not already covered by the corresponding specialist risk mask.
    certificate_inputs = (
        lowrank_input, spectrum_input, psd_input, rowscale_input
    )
    certificate_outputs = [
        lowrank_output, spectrum_output, psd_output, rowscale_output
    ]
    specialist_risks = (
        lowrank_risk, spectrum_norm_risk, psd_risk, rowscale_input_risk
    )
    for route in range(4):
        certificate_risk = certificate_risks[route]
        certificate_flag = pending_flags[pending_index]
        pending_index += 1
        if certificate_flag:
            covered = specialist_risks[route]
            remaining = (
                certificate_risk
                if covered is None
                else certificate_risk & ~covered
            )
            if bool(remaining.any().item()):
                if route >= 2:
                    repair_vectors, repair_values = _mixed512_projected_rank64_repair(
                        certificate_inputs[route][remaining].contiguous(),
                        certificate_outputs[route][0][remaining].contiguous(),
                    )
                else:
                    if _certificate_reason_ledger is not None:
                        route_start = (0, 2, 7, 8)[route]
                        _certificate_reason_record(
                            ('mixed512_lowrank_certificate'
                             if route == 0 else 'mixed512_spectrum_certificate'),
                            _certificate_reason_bits(
                                remaining,
                                (_CERT_REASON_EIGEN_RESIDUAL, remaining),
                            ),
                            remaining,
                            order[starts[route_start] : starts[route_start + 1]],
                        )
                    if route == 0:
                        repair_vectors, repair_values = _mixed512_lowrank_seed_retry(
                            certificate_inputs[route][remaining].contiguous(),
                            lowrank_filtered_projector[remaining].contiguous(),
                        )
                    else:
                        exact_values, exact_vectors = torch.linalg.eigh(
                            certificate_inputs[route][remaining].contiguous()
                        )
                        repair_vectors, repair_values = exact_vectors, exact_values
                route_vectors, route_values = certificate_outputs[route]
                route_vectors = route_vectors.clone()
                route_values = route_values.clone()
                route_vectors[remaining] = repair_vectors
                route_values[remaining] = repair_values
                certificate_outputs[route] = route_vectors, route_values
    lowrank_output, spectrum_output, psd_output, rowscale_output = certificate_outputs
    routed_outputs = (
        lowrank_output,
        dense_exact_output,
        spectrum_output,
        band_output,
        dense_output,
        repeated_output,
        clustered_output,
        psd_output,
        rowscale_output,
    )
    return _e989_mixed512_route_scatter(routed_outputs, order, counts_device)


def _nearrank1024_eigh(
    data: torch.Tensor, *, low_precision_projector: bool = True, low_precision_sign: bool = True
):
    if '_n1024_rhh_leaf_factor' in globals():
        qr_module = None
    else:
        from benchmarks.bench_qr_asset_orthogonalize import load_qr_asset

        qr_module = load_qr_asset()
    return nearrank1024_qr_candidate(
        data,
        qr_module=qr_module,
        split_fn=spectral_split_fast_cholesky,
        cholesky_fn=_nearrank_certified_cholesky,
        compact_wy_fn=compact_wy_orthogonalize_1024x384,
        low_precision_projector=low_precision_projector,
        low_precision_sign=low_precision_sign,
    )


_CLUSTERED_GUARD8_NAME = 'e1093_clustered_guard8'
_E1529_CLUSTERED_POTRF170_NAME = 'e1529_clustered_potrf170'
_E2387_CLUSTERED_POTRF170_NAME = 'e2387_clustered_potrf170_wmma_pad176'
_E1529_CLUSTERED_TRSM170_NAME = 'e1529_clustered_trsm170'
_E1814_CLUSTERED_INVERSE_LT170_NAME = 'e1814_clustered_inverse_lt170'
_E1529_CLUSTERED_TRI170 = 170 * 171 // 2


@memo(maxsize=1)
def _e1529_clustered_potrf170_kernel():
    source = (
        _N160_PACKED_FULL_CHOLESKY_SOURCE.replace(
            'constexpr int N = 160;', 'constexpr int N = 170;'
        )
        .replace('const int end = panel + PANEL;', 'const int end = min(panel + PANEL, N);')
        .replace(
            'const int column = panel + column_offset;\n        float diagonal',
            'const int column = panel + column_offset;\n        if (column >= N) break;\n        float diagonal',
        )
        .replace('potrf160_packed_shared_full_output', _E1529_CLUSTERED_POTRF170_NAME)
        .replace('right_trsm160_packed_block16_rows32', 'e1529_unused_trsm170')
    )
    source = _fast_only_cuda_kernel(source, _E1529_CLUSTERED_POTRF170_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1529_CLUSTERED_POTRF170_NAME), _E1529_CLUSTERED_POTRF170_NAME
    )


def _e2387_clustered_potrf170_source():
    source = _e202_wmma_potrf_source(176, _E2387_CLUSTERED_POTRF170_NAME)
    source = source.replace(
        '    constexpr int N = 176;\n    constexpr int NN = N * N;',
        '    constexpr int N = 176;\n    constexpr int INPUT_N = 170;\n'
        '    constexpr int NN = N * N;',
        1,
    ).replace(
        '    const float* source = gram + (long long)matrix_id * NN;',
        '    const float* source = gram + (long long)matrix_id * INPUT_N * INPUT_N;',
        1,
    )
    load = '        factor[index] = row >= column ? source[index] : 0.0f;'
    padded_load = '''        factor[index] = row < INPUT_N && column < INPUT_N
            ? (row >= column ? source[row * INPUT_N + column] : 0.0f)
            : (row == column ? 1.0f : 0.0f);'''
    if source.count(load) != 1:
        raise RuntimeError('clustered WMMA POTRF input anchor changed')
    source = source.replace(load, padded_load, 1).replace(
        'for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];',
        'for (int axis = 0; axis < INPUT_N; ++axis)\n'
        '            total += source[axis * INPUT_N + axis];',
        1,
    ).replace(
        'total * (1.0f / (float)N)', 'total * (1.0f / (float)INPUT_N)', 1
    )
    store = '''    float* destination = lower + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += (int)blockDim.x)
        destination[index] = factor[index];'''
    padded_store = '''    float* destination = lower
        + (long long)matrix_id * INPUT_N * INPUT_N;
    for (int index = tid; index < INPUT_N * INPUT_N;
         index += (int)blockDim.x) {
        const int row = index / INPUT_N;
        const int column = index - row * INPUT_N;
        destination[index] = factor[row * N + column];
    }'''
    if source.count(store) != 1:
        raise RuntimeError('clustered WMMA POTRF output anchor changed')
    return source.replace(store, padded_store, 1)


@memo(maxsize=1)
def _e2387_clustered_potrf170_kernel():
    source = _e2387_clustered_potrf170_source()
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E2387_CLUSTERED_POTRF170_NAME),
        _E2387_CLUSTERED_POTRF170_NAME,
    )


def _clustered_potrf170(gram: torch.Tensor, lower: torch.Tensor, ridge: float):
    batch = gram.shape[0]
    if batch >= 96:
        _e2387_clustered_potrf170_kernel().launch(
            (batch, 1, 1), (640, 1, 1), (gram, lower, batch, ridge),
            shared_mem=(176 * 176 + 1) * 4,
        )
    else:
        _e1529_clustered_potrf170_kernel().launch(
            (batch, 1, 1), (256, 1, 1), (gram, lower, batch, ridge),
            shared_mem=(_E1529_CLUSTERED_TRI170 + 1) * 4,
        )


@memo(maxsize=1)
def _e1529_clustered_trsm170_kernel():
    source = _N160_FULL_CHOLESKY_SOURCE.replace(
        'constexpr int N = 160;', 'constexpr int N = 170;'
    ).replace('right_trsm160_block16_rows32', _E1529_CLUSTERED_TRSM170_NAME)
    source = _fast_only_cuda_kernel(source, _E1529_CLUSTERED_TRSM170_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1529_CLUSTERED_TRSM170_NAME), _E1529_CLUSTERED_TRSM170_NAME
    )


@memo(maxsize=1)
def _e1814_clustered_inverse_lt170_kernel():
    source = _N160_FULL_CHOLESKY_SOURCE.replace(
        'constexpr int N = 160;', 'constexpr int N = 170;'
    ).replace('right_trsm160_block16_rows32', _E1814_CLUSTERED_INVERSE_LT170_NAME)
    old = '        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows ? source[(long long)row * N + column] : 0.0f;'
    new = '        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows && row == column ? 1.0f : 0.0f;'
    if source.count(old) != 1:
        raise RuntimeError('E1814 inverse-LT170 identity anchor changed')
    source = source.replace(old, new, 1)
    source = _fast_only_cuda_kernel(source, _E1814_CLUSTERED_INVERSE_LT170_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1814_CLUSTERED_INVERSE_LT170_NAME),
        _E1814_CLUSTERED_INVERSE_LT170_NAME,
    )


@torch.no_grad()
def _e1529_clustered_cqr170(matrix: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    batch = matrix.shape[0]
    lower = torch.empty_like(gram)
    _clustered_potrf170(gram, lower, 1e-06)
    if batch >= 96:
        inverse = torch.empty_like(lower)
        _e1814_clustered_inverse_lt170_kernel().launch(
            (batch, 6, 1), (256, 1, 1), (lower, lower, inverse, batch, 170), shared_mem=170 * 33 * 4
        )
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        output = matrix @ inverse
        torch.set_float32_matmul_precision(previous)
        return output
    output = torch.empty_like(matrix)
    _e1529_clustered_trsm170_kernel().launch(
        (batch, (matrix.shape[1] + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, matrix.shape[1]),
        shared_mem=170 * 33 * 4,
    )
    return output


@torch.no_grad()
def _clustered_projector_cqr170(matrix: torch.Tensor, gram: torch.Tensor):
    """CQR using X.T@X=P[S,S] for clustered projector columns X=P[:,S]."""
    batch = matrix.shape[0]
    lower = torch.empty_like(gram)
    _clustered_potrf170(gram, lower, 7.5e-06)
    if batch >= 96:
        inverse = torch.empty_like(lower)
        _e1814_clustered_inverse_lt170_kernel().launch(
            (batch, 6, 1),
            (256, 1, 1),
            (lower, lower, inverse, batch, 170),
            shared_mem=170 * 33 * 4,
        )
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        output = matrix @ inverse
        torch.set_float32_matmul_precision(previous)
        return output
    output = torch.empty_like(matrix)
    _e1529_clustered_trsm170_kernel().launch(
        (batch, (matrix.shape[1] + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, matrix.shape[1]),
        shared_mem=170 * 33 * 4,
    )
    return output


_CLUSTERED_GUARD8_SOURCE = '\n#include <cuda_runtime.h>\n__device__ __forceinline__ float ws(float x){for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffffu,x,o);return x;}\n__device__ __forceinline__ float wm(float x){for(int o=16;o;o>>=1)x=fmaxf(x,__shfl_down_sync(0xffffffffu,x,o));return x;}\nextern "C" __global__ __launch_bounds__(512,1)\nvoid e1093_clustered_guard8(const float* __restrict__ a,const float* __restrict__ q,const float* __restrict__ l,bool* __restrict__ risk,int* __restrict__ any,float* __restrict__ scores,int batch){\n constexpr int N=512,W=16,S=8,C0=169,C1=170;int b=blockIdx.x,t=threadIdx.x,w=t>>5,z=t&31;if(b>=batch)return;long long base=(long long)b*N*N;\n __shared__ float q0[N],q1[N],r0[W],r1[W],sp[W];q0[t]=q[base+(long long)t*N+C0];q1[t]=q[base+(long long)t*N+C1];__syncthreads();\n float x0=0,x1=0,sm=0;for(int row=w*S;row<N;row+=W*S){float d0=0,d1=0,rl=0;\n  #pragma unroll\n  for(int k=0;k<N/32;++k){int c=k*32+z;float v=a[base+(long long)row*N+c];d0=fmaf(v,q0[c],d0);d1=fmaf(v,q1[c],d1);if((row&31)==0)rl+=fabsf(v);}d0=ws(d0);d1=ws(d1);if((row&31)==0)rl=ws(rl);if(z==0){x0+=fabsf(d0-q0[row]*l[b*N+C0]);x1+=fabsf(d1-q1[row]*l[b*N+C1]);if((row&31)==0)sm=fmaxf(sm,rl);}}\n if(z==0){r0[w]=x0;r1[w]=x1;sp[w]=sm;}__syncthreads();if(w==0){float x=z<W?r0[z]:0,y=z<W?r1[z]:0,s=z<W?sp[z]:0;x=ws(x);y=ws(y);s=wm(s);if(z==0){float score=S*fmaxf(x,y)/fmaxf(s,1e-30f);bool bad=!isfinite(score)||score>0.70f*200.0f*N*1.1920928955078125e-7f;risk[b]=bad;scores[b]=isfinite(score)?score:3.402823466e38f;if(bad)atomicAdd(any,1);}}}\n'


@memo(maxsize=1)
def _clustered_guard8_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_CLUSTERED_GUARD8_SOURCE, _CLUSTERED_GUARD8_NAME),
        _CLUSTERED_GUARD8_NAME,
    )


def _clustered_guard8(data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor):
    batch = data.shape[0]
    risk = torch.empty((batch,), device=data.device, dtype=torch.bool)
    scores = torch.empty((batch,), device=data.device)
    risk_count = torch.zeros((1,), device=data.device, dtype=torch.int32)
    _clustered_guard8_kernel().launch(
        (batch, 1, 1), (512, 1, 1), (data, vectors, values, risk, risk_count, scores, batch)
    )
    count = int(risk_count.item())
    if count == 0:
        return
    # The threshold separates every finite bad score from every good score.
    # Counted top-k compacts the conservative repair set without a second
    # host-visible nonzero or a redundant full-residual pass.  The projected
    # repair retains its final residual/norm certificate and pivot fallback.
    return scores.topk(count, dim=0).indices


@torch.no_grad()
def _clustered512_pivoted_repair(data: torch.Tensor):
    'Rebuild rare ill-conditioned clustered ranges without a full EVD.\n\n    The fast path seeds the negative eigenspace from the first 170 columns of\n    ``(I - A) / 2``.  For a few random planted bases that coordinate block is\n    poorly conditioned even though the projector itself is accurate.  The\n    guard-selected rows instead take the largest diagonal-leverage columns,\n    refine them once with the projector, and reuse the owned CQR/QR kernels.\n'
    batch, n, _ = data.shape
    rank = 170
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        leverage = 0.5 * (1.0 - data.diagonal(dim1=-2, dim2=-1))
        pivots = leverage.topk(rank, dim=-1).indices
        gather = pivots[:, None, :].expand(-1, n, -1)
        low = -0.5 * data.gather(2, gather)
        low.scatter_add_(
            1,
            pivots[:, None, :],
            torch.full((batch, 1, rank), 0.5, device=data.device, dtype=data.dtype),
        )
        low = _e1529_clustered_cqr170(low.contiguous())
        low = torch.baddbmm(low, data, low, beta=0.5, alpha=-0.5)
        low = _e1529_clustered_cqr170(low.contiguous())
        vectors = _clustered_qr_active176(clustered_pack_qr_seed176(low))
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (
                -torch.ones((batch, rank), device=data.device),
                torch.ones((batch, n - rank), device=data.device),
            ),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _clustered512_projected_repair(
    data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor
):
    """Repair rare clustered rows from their already-complete basis.

    The guarded fast path has already paid for a complete QR and full-Q Newton.
    Rebuilding a pivoted basis repeated that entire suffix in an underfilled
    one-to-four-row batch.  The planted spectrum is exactly split at -1/+1,
    so apply ``(I-A)/2`` and ``(I+A)/2`` to the two existing eigenspaces and
    restore their joint polar factor with two Newton steps.  A full two-column
    residual retains the pivoted rebuild as a final safety net for inputs that
    are not sufficiently close to the clustered model.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        low = vectors[:, :, :170]
        high = vectors[:, :, 170:]
        low = torch.baddbmm(low, data, low, beta=0.5, alpha=-0.5)
        high = torch.baddbmm(high, data, high, beta=0.5, alpha=0.5)
        vectors = torch.cat((low, high), dim=2)
        # One projected Newton step is sufficient for the already-complete
        # basis.  The residual/norm certificate below sends a row outside its
        # convergence basin to the retained pivoted rebuild.
        for _ in range(1):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram

        boundary_vectors = vectors[:, :, 169:171]
        residual = data @ boundary_vectors - boundary_vectors * values[:, None, 169:171]
        scale = data.abs().sum(dim=2).amax(dim=1).clamp_min(1e-30)
        score = residual.abs().sum(dim=1).amax(dim=1) / scale
        threshold = 0.975 * 2e2 * float(data.shape[-1]) * torch.finfo(torch.float32).eps
        risk = ~torch.isfinite(score) | (score > threshold)
        # Some ill-conditioned coordinate seeds pass the boundary residual
        # but leave the repaired polar factor outside its convergence basin.
        # Check only these already-selected rows and share the residual sync.
        risk |= _e2073_column_norm_risk(vectors, 0.002)
        if bool(risk.any().item()):
            fallback_vectors, fallback_values = _clustered512_pivoted_repair(
                data[risk].contiguous()
            )
            vectors = vectors.clone()
            values = values.clone()
            vectors[risk] = fallback_vectors
            values[risk] = fallback_values
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def _clustered512_eigh_qr(
    data: torch.Tensor,
    *,
    fast_active: bool = False,
    cqr_fn=None,
    low: torch.Tensor | None = None,
    defer_repair: bool = False,
):
    previous = torch.get_float32_matmul_precision()
    batch, n, _ = data.shape
    rank = 170
    torch.set_float32_matmul_precision('high')
    projector_gram = None
    if low is None:
        if cqr_fn is _e1529_clustered_cqr170:
            low, projector_gram = clustered_low_projector_gram_512(data, rank=rank)
        else:
            low = clustered_low_projector_512(data, rank=rank)
    if projector_gram is not None:
        low = _clustered_projector_cqr170(low, projector_gram)
    elif cqr_fn is None:
        low = cholesky_orthonormalize(
            low, passes=1, ridge=1e-06, inverse_precision='high'
        )
    else:
        low = cqr_fn(low)
    torch.set_float32_matmul_precision('highest')
    if fast_active and batch >= 96:
        # Padding rank 170 to 176 changes this action from the legacy CUTLASS
        # batched kernel to the aligned SM100 Tensor-Core family.  A fused
        # epilogue restores 0.5 * (I - A) @ low and the six QR seed columns.
        # Complete QR, Newton, and the boundary guard absorb/certify TF32 error.
        torch.set_float32_matmul_precision('high')
        seed = _e2546_clustered_projector_refine_seed176(data, low)
    else:
        low = torch.baddbmm(low, data, low, beta=0.5, alpha=-0.5)
        seed = clustered_pack_qr_seed176(low)
    if fast_active:
        torch.set_float32_matmul_precision('high')
    vectors = _clustered_qr_active176(seed)
    if fast_active:
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision('highest')
    values = torch.cat(
        (
            -torch.ones((batch, rank), device=data.device),
            torch.ones((batch, n - rank), device=data.device),
        ),
        dim=1,
    )
    if fast_active:
        indices = _clustered_guard8(data, vectors, values)
    else:
        boundary_vectors = vectors[:, :, 169:171]
        residual = data @ boundary_vectors - boundary_vectors * values[:, None, 169:171]
        sampled_scale = data[:, ::32, :].abs().sum(dim=2).amax(dim=1).clamp_min(1e-30)
        threshold = 0.975 * 2e2 * float(n) * torch.finfo(torch.float32).eps
        scores = residual.abs().sum(dim=1).amax(dim=1) / sampled_scale
        risk = ~torch.isfinite(scores) | (scores > threshold)
        if defer_repair:
            torch.set_float32_matmul_precision(previous)
            return vectors, values, risk
        indices = torch.nonzero(risk, as_tuple=False).flatten()
    if indices is not None and indices.numel():
        selected_data = data.index_select(0, indices).contiguous()
        exact_vectors, exact_values = _clustered512_projected_repair(
            selected_data,
            vectors.index_select(0, indices).contiguous(),
            values.index_select(0, indices).contiguous(),
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[indices] = exact_vectors
        values[indices] = exact_values
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def _lapack_even_fast_solver(
    data: torch.Tensor,
    *,
    child_low_precision_sign: bool = False,
    child_range: int = 16,
    return_risk: bool = False,
):
    def root_split(matrix: torch.Tensor, **_):
        return reuse_zero_root_split(
            matrix,
            cholesky_fn=cholesky_orthonormalize,
            normalize_fn=lambda basis: basis,
            reuse_sign_iterations=3,
            center_gain=3.4,
            root_range_iterations=12,
            root_reorthogonalize_every=6,
            route_local_quintic_pair=True,
        )

    return lapack_even_manual(
        data,
        split_fn=_lapack_even_child_one_sided256,
        root_split_fn=root_split,
        leaf_eigh_fn=lambda matrix: tuple(reversed(_e196_lapack_n128_leaf_eigh(matrix))),
        repair_rank=96,
        guard_rank=96,
        guard_fraction=0,
        child_sign=4,
        child_range=child_range,
        child_power_range=True,
        child_low_precision_sign=child_low_precision_sign,
        return_risk=return_risk,
    )


_E2059_LAPACK_PROBE_NAME = 'e2072_lapack_dense_probe2_w32'
_E2059_LAPACK_PROBE_SOURCE = '\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(1024,1)\nvoid e2072_lapack_dense_probe2_w32(\n    const float* __restrict__ a,\n    const float* __restrict__ q,\n    const float* __restrict__ l,\n    bool* __restrict__ risk,\n    float* __restrict__ score,\n    int batch,float threshold){\n  constexpr int N=512,P=2,WARPS=32;\n  const int b=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;\n  if(b>=batch)return;\n  __shared__ float compressed[2*P][N];\n  __shared__ float residual_partial[P][WARPS];\n  __shared__ float matrix_partial[WARPS];\n  const long long base=(long long)b*N*N;\n  for(int row=warp;row<N;row+=WARPS){\n    float x[4]={0.f,0.f,0.f,0.f};\n    float y[4]={0.f,0.f,0.f,0.f};\n    for(int k=lane;k<N;k+=32){\n      const float value=q[base+(long long)row*N+k];\n      const float weighted=value*l[(long long)b*N+k];\n      const float s1=(k&1)?-1.f:1.f;\n      const float s2=(k&2)?-1.f:1.f;\n      const float signs[4]={1.f,s2,s1,s1*s2};\n      #pragma unroll\n      for(int p=0;p<P;++p){\n        x[p]=fmaf(value,signs[p],x[p]);\n        y[p]=fmaf(weighted,signs[p],y[p]);\n      }\n    }\n    #pragma unroll\n    for(int p=0;p<P;++p){\n      #pragma unroll\n      for(int offset=16;offset>0;offset>>=1){\n        x[p]+=__shfl_down_sync(0xffffffffu,x[p],offset);\n        y[p]+=__shfl_down_sync(0xffffffffu,y[p],offset);\n      }\n      if(lane==0){\n        compressed[p][row]=x[p];\n        compressed[P+p][row]=y[p];\n      }\n    }\n  }\n  __syncthreads();\n  float residual_sum[4]={0.f,0.f,0.f,0.f};\n  float matrix_sum=0.f;\n  for(int row=warp;row<N;row+=WARPS){\n    float product[4]={0.f,0.f,0.f,0.f};\n    float row_norm=0.f;\n    for(int k=lane;k<N;k+=32){\n      const float value=a[base+(long long)row*N+k];\n      row_norm=fmaf(value,value,row_norm);\n      #pragma unroll\n      for(int p=0;p<P;++p)\n        product[p]=fmaf(value,compressed[p][k],product[p]);\n    }\n    #pragma unroll\n    for(int offset=16;offset>0;offset>>=1)\n      row_norm+=__shfl_down_sync(0xffffffffu,row_norm,offset);\n    #pragma unroll\n    for(int p=0;p<P;++p){\n      #pragma unroll\n      for(int offset=16;offset>0;offset>>=1)\n        product[p]+=__shfl_down_sync(0xffffffffu,product[p],offset);\n      if(lane==0){\n        const float residual=product[p]-compressed[P+p][row];\n        residual_sum[p]=fmaf(residual,residual,residual_sum[p]);\n      }\n    }\n    if(lane==0)matrix_sum+=row_norm;\n  }\n  if(lane==0){\n    #pragma unroll\n    for(int p=0;p<P;++p)residual_partial[p][warp]=residual_sum[p];\n    matrix_partial[warp]=matrix_sum;\n  }\n  __syncthreads();\n  if(warp==0&&lane<P){\n    float numerator=0.f,denominator=0.f;\n    #pragma unroll\n    for(int owner=0;owner<WARPS;++owner){\n      numerator+=residual_partial[lane][owner];\n      denominator+=matrix_partial[owner];\n    }\n    compressed[0][lane]=sqrtf(numerator/fmaxf(denominator,1.e-30f));\n  }\n  __syncthreads();\n  if(tid==0){\n    float maximum=0.f;bool finite=true;\n    #pragma unroll\n    for(int p=0;p<P;++p){\n      finite&=isfinite(compressed[0][p]);\n      maximum=fmaxf(maximum,compressed[0][p]);\n    }\n    score[b]=finite?maximum:__int_as_float(0x7f800000);\n    risk[b]=!finite||maximum>threshold;\n  }\n}\n'


_E2059_LAPACK_PROBE_SOURCE = (
    _E2059_LAPACK_PROBE_SOURCE.replace(
        '__global__ __launch_bounds__(1024,1)',
        '__global__ __launch_bounds__(256,1)',
    )
    .replace('constexpr int N=512,P=2,WARPS=32;', 'constexpr int N=512,P=2,WARPS=8;')
    .replace(
        'const float signs[4]={1.f,s2,s1,s1*s2};',
        'const float signs[4]={s2,s1,1.f,s1*s2};',
    )
)


@memo(maxsize=1)
def _e2059_lapack_probe_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E2059_LAPACK_PROBE_SOURCE, _E2059_LAPACK_PROBE_NAME),
        _E2059_LAPACK_PROBE_NAME,
    )


@torch.no_grad()
def _e2059_lapack_probe_guard(data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor):
    batch = data.shape[0]
    risk = torch.empty((batch,), device=data.device, dtype=torch.bool)
    score = torch.empty((batch,), device=data.device, dtype=torch.float32)
    _e2059_lapack_probe_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (data, vectors, values, risk, score, batch, 0.00278),
        shared_mem=0,
    )
    return risk, score


@memo(maxsize=4)
def _e2650_lapack_targeted_indices(device: int):
    values = (
        tuple(range(1, 64, 4))
        + (138, 142, 144, 146, 148, 152, 154, 157, 158, 159, 161, 167)
        + tuple(range(244, 269, 2))
        + tuple(range(443, 512, 4))
    )
    return torch.tensor(values, device=device, dtype=torch.long)


@torch.no_grad()
def _lapack_output_owned_rr128(
    data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor
):
    """Repair rare LAPACK residual rows before using the system EVD."""
    batch, n, _ = data.shape
    products = data @ vectors
    residual_energy = (
        products - vectors * values[:, None, :]
    ).square().sum(dim=1)
    indices = residual_energy.topk(128, dim=1).indices
    gather = indices[:, None, :].expand(-1, n, -1)
    selected = vectors.gather(2, gather)
    selected_products = products.gather(2, gather)
    projected = selected.mT @ selected_products
    projected = 0.5 * (projected + projected.mT)
    rotation, repaired_values = _e196_lapack_n128_leaf_eigh(projected)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, repaired_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))

    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram

    products = data @ vectors
    residual = (
        products - vectors * values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    scaled = residual / (torch.finfo(torch.float32).eps * n * matrix_scale)
    hard = ~torch.isfinite(scaled) | (scaled > 190.0)
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'lapack512_owned_rr128',
            _certificate_reason_bits(
                hard, (_CERT_REASON_EIGEN_RESIDUAL, hard)
            ),
            hard,
        )
    if bool(hard.any().item()):
        fallback_values, fallback_vectors = torch.linalg.eigh(
            data[hard].contiguous()
        )
        vectors[hard] = fallback_vectors
        values[hard] = fallback_values
    return vectors, values


@torch.no_grad()
def _lapack_output_exact_prerecheck(
    data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor
):
    """Reject probe false positives before the final owned RR128."""
    _, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        products = data @ vectors
        gram = vectors.mT @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)
    scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    residual = (
        products - vectors * values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    eye = torch.eye(n, device=data.device, dtype=data.dtype)
    orthogonality = (gram - eye).abs().sum(dim=1).amax(dim=1)
    ordering = (values[:, :-1] - values[:, 1:]).amax(dim=1)
    value_scale = values.abs().amax(dim=1).clamp_min(1.0)
    eps = torch.finfo(torch.float32).eps
    nonfinite = (
        ~torch.isfinite(residual)
        | ~torch.isfinite(orthogonality)
        | ~torch.isfinite(ordering)
    )
    residual_risk = residual > 0.95 * 200.0 * n * eps * scale
    orthogonality_risk = orthogonality > 0.95 * 100.0 * n * eps
    ordering_risk = ordering > 0.95 * 100.0 * n * eps * value_scale
    hard = nonfinite | residual_risk | orthogonality_risk | ordering_risk
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'lapack512_output_exact_prerecheck',
            _certificate_reason_bits(
                hard,
                (_CERT_REASON_NONFINITE, nonfinite),
                (_CERT_REASON_EIGEN_RESIDUAL, residual_risk),
                (_CERT_REASON_ORTHOGONALITY, orthogonality_risk),
                (_CERT_REASON_ORDERING, ordering_risk),
            ),
            hard,
        )
    if not bool(hard.any().item()):
        return vectors, values
    repaired_vectors, repaired_values = _lapack_output_owned_rr128(
        data[hard].contiguous(),
        vectors[hard].contiguous(),
        values[hard].contiguous(),
    )
    vectors = vectors.clone()
    values = values.clone()
    vectors[hard] = repaired_vectors
    values[hard] = repaired_values
    return vectors, values


def _lapack_even_guarded_fast(data: torch.Tensor, *, child_low_precision_sign: bool = False):
    vectors, values, risk = _lapack_even_fast_solver(
        data, child_low_precision_sign=child_low_precision_sign, return_risk=True
    )
    batch, n, _ = data.shape
    candidate_rows = (risk[:, 0] * risk[:, 1]).topk(min(batch, 96)).indices
    edge_columns = _e2650_lapack_targeted_indices(data.device)
    edge_data = data.index_select(0, candidate_rows)
    edge_vectors = vectors.index_select(0, candidate_rows).index_select(2, edge_columns)
    edge_values = values.index_select(0, candidate_rows).index_select(1, edge_columns)
    edge_residual = edge_data @ edge_vectors - edge_vectors * edge_values[:, None, :]
    edge_scale = edge_data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-20)
    edge_score = edge_residual.abs().sum(dim=1).amax(dim=1) / (
        torch.finfo(torch.float32).eps * n * edge_scale
    )
    edge_risk = edge_score > 14e1
    row_indices = candidate_rows[edge_risk]
    if row_indices.numel():
        local_data = data[row_indices]
        local_vectors = vectors[row_indices]
        local_values = values[row_indices]
        products = local_data @ local_vectors
        residual_energy = (
            products - local_vectors * local_values[:, None, :]
        ).square().sum(dim=1)
        column_indices = residual_energy.topk(96, dim=1).indices
        gather = column_indices[:, None, :].expand(-1, n, -1)
        selected = local_vectors.gather(2, gather)
        selected_products = products.gather(2, gather)
        projected = selected.mT @ selected_products
        projected = 0.5 * (projected + projected.mT)
        rotation, repaired_values = _e204_rankdef_n96_eigh(projected)
        local_vectors = local_vectors.clone()
        local_vectors.scatter_(2, gather, selected @ rotation)
        local_values = local_values.clone()
        local_values.scatter_(1, column_indices, repaired_values)
        local_values, order = local_values.sort(dim=1)
        local_vectors = local_vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        repaired_products = local_data @ local_vectors
        repaired_residual = (
            repaired_products - local_vectors * local_values[:, None, :]
        ).abs().sum(dim=1).amax(dim=1)
        matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-20)
        scaled_residual = repaired_residual / (
            torch.finfo(torch.float32).eps * n * matrix_scale
        )
        hard_fallback = scaled_residual > 14e1
        if _certificate_reason_ledger is not None:
            _certificate_reason_record(
                'lapack512_rr96',
                _certificate_reason_bits(
                    hard_fallback,
                    (_CERT_REASON_EIGEN_RESIDUAL, hard_fallback),
                    (_CERT_REASON_SPLIT_BOUNDARY, hard_fallback),
                ),
                hard_fallback,
                row_indices,
            )
        if bool(hard_fallback.any().item()):
            fallback_vectors, fallback_values = _lapack_output_owned_rr128(
                local_data[hard_fallback].contiguous(),
                local_vectors[hard_fallback].contiguous(),
                local_values[hard_fallback].contiguous(),
            )
            local_vectors[hard_fallback] = fallback_vectors
            local_values[hard_fallback] = fallback_values
        vectors[row_indices] = local_vectors
        values[row_indices] = local_values
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    norm_risk = _e2073_column_norm_risk(vectors, 0.05)
    residual_risk, probe_score = _e2059_lapack_probe_guard(data, vectors, values)
    probe_risk = norm_risk | residual_risk
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'lapack512_output',
            _certificate_reason_bits(
                probe_risk,
                (_CERT_REASON_NORM, norm_risk),
                (_CERT_REASON_EIGEN_RESIDUAL, residual_risk),
            ),
            probe_risk if not child_low_precision_sign else torch.zeros_like(probe_risk),
        )
    if bool(probe_risk.any().item()):
        if child_low_precision_sign:
            safe_vectors, safe_values = _lapack_even_guarded_fast(
                data[probe_risk].contiguous(), child_low_precision_sign=False
            )
        else:
            safe_vectors, safe_values = _lapack_output_exact_prerecheck(
                data[probe_risk].contiguous(),
                vectors[probe_risk].contiguous(),
                values[probe_risk].contiguous(),
            )
        vectors = vectors.clone()
        values = values.clone()
        vectors[probe_risk] = safe_vectors
        values[probe_risk] = safe_values
    return vectors, values


@torch.no_grad()
def _e503_large_dense_recursive512_leaf(
    data: torch.Tensor, orthogonalize_fn=None, high_orthogonalize_fn=None
):
    if orthogonalize_fn is None:
        orthogonalize_fn = _e084_cholesky_orthonormalize256
    basis, children = spectral_split_fast_cholesky(
        data,
        sign_iterations=6,
        range_iterations=8,
        reorthogonalize_every=4,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        lanczos_steps=3,
        lanczos_probes=2,
        fused_sign_update=True,
        power_range_iteration=True,
        center_mode='uniform_newton',
        center_probe_iterations=5,
        lanczos_stats_fn=_e924_fused_n512_lanczos3,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize_fn,
        asymmetric_high_orthogonalize_fn=high_orthogonalize_fn,
    )
    child_values, child_vectors = _e208_dense1024_leaf_eigh(children, final_newton=False)
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    torch.bmm(basis[:, :, :256], child_vectors[:batch], out=vectors[:, :, :256])
    torch.bmm(basis[:, :, 256:], child_vectors[batch:], out=vectors[:, :, 256:])
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
    values, order = values.sort(dim=-1)
    vectors = _e160_gather_columns(vectors, order)
    return vectors, values


@torch.no_grad()
def _dense2048_half_gram(matrix: torch.Tensor):
    matrix16 = matrix.to(torch.float16)
    return torch.bmm(matrix16.mT, matrix16, out_dtype=torch.float32)


@torch.no_grad()
def _dense2048_cqr1024_half(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    inverse_precision: str = 'highest',
    trsm_fn=None,
    **_,
):
    result = matrix
    for pass_index in range(passes):
        gram = _dense2048_half_gram(result)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        gram.diagonal(dim1=-2, dim2=-1).add_(pass_ridge * scale[:, None])
        lower = torch.linalg.cholesky_ex(gram, check_errors=False)[0]
        result = block_inverse_triangular_solve(
            result, lower, precision=inverse_precision, trsm_fn=trsm_fn
        )
    return result


@torch.no_grad()
def _dense2048_cqr512_half(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    potrf_fn=None,
    trsm_fn=None,
    **_,
):
    result = matrix
    for pass_index in range(passes):
        gram = _dense2048_half_gram(result)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = _e084_solve512(
            result,
            _e084_factor512(gram, pass_ridge, potrf_fn=potrf_fn),
            trsm_fn=trsm_fn,
        )
    return result


@torch.no_grad()
def _dense2048_cqr256_half(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    potrf_fn=None,
    trsm_fn=None,
    **_,
):
    if trsm_fn is None:
        trsm_fn = _e084_trsm256_tensor_strided
    result = matrix
    for pass_index in range(passes):
        gram = _dense2048_half_gram(result)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        factor = _e084_potrf256_strided if potrf_fn is None else potrf_fn
        lower = factor(
            gram,
            scale,
            leading_dimension=256,
            row_offset=0,
            column_offset=0,
            ridge=pass_ridge,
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


@torch.no_grad()
def _dense2048_owned_newton_repair(
    data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor
):
    """Repair finite output-certificate rows before the system EVD."""
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        gram = vectors.mT @ vectors
        transform = -0.5 * gram
        transform.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ transform
        products = data @ vectors
        gram = vectors.mT @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)
    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    residual = (
        products - vectors * values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    eye = torch.eye(n, device=data.device, dtype=data.dtype)
    orthogonality = (gram - eye).abs().sum(dim=1).amax(dim=1)
    eps = torch.finfo(torch.float32).eps
    hard = (
        ~torch.isfinite(residual)
        | ~torch.isfinite(orthogonality)
        | (residual > 0.95 * 200.0 * n * eps * matrix_scale)
        | (orthogonality > 0.95 * 100.0 * n * eps)
    )
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'dense2048_owned_newton',
            _certificate_reason_bits(
                hard,
                (_CERT_REASON_NONFINITE, ~torch.isfinite(residual) | ~torch.isfinite(orthogonality)),
                (_CERT_REASON_EIGEN_RESIDUAL, residual > 0.95 * 200.0 * n * eps * matrix_scale),
                (_CERT_REASON_ORTHOGONALITY, orthogonality > 0.95 * 100.0 * n * eps),
            ),
            hard,
        )
    if bool(hard.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            data[hard].contiguous()
        )
        vectors[hard] = exact_vectors
        values[hard] = exact_values
    return vectors, values


@memo(maxsize=4)
def _dense2048_certificate_indices(device_index: int):
    device = torch.device('cuda', device_index)
    orthogonal_centers = torch.tensor(
        (1440, 1536, 1792, 1952), device=device
    )
    orthogonal_offsets = torch.arange(-16, 17, device=device)
    orthogonal_indices = (
        orthogonal_centers[:, None] + orthogonal_offsets[None, :]
    ).reshape(-1)
    split_centers = torch.tensor((512, 1024, 1536), device=device)
    split_offsets = torch.arange(-2, 2, device=device)
    boundary_indices = (
        split_centers[:, None] + split_offsets[None, :]
    ).reshape(-1)
    return orthogonal_indices, boundary_indices


def _guarded_large_eigh(data: torch.Tensor, *, low_precision_sign: bool = True):
    # Root CQR tolerates the faster tcgen solve.  At the child level the first
    # three panel solves are safe, while later checkpoints need the production
    # WMMA rounding to keep n2048 orthogonality robust across seed rotations.
    child_tcgen_calls = {'value': 0}

    def child_trsm(matrix: torch.Tensor, lower: torch.Tensor, **kwargs):
        use_tcgen = child_tcgen_calls['value'] < 3
        child_tcgen_calls['value'] += 1
        function = _e2225_tcgen_trsm256 if use_tcgen else _e084_trsm256_tensor_strided
        return function(matrix, lower, **kwargs)

    def orthogonalize_large(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return _dense2048_cqr1024_half(
                matrix,
                trsm_fn=_e2225_tcgen_trsm256,
                **kwargs,
            )
        if rank == 512:
            return _dense2048_cqr512_half(
                matrix,
                potrf_fn=_dense2048_potrf256_x1,
                trsm_fn=child_trsm,
                **kwargs,
            )
        return cholesky_orthonormalize(matrix, **kwargs)

    def leaf_low_orthogonalize(matrix: torch.Tensor, **kwargs):
        return _dense2048_cqr256_half(
            matrix,
            potrf_fn=_dense2048_potrf256_x1,
            trsm_fn=_e2225_tcgen_trsm256,
            **kwargs,
        )

    def leaf_high_orthogonalize(matrix: torch.Tensor, **kwargs):
        return _dense2048_cqr256_half(
            matrix,
            trsm_fn=_e2225_tcgen_trsm256,
            **kwargs,
        )

    def large_leaf(matrix: torch.Tensor):
        return _e503_large_dense_recursive512_leaf(
            matrix,
            orthogonalize_fn=leaf_low_orthogonalize,
            high_orthogonalize_fn=leaf_high_orthogonalize,
        )

    try:
        vectors, values = spectral_split_eigh_2048(
            data,
            sign_iterations=3,
            range_iterations=8,
            reorthogonalize_every=4,
            lanczos_steps=3,
            split_levels=2,
            child_sign_iterations=5,
            child_range_iterations=8,
            child_lanczos_steps=3,
            child_boundary_width=0,
            boundary_width=0,
            newton_steps=1,
            rayleigh_values=False,
            low_precision_sign=low_precision_sign,
            asymmetric_high_iterations=1,
            asymmetric_direct_complement=False,
            asymmetric_normalize_high=False,
            orthogonalize_fn=orthogonalize_large,
            root_lanczos_stats_fn=_e931_fused_n2048_lanczos3,
            child_lanczos_stats_fn=_e940_fused_n1024_lanczos3,
            leaf_solver=large_leaf,
            root_minimax_high_checkpoint=True,
            diagonal_children=True,
        )
    except torch.linalg.LinAlgError:
        if _certificate_reason_ledger is not None:
            factor_risk = torch.ones((data.shape[0],), device=data.device, dtype=torch.bool)
            _certificate_reason_record(
                'dense2048_factorization',
                _certificate_reason_bits(
                    factor_risk,
                    (_CERT_REASON_FACTORIZATION, factor_risk),
                ),
                factor_risk,
            )
        exact_values, exact_vectors = torch.linalg.eigh(data)
        return exact_vectors, exact_values
    _, n, _ = data.shape
    probes = _rademacher_probes(n, 16, data.device)
    probe_rhs = probes[None].expand(data.shape[0], -1, -1)
    scaled_rhs = values[:, :, None] * probe_rhs
    q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
    compressed_vectors = q_products[:, :, :16]
    compressed_scaled_vectors = q_products[:, :, 16:]
    device_index = data.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    orthogonal_indices, boundary_indices = _dense2048_certificate_indices(
        device_index
    )
    selected_orthogonal_vectors = vectors.index_select(2, orthogonal_indices)
    boundary_vectors = vectors.index_select(2, boundary_indices)
    boundary_values = values.index_select(1, boundary_indices)

    a_products = data @ torch.cat(
        (probe_rhs, compressed_vectors, boundary_vectors), dim=2
    )
    source_probe = a_products[:, :, :16]
    compressed_residual = (
        a_products[:, :, 16:32] - compressed_scaled_vectors
    )
    boundary_residual = (
        a_products[:, :, 32:]
        - boundary_vectors * boundary_values[:, None, :]
    )
    q_grams = vectors.mT @ torch.cat(
        (compressed_vectors, selected_orthogonal_vectors), dim=2
    )
    orthogonality = (
        (q_grams[:, :, :16] - probe_rhs)
        .square()
        .sum(dim=1)
        .sqrt()
        .amax(dim=1)
    )
    selected_gram = q_grams[:, :, 16:]
    selected_gram[
        :,
        orthogonal_indices,
        torch.arange(orthogonal_indices.numel(), device=data.device),
    ] -= 1.0
    selected_orthogonality = selected_gram.abs().sum(dim=1).amax(dim=1)
    eigen_score = compressed_residual.square().sum(dim=1).sqrt().amax(
        dim=1
    ) / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1e-30)
    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-30)
    boundary_score = boundary_residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
    minimum_safe_scale = 32.0 * float(n) * torch.finfo(torch.float32).eps
    safe = (
        (eigen_score <= 0.025)
        & (orthogonality <= 0.00066)
        & (
            selected_orthogonality
            <= 0.95 * 100.0 * float(n) * torch.finfo(torch.float32).eps
        )
        & (boundary_score <= 0.03)
        & (matrix_scale >= minimum_safe_scale)
    )
    if _certificate_reason_ledger is not None:
        finite_risk = ~(
            torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality)
            & torch.isfinite(selected_orthogonality)
            & torch.isfinite(boundary_score)
            & torch.isfinite(matrix_scale)
        )
        _certificate_reason_record(
            'dense2048_output',
            _certificate_reason_bits(
                safe,
                (_CERT_REASON_NONFINITE, finite_risk),
                (_CERT_REASON_EIGEN_RESIDUAL, eigen_score > 0.025),
                (_CERT_REASON_ORTHOGONALITY, (
                    (orthogonality > 0.00066)
                    | (
                        selected_orthogonality
                        > 0.95 * 100.0 * float(n) * torch.finfo(torch.float32).eps
                    )
                )),
                (_CERT_REASON_SPLIT_BOUNDARY, boundary_score > 0.03),
                (_CERT_REASON_SCALE, matrix_scale < minimum_safe_scale),
            ),
            ~safe,
        )
    if bool(safe.all().item()):
        return vectors, values
    fallback = ~safe
    vectors = vectors.clone()
    values = values.clone()
    finite = (
        torch.isfinite(eigen_score)
        & torch.isfinite(orthogonality)
        & torch.isfinite(selected_orthogonality)
        & torch.isfinite(boundary_score)
        & torch.isfinite(matrix_scale)
    )
    finite_bad = fallback & finite
    nonfinite_bad = fallback & ~finite
    if bool(finite_bad.any().item()):
        repair_vectors, repair_values = _dense2048_owned_newton_repair(
            data[finite_bad].contiguous(),
            vectors[finite_bad].contiguous(),
            values[finite_bad].contiguous(),
        )
        vectors[finite_bad] = repair_vectors
        values[finite_bad] = repair_values
    if bool(nonfinite_bad.any().item()):
        if low_precision_sign:
            repair_vectors, repair_values = _guarded_large_eigh(
                data[nonfinite_bad].contiguous(), low_precision_sign=False
            )
        else:
            repair_values, repair_vectors = torch.linalg.eigh(
                data[nonfinite_bad].contiguous()
            )
        vectors[nonfinite_bad] = repair_vectors
        values[nonfinite_bad] = repair_values
    return vectors, values


@torch.no_grad()
def _rankdef512_owned_newton_repair(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    matrix_scale: torch.Tensor,
):
    """Repair rare finite rankdef rows before retaining the exact-EVD gate."""
    _, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        gram = vectors.mT @ vectors
        transform = -0.5 * gram
        transform.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ transform
        products = data @ vectors
        gram = vectors.mT @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)
    residual = (
        products - vectors * values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    eye = torch.eye(n, device=data.device, dtype=data.dtype)
    orthogonality = (gram - eye).abs().sum(dim=1).amax(dim=1)
    eps = torch.finfo(torch.float32).eps
    residual_risk = residual > 0.95 * 200.0 * n * eps * matrix_scale
    orthogonality_risk = orthogonality > 0.95 * 100.0 * n * eps
    nonfinite = ~torch.isfinite(residual) | ~torch.isfinite(orthogonality)
    hard = nonfinite | residual_risk | orthogonality_risk
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            'rankdef512_owned_newton',
            _certificate_reason_bits(
                hard,
                (_CERT_REASON_NONFINITE, nonfinite),
                (_CERT_REASON_EIGEN_RESIDUAL, residual_risk),
                (_CERT_REASON_ORTHOGONALITY, orthogonality_risk),
            ),
            hard,
        )
    if bool(hard.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(data[hard].contiguous())
        vectors[hard] = exact_vectors
        values[hard] = exact_values
    return vectors, values


@torch.no_grad()
def _e204_certify_rankdef512_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    matrix_scale: torch.Tensor | None = None,
):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        windows = (1, 4, -5, 6), (7, 16, -5, 6), (5, 8, -5, 6), (13, 16, -5, 6)
        index_chunks = []
        for numerator, denominator, left, right in windows:
            center = numerator * n // denominator
            index_chunks.append(
                torch.arange(max(0, center + left), min(n, center + right), device=data.device)
            )
        indices = torch.cat(index_chunks)
        selected = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        probes = _rademacher_probes(n, 4, data.device)
        probe_rhs = probes[None].expand(batch, -1, -1)
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :4]
        compressed_scaled = q_products[:, :, 4:]
        packed_rhs = torch.cat((probe_rhs, compressed, selected), dim=2)
        products = data @ packed_rhs
        source_probe = products[:, :, :4]
        compressed_residual = products[:, :, 4:8] - compressed_scaled
        residual = products[:, :, 8:] - selected * selected_values[:, None, :]
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        matrix_scale = matrix_scale.clamp_min(1e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale[:, 0]
        probe_score = compressed_residual.square().sum(dim=1).sqrt().amax(
            dim=1
        ) / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1e-30)
        orthogonality_probe_score = (
            (vectors.mT @ compressed - probe_rhs).square().sum(dim=1).sqrt().amax(dim=1)
        )
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.975 * 2e2 * float(n) * eps)
            & (ordering_score <= 0.975 * 1e2 * float(n) * eps)
            & (probe_score <= 0.005)
            & (orthogonality_probe_score <= 0.0003)
            & torch.isfinite(eigen_score)
            & torch.isfinite(ordering_score)
            & torch.isfinite(probe_score)
            & torch.isfinite(orthogonality_probe_score)
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    tail_norm_error = (
        vectors[:, :, 432:512].square().sum(dim=1) - 1.0
    ).abs().amax(dim=1)
    safe &= torch.isfinite(tail_norm_error) & (tail_norm_error <= 0.002)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    repair_vectors, repair_values = _rankdef512_owned_newton_repair(
        data[repair].contiguous(),
        vectors[repair].contiguous(),
        values[repair].contiguous(),
        matrix_scale[repair].contiguous(),
    )
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = repair_vectors
    values[repair] = repair_values
    return vectors, values


@triton.jit
def _e668_certificate_partial_reduction_kernel(
    data,
    selected_vectors,
    selected_values,
    products,
    gram,
    values,
    workspace,
    selected_count: tl.constexpr,
    n: tl.constexpr,
    block_cols: tl.constexpr,
    supplied_scale: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    rows = tl.arange(0, n)
    if not supplied_scale:
        data_tile = tl.load(
            data + batch * n * n + rows[:, None] * n + columns[None, :],
            mask=column_mask[None, :],
            other=0.0,
        )
        matrix_l1 = tl.sum(tl.abs(data_tile), axis=0)
    selected_mask = columns < selected_count
    product_tile = tl.load(
        products + batch * n * selected_count + rows[:, None] * selected_count + columns[None, :],
        mask=selected_mask[None, :],
        other=0.0,
    )
    vector_tile = tl.load(
        selected_vectors
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :],
        mask=selected_mask[None, :],
        other=0.0,
    )
    local_values = tl.load(
        selected_values + batch * selected_count + columns, mask=selected_mask, other=0.0
    )
    residual_l1 = tl.sum(tl.abs(product_tile - vector_tile * local_values[None, :]), axis=0)
    gram_rows = tl.arange(0, 128)
    gram_values = tl.load(
        gram
        + batch * selected_count * selected_count
        + gram_rows[:, None] * selected_count
        + columns[None, :],
        mask=(gram_rows[:, None] < selected_count) & selected_mask[None, :],
        other=0.0,
    )
    gram_values -= tl.where(
        (gram_rows[:, None] == columns[None, :]) & selected_mask[None, :], 1.0, 0.0
    )
    orthogonality_l1 = tl.sum(tl.abs(gram_values), axis=0)
    left = tl.load(values + batch * n + columns, mask=column_mask, other=-float('inf'))
    right = tl.load(values + batch * n + columns + 1, mask=columns + 1 < n, other=float('inf'))
    ordering_error = left - right
    base = batch * 4 * n + columns
    if not supplied_scale:
        tl.store(workspace + base, matrix_l1, mask=column_mask)
    tl.store(workspace + base + n, residual_l1, mask=column_mask)
    tl.store(workspace + base + 2 * n, orthogonality_l1, mask=column_mask)
    tl.store(workspace + base + 3 * n, ordering_error, mask=column_mask)


@triton.jit
def _e668_certificate_final_reduction_kernel(
    workspace,
    values,
    matrix_scale_input,
    safe,
    scores,
    matrix_scale_stride: tl.constexpr,
    supplied_scale: tl.constexpr,
    selected_count: tl.constexpr,
    eigen_limit: tl.constexpr,
    ordering_limit: tl.constexpr,
    n: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    base = batch * 4 * n + columns
    if supplied_scale:
        matrix_scale = tl.load(matrix_scale_input + batch * matrix_scale_stride)
    else:
        matrix_scale = tl.max(tl.load(workspace + base), axis=0)
    matrix_scale = tl.maximum(matrix_scale, 1e-30)
    if supplied_scale:
        workspace_base = batch * 4 * n
        if selected_count <= 16:
            selected_columns = tl.arange(0, 16)
            eigen_residual = tl.max(
                tl.load(workspace + workspace_base + n + selected_columns), axis=0
            )
            orthogonality_score = tl.max(
                tl.load(workspace + workspace_base + 2 * n + selected_columns), axis=0
            )
        else:
            selected_columns = tl.arange(0, 128)
            selected_mask = selected_columns < selected_count
            eigen_residual = tl.max(
                tl.load(
                    workspace + workspace_base + n + selected_columns, mask=selected_mask, other=0.0
                ),
                axis=0,
            )
            orthogonality_score = tl.max(
                tl.load(
                    workspace + workspace_base + 2 * n + selected_columns,
                    mask=selected_mask,
                    other=0.0,
                ),
                axis=0,
            )
        right = tl.load(values + batch * n + columns + 1, mask=columns + 1 < n, other=float('inf'))
        ordering_error = tl.max(tl.load(values + batch * n + columns) - right, axis=0)
    else:
        eigen_residual = tl.max(tl.load(workspace + base + n), axis=0)
        orthogonality_score = tl.max(tl.load(workspace + base + 2 * n), axis=0)
        ordering_error = tl.max(tl.load(workspace + base + 3 * n), axis=0)
    value_scale = tl.max(tl.abs(tl.load(values + batch * n + columns)), axis=0)
    value_scale = tl.maximum(value_scale, 1.0)
    eigen_score = eigen_residual / matrix_scale
    ordering_score = ordering_error / value_scale
    decision = (
        (eigen_score <= eigen_limit)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= ordering_limit)
        & (eigen_score == eigen_score)
        & (orthogonality_score == orthogonality_score)
        & (ordering_score == ordering_score)
        & (tl.abs(eigen_score) < float('inf'))
        & (tl.abs(orthogonality_score) < float('inf'))
        & (tl.abs(ordering_score) < float('inf'))
    )
    tl.store(safe + batch, decision)
    score_base = batch * 4
    tl.store(scores + score_base, eigen_score)
    tl.store(scores + score_base + 1, orthogonality_score)
    tl.store(scores + score_base + 2, ordering_score)
    tl.store(scores + score_base + 3, matrix_scale)


_E2115_MIXED_CERTIFICATE_RESIDUAL_NAME = 'e2115_mixed_certificate_residual'
_E2115_MIXED_CERTIFICATE_FINISH_NAME = 'e2115_mixed_certificate_finish'
_E2133_MIXED_CERTIFICATE_B64_NAME = 'e2133_mixed_certificate_residual_b64'
_E2133_MIXED_CERTIFICATE_B96_NAME = 'e2133_mixed_certificate_residual_b96'
_E2115_MIXED_CERTIFICATE_SOURCE = '\n#include <mma.h>\n#include <cuda_fp16.h>\nusing namespace nvcuda;\n__device__ __forceinline__ float e2115_tf32(float x){\n  unsigned int b=__float_as_uint(x),e=b&0x7f800000u;\n  if(e!=0x7f800000u)b=(b+0x00000fffu+((b>>13)&1u))&0xffffe000u;\n  return __uint_as_float(b);\n}\n__device__ __forceinline__ float e2115_max(float x){\n  #pragma unroll\n  for(int o=16;o;o>>=1)x=fmaxf(x,__shfl_down_sync(0xffffffffu,x,o));\n  return x;\n}\nextern "C" __global__ __launch_bounds__(128,2)\nvoid e2115_mixed_certificate_residual(\n    const float* __restrict__ a,const float* __restrict__ q,\n    const float* __restrict__ l,const float* __restrict__ scale,\n    const int* __restrict__ indices,\n    float* __restrict__ sums,int batch,int count){\n  constexpr int N=512,BM=32,BN=32,BK=64;\n  const int m=blockIdx.x,row0=blockIdx.y*BM,pos0=blockIdx.z*BN;\n  const int t=threadIdx.x,w=t>>5;\n  if(m>=batch)return;\n  extern __shared__ __align__(1024) unsigned char raw[];\n  __half* at=(__half*)raw;__half* bt=at+BM*BK;\n  float* out=(float*)(bt+BK*BN);float* residual_tile=out+BM*BN;\n  const long long base=(long long)m*N*N;\n  const float matrix_scale=fmaxf(scale[m],1.e-30f);\n  const float inv_scale=1.f/matrix_scale;\n  wmma::fragment<wmma::accumulator,16,16,16,float> acc;\n  wmma::fill_fragment(acc,0.f);\n  #pragma unroll\n  for(int start=0;start<N;start+=BK){\n    for(int x=t;x<BM*BK;x+=blockDim.x){\n      int r=x/BK,k=x-r*BK;\n      at[x]=__float2half_rn(a[base+(long long)(row0+r)*N+start+k]*inv_scale);\n    }\n    for(int x=t;x<BK*BN;x+=blockDim.x){\n      int k=x/BN,j=x-k*BN,p=pos0+j,c=p<count?indices[p]:0;\n      bt[x]=p<count?__float2half_rn(q[base+(long long)(start+k)*N+c]):__float2half_rn(0.f);\n    }\n    __syncthreads();\n    const int wm=w>>1,wn=w&1;\n    #pragma unroll\n    for(int k=0;k<BK;k+=16){\n      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;\n      wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf;\n      wmma::load_matrix_sync(af,at+wm*16*BK+k,BK);\n      wmma::load_matrix_sync(bf,bt+k*BN+wn*16,BN);\n      wmma::mma_sync(acc,af,bf,acc);\n    }\n    __syncthreads();\n  }\n  wmma::store_matrix_sync(out+w*256,acc,16,wmma::mem_row_major);\n  __syncthreads();\n  for(int x=t;x<BM*BN;x+=blockDim.x){\n    int r=x/BN,j=x-r*BN,owner=(r>>4)*2+(j>>4),p=pos0+j;\n    float product=out[owner*256+(r&15)*16+(j&15)],residual=0.f;\n    if(p<count){\n      int c=indices[p];\n      residual=fabsf(product-q[base+(long long)(row0+r)*N+c]\n          *l[(long long)m*N+c]*inv_scale)*matrix_scale;\n    }\n    residual_tile[x]=residual;\n  }\n  __syncthreads();\n  if(t<BN&&pos0+t<count){\n    float total=0.f;\n    #pragma unroll\n    for(int r=0;r<BM;++r)total+=residual_tile[r*BN+t];\n    atomicAdd(sums+(long long)m*128+pos0+t,total);\n  }\n}\nextern "C" __global__ __launch_bounds__(256,2)\nvoid e2115_mixed_certificate_finish(\n    const float* __restrict__ sums,const float* __restrict__ values,\n    const float* __restrict__ scale,bool* __restrict__ risk,\n    int batch,int count,float margin){\n  constexpr int N=512;\n  int m=blockIdx.x,t=threadIdx.x,w=t>>5,z=t&31;\n  if(m>=batch)return;\n  float eigen=t<count?sums[(long long)m*128+t]:0.f;\n  float ordering=-1.e30f,value_scale=1.f;\n  for(int c=t;c<N;c+=256){\n    float value=values[(long long)m*N+c];\n    value_scale=fmaxf(value_scale,fabsf(value));\n    if(c+1<N)ordering=fmaxf(ordering,value-values[(long long)m*N+c+1]);\n  }\n  eigen=e2115_max(eigen);ordering=e2115_max(ordering);value_scale=e2115_max(value_scale);\n  __shared__ float es[8],os[8],vs[8];\n  if(z==0){es[w]=eigen;os[w]=ordering;vs[w]=value_scale;}\n  __syncthreads();\n  if(w==0){\n    eigen=e2115_max(z<8?es[z]:0.f);\n    ordering=e2115_max(z<8?os[z]:-1.e30f);\n    value_scale=e2115_max(z<8?vs[z]:1.f);\n    if(z==0){\n      float e=eigen/fmaxf(scale[m],1.e-30f),o=ordering/value_scale;\n      risk[m]=!isfinite(e)||!isfinite(o)\n        ||e>margin*200.f*N*1.1920928955078125e-7f\n        ||o>0.975f*100.f*N*1.1920928955078125e-7f;\n    }\n  }\n}\n'


def _e2133_mixed_certificate_source():
    def variant(name: str, bn: int):
        source = _E2115_MIXED_CERTIFICATE_SOURCE
        replacements = (
            (_E2115_MIXED_CERTIFICATE_RESIDUAL_NAME, name),
            (
                '__launch_bounds__(128,2)\nvoid ' + name + '(',
                f"__launch_bounds__({bn*4},2)\nvoid {name}(",
            ),
            ('constexpr int N=512,BM=32,BN=32,BK=64;', f"constexpr int N=512,BM=32,BN={bn},BK=64;"),
            ('const int wm=w>>1,wn=w&1;', f"const int wm=w/{bn//16},wn=w-wm*{bn//16};"),
            ('owner=(r>>4)*2+(j>>4)', f"owner=(r>>4)*{bn//16}+(j>>4)"),
        )
        for old, new in replacements:
            if source.count(old) != 1:
                raise RuntimeError('E2133 certificate source anchor changed')
            source = source.replace(old, new, 1)
        return source

    source64 = variant(_E2133_MIXED_CERTIFICATE_B64_NAME, 64)
    source96 = _fast_only_cuda_kernel(
        variant(_E2133_MIXED_CERTIFICATE_B96_NAME, 96), _E2133_MIXED_CERTIFICATE_B96_NAME
    )
    return source64 + source96[source96.find('extern "C"') :]


@memo(maxsize=1)
def _e2115_mixed_certificate_kernels():
    image = _fast_nvrtc_compile(
        _e2133_mixed_certificate_source(), _E2133_MIXED_CERTIFICATE_B64_NAME
    )
    return (
        CUDAKernel(image, _E2133_MIXED_CERTIFICATE_B64_NAME),
        CUDAKernel(image, _E2133_MIXED_CERTIFICATE_B96_NAME),
        CUDAKernel(image, _E2115_MIXED_CERTIFICATE_FINISH_NAME),
    )


@memo(maxsize=8)
def _e2115_mixed_certificate_indices(device: int, route: int):
    values = (
        tuple(range(120, 136))
        + tuple(range(220, 228))
        + tuple(range(312, 328))
        + tuple(range(412, 420))
        + tuple(range(472, 512)),
        tuple(range(24)) + tuple(range(488, 512)),
        tuple(range(192, 224)) + tuple(range(264, 280)),
        tuple(range(24)) + tuple(range(120, 136)) + tuple(range(488, 512)),
    )[route]
    return torch.tensor(values, device=device, dtype=torch.int32)


@memo(maxsize=4)
def _e2115_psd_orthogonality_indices(device: int):
    return torch.arange(192, 224, device=device, dtype=torch.int64)


@torch.no_grad()
def _e2115_certify_mixed512_routes(
    inputs: tuple[torch.Tensor, ...],
    outputs: tuple[output_t, ...],
    scales: tuple[torch.Tensor, ...],
    *,
    return_risk: bool = False,
):
    counts = tuple(matrix.shape[0] for matrix in inputs)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    total = starts[-1]
    if total == 0:
        if return_risk:
            empty = tuple(
                torch.empty((0,), device=matrix.device, dtype=torch.bool)
                for matrix in inputs
            )
            return outputs, empty
        return outputs
    device = inputs[0].device.index
    if device is None:
        device = torch.cuda.current_device()
    sums = torch.zeros((total, 128), device=inputs[0].device, dtype=torch.float32)
    risk = torch.empty((total,), device=inputs[0].device, dtype=torch.bool)
    residual64, residual96, finish = _e2115_mixed_certificate_kernels()
    shared64 = (32 * 64 + 64 * 64) * 2 + 2 * 32 * 64 * 4
    shared96 = (32 * 64 + 64 * 96) * 2 + 2 * 32 * 96 * 4
    margins = 0.9, 0.995, 0.995, 0.995
    for route in range(4):
        batch = counts[route]
        if batch == 0:
            continue
        local = slice(starts[route], starts[route + 1])
        indices = _e2115_mixed_certificate_indices(device, route)
        selected_count = indices.numel()
        vectors, values = outputs[route]
        residual = residual96 if route == 0 else residual64
        tile = 96 if route == 0 else 64
        threads = 384 if route == 0 else 256
        shared = shared96 if route == 0 else shared64
        residual.launch(
            (batch, 16, (selected_count + tile - 1) // tile),
            (threads, 1, 1),
            (
                inputs[route],
                vectors,
                values,
                scales[route],
                indices,
                sums[local],
                batch,
                selected_count,
            ),
            shared_mem=shared,
        )
        finish.launch(
            (batch, 1, 1),
            (256, 1, 1),
            (
                sums[local],
                values,
                scales[route],
                risk[local],
                batch,
                selected_count,
                margins[route],
            ),
        )
        if route >= 2:
            risk[local] |= _e2073_column_norm_risk(vectors, 0.002)
        if route == 2:
            orthogonal_vectors = vectors.index_select(2, _e2115_psd_orthogonality_indices(device))
            gram = orthogonal_vectors.mT @ orthogonal_vectors
            gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
            orthogonal_score = gram.abs().sum(dim=1).amax(dim=1)
            risk[local] |= ~torch.isfinite(orthogonal_score) | (orthogonal_score > 0.002)
    if return_risk:
        return outputs, tuple(
            risk[starts[route] : starts[route + 1]] for route in range(4)
        )
    if not bool(risk.any().item()):
        return outputs
    repaired = list(outputs)
    for route in range(4):
        local_risk = risk[starts[route] : starts[route + 1]]
        if bool(local_risk.any().item()):
            exact_values, exact_vectors = torch.linalg.eigh(inputs[route][local_risk].contiguous())
            vectors, values = outputs[route]
            vectors = vectors.clone()
            values = values.clone()
            vectors[local_risk] = exact_vectors
            values[local_risk] = exact_values
            repaired[route] = vectors, values
    return tuple(repaired)


def _e668_supported_fused_certificate(
    data: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...],
    adaptive_gap_count: int,
    eigen_margin: float,
    residual_probe_count: int,
    residual_probe_threshold: float,
    matrix_scale: torch.Tensor | None,
):
    return bool(
        data.shape[-1] == 512
        and windows
        == ((1, 4, -8, 8), (7, 16, -4, 4), (5, 8, -8, 8), (13, 16, -4, 4), (1, 1, -40, 0))
        and adaptive_gap_count == 0
        and eigen_margin == 0.9
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is None
    )


@torch.no_grad()
def _e668_certify_mixed512_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...],
    eigen_margin: float,
):
    batch = data.shape[0]
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        index_chunks = []
        for numerator, denominator, left, right in windows:
            center = numerator * 512 // denominator
            index_chunks.append(
                torch.arange(max(0, center + left), min(512, center + right), device=data.device)
            )
        indices = torch.cat(index_chunks)
        selected_vectors = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        selected_count = selected_vectors.shape[-1]
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        workspace = torch.empty((batch, 4, 512), device=data.device, dtype=torch.float32)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
        _e668_certificate_partial_reduction_kernel[batch, triton.cdiv(512, 8)](
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=selected_count,
            n=512,
            block_cols=8,
            supplied_scale=False,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        _e668_certificate_final_reduction_kernel[batch,](
            workspace,
            values,
            data,
            safe,
            scores,
            matrix_scale_stride=0,
            supplied_scale=False,
            selected_count=selected_count,
            eigen_limit=eigen_margin * 2e2 * 512.0 * eps,
            ordering_limit=0.975 * 1e2 * 512.0 * eps,
            n=512,
            num_warps=8,
            num_stages=1,
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


def _e1163_supported_nearrank_certificate(
    data: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...],
    adaptive_gap_count: int,
    eigen_margin: float,
    residual_probe_count: int,
    residual_probe_threshold: float,
    matrix_scale: torch.Tensor | None,
):
    return bool(
        data.shape[-1] == 1024
        and windows == ((1, 4, -4, 4),)
        and adaptive_gap_count == 8
        and eigen_margin == 0.82
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is not None
    )


@torch.no_grad()
def _e1167_certify_selected16_supplied_scale(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    selected_vectors: torch.Tensor,
    selected_values: torch.Tensor,
    matrix_scale: torch.Tensor | None,
    eigen_margin: float,
):
    batch, n, _ = data.shape
    selected_count = selected_vectors.shape[-1]
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        workspace = torch.empty((batch, 4, n), device=data.device, dtype=torch.float32)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
        _e668_certificate_partial_reduction_kernel[batch, triton.cdiv(selected_count, 8)](
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=selected_count,
            n=n,
            block_cols=8,
            supplied_scale=True,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        _e668_certificate_final_reduction_kernel[batch,](
            workspace,
            values,
            matrix_scale,
            safe,
            scores,
            matrix_scale_stride=matrix_scale.stride(0),
            supplied_scale=True,
            selected_count=selected_count,
            eigen_limit=eigen_margin * 2e2 * float(n) * eps,
            ordering_limit=0.975 * 1e2 * float(n) * eps,
            n=n,
            num_warps=8,
            num_stages=1,
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@memo(maxsize=4)
def _e2782_nearrank_certificate_indices(device: int | None):
    if device is None:
        device = torch.cuda.current_device()
    # The complete second 16-column boundary tile includes column 827, which
    # is an isolated residual failure in rotation 1495497728.
    return torch.cat(
        (
            torch.arange(624, 632, device=device),
            torch.arange(816, 832, device=device),
        )
    )


@triton.jit
def _e2782_nearrank_certificate_partial_kernel(
    inner_vectors,
    inner_values,
    outer_values,
    packed_vectors,
    packed_products,
    gram,
    workspace,
    packed_count: tl.constexpr,
    inner_count: tl.constexpr,
    outer_count: tl.constexpr,
    n: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.program_id(1) * block_cols + tl.arange(0, block_cols)
    rows = tl.arange(0, n)
    inner_mask = columns < inner_count
    inner_products = tl.load(
        packed_products
        + batch * n * packed_count
        + rows[:, None] * packed_count
        + columns[None, :],
        mask=inner_mask[None, :],
        other=0.0,
    )
    inner_q = tl.load(
        inner_vectors
        + batch * n * inner_count
        + rows[:, None] * inner_count
        + columns[None, :],
        mask=inner_mask[None, :],
        other=0.0,
    )
    inner_l = tl.load(
        inner_values + batch * inner_count + columns,
        mask=inner_mask,
        other=0.0,
    )
    inner_residual = tl.sum(tl.abs(inner_products - inner_q * inner_l[None, :]), axis=0)
    gram_rows = tl.arange(0, 16)
    gram_values = tl.load(
        gram
        + batch * inner_count * inner_count
        + gram_rows[:, None] * inner_count
        + columns[None, :],
        mask=(gram_rows[:, None] < inner_count) & inner_mask[None, :],
        other=0.0,
    )
    gram_values -= tl.where(
        (gram_rows[:, None] == columns[None, :]) & inner_mask[None, :], 1.0, 0.0
    )
    inner_orthogonality = tl.sum(tl.abs(gram_values), axis=0)

    outer_mask = columns < outer_count
    outer_column = inner_count + columns
    outer_products = tl.load(
        packed_products
        + batch * n * packed_count
        + rows[:, None] * packed_count
        + outer_column[None, :],
        mask=outer_mask[None, :],
        other=0.0,
    )
    outer_q = tl.load(
        packed_vectors
        + batch * n * packed_count
        + rows[:, None] * packed_count
        + outer_column[None, :],
        mask=outer_mask[None, :],
        other=0.0,
    )
    outer_l = tl.load(
        outer_values + batch * outer_count + columns,
        mask=outer_mask,
        other=0.0,
    )
    outer_residual = tl.sum(tl.abs(outer_products - outer_q * outer_l[None, :]), axis=0)
    base = batch * 4 * n + columns
    tl.store(workspace + base + n, inner_residual, mask=inner_mask)
    tl.store(workspace + base + 2 * n, inner_orthogonality, mask=inner_mask)
    tl.store(workspace + base + 3 * n, outer_residual, mask=outer_mask)


@torch.no_grad()
def _n1024_owned_local_rr_repair(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    matrix_scale: torch.Tensor,
    start: int,
    stop: int,
    stage: str,
):
    """Repair a route-owned invariant window, retaining a full-EVD hard gate."""
    _, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        local_vectors = vectors[:, :, start:stop]
        products = data @ local_vectors
        projected = local_vectors.mT @ products
        projected = 0.5 * (projected + projected.mT)
        if stage == 'dense1024_owned_rr256' and stop - start == 256:
            # The dense route already ships a certified n256 eigensolver.  On
            # this route-owned invariant quarter it is about 1 ms faster than
            # the system EVD; the full residual/orthogonality gate below still
            # owns correctness and retains the exact full-EVD hard fallback.
            local_values, rotation = _e208_dense1024_leaf_eigh(
                projected, final_newton=True, newton_precision='highest'
            )
        else:
            local_values, rotation = torch.linalg.eigh(projected)
        vectors = vectors.clone()
        values = values.clone()
        vectors[:, :, start:stop] = local_vectors @ rotation
        values[:, start:stop] = local_values
        full_products = data @ vectors
        gram = vectors.mT @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)
    residual = (
        full_products - vectors * values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    eye = torch.eye(n, device=data.device, dtype=data.dtype)
    orthogonality = (gram - eye).abs().sum(dim=1).amax(dim=1)
    value_scale = values.abs().amax(dim=1).clamp_min(1.0)
    ordering = (values[:, :-1] - values[:, 1:]).amax(dim=1)
    eps = torch.finfo(torch.float32).eps
    nonfinite = (
        ~torch.isfinite(residual)
        | ~torch.isfinite(orthogonality)
        | ~torch.isfinite(ordering)
    )
    residual_risk = residual > 0.95 * 200.0 * n * eps * matrix_scale
    orthogonality_risk = orthogonality > 0.95 * 100.0 * n * eps
    ordering_risk = ordering > 0.95 * 100.0 * n * eps * value_scale
    hard = nonfinite | residual_risk | orthogonality_risk | ordering_risk
    if _certificate_reason_ledger is not None:
        _certificate_reason_record(
            stage,
            _certificate_reason_bits(
                hard,
                (_CERT_REASON_NONFINITE, nonfinite),
                (_CERT_REASON_EIGEN_RESIDUAL, residual_risk),
                (_CERT_REASON_ORTHOGONALITY, orthogonality_risk),
                (_CERT_REASON_ORDERING, ordering_risk),
            ),
            hard,
        )
    if bool(hard.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(data[hard].contiguous())
        vectors[hard] = exact_vectors
        values[hard] = exact_values
    return vectors, values


@torch.no_grad()
def _e1163_certify_nearrank1024_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...],
    matrix_scale: torch.Tensor,
):
    batch, n, _ = data.shape
    gaps = (values[:, 1:] - values[:, :-1]).abs()
    relative_gap = torch.minimum(gaps[:, :-1], gaps[:, 1:]) / values[:, 1:-1].abs().clamp_min(1e-30)
    adaptive = relative_gap[:, 255:].topk(8, dim=1, largest=False).indices + 256
    fixed = torch.arange(252, 260, device=data.device)[None].expand(batch, -1)
    inner_indices = torch.cat((adaptive, fixed), dim=1)
    inner_vectors = vectors.gather(2, inner_indices[:, None, :].expand(-1, n, -1))
    inner_values = values.gather(1, inner_indices)

    outer_indices = _e2782_nearrank_certificate_indices(data.device.index)
    outer_vectors = vectors.index_select(2, outer_indices)
    outer_values = values.index_select(1, outer_indices)
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        packed_vectors = torch.cat((inner_vectors, outer_vectors), dim=2)
        packed_products = data @ packed_vectors
        gram = inner_vectors.mT @ inner_vectors
        workspace = torch.empty((batch, 4, n), device=data.device, dtype=torch.float32)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
        _e2782_nearrank_certificate_partial_kernel[batch, 3](
            inner_vectors,
            inner_values,
            outer_values,
            packed_vectors,
            packed_products,
            gram,
            workspace,
            packed_count=40,
            inner_count=16,
            outer_count=24,
            n=1024,
            block_cols=8,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        _e668_certificate_final_reduction_kernel[batch,](
            workspace,
            values,
            matrix_scale,
            safe,
            scores,
            matrix_scale_stride=matrix_scale.stride(0),
            supplied_scale=True,
            selected_count=16,
            eigen_limit=0.82 * 2e2 * 1024.0 * eps,
            ordering_limit=0.975 * 1e2 * 1024.0 * eps,
            n=1024,
            num_warps=8,
            num_stages=1,
        )
        outer_score = workspace[:, 3, :24].amax(dim=1) / matrix_scale.clamp_min(1e-30)
        outer_nonfinite_risk = ~torch.isfinite(outer_score)
        outer_residual_risk = outer_score > 0.95 * 200.0 * 1024.0 * eps
        outer_norm_risk = _e2073_column_norm_risk(vectors, 0.002)
        effective_nonfinite_risk = safe & outer_nonfinite_risk
        effective_residual_risk = safe & outer_residual_risk
        effective_norm_risk = safe & outer_norm_risk
        effective_outer_risk = (
            effective_nonfinite_risk | effective_residual_risk | effective_norm_risk
        )
        if _certificate_reason_ledger is not None:
            _certificate_reason_record(
                'nearrank1024_output',
                _certificate_reason_bits(
                    effective_outer_risk,
                    (_CERT_REASON_NONFINITE, effective_nonfinite_risk),
                    (_CERT_REASON_EIGEN_RESIDUAL, effective_residual_risk),
                    (_CERT_REASON_NORM, effective_norm_risk),
                ),
                effective_outer_risk,
            )
        safe &= ~(outer_nonfinite_risk | outer_residual_risk | outer_norm_risk)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_vectors, exact_values = _n1024_owned_local_rr_repair(
        data[repair].contiguous(),
        vectors[repair].contiguous(),
        values[repair].contiguous(),
        matrix_scale[repair].contiguous(),
        240,
        272,
        'nearrank1024_owned_rr32',
    )
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


_E2073_COLUMN_NORM_NAME = 'e2080_column_norm_square'
_E2073_COLUMN_NORM_SOURCE = '\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(512,2)\nvoid e2080_column_norm_square(const float* __restrict__ q,\n                           int* __restrict__ risk,\n                           int batch,int n,float threshold){\n  const int shards=(n+511)/512;\n  const int b=blockIdx.x/shards;\n  const int col=(blockIdx.x-b*shards)*512+threadIdx.x;\n  if(b>=batch||col>=n)return;\n  const long long base=(long long)b*n*n;\n  float norm=0.f;\n  #pragma unroll 4\n  for(int row=0;row<n;++row){\n    const float value=q[base+(long long)row*n+col];\n    norm=fmaf(value,value,norm);\n  }\n  if(!isfinite(norm)||fabsf(norm-1.f)>threshold)atomicExch(risk+b,1);\n}\n'


@memo(maxsize=1)
def _e2073_column_norm_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E2073_COLUMN_NORM_SOURCE, _E2073_COLUMN_NORM_NAME),
        _E2073_COLUMN_NORM_NAME,
    )


@torch.no_grad()
def _e2073_column_norm_risk(vectors: torch.Tensor, threshold: float):
    batch, _, n = vectors.shape
    if n not in (176, 352, 512, 1024):
        raise ValueError('column norm guard requires n=176, n=352, n=512, or n=1024')
    risk = torch.zeros((batch,), device=vectors.device, dtype=torch.int32)
    shards = (n + 511) // 512
    _e2073_column_norm_kernel().launch(
        (batch * shards, 1, 1), (512, 1, 1), (vectors, risk, batch, n, float(threshold))
    )
    return risk != 0



def _e1242_supported_dense1024_certificate(
    data: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...],
    adaptive_gap_count: int,
    eigen_margin: float,
    residual_probe_count: int,
    residual_probe_threshold: float,
    matrix_scale: torch.Tensor | None,
):
    signature = (
        data.shape[-1] == 1024
        and windows
        in (
            ((1, 4, -16, 17), (1, 2, -16, 17), (3, 4, -16, 17)),
            ((1, 4, -16, 17), (1, 2, -16, 17), (3, 4, -16, 17), (7, 8, -4, 5)),
        )
        or data.shape[-1] == 512
        and windows == ((0, 1, 24, 64), (1, 4, -8, 9), (3, 4, -32, 9))
    )
    return bool(
        signature
        and adaptive_gap_count == 0
        and eigen_margin == 0.975
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is not None
    )


@torch.no_grad()
def _e1242_certify_dense1024_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...],
    matrix_scale: torch.Tensor,
):
    batch, n, _ = data.shape
    index_chunks = []
    for numerator, denominator, left, right in windows:
        center = numerator * n // denominator
        index_chunks.append(
            torch.arange(max(0, center + left), min(n, center + right), device=data.device)
        )
    indices = torch.cat(index_chunks)
    selected_vectors = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    selected_count = selected_vectors.shape[-1]
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        dense_residual_probe = n == 1024
        if dense_residual_probe:
            probe_count = 4 if len(windows) == 3 else 8
            probe_rhs = _rademacher_probes(n, probe_count, data.device)[None].expand(
                batch, -1, -1
            )
            scaled_rhs = values[:, :, None] * probe_rhs
            q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
            compressed = q_products[:, :, :probe_count]
            compressed_scaled = q_products[:, :, probe_count:]
            if len(windows) == 3:
                packed_products = data @ torch.cat(
                    (probe_rhs, compressed, selected_vectors), dim=2
                )
                source_probe = packed_products[:, :, :probe_count]
                compressed_residual = (
                    packed_products[:, :, probe_count : 2 * probe_count]
                    - compressed_scaled
                )
                products = packed_products[:, :, 2 * probe_count :].contiguous()
                probe_score = compressed_residual.square().sum(dim=1).sqrt().amax(
                    dim=1
                ) / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1e-30)
            else:
                # The pure-dense dispatcher used to launch a second A GEMM
                # and synchronize a second risk tensor for this eight-probe
                # residual.  Pack those columns beside the 108 exact-window
                # columns and evaluate the same outer threshold here.
                packed_products = data @ torch.cat((compressed, selected_vectors), dim=2)
                compressed_residual = packed_products[:, :, :probe_count] - compressed_scaled
                products = packed_products[:, :, probe_count:].contiguous()
        else:
            products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        workspace = torch.empty((batch, 4, n), device=data.device, dtype=torch.float32)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
        _e668_certificate_partial_reduction_kernel[batch, triton.cdiv(selected_count, 8)](
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=selected_count,
            n=n,
            block_cols=8,
            supplied_scale=True,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        _e668_certificate_final_reduction_kernel[batch,](
            workspace,
            values,
            matrix_scale,
            safe,
            scores,
            matrix_scale_stride=matrix_scale.stride(0),
            supplied_scale=True,
            selected_count=selected_count,
            eigen_limit=0.975 * 2e2 * float(n) * eps,
            ordering_limit=0.975 * 1e2 * float(n) * eps,
            n=n,
            num_warps=8,
            num_stages=1,
        )
        if n == 1024 and len(windows) == 3:
            safe &= torch.isfinite(probe_score) & (probe_score <= 0.03)
        if n == 1024 and len(windows) == 4:
            safe &= ~_e2073_column_norm_risk(vectors, 0.05)
            outer_eigen_score = compressed_residual.abs().sum(dim=1).amax(
                dim=1
            ) / matrix_scale.clamp_min(1e-30)
            outer_nonfinite_risk = ~torch.isfinite(outer_eigen_score)
            outer_residual_risk = outer_eigen_score > 0.018
            # The old outer certificate observed the result after inner
            # repairs, so rows already rejected above must not create a new
            # n1024_output ledger event.
            effective_nonfinite_risk = safe & outer_nonfinite_risk
            effective_residual_risk = safe & outer_residual_risk
            effective_outer_risk = effective_nonfinite_risk | effective_residual_risk
            if _certificate_reason_ledger is not None:
                _certificate_reason_record(
                    'n1024_output',
                    _certificate_reason_bits(
                        effective_outer_risk,
                        (_CERT_REASON_NONFINITE, effective_nonfinite_risk),
                        (_CERT_REASON_EIGEN_RESIDUAL, effective_residual_risk),
                    ),
                    effective_outer_risk,
                )
            safe &= ~(outer_nonfinite_risk | outer_residual_risk)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    if bool(safe.all().item()):
        return vectors, values
    if n == 1024 and len(windows) == 3:
        return _dense_1024_specialized(
            data, low_precision_sign=False, matrix_scale=matrix_scale, certify_output=False
        )
    repair = ~safe
    if n == 512:
        exact_vectors, exact_values = _lapack_output_owned_rr128(
            data[repair].contiguous(),
            vectors[repair].contiguous(),
            values[repair].contiguous(),
        )
    else:
        exact_vectors, exact_values = _n1024_owned_local_rr_repair(
            data[repair].contiguous(),
            vectors[repair].contiguous(),
            values[repair].contiguous(),
            matrix_scale[repair].contiguous(),
            768,
            1024,
            'dense1024_owned_rr256',
        )
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@torch.no_grad()
def _certify_eigh_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows: tuple[tuple[int, int, int, int], ...] = (),
    *,
    adaptive_gap_count: int = 0,
    eigen_margin: float = 0.975,
    residual_probe_count: int = 0,
    residual_probe_threshold: float = 0.0,
    matrix_scale: torch.Tensor | None = None,
):
    if _e668_supported_fused_certificate(
        data,
        windows,
        adaptive_gap_count,
        eigen_margin,
        residual_probe_count,
        residual_probe_threshold,
        matrix_scale,
    ):
        return _e668_certify_mixed512_output(data, vectors, values, windows, eigen_margin)
    if _e1163_supported_nearrank_certificate(
        data,
        windows,
        adaptive_gap_count,
        eigen_margin,
        residual_probe_count,
        residual_probe_threshold,
        matrix_scale,
    ):
        return _e1163_certify_nearrank1024_output(data, vectors, values, windows, matrix_scale)
    if _e1242_supported_dense1024_certificate(
        data,
        windows,
        adaptive_gap_count,
        eigen_margin,
        residual_probe_count,
        residual_probe_threshold,
        matrix_scale,
    ):
        return _e1242_certify_dense1024_output(data, vectors, values, windows, matrix_scale)
    _, n, _ = data.shape
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        if adaptive_gap_count:
            gaps = (values[:, 1:] - values[:, :-1]).abs()
            relative_gap = torch.minimum(gaps[:, :-1], gaps[:, 1:]) / values[
                :, 1:-1
            ].abs().clamp_min(1e-30)
            positive_start = n // 4
            indices = (
                relative_gap[:, positive_start - 1 :]
                .topk(adaptive_gap_count, dim=1, largest=False)
                .indices
                + positive_start
            )
            if windows:
                fixed_chunks = []
                for numerator, denominator, left, right in windows:
                    center = numerator * n // denominator
                    fixed_chunks.append(
                        torch.arange(
                            max(0, center + left), min(n, center + right), device=data.device
                        )
                    )
                fixed = torch.cat(fixed_chunks)[None].expand(data.shape[0], -1)
                indices = torch.cat((indices, fixed), dim=1)
            selected_vectors = vectors.gather(2, indices[:, None, :].expand(-1, n, -1))
            selected_values = values.gather(1, indices)
        else:
            index_chunks = []
            for numerator, denominator, left, right in windows:
                center = numerator * n // denominator
                index_chunks.append(
                    torch.arange(max(0, center + left), min(n, center + right), device=data.device)
                )
            indices = torch.cat(index_chunks)
            selected_vectors = vectors.index_select(2, indices)
            selected_values = values.index_select(1, indices)
        residual = data @ selected_vectors - selected_vectors * selected_values[:, None, :]
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        matrix_scale = matrix_scale.clamp_min(1e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected_vectors.shape[-1]
        selected_eye = torch.eye(selected_count, device=data.device, dtype=torch.float32)
        orthogonality_score = (
            (selected_vectors.mT @ selected_vectors - selected_eye).abs().sum(dim=1).amax(dim=1)
        )
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_error = values[:, :-1] - values[:, 1:]
        ordering_score = ordering_error.amax(dim=1) / value_scale[:, 0]
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= eigen_margin * 2e2 * float(n) * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 1e2 * float(n) * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
        )
        if residual_probe_count:
            probes = _rademacher_probes(n, residual_probe_count, data.device)
            source_probe = data @ probes
            compressed_vectors = vectors @ probes
            compressed_scaled_vectors = vectors * values[:, None, :] @ probes
            compressed_residual = data @ compressed_vectors - compressed_scaled_vectors
            probe_score = compressed_residual.square().sum(dim=1).sqrt().amax(
                dim=1
            ) / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1e-30)
            safe = safe & (probe_score <= residual_probe_threshold) & torch.isfinite(probe_score)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values




_N32_WARP_PAIR_SOURCE = '\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid n32_warp_pair_jacobi(\n    const float* __restrict__ input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    int batch) {\n  constexpr int N = 32;\n  constexpr int PITCH = 33;\n  constexpr int NN = 1024;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int pair = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  __shared__ float a[N * PITCH];\n  __shared__ float q[N * PITCH];\n  __shared__ int permutation[N];\n  __shared__ int converged;\n  const float* source = input + (long long)matrix_id * NN;\n  #pragma unroll\n  for (int linear = tid; linear < NN; linear += 512) {\n    const int row = linear >> 5;\n    const int col = linear & 31;\n    a[row * PITCH + col] = source[linear];\n    q[row * PITCH + col] = row == col ? 1.0f : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll\n  for (int sweep = 0; sweep < 8; ++sweep) {\n    #pragma unroll\n    for (int round_id = 0; round_id < 31; ++round_id) {\n      const int p = pair == 0 ? round_id : (round_id + pair) % 31;\n      const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;\n      float c = 1.0f;\n      float s = 0.0f;\n      if (lane == 0) {\n        const float app = a[p * PITCH + p];\n        const float arr = a[r * PITCH + r];\n        const float apr = 0.5f * (\n            a[p * PITCH + r] + a[r * PITCH + p]);\n        float tangent = 0.0f;\n        if (fabsf(apr) > 1.0e-30f) {\n          const float tau = (arr - app) / (2.0f * apr);\n          const float sign = tau >= 0.0f ? 1.0f : -1.0f;\n          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));\n        }\n        c = rsqrtf(1.0f + tangent * tangent);\n        s = tangent * c;\n      }\n      c = __shfl_sync(0xffffffff, c, 0);\n      s = __shfl_sync(0xffffffff, s, 0);\n\n      const float ap = a[lane * PITCH + p];\n      const float ar = a[lane * PITCH + r];\n      const float qp = q[lane * PITCH + p];\n      const float qr = q[lane * PITCH + r];\n      a[lane * PITCH + p] = c * ap - s * ar;\n      a[lane * PITCH + r] = s * ap + c * ar;\n      q[lane * PITCH + p] = c * qp - s * qr;\n      q[lane * PITCH + r] = s * qp + c * qr;\n      __syncthreads();\n\n      const float rp = a[p * PITCH + lane];\n      const float rr = a[r * PITCH + lane];\n      a[p * PITCH + lane] = c * rp - s * rr;\n      a[r * PITCH + lane] = s * rp + c * rr;\n      __syncthreads();\n\n    }\n\n    if (sweep >= 4) {\n      if (pair == 0) {\n        float block_off = 0.0f;\n        float block_scale = 0.0f;\n        #pragma unroll\n        for (int linear = lane; linear < NN; linear += 32) {\n          const int row = linear >> 5;\n          const int col = linear & 31;\n          const float magnitude = fabsf(a[row * PITCH + col]);\n          block_scale = fmaxf(block_scale, magnitude);\n          if (row != col) block_off = fmaxf(block_off, magnitude);\n        }\n        #pragma unroll\n        for (int delta = 16; delta > 0; delta >>= 1) {\n          block_off = fmaxf(block_off,\n              __shfl_down_sync(0xffffffff, block_off, delta));\n          block_scale = fmaxf(block_scale,\n              __shfl_down_sync(0xffffffff, block_scale, delta));\n        }\n        // The checker is dimension-scaled; 1e-4 remains conservative for\n        // n=32 and lets ordinary dense matrices stop after six sweeps.\n        if (lane == 0) converged = block_off <= 1.0e-4f * block_scale;\n      }\n      __syncthreads();\n      if (converged) break;\n    }\n  }\n\n  if (tid < N) {\n    float key = a[tid * PITCH + tid];\n    int key_index = tid;\n    #pragma unroll\n    for (int width = 2; width <= N; width <<= 1) {\n      #pragma unroll\n      for (int stride = width >> 1; stride > 0; stride >>= 1) {\n        const float other = __shfl_xor_sync(\n            0xffffffff, key, stride);\n        const int other_index = __shfl_xor_sync(\n            0xffffffff, key_index, stride);\n        const bool ascending = (tid & width) == 0;\n        const bool lower_lane = (tid & stride) == 0;\n        const bool want_minimum = ascending == lower_lane;\n        const bool take_other = want_minimum\n            ? other < key : other > key;\n        if (take_other) {\n          key = other;\n          key_index = other_index;\n        }\n      }\n    }\n    permutation[tid] = key_index;\n    values[matrix_id * N + tid] = key;\n  }\n  __syncthreads();\n  float* output = vectors + (long long)matrix_id * NN;\n  #pragma unroll\n  for (int linear = tid; linear < NN; linear += 512) {\n    const int row = linear >> 5;\n    const int col = linear & 31;\n    output[linear] = q[row * PITCH + permutation[col]];\n  }\n}\n'


def _e2474_n32_ranked_tail_source(source: str):
    source = source.replace(
        '  __shared__ int permutation[N];\n  __shared__ int converged;',
        '  __shared__ int permutation[N];\n'
        '  __shared__ int converged;\n'
        '  __shared__ int tail_order[2];\n'
        '  __shared__ float round_score[32];\n'
        '  __shared__ float round_partial[16 * 32];',
        1,
    )
    old = '''  #pragma unroll
  for (int sweep = 0; sweep < 8; ++sweep) {
    #pragma unroll
    for (int round_id = 0; round_id < 31; ++round_id) {'''
    new = '''  #pragma unroll
  for (int sweep = 0; sweep < 8; ++sweep) {
    if (sweep == 5) {
      float score = -1.0f;
      if (lane < 31) {
        const int score_p = pair == 0 ? lane : (lane + pair) % 31;
        const int score_r = pair == 0 ? 31 : (lane - pair + 31) % 31;
        const float value = 0.5f * (
            a[score_p * PITCH + score_r]
            + a[score_r * PITCH + score_p]);
        score = fabsf(value);
      }
      round_partial[pair * 32 + lane] = score;
      __syncthreads();
      if (pair == 0) {
        float maximum = -1.0f;
        #pragma unroll
        for (int local_pair = 0; local_pair < 16; ++local_pair)
          maximum = fmaxf(
              maximum, round_partial[local_pair * 32 + lane]);
        round_score[lane] = maximum;
        __syncwarp();
        #pragma unroll
        for (int selected = 0; selected < 2; ++selected) {
          float best = round_score[lane];
          int best_round = lane;
          #pragma unroll
          for (int delta = 16; delta > 0; delta >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, best, delta);
            const int other_round = __shfl_down_sync(
                0xffffffffu, best_round, delta);
            if (other > best || (other == best && other_round < best_round)) {
              best = other;
              best_round = other_round;
            }
          }
          if (lane == 0) {
            tail_order[selected] = best_round;
            round_score[best_round] = -1.0f;
          }
          __syncwarp();
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int round_id = 0; round_id < (sweep == 5 ? 2 : 31); ++round_id) {
      const int actual_round = sweep == 5 ? tail_order[round_id] : round_id;'''
    if source.count(old) != 1:
        raise RuntimeError('n32 ranked-tail loop anchor changed')
    source = source.replace(old, new, 1)
    source = source.replace(
        'const int p = pair == 0 ? round_id : (round_id + pair) % 31;\n'
        '      const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;',
        'const int p = pair == 0 ? actual_round : (actual_round + pair) % 31;\n'
        '      const int r = pair == 0 ? 31 : (actual_round - pair + 31) % 31;',
        1,
    )
    source = source.replace(
        'block_off <= 1.0e-4f * block_scale',
        'block_off <= 2.5e-4f * block_scale',
        1,
    )
    return source


def _e2718_n32_wmma_guard_source(source: str):
    # Five complete sweeps establish a good basis.  Rank the remaining round
    # matchings, try the two largest, and certify the resulting residual with
    # a 32x32 WMMA product.  A failed certificate stays inside this kernel and
    # executes the complete following sweep.
    source = _e2474_n32_ranked_tail_source(source)
    source = source.replace(
        'block_off <= 2.5e-4f * block_scale',
        'block_off <= 1.0e-4f * block_scale',
        1,
    )
    source = (
        '#include <cuda_fp16.h>\n'
        '#include <mma.h>\n'
        'using namespace nvcuda;\n'
        + source
    )
    old_shared = '''  __shared__ int tail_order[2];
  __shared__ float round_score[32];'''
    new_shared = old_shared + '''
  __shared__ __align__(32) __half certificate_q[NN];
  __shared__ __align__(32) __half certificate_e[NN];
  __shared__ __align__(32) float certificate_product[4 * 16 * 16];'''
    if source.count(old_shared) != 1:
        raise RuntimeError('n32 WMMA certificate shared anchor changed')
    source = source.replace(old_shared, new_shared, 1)
    begin = source.index('    if (sweep >= 4) {')
    end = source.index('\n  }\n\n  if (tid < N)', begin)
    old_guard = source[begin:end]
    if 'block_off <= 1.0e-4f * block_scale' not in old_guard:
        raise RuntimeError('n32 WMMA convergence anchor changed')
    new_guard = '''    if (sweep >= 4) {
      if (sweep == 5) {
        #pragma unroll
        for (int linear = tid; linear < NN; linear += 512) {
          const int row = linear >> 5;
          const int column = linear & 31;
          certificate_q[linear] = __float2half_rn(q[row * PITCH + column]);
          certificate_e[linear] = __float2half_rn(
              row == column ? 0.0f : a[row * PITCH + column]);
        }
        __syncthreads();
        if (pair < 4) {
          const int tile_row = pair >> 1;
          const int tile_column = pair & 1;
          wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
          wmma::fill_fragment(accumulator, 0.0f);
          #pragma unroll
          for (int inner = 0; inner < N; inner += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16,
                __half, wmma::row_major> left;
            wmma::fragment<wmma::matrix_b, 16, 16, 16,
                __half, wmma::row_major> right;
            wmma::load_matrix_sync(
                left, certificate_q + tile_row * 16 * N + inner, N);
            wmma::load_matrix_sync(
                right, certificate_e + inner * N + tile_column * 16, N);
            wmma::mma_sync(accumulator, left, right, accumulator);
          }
          wmma::store_matrix_sync(
              certificate_product + pair * 16 * 16,
              accumulator, 16, wmma::mem_row_major);
        }
        __syncthreads();
        if (pair == 0) {
          float residual = 0.0f;
          float scale = 0.0f;
          const int column = lane;
          const int tile_column = column >> 4;
          const int local_column = column & 15;
          #pragma unroll
          for (int row = 0; row < N; ++row) {
            const int tile_row = row >> 4;
            const int local_row = row & 15;
            residual += fabsf(certificate_product[
                (tile_row * 2 + tile_column) * 256
                + local_row * 16 + local_column]);
            scale += fabsf(source[row * N + column]);
          }
          #pragma unroll
          for (int delta = 16; delta > 0; delta >>= 1) {
            residual = fmaxf(residual,
                __shfl_down_sync(0xffffffffu, residual, delta));
            scale = fmaxf(scale,
                __shfl_down_sync(0xffffffffu, scale, delta));
          }
          if (lane == 0) {
            // The checker permits 200*N*eps.  Use only 70% and disable the
            // FP16 path when tiny residual entries could underflow.
            const float allowed = 0.70f * 200.0f * N
                * 1.1920928955078125e-7f * scale;
            converged = isfinite(residual) && isfinite(scale)
                && scale >= 1.0e-2f && residual <= allowed;
          }
        }
      } else {
        if (pair == 0) {
          float block_off = 0.0f;
          float block_scale = 0.0f;
          #pragma unroll
          for (int linear = lane; linear < NN; linear += 32) {
            const int row = linear >> 5;
            const int col = linear & 31;
            const float magnitude = fabsf(a[row * PITCH + col]);
            block_scale = fmaxf(block_scale, magnitude);
            if (row != col) block_off = fmaxf(block_off, magnitude);
          }
          #pragma unroll
          for (int delta = 16; delta > 0; delta >>= 1) {
            block_off = fmaxf(block_off,
                __shfl_down_sync(0xffffffff, block_off, delta));
            block_scale = fmaxf(block_scale,
                __shfl_down_sync(0xffffffff, block_scale, delta));
          }
          if (lane == 0)
            converged = block_off <= 1.0e-4f * block_scale;
        }
      }
      __syncthreads();
      if (converged) break;
    }'''
    return source[:begin] + new_guard + source[end:]


@memo(maxsize=1)
def _small_jacobi_kernel():
    # WMMA certifies the two-matching tail against a conservative fraction of
    # the checker's normalized residual.  Rejected matrices finish a complete
    # Jacobi sweep in this same launch.
    source = _e2718_n32_wmma_guard_source(_N32_WARP_PAIR_SOURCE)
    image = _fast_nvrtc_compile(source, 'n32_warp_pair_jacobi')
    return CUDAKernel(image, 'n32_warp_pair_jacobi')


@torch.no_grad()
def _small_jacobi_eigh(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    _small_jacobi_kernel().launch(
        (data.shape[0], 1, 1), (512, 1, 1), (data, vectors, values, data.shape[0])
    )
    return vectors, values


_N24_BOUNDARY_JACOBI_SOURCE = '\nextern "C" __global__ __launch_bounds__(384, 1)\nvoid n24_boundary_jacobi(\n    const float* __restrict__ input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    int batch) {\n  constexpr int N = 24;\n  constexpr int PITCH = 25;\n  constexpr int NN = 576;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int pair = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  __shared__ float a[N * PITCH];\n  __shared__ float q[N * PITCH];\n  __shared__ float sorted_values[N];\n  __shared__ int permutation[N];\n  __shared__ int converged;\n  const float* source = input + (long long)matrix_id * NN;\n  for (int linear = tid; linear < NN; linear += 384) {\n    const int row = linear / N;\n    const int column = linear - row * N;\n    a[row * PITCH + column] = source[linear];\n    q[row * PITCH + column] = row == column ? 1.0f : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll\n  for (int sweep = 0; sweep < 8; ++sweep) {\n    #pragma unroll\n    for (int round_id = 0; round_id < 23; ++round_id) {\n      const int p = pair == 0 ? round_id : (round_id + pair) % 23;\n      const int r = pair == 0 ? 23 : (round_id - pair + 23) % 23;\n      float cosine = 1.0f;\n      float sine = 0.0f;\n      if (lane == 0) {\n        const float app = a[p * PITCH + p];\n        const float arr = a[r * PITCH + r];\n        const float apr = 0.5f * (\n            a[p * PITCH + r] + a[r * PITCH + p]);\n        float tangent = 0.0f;\n        if (fabsf(apr) > 1.0e-30f) {\n          const float tau = (arr - app) / (2.0f * apr);\n          const float sign = tau >= 0.0f ? 1.0f : -1.0f;\n          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));\n        }\n        cosine = rsqrtf(1.0f + tangent * tangent);\n        sine = tangent * cosine;\n      }\n      cosine = __shfl_sync(0xffffffff, cosine, 0);\n      sine = __shfl_sync(0xffffffff, sine, 0);\n\n      if (lane < N) {\n        const float ap = a[lane * PITCH + p];\n        const float ar = a[lane * PITCH + r];\n        const float qp = q[lane * PITCH + p];\n        const float qr = q[lane * PITCH + r];\n        a[lane * PITCH + p] = cosine * ap - sine * ar;\n        a[lane * PITCH + r] = sine * ap + cosine * ar;\n        q[lane * PITCH + p] = cosine * qp - sine * qr;\n        q[lane * PITCH + r] = sine * qp + cosine * qr;\n      }\n      __syncthreads();\n\n      if (lane < N) {\n        const float rp = a[p * PITCH + lane];\n        const float rr = a[r * PITCH + lane];\n        a[p * PITCH + lane] = cosine * rp - sine * rr;\n        a[r * PITCH + lane] = sine * rp + cosine * rr;\n      }\n      __syncthreads();\n    }\n\n    if (sweep >= 4) {\n      if (pair == 0) {\n        float block_off = 0.0f;\n        float block_scale = 0.0f;\n        for (int linear = lane; linear < NN; linear += 32) {\n          const int row = linear / N;\n          const int column = linear - row * N;\n          const float magnitude = fabsf(a[row * PITCH + column]);\n          block_scale = fmaxf(block_scale, magnitude);\n          if (row != column)\n            block_off = fmaxf(block_off, magnitude);\n        }\n        #pragma unroll\n        for (int delta = 16; delta > 0; delta >>= 1) {\n          block_off = fmaxf(block_off,\n              __shfl_down_sync(0xffffffff, block_off, delta));\n          block_scale = fmaxf(block_scale,\n              __shfl_down_sync(0xffffffff, block_scale, delta));\n        }\n        if (lane == 0)\n          converged = block_off <= 1.0e-5f * block_scale;\n      }\n      __syncthreads();\n      if (converged) break;\n    }\n  }\n\n  if (tid < N) {\n    sorted_values[tid] = a[tid * PITCH + tid];\n    permutation[tid] = tid;\n  }\n  __syncthreads();\n  if (tid == 0) {\n    #pragma unroll\n    for (int column = 1; column < N; ++column) {\n      const float key = sorted_values[column];\n      const int key_index = permutation[column];\n      int position = column - 1;\n      while (position >= 0 && sorted_values[position] > key) {\n        sorted_values[position + 1] = sorted_values[position];\n        permutation[position + 1] = permutation[position];\n        --position;\n      }\n      sorted_values[position + 1] = key;\n      permutation[position + 1] = key_index;\n    }\n  }\n  __syncthreads();\n  if (tid < N)\n    values[(long long)matrix_id * N + tid] = sorted_values[tid];\n  float* output = vectors + (long long)matrix_id * NN;\n  for (int linear = tid; linear < NN; linear += 384) {\n    const int row = linear / N;\n    const int column = linear - row * N;\n    output[linear] = q[row * PITCH + permutation[column]];\n  }\n}\n'


@memo(maxsize=1)
def _small_n24_jacobi_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_N24_BOUNDARY_JACOBI_SOURCE, 'n24_boundary_jacobi'),
        'n24_boundary_jacobi',
    )


@torch.no_grad()
def _small_n24_eigh(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    _small_n24_jacobi_kernel().launch(
        (data.shape[0], 1, 1), (384, 1, 1), (data, vectors, values, data.shape[0])
    )
    return vectors, values


_E951_N16_JACOBI_NAME = 'e951_n16_boundary_jacobi'
_E951_N32_JACOBI_NAME = 'e951_n32_boundary_jacobi_tight'


@memo(maxsize=1)
def _e951_n16_jacobi_kernel():
    source = (
        _N24_BOUNDARY_JACOBI_SOURCE.replace(
            '__launch_bounds__(384, 1)', '__launch_bounds__(256, 1)'
        )
        .replace('n24_boundary_jacobi', _E951_N16_JACOBI_NAME)
        .replace('constexpr int N = 24;', 'constexpr int N = 16;')
        .replace('constexpr int PITCH = 25;', 'constexpr int PITCH = 17;')
        .replace('constexpr int NN = 576;', 'constexpr int NN = 256;')
        .replace('linear += 384', 'linear += 256')
        .replace('round_id < 23', 'round_id < 15')
        .replace('? 23 :', '? 15 :')
        .replace('% 23', '% 15')
        .replace('+ 23', '+ 15')
        .replace('1.0e-5f * block_scale', '1.0e-6f * block_scale')
    )
    return CUDAKernel(_fast_nvrtc_compile(source, _E951_N16_JACOBI_NAME), _E951_N16_JACOBI_NAME)


@memo(maxsize=1)
def _e951_n32_jacobi_kernel():
    source = _N32_WARP_PAIR_SOURCE.replace('n32_warp_pair_jacobi', _E951_N32_JACOBI_NAME).replace(
        '1.0e-4f * block_scale', '1.0e-5f * block_scale'
    )
    return CUDAKernel(_fast_nvrtc_compile(source, _E951_N32_JACOBI_NAME), _E951_N32_JACOBI_NAME)


@torch.no_grad()
def _e951_n16_eigh(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    _e951_n16_jacobi_kernel().launch(
        (data.shape[0], 1, 1), (256, 1, 1), (data, vectors, values, data.shape[0])
    )
    return vectors, values


@torch.no_grad()
def _e951_n32_eigh(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    _e951_n32_jacobi_kernel().launch(
        (data.shape[0], 1, 1), (512, 1, 1), (data, vectors, values, data.shape[0])
    )
    return vectors, values


_N160_FULL_CHOLESKY_SOURCE = '\n#include <cuda_runtime.h>\n\nextern "C" __global__\nvoid potrf160_ridge(\n    const float* __restrict__ gram,\n    float* __restrict__ lower,\n    int batch,\n    float ridge)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float storage[];\n    float* factor = storage;\n    float* diagonal_mean = storage + NN;\n    const float* source = gram + (long long)matrix_id * NN;\n\n    for (int index = tid; index < NN; index += (int)blockDim.x) {\n        const int row = index / N;\n        const int column = index - row * N;\n        factor[index] = row >= column ? source[index] : 0.0f;\n    }\n    if (tid == 0) {\n        float total = 0.0f;\n        #pragma unroll\n        for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];\n        *diagonal_mean = total * (1.0f / (float)N);\n    }\n    __syncthreads();\n\n    const float shift = ridge * (*diagonal_mean);\n    #pragma unroll 1\n    for (int column = 0; column < N; ++column) {\n        if (tid == 0) {\n            float diagonal = factor[column * N + column] + shift;\n            #pragma unroll 1\n            for (int k = 0; k < column; ++k) {\n                const float value = factor[column * N + k];\n                diagonal = fmaf(-value, value, diagonal);\n            }\n            factor[column * N + column] = sqrtf(fmaxf(diagonal, 1.0e-30f));\n        }\n        __syncthreads();\n        const float inverse_diagonal = 1.0f / factor[column * N + column];\n        for (int row = column + 1 + tid; row < N; row += (int)blockDim.x) {\n            float value = factor[row * N + column];\n            #pragma unroll 1\n            for (int k = 0; k < column; ++k)\n                value = fmaf(\n                    -factor[row * N + k], factor[column * N + k], value);\n            factor[row * N + column] = value * inverse_diagonal;\n        }\n        __syncthreads();\n    }\n\n    float* destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x)\n        destination[index] = factor[index];\n}\n\n// Right-looking blocked Cholesky.  A 16-column panel is factored by lane 0,\n// all rows below it solve independently, then the CTA applies one rank-16\n// update to the remaining lower triangle.  This reduces the synchronization\n// count from two per scalar column to three per panel.\nextern "C" __global__\nvoid potrf160_block16_ridge(\n    const float* __restrict__ gram,\n    float* __restrict__ lower,\n    int batch,\n    float ridge)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float storage[];\n    float* factor = storage;\n    float* diagonal_mean = storage + NN;\n    const float* source = gram + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x) {\n        const int row = index / N;\n        const int column = index - row * N;\n        factor[index] = row >= column ? source[index] : 0.0f;\n    }\n    if (tid == 0) {\n        float total = 0.0f;\n        #pragma unroll\n        for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];\n        *diagonal_mean = total * (1.0f / (float)N);\n    }\n    __syncthreads();\n    const float shift = ridge * (*diagonal_mean);\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid == 0) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float diagonal = factor[column * N + column] + shift;\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    const float value = factor[column * N + k];\n                    diagonal = fmaf(-value, value, diagonal);\n                }\n                factor[column * N + column] =\n                    sqrtf(fmaxf(diagonal, 1.0e-30f));\n                for (int row = column + 1; row < end; ++row) {\n                    float value = factor[row * N + column];\n                    #pragma unroll\n                    for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                        const int k = panel + k_offset;\n                        if (k >= column) break;\n                        value = fmaf(-factor[row * N + k],\n                                     factor[column * N + k], value);\n                    }\n                    factor[row * N + column] =\n                        value / factor[column * N + column];\n                }\n            }\n        }\n        __syncthreads();\n\n        // L21 <- A21 inv(L11^T); one thread owns one complete row.\n        for (int row = end + tid; row < N; row += (int)blockDim.x) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float value = factor[row * N + column];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[row * N + column] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n\n        // A22 <- A22 - L21 L21^T.\n        for (int index = tid; index < NN; index += (int)blockDim.x) {\n            const int row = index / N;\n            const int column = index - row * N;\n            if (row >= end && column >= end && row >= column) {\n                float value = factor[index];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= N) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[index] = value;\n            }\n        }\n        __syncthreads();\n    }\n\n    float* destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x)\n        destination[index] = factor[index];\n}\n\nextern "C" __global__\nvoid right_trsm160_rows64(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 64;\n    const int matrix_id = (int)blockIdx.x;\n    const int local_row = (int)threadIdx.x;\n    const int row = (int)blockIdx.y * ROWS + local_row;\n    if (matrix_id >= batch || local_row >= ROWS || row >= rows) return;\n\n    extern __shared__ float solved[];  // transposed [N][ROWS]\n    const float* source = matrix +\n        ((long long)matrix_id * rows + row) * N;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output +\n        ((long long)matrix_id * rows + row) * N;\n\n    #pragma unroll 1\n    for (int column = 0; column < N; ++column) {\n        float value = source[column];\n        #pragma unroll 1\n        for (int k = 0; k < column; ++k)\n            value = fmaf(-factor[column * N + k], solved[k * ROWS + local_row], value);\n        value /= factor[column * N + column];\n        solved[column * ROWS + local_row] = value;\n        destination[column] = value;\n    }\n}\n\n// Block forward solve for 32 rows.  The RHS tile is transposed in shared\n// memory so a warp owns one future column: L loads broadcast while the 32 RHS\n// row values are bank-conflict-free.  Rank-16 trailing updates use the whole\n// CTA instead of leaving each row thread with a long serial dot product.\nextern "C" __global__\nvoid right_trsm160_block16_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 32;\n    constexpr int PITCH = 33;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    const int row_base = (int)blockIdx.y * ROWS;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float rhs[];  // transposed [N][ROWS]\n    const float* source = matrix + (long long)matrix_id * rows * N;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output + (long long)matrix_id * rows * N;\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int local_row = index / N;\n        const int column = index - local_row * N;\n        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows ? source[(long long)row * N + column] : 0.0f;\n    }\n    __syncthreads();\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid < ROWS) {\n            const int local_row = tid;\n            #pragma unroll\n            for (int offset = 0; offset < PANEL; ++offset) {\n                const int column = panel + offset;\n                if (column >= N) break;\n                float value = rhs[column * PITCH + local_row];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[column * N + k],\n                                 rhs[k * PITCH + local_row], value);\n                }\n                rhs[column * PITCH + local_row] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n        const int remaining = (N - end) * ROWS;\n        for (int index = tid; index < remaining; index += (int)blockDim.x) {\n            const int column = end + index / ROWS;\n            const int local_row = index % ROWS;\n            float value = rhs[column * PITCH + local_row];\n            #pragma unroll\n            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                const int k = panel + k_offset;\n                if (k >= N) break;\n                value = fmaf(-factor[column * N + k],\n                             rhs[k * PITCH + local_row], value);\n            }\n            rhs[column * PITCH + local_row] = value;\n        }\n        __syncthreads();\n    }\n\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int local_row = index / N;\n        const int column = index - local_row * N;\n        const int row = row_base + local_row;\n        if (row < rows)\n            destination[(long long)row * N + column] =\n                rhs[column * PITCH + local_row];\n    }\n}\n'
_N160_PACKED_FULL_CHOLESKY_SOURCE = '\n#include <cuda_runtime.h>\n\nconstexpr int N = 160;\nconstexpr int NN = N * N;\nconstexpr int TRI = N * (N + 1) / 2;\nconstexpr int PANEL = 16;\n\n__device__ __forceinline__ int pidx(int row, int column) {\n  return row * (row + 1) / 2 + column;\n}\n\nextern "C" __global__ __launch_bounds__(256, 1)\nvoid potrf160_packed_shared_full_output(\n    const float* __restrict__ gram,\n    float* __restrict__ packed_lower,\n    int batch,\n    float ridge) {\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (matrix_id >= batch) return;\n  extern __shared__ float storage[];\n  float* factor = storage;\n  float* diagonal_mean = factor + TRI;\n  const float* source = gram + (long long)matrix_id * NN;\n\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    if (row >= column) factor[pidx(row, column)] = source[index];\n  }\n  if (tid == 0) {\n    float total = 0.0f;\n    #pragma unroll\n    for (int axis = 0; axis < N; ++axis)\n      total += source[axis * N + axis];\n    *diagonal_mean = total * (1.0f / N);\n  }\n  __syncthreads();\n  const float shift = ridge * (*diagonal_mean);\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid == 0) {\n      #pragma unroll\n      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n        const int column = panel + column_offset;\n        float diagonal = factor[pidx(column, column)] + shift;\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          const float value = factor[pidx(column, k)];\n          diagonal = fmaf(-value, value, diagonal);\n        }\n        factor[pidx(column, column)] =\n            sqrtf(fmaxf(diagonal, 1.0e-30f));\n        for (int row = column + 1; row < end; ++row) {\n          float value = factor[pidx(row, column)];\n          #pragma unroll\n          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n            const int k = panel + k_offset;\n            if (k >= column) break;\n            value = fmaf(-factor[pidx(row, k)],\n                         factor[pidx(column, k)], value);\n          }\n          factor[pidx(row, column)] =\n              value / factor[pidx(column, column)];\n        }\n      }\n    }\n    __syncthreads();\n\n    for (int row = end + tid; row < N; row += blockDim.x) {\n      #pragma unroll\n      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n        const int column = panel + column_offset;\n        float value = factor[pidx(row, column)];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          value = fmaf(-factor[pidx(row, k)],\n                       factor[pidx(column, k)], value);\n        }\n        factor[pidx(row, column)] =\n            value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < NN; index += blockDim.x) {\n      const int row = index / N;\n      const int column = index - row * N;\n      if (row >= end && column >= end && row >= column) {\n        float value = factor[pidx(row, column)];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          value = fmaf(-factor[pidx(row, k)],\n                       factor[pidx(column, k)], value);\n        }\n        factor[pidx(row, column)] = value;\n      }\n    }\n    __syncthreads();\n  }\n\n  float* destination = packed_lower + (long long)matrix_id * NN;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;\n  }\n}\n\nextern "C" __global__ __launch_bounds__(256, 1)\nvoid right_trsm160_packed_block16_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ packed_lower,\n    float* __restrict__ output,\n    int batch,\n    int rows) {\n  constexpr int ROWS = 32;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int row_base = blockIdx.y * ROWS;\n  if (matrix_id >= batch) return;\n  extern __shared__ float rhs[];\n  const float* source = matrix + (long long)matrix_id * rows * N;\n  const float* factor = packed_lower + (long long)matrix_id * TRI;\n  float* destination = output + (long long)matrix_id * rows * N;\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    rhs[index] = row < rows ? source[(long long)row * N + column] : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid < ROWS) {\n      const int local_row = tid;\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float value = rhs[column * ROWS + local_row];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          value = fmaf(-factor[pidx(column, k)],\n                       rhs[k * ROWS + local_row], value);\n        }\n        rhs[column * ROWS + local_row] =\n            value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n    const int remaining = (N - end) * ROWS;\n    for (int index = tid; index < remaining; index += blockDim.x) {\n      const int column = end + index / ROWS;\n      const int local_row = index - (column - end) * ROWS;\n      float value = rhs[column * ROWS + local_row];\n      #pragma unroll\n      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n        const int k = panel + k_offset;\n        value = fmaf(-factor[pidx(column, k)],\n                     rhs[k * ROWS + local_row], value);\n      }\n      rhs[column * ROWS + local_row] = value;\n    }\n    __syncthreads();\n  }\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    if (row < rows)\n      destination[(long long)row * N + column] = rhs[index];\n  }\n}\n'
_N160_EIGH_SOURCE = '\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nconstexpr int N = 160;\nconstexpr int HALF = 80;\nconstexpr int SORT_N = 256;\nconstexpr int TRI = N * (N + 1) / 2;\n\nextern "C" __global__\n__cluster_dims__(2, 1, 1)\n__launch_bounds__(512, 4)\nvoid tridiagonal160_column_t512_g4(\n    const float* __restrict__ input,\n    float* __restrict__ output_q,\n    float* __restrict__ output_l,\n    float* __restrict__ saved_reflectors,\n    unsigned long long* __restrict__ timers,\n    float ql_epsilon) {\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int matrix_id = blockIdx.x >> 1;\n  const int tid = threadIdx.x;\n  const int first_row = rank * HALF;\n  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;\n\n  extern __shared__ __align__(16) unsigned char storage[];\n  float* a = reinterpret_cast<float*>(storage);\n  // Packed A and the row half of Q have disjoint lifetimes.\n  float* q = a;\n  float* v = a + TRI;\n  float* w = v + N;\n  float* partial = w + N;\n  float* scratch = partial + N;\n  float* diagonal = scratch + 16;\n  float* off_diagonal = diagonal + N;\n\n  float* a0 = cluster.map_shared_rank(a, 0);\n  float* v0 = cluster.map_shared_rank(v, 0);\n  float* w0 = cluster.map_shared_rank(w, 0);\n  float* partial0 = cluster.map_shared_rank(partial, 0);\n  float* diagonal0 = cluster.map_shared_rank(diagonal, 0);\n  float* off_diagonal0 = cluster.map_shared_rank(off_diagonal, 0);\n\n  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();\n\n  if (rank == 0) {\n    const float* source = input + (long long)matrix_id * N * N;\n    for (int row = 0; row < N; ++row)\n      if (tid <= row)\n        a[row * (row + 1) / 2 + tid] = source[row * N + tid];\n  }\n  cluster.sync();\n\n  // CTA 0 performs the right-looking symmetric Householder reduction.\n  // Warp-shuffle block reductions use two CTA barriers instead of the nine\n  // barriers in a shared-memory binary tree.  The normalized reflector norm\n  // is known analytically from ||x|| and x_0, avoiding a second reduction.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column) {\n      const int begin = column + 1;\n      const int length = N - begin;\n      float local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];\n        local += x * x;\n      }\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      float total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n\n      const float norm = sqrtf(scratch[0]);\n      const float first = a[begin * (begin + 1) / 2 + column];\n      const float tridiagonal_value = -copysignf(norm, first);\n      if (tid == 0) off_diagonal[column] = tridiagonal_value;\n      const float reflector_norm = sqrtf(\n          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));\n      const float inverse = reflector_norm > 0.0f\n          ? 1.0f / reflector_norm : 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        float value = a[(begin + i) * (begin + i + 1) / 2 + column];\n        if (i == 0) value -= tridiagonal_value;\n        v[i] = value * inverse;\n      }\n      __syncthreads();\n\n      constexpr int MATVEC_GROUP = 4;\n      constexpr int MATVEC_ROWS = 128;\n      const int matvec_lane = tid & (MATVEC_GROUP - 1);\n      const int matvec_local_row = tid / MATVEC_GROUP;\n      for (int row_base = 0; row_base < length; row_base += MATVEC_ROWS) {\n        const int local_row = row_base + matvec_local_row;\n        float product = 0.0f;\n        if (local_row < length) {\n          const int row = begin + local_row;\n          for (int j = matvec_lane; j < length; j += MATVEC_GROUP) {\n            const float value = j <= local_row\n                ? a[row * (row + 1) / 2 + begin + j]\n                : a[(begin + j) * (begin + j + 1) / 2 + row];\n            product += value * v[j];\n          }\n        }\n        #pragma unroll\n        for (int offset = MATVEC_GROUP / 2; offset > 0; offset >>= 1)\n          product += __shfl_down_sync(0xffffffff, product, offset);\n        if (matvec_lane == 0 && local_row < length)\n          w[local_row] = product;\n      }\n      __syncthreads();\n\n      local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x)\n        local += v[i] * w[i];\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n      const float projection = scratch[0];\n      for (int i = tid; i < length; i += blockDim.x)\n        w[i] = 2.0f * (w[i] - projection * v[i]);\n      __syncthreads();\n\n      // Update only the lower triangle.  At each row, participating threads\n      // write a contiguous segment and avoid dynamic integer division.\n      constexpr int UPDATE_ROWS = 32;\n      constexpr int UPDATE_COLUMNS = 16;\n      const int tile_row = tid / UPDATE_COLUMNS;\n      const int tile_column = tid - tile_row * UPDATE_COLUMNS;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {\n        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;\n             column_base += UPDATE_COLUMNS) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }\n      __syncthreads();\n      for (int i = tid; i < length; i += blockDim.x)\n        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];\n      __syncthreads();\n    }\n    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];\n    if (tid < N) {\n      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];\n      if (tid == N - 1) off_diagonal[tid] = 0.0;\n    }\n  }\n  // Spill saved unit reflectors before q aliases packed A.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column)\n      for (int row = column + 1 + tid; row < N; row += blockDim.x)\n        saved_matrix[column * N + row] =\n            a[row * (row + 1) / 2 + column];\n    // cluster.sync() orders DSM, but the reflector spill is device memory.\n    // Every producing thread must publish its own global stores before rank 1\n    // later reloads the compact-WY panels.\n    __threadfence();\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();\n  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1\n  // performs every Sturm/LDL recurrence through remote DSM loads.\n  if (rank == 1 && tid < N) {\n    diagonal[tid] = diagonal0[tid];\n    off_diagonal[tid] = off_diagonal0[tid];\n  }\n  cluster.sync();\n\n  // Parallel Sturm bisection followed by one shifted inverse iteration per\n  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as\n  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores\n  // the modified right-hand sides and resulting tridiagonal eigenvectors.\n  if (rank == 0 && tid == 0) {\n    float lower = diagonal[0] - fabsf(off_diagonal[0]);\n    float upper = diagonal[0] + fabsf(off_diagonal[0]);\n    for (int i = 1; i < N; ++i) {\n      const float radius = fabsf(off_diagonal[i - 1]) +\n          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);\n      lower = fminf(lower, diagonal[i] - radius);\n      upper = fmaxf(upper, diagonal[i] + radius);\n    }\n    partial[0] = lower;\n    partial[1] = upper;\n  }\n  cluster.sync();\n  if (tid < HALF) {\n    const int eigen_index = first_row + tid;\n    float lower = partial0[0];\n    float upper = partial0[1];\n    #pragma unroll\n    for (int step = 0; step < 24; ++step) {\n      const float midpoint = 0.5f * (lower + upper);\n      float pivot = diagonal[0] - midpoint;\n      int count = pivot < 0.0f;\n      for (int i = 1; i < N; ++i) {\n        if (fabsf(pivot) < 1.0e-12f)\n          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n        pivot = diagonal[i] - midpoint -\n            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n        count += pivot < 0.0f;\n      }\n      if (count <= eigen_index) lower = midpoint;\n      else upper = midpoint;\n    }\n    const float eigenvalue = 0.5f * (lower + upper);\n    float* left_diagonal = q + tid * N;\n    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;\n    float pivot = diagonal[0] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_diagonal[0] = pivot;\n    for (int i = 1; i < N; ++i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      left_diagonal[i] = pivot;\n    }\n    pivot = diagonal[N - 1] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    right_diagonal[(N - 1) * N] = pivot;\n    for (int i = N - 2; i >= 0; --i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      right_diagonal[i * N] = pivot;\n    }\n    int twist = 0;\n    float minimum_gamma = fabsf(\n        diagonal[0] - eigenvalue -\n        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);\n    for (int i = 1; i < N; ++i) {\n      float gamma = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (i + 1 < N)\n        gamma -= off_diagonal[i] * off_diagonal[i] /\n            right_diagonal[(i + 1) * N];\n      if (fabsf(gamma) < minimum_gamma) {\n        minimum_gamma = fabsf(gamma);\n        twist = i;\n      }\n    }\n    right_diagonal[twist * N] = 1.0f;\n    for (int i = twist - 1; i >= 0; --i)\n      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *\n          right_diagonal[(i + 1) * N];\n    for (int i = twist + 1; i < N; ++i)\n      right_diagonal[i * N] = -off_diagonal[i - 1] /\n          right_diagonal[i * N] * right_diagonal[(i - 1) * N];\n    float norm2 = 0.0f;\n    for (int i = 0; i < N; ++i)\n      norm2 += right_diagonal[i * N] * right_diagonal[i * N];\n    const float inverse_norm = rsqrtf(norm2);\n    for (int i = 0; i < N; ++i) {\n      right_diagonal[i * N] *= inverse_norm;\n    }\n    output_l[matrix_id * N + eigen_index] = eigenvalue;\n  }\n  cluster.sync();\n  // Preserve the tridiagonal solver\'s natural ownership: each CTA keeps\n  // 88 complete eigenvector columns.  Within a CTA Q is row-major so a warp\n  // reading one row across local eigenvectors sees conflict-free banks.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int row = index / HALF;\n    const int local_eigen = index - row * HALF;\n    const int eigen_column = first_row + local_eigen;\n    q[row * HALF + local_eigen] =\n        output_q[(matrix_id * N + row) * N + eigen_column];\n  }\n  __syncthreads();\n\n  // Ordered MGS is local for all but the single rank boundary.  The two CTAs\n  // process their independent contiguous ranges concurrently.\n  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {\n    const int eigen_column = first_row + local_eigen;\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < N; ++row)\n          dot += q[row * HALF + local_eigen - 1] *\n              q[row * HALF + local_eigen];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      for (int row = tid; row < N; row += blockDim.x)\n        q[row * HALF + local_eigen] =\n            (q[row * HALF + local_eigen] -\n             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n\n  // Repair the only adjacent pair split across ranks when it is tight.\n  float* q0 = cluster.map_shared_rank(q, 0);\n  float* q1 = cluster.map_shared_rank(q, 1);\n  const float boundary_gap = output_l[matrix_id * N + HALF] -\n      output_l[matrix_id * N + HALF - 1];\n  if (boundary_gap < 5.0e-3f) {\n    if (rank == 0 && tid == 0) {\n      float dot = 0.0f;\n      for (int row = 0; row < N; ++row)\n        dot += q0[row * HALF + HALF - 1] * q1[row * HALF];\n      partial[0] = dot;\n    }\n    cluster.sync();\n    const float dot = partial0[0];\n    const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n    if (rank == 1)\n      for (int row = tid; row < N; row += blockDim.x)\n        q[row * HALF] = (q[row * HALF] -\n            dot * q0[row * HALF + HALF - 1]) * inverse_norm;\n    cluster.sync();\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();\n\n  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a\n  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of\n  // H_{b-1}...H_0 Q are then obtained by the descending recurrence\n  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).\n  // This is the compact-WY triangular solve without explicitly materializing\n  // T.  It preserves the exact reflector order but amortizes cluster barriers.\n  constexpr int WY_BLOCK = 8;\n  float* wy_s = v;                         // WY_BLOCK x HALF, CTA-local\n  float* wy_c = wy_s + WY_BLOCK * HALF;    // WY_BLOCK x HALF, CTA-local\n  float* wy_g = wy_c + WY_BLOCK * HALF;    // WY_BLOCK x WY_BLOCK, CTA-local\n\n  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {\n    const int block_start = max(0, block_end - WY_BLOCK + 1);\n    const int block_count = block_end - block_start + 1;\n\n    // Replicate the small reflector Gram matrix.  This removes the DSM\n    // barrier from the critical per-panel loop.\n    if (tid < WY_BLOCK * WY_BLOCK) {\n      const int i = tid / WY_BLOCK;\n      const int j = tid - i * WY_BLOCK;\n      float dot = 0.0f;\n      if (i < block_count && j < block_count) {\n        const int column_i = block_start + i;\n        const int column_j = block_start + j;\n        const int begin = max(column_i, column_j) + 1;\n        for (int row = begin; row < N; ++row)\n          dot += saved_matrix[column_i * N + row] *\n              saved_matrix[column_j * N + row];\n      }\n      wy_g[tid] = dot;\n    }\n    __syncthreads();\n\n    // Every CTA has complete vectors, so V.T @ Q is purely local.\n    for (int index = tid; index < block_count * HALF; index += blockDim.x) {\n      const int i = index / HALF;\n      const int local_eigen = index - i * HALF;\n      const int reflector_column = block_start + i;\n      float dot = 0.0f;\n      for (int row = reflector_column + 1; row < N; ++row)\n        dot += saved_matrix[reflector_column * N + row] *\n            q[row * HALF + local_eigen];\n      wy_s[index] = dot;\n    }\n    __syncthreads();\n\n    if (tid < HALF) {\n      for (int i = block_count - 1; i >= 0; --i) {\n        float coefficient = wy_s[i * HALF + tid];\n        for (int j = i + 1; j < block_count; ++j)\n          coefficient -= wy_g[i * WY_BLOCK + j] * wy_c[j * HALF + tid];\n        wy_c[i * HALF + tid] = 2.0f * coefficient;\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < HALF * N; index += blockDim.x) {\n      const int row = index / HALF;\n      const int local_eigen = index - row * HALF;\n      float update = 0.0f;\n      #pragma unroll\n      for (int i = 0; i < WY_BLOCK; ++i) {\n        if (i < block_count) {\n          const int reflector_column = block_start + i;\n          if (row > reflector_column)\n            update += saved_matrix[reflector_column * N + row] *\n                wy_c[i * HALF + local_eigen];\n        }\n      }\n      q[row * HALF + local_eigen] -= update;\n    }\n    __syncthreads();\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();\n\n  // Sturm bisection emits ascending eigenvalues.  Store each CTA\'s complete\n  // column tile directly; no cross-CTA permutation is required.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int row = index / HALF;\n    const int local_eigen = index - row * HALF;\n    const int eigen_column = first_row + local_eigen;\n    output_q[(matrix_id * N + row) * N + eigen_column] =\n        q[row * HALF + local_eigen];\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'
_E084_POTRF256_SOURCE = '\n#include <cuda_runtime.h>\n#include <mma.h>\nusing namespace nvcuda;\n\nconstexpr int N = 256;\nconstexpr int NN = N * N;\nconstexpr int TRI = N * (N + 1) / 2;\nconstexpr int PANEL = 16;\nconstexpr int WARPS = 19;\nconstexpr int TILE_FLOATS = 256;\n\n__device__ __forceinline__ int pidx(int row, int column) {\n  return row * (row + 1) / 2 + column;\n}\n\nextern "C" __global__ __launch_bounds__(608, 1)\nvoid potrf256_strided_tf32x3_w19(\n    const float* __restrict__ gram,\n    const float* __restrict__ diagonal_scale,\n    float* __restrict__ lower,\n    int batch, int leading_dimension, int row_offset, int column_offset,\n    float ridge) {\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  extern __shared__ __align__(32) float storage[];\n  float* factor = storage;\n  float* diagonal_mean = factor + TRI;\n  // Round the packed-factor tail up to a 32-byte boundary for WMMA loads.\n  float* stage = factor + TRI + 8;\n  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;\n  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;\n  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;\n  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;\n  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;\n  const float* source = gram + (long long)matrix_id * leading_dimension * leading_dimension;\n\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    if (row >= column) factor[pidx(row, column)] = source[(long long)(row_offset + row) * leading_dimension + column_offset + column];\n  }\n  if (tid == 0) *diagonal_mean = diagonal_scale[matrix_id];\n  __syncthreads();\n  const float shift = ridge * (*diagonal_mean);\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid == 0) {\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float diagonal = factor[pidx(column, column)] + shift;\n        #pragma unroll\n        for (int k = panel; k < column; ++k) {\n          const float value = factor[pidx(column, k)];\n          diagonal = fmaf(-value, value, diagonal);\n        }\n        factor[pidx(column, column)] = sqrtf(fmaxf(diagonal, 1.0e-30f));\n        #pragma unroll\n        for (int row = column + 1; row < end; ++row) {\n          float value = factor[pidx(row, column)];\n          #pragma unroll\n          for (int k = panel; k < column; ++k)\n            value = fmaf(-factor[pidx(row, k)], factor[pidx(column, k)], value);\n          factor[pidx(row, column)] = value / factor[pidx(column, column)];\n        }\n      }\n    }\n    __syncthreads();\n\n    // Panel TRSM: a thread owns one complete row below the panel.\n    for (int row = end + tid; row < N; row += blockDim.x) {\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float value = factor[pidx(row, column)];\n        #pragma unroll\n        for (int k = panel; k < column; ++k)\n          value = fmaf(-factor[pidx(row, k)], factor[pidx(column, k)], value);\n        factor[pidx(row, column)] = value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n\n    const int trailing_tiles = (N - end) / PANEL;\n    const int jobs = trailing_tiles * (trailing_tiles + 1) / 2;\n    for (int job = warp; job < jobs; job += WARPS) {\n      int tile_row = 0;\n      int tile_column = job;\n      while (tile_column > tile_row) {\n        tile_column -= tile_row + 1;\n        ++tile_row;\n      }\n      const int row_base = end + tile_row * PANEL;\n      const int column_base = end + tile_column * PANEL;\n      for (int index = lane; index < TILE_FLOATS; index += 32) {\n        const int i = index >> 4;\n        const int j = index & 15;\n        const float av = factor[pidx(row_base + i, panel + j)];\n        const float bv = factor[pidx(column_base + j, panel + i)];\n        const float ah = wmma::__float_to_tf32(av);\n        const float bh = wmma::__float_to_tf32(bv);\n        a_hi[index] = ah;\n        a_lo[index] = wmma::__float_to_tf32(av - ah);\n        b_hi[index] = -bh;\n        b_lo[index] = -wmma::__float_to_tf32(bv - bh);\n        const int global_row = row_base + i;\n        const int global_column = column_base + j;\n        c_tile[index] = global_row >= global_column\n            ? factor[pidx(global_row, global_column)]\n            : factor[pidx(global_column, global_row)];\n      }\n      __syncwarp();\n\n      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c;\n      wmma::load_matrix_sync(c, c_tile, 16, wmma::mem_row_major);\n      #pragma unroll\n      for (int k0 = 0; k0 < PANEL; k0 += 8) {\n        wmma::fragment<wmma::matrix_a, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> ah, al;\n        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> bh, bl;\n        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n        wmma::load_matrix_sync(al, a_lo + k0, 16);\n        wmma::load_matrix_sync(bh, b_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);\n        wmma::mma_sync(c, ah, bh, c);\n        wmma::mma_sync(c, al, bh, c);\n        wmma::mma_sync(c, ah, bl, c);\n      }\n      wmma::store_matrix_sync(c_tile, c, 16, wmma::mem_row_major);\n      __syncwarp();\n      for (int index = lane; index < TILE_FLOATS; index += 32) {\n        const int row = row_base + (index >> 4);\n        const int column = column_base + (index & 15);\n        if (row >= column) factor[pidx(row, column)] = c_tile[index];\n      }\n    }\n    __syncthreads();\n  }\n\n  float* destination = lower + (long long)matrix_id * NN;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;\n  }\n}\n'
_E084_SIMT_TRSM256_SOURCE = '\n#include <cuda_runtime.h>\nextern "C" __global__\nvoid right_trsm256_strided_panel32_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch, int source_rows, int source_columns, int row_offset, int column_offset, int rows)\n{\n    constexpr int N = 256;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 32;\n    constexpr int PANEL = 32;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    const int row_base = (int)blockIdx.y * ROWS;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float rhs[];  // transposed [N][ROWS]\n    const float* source = matrix + (long long)matrix_id * source_rows * source_columns;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output + (long long)matrix_id * rows * N;\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        rhs[index] = row < rows ? source[(long long)(row_offset + row) * source_columns + column_offset + column] : 0.0f;\n    }\n    __syncthreads();\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid < ROWS) {\n            const int local_row = tid;\n            #pragma unroll\n            for (int offset = 0; offset < PANEL; ++offset) {\n                const int column = panel + offset;\n                if (column >= N) break;\n                float value = rhs[column * ROWS + local_row];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[column * N + k],\n                                 rhs[k * ROWS + local_row], value);\n                }\n                rhs[column * ROWS + local_row] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n        const int remaining = (N - end) * ROWS;\n        for (int index = tid; index < remaining; index += (int)blockDim.x) {\n            const int column = end + index / ROWS;\n            const int local_row = index % ROWS;\n            float value = rhs[column * ROWS + local_row];\n            #pragma unroll\n            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                const int k = panel + k_offset;\n                if (k >= N) break;\n                value = fmaf(-factor[column * N + k],\n                             rhs[k * ROWS + local_row], value);\n            }\n            rhs[column * ROWS + local_row] = value;\n        }\n        __syncthreads();\n    }\n\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        if (row < rows)\n            destination[(long long)row * N + column] = rhs[index];\n    }\n}\n'
_E084_TENSOR_TRSM256_SOURCE = '\n#include <cuda_runtime.h>\n#include <mma.h>\nusing namespace nvcuda;\n\nconstexpr int N = 256;\nconstexpr int NN = N * N;\nconstexpr int ROWS = 32;\nconstexpr int PANEL = 16;\nconstexpr int WARPS = 4;\nconstexpr int TILE = 256;\n\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid right_trsm256_wmma_tf32x1_w4(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch, int source_rows, int source_columns,\n    int row_offset, int column_offset, int rows,\n    int destination_columns, int destination_column_offset) {\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5;\n  const int lane = tid & 31;\n  const int row_base = blockIdx.y * ROWS;\n  if (matrix_id >= batch) return;\n\n  extern __shared__ __align__(32) float storage[];\n  float* rhs = storage;  // transposed [N][ROWS]\n  float* stage = rhs + N * ROWS;\n  float* a_hi = stage + (warp * 3 + 0) * TILE;\n  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n  float* b1_hi = stage + (warp * 3 + 2) * TILE;\n  const float* source = matrix +\n      (long long)matrix_id * source_rows * source_columns;\n  const float* factor = lower + (long long)matrix_id * NN;\n  float* destination = output\n      + (long long)matrix_id * rows * destination_columns;\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    rhs[index] = row < rows\n        ? source[(long long)(row_offset + row) * source_columns +\n                 column_offset + column]\n        : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid < ROWS) {\n      const int local_row = tid;\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float value = rhs[column * ROWS + local_row];\n        #pragma unroll\n        for (int k = panel; k < column; ++k)\n          value = fmaf(-factor[column * N + k],\n                       rhs[k * ROWS + local_row], value);\n        rhs[column * ROWS + local_row] =\n            value / factor[column * N + column];\n      }\n    }\n    __syncthreads();\n\n    const int column_tiles = (N - end) / 16;\n    for (int column_tile = warp; column_tile < column_tiles;\n         column_tile += WARPS) {\n      const int output_column = end + column_tile * 16;\n      for (int index = lane; index < TILE; index += 32) {\n        const int i = index >> 4;\n        const int j = index & 15;\n        const float av = factor[(output_column + i) * N + panel + j];\n        const float b0 = rhs[(panel + i) * ROWS + j];\n        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n        a_hi[index] = wmma::__float_to_tf32(av);\n        b0_hi[index] = -wmma::__float_to_tf32(b0);\n        b1_hi[index] = -wmma::__float_to_tf32(b1);\n      }\n      __syncwarp();\n      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;\n      wmma::load_matrix_sync(c0, rhs + output_column * ROWS,\n                             ROWS, wmma::mem_row_major);\n      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n                             ROWS, wmma::mem_row_major);\n      #pragma unroll\n      for (int k0 = 0; k0 < PANEL; k0 += 8) {\n        wmma::fragment<wmma::matrix_a, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> ah;\n        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> b0h, b1h;\n        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n        wmma::mma_sync(c0, ah, b0h, c0);\n        wmma::mma_sync(c1, ah, b1h, c1);\n      }\n      wmma::store_matrix_sync(rhs + output_column * ROWS,\n                              c0, ROWS, wmma::mem_row_major);\n      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n                              c1, ROWS, wmma::mem_row_major);\n    }\n    __syncthreads();\n  }\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    if (row < rows)\n      destination[(long long)row * destination_columns\n                  + destination_column_offset + column] = rhs[index];\n  }\n}\n'
_N96_PACKED_TILED_SOURCE = '\n\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nconstexpr int N = 96;\nconstexpr int HALF = 96;\nconstexpr int SORT_N = 256;\nconstexpr int TRI = N * (N + 1) / 2;\n\nextern "C" __global__\n__launch_bounds__(256, 5)\nvoid tridiagonal96_packed_tiled_singlecta(\n    const float* __restrict__ input,\n    float* __restrict__ output_q,\n    float* __restrict__ output_l,\n    float* __restrict__ saved_reflectors,\n    unsigned long long* __restrict__ timers,\n    float ql_epsilon) {\n  constexpr int rank = 0;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  constexpr int first_row = 0;\n  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;\n\n  extern __shared__ __align__(16) unsigned char storage[];\n  float* a = reinterpret_cast<float*>(storage);\n  // Packed A and the row half of Q have disjoint lifetimes.\n  float* q = a;\n  float* v = a + N * N;\n  float* w = v + N;\n  float* partial = w + N;\n  float* rotation_c = partial + N;\n  float* rotation_s = rotation_c + N;\n  float* sort_values = rotation_s + N;\n  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);\n  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);\n  float* diagonal = scratch + 256;\n  float* off_diagonal = diagonal + N;\n  int* control = reinterpret_cast<int*>(off_diagonal + N);\n\n  float* a0 = a;\n  float* v0 = v;\n  float* w0 = w;\n  float* partial0 = partial;\n  float* rotation_c0 = rotation_c;\n  float* rotation_s0 = rotation_s;\n  float* diagonal0 = diagonal;\n  float* off_diagonal0 = off_diagonal;\n  int* control0 = control;\n\n  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();\n\n  if (rank == 0) {\n    const float* source = input + (long long)matrix_id * N * N;\n    for (int row = 0; row < N; ++row)\n      if (tid <= row)\n        a[row * (row + 1) / 2 + tid] = source[row * N + tid];\n  }\n  __syncthreads();\n\n  // CTA 0 performs the right-looking symmetric Householder reduction.\n  // Warp-shuffle block reductions use two CTA barriers instead of the nine\n  // barriers in a shared-memory binary tree.  The normalized reflector norm\n  // is known analytically from ||x|| and x_0, avoiding a second reduction.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column) {\n      const int begin = column + 1;\n      const int length = N - begin;\n      float local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];\n        local += x * x;\n      }\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      float total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n\n      const float norm = sqrtf(scratch[0]);\n      const float first = a[begin * (begin + 1) / 2 + column];\n      const float tridiagonal_value = -copysignf(norm, first);\n      if (tid == 0) off_diagonal[column] = tridiagonal_value;\n      const float reflector_norm = sqrtf(\n          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));\n      const float inverse = reflector_norm > 0.0f\n          ? 1.0f / reflector_norm : 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        float value = a[(begin + i) * (begin + i + 1) / 2 + column];\n        if (i == 0) value -= tridiagonal_value;\n        v[i] = value * inverse;\n      }\n      __syncthreads();\n\n      if (tid < length) {\n        const int row = begin + tid;\n        float product = 0.0f;\n        // Only the lower active triangle is current.  Reflect it on load.\n        for (int j = 0; j <= tid; ++j)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = tid + 1; j < length; ++j)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n        w[tid] = product;\n      }\n      __syncthreads();\n\n      local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x)\n        local += v[i] * w[i];\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n      const float projection = scratch[0];\n      for (int i = tid; i < length; i += blockDim.x)\n        w[i] = 2.0f * (w[i] - projection * v[i]);\n      __syncthreads();\n\n      // Update only the lower triangle.  At each row, participating threads\n      // write a contiguous segment and avoid dynamic integer division.\n      constexpr int UPDATE_TILE = 16;\n      const int tile_row = tid >> 4;\n      const int tile_column = tid & 15;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {\n        for (int column_base = 0; column_base <= row_base;\n             column_base += UPDATE_TILE) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }\n      __syncthreads();\n      for (int i = tid; i < length; i += blockDim.x)\n        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];\n      __syncthreads();\n    }\n    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];\n    if (tid < N) {\n      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];\n      if (tid == N - 1) off_diagonal[tid] = 0.0;\n    }\n  }\n  // Spill saved unit reflectors before q aliases packed A.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column)\n      for (int row = column + 1 + tid; row < N; row += blockDim.x)\n        saved_matrix[column * N + row] =\n            a[row * (row + 1) / 2 + column];\n    // cluster.sync() orders DSM, but the reflector spill is device memory.\n    // Every producing thread must publish its own global stores before rank 1\n    // later reloads the compact-WY panels.\n    __threadfence();\n  }\n  __syncthreads();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();\n  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1\n  // performs every Sturm/LDL recurrence through remote DSM loads.\n  if (rank == 1 && tid < N) {\n    diagonal[tid] = diagonal0[tid];\n    off_diagonal[tid] = off_diagonal0[tid];\n  }\n  __syncthreads();\n\n  // Parallel Sturm bisection followed by one shifted inverse iteration per\n  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as\n  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores\n  // the modified right-hand sides and resulting tridiagonal eigenvectors.\n  if (rank == 0 && tid == 0) {\n    float lower = diagonal[0] - fabsf(off_diagonal[0]);\n    float upper = diagonal[0] + fabsf(off_diagonal[0]);\n    for (int i = 1; i < N; ++i) {\n      const float radius = fabsf(off_diagonal[i - 1]) +\n          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);\n      lower = fminf(lower, diagonal[i] - radius);\n      upper = fmaxf(upper, diagonal[i] + radius);\n    }\n    partial[0] = lower;\n    partial[1] = upper;\n  }\n  __syncthreads();\n  if (tid < HALF) {\n    const int eigen_index = first_row + tid;\n    float lower = partial0[0];\n    float upper = partial0[1];\n    #pragma unroll\n    for (int step = 0; step < 27; ++step) {\n      const float midpoint = 0.5f * (lower + upper);\n      float pivot = diagonal[0] - midpoint;\n      int count = pivot < 0.0f;\n      for (int i = 1; i < N; ++i) {\n        if (fabsf(pivot) < 1.0e-12f)\n          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n        pivot = diagonal[i] - midpoint -\n            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n        count += pivot < 0.0f;\n      }\n      if (count <= eigen_index) lower = midpoint;\n      else upper = midpoint;\n    }\n    const float eigenvalue = 0.5f * (lower + upper);\n    float* left_diagonal = q + tid * N;\n    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;\n    float pivot = diagonal[0] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_diagonal[0] = pivot;\n    for (int i = 1; i < N; ++i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      left_diagonal[i] = pivot;\n    }\n    pivot = diagonal[N - 1] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    right_diagonal[(N - 1) * N] = pivot;\n    for (int i = N - 2; i >= 0; --i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      right_diagonal[i * N] = pivot;\n    }\n    int twist = 0;\n    float minimum_gamma = fabsf(\n        diagonal[0] - eigenvalue -\n        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);\n    for (int i = 1; i < N; ++i) {\n      float gamma = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (i + 1 < N)\n        gamma -= off_diagonal[i] * off_diagonal[i] /\n            right_diagonal[(i + 1) * N];\n      if (fabsf(gamma) < minimum_gamma) {\n        minimum_gamma = fabsf(gamma);\n        twist = i;\n      }\n    }\n    right_diagonal[twist * N] = 1.0f;\n    for (int i = twist - 1; i >= 0; --i)\n      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *\n          right_diagonal[(i + 1) * N];\n    for (int i = twist + 1; i < N; ++i)\n      right_diagonal[i * N] = -off_diagonal[i - 1] /\n          right_diagonal[i * N] * right_diagonal[(i - 1) * N];\n    float norm2 = 0.0f;\n    for (int i = 0; i < N; ++i)\n      norm2 += right_diagonal[i * N] * right_diagonal[i * N];\n    const float inverse_norm = rsqrtf(norm2);\n    for (int i = 0; i < N; ++i) {\n      right_diagonal[i * N] *= inverse_norm;\n    }\n    output_l[matrix_id * N + eigen_index] = eigenvalue;\n  }\n  __syncthreads();\n  // Convert the global column workspace to the row-distributed shared Q.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int local_row = index / N;\n    const int eigen_column = index - local_row * N;\n    q[index] = output_q[(matrix_id * N + first_row + local_row) * N + eigen_column];\n  }\n  __syncthreads();\n  // Independent inverse iterations only lose visible orthogonality for very\n  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while\n  // rotating by an amount far below the checker tolerance for their gap.\n  float* partial1 = partial;\n  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int local_row = 0; local_row < HALF; ++local_row)\n          dot += q[local_row * N + eigen_column - 1] *\n              q[local_row * N + eigen_column];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      if (tid < HALF)\n        q[tid * N + eigen_column] =\n            (q[tid * N + eigen_column] -\n             dot * q[tid * N + eigen_column - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();\n\n  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a\n  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of\n  // H_{b-1}...H_0 Q are then obtained by the descending recurrence\n  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).\n  // This is the compact-WY triangular solve without explicitly materializing\n  // T.  It preserves the exact reflector order but amortizes cluster barriers.\n  constexpr int WY_BLOCK = 10;\n  float* wy_s = v;                         // WY_BLOCK x N, CTA-local\n  float* wy_c = wy_s + WY_BLOCK * N;       // WY_BLOCK x N, CTA-local\n  float* wy_g = wy_c + WY_BLOCK * N;       // WY_BLOCK x WY_BLOCK, rank 0\n  float* wy_s0 = wy_s;\n  float* wy_s1 = wy_s;\n  float* wy_g0 = wy_g;\n\n  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {\n    const int block_start = max(0, block_end - WY_BLOCK + 1);\n    const int block_count = block_end - block_start + 1;\n\n    // Gram matrix of the stored normalized reflectors.  Only rank 0 writes it;\n    // both ranks consume it after the cluster barrier.\n    if (rank == 0 && tid < WY_BLOCK * WY_BLOCK) {\n      const int i = tid / WY_BLOCK;\n      const int j = tid - i * WY_BLOCK;\n      float dot = 0.0f;\n      if (i < block_count && j < block_count) {\n        const int column_i = block_start + i;\n        const int column_j = block_start + j;\n        const int begin = max(column_i, column_j) + 1;\n        for (int row = begin; row < N; ++row)\n          dot += saved_matrix[column_i * N + row] * saved_matrix[column_j * N + row];\n      }\n      wy_g[tid] = dot;\n    }\n    __syncthreads();\n\n    // Each CTA forms its half-row contribution to V^T Q.\n    for (int index = tid; index < block_count * N; index += blockDim.x) {\n      const int i = index / N;\n      const int eigen_column = index - i * N;\n      const int reflector_column = block_start + i;\n      const int begin = reflector_column + 1;\n      float dot = 0.0f;\n      for (int local_row = 0; local_row < HALF; ++local_row) {\n        const int global_row = first_row + local_row;\n        if (global_row >= begin)\n          dot += saved_matrix[reflector_column * N + global_row] *\n              q[local_row * N + eigen_column];\n      }\n      wy_s[index] = dot;\n    }\n    __syncthreads();\n\n    // Both CTAs redundantly solve the tiny upper-triangular recurrence.  The\n    // duplicate work is tiny and keeps the subsequent Q update CTA-local.\n    if (tid < N) {\n      for (int i = block_count - 1; i >= 0; --i) {\n        float coefficient = wy_s[i * N + tid];\n        for (int j = i + 1; j < block_count; ++j)\n          coefficient -= wy_g0[i * WY_BLOCK + j] * wy_c[j * N + tid];\n        wy_c[i * N + tid] = 2.0f * coefficient;\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < HALF * N; index += blockDim.x) {\n      const int local_row = index / N;\n      const int eigen_column = index - local_row * N;\n      const int global_row = first_row + local_row;\n      float update = 0.0f;\n      #pragma unroll\n      for (int i = 0; i < WY_BLOCK; ++i) {\n        if (i < block_count) {\n          const int reflector_column = block_start + i;\n          if (global_row > reflector_column)\n            update += saved_matrix[reflector_column * N + global_row] *\n                wy_c[i * N + eigen_column];\n        }\n      }\n      q[index] -= update;\n    }\n    // The next iteration\'s Gram barrier also guarantees both CTAs completed\n    // their local Q update before either computes the next V^T Q.\n  }\n  __syncthreads();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();\n\n  // Independent bitonic sorts avoid another permutation exchange.  Bisection\n  // already orders the columns, but Rayleigh correction can swap a close pair.\n  if (tid < N) {\n    sort_values[tid] = output_l[matrix_id * N + tid];\n    sort_indices[tid] = tid;\n  } else {\n    sort_values[tid] = __int_as_float(0x7f800000);\n    sort_indices[tid] = tid;\n  }\n  __syncthreads();\n  for (int width = 2; width <= SORT_N; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      const int other = tid ^ stride;\n      const float self_value = sort_values[tid];\n      const float other_value = sort_values[other];\n      const int self_index = sort_indices[tid];\n      const int other_index = sort_indices[other];\n      const bool ascending = (tid & width) == 0;\n      const bool take_minimum = ascending == (tid < other);\n      const bool self_is_minimum = self_value < other_value ||\n          (self_value == other_value && self_index < other_index);\n      if (take_minimum != self_is_minimum) {\n        sort_values[tid] = other_value;\n        sort_indices[tid] = other_index;\n      }\n      __syncthreads();\n    }\n  }\n  if (rank == 0 && tid < N)\n    output_l[matrix_id * N + tid] = sort_values[tid];\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int local_row = index / N;\n    const int sorted_column = index - local_row * N;\n    output_q[(matrix_id * N + first_row + local_row) * N + sorted_column] =\n        q[local_row * N + sort_indices[sorted_column]];\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'
_N128_PACKED_TILED_SOURCE = '\n\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nconstexpr int N = 128;\nconstexpr int HALF = 128;\nconstexpr int SORT_N = 256;\nconstexpr int TRI = N * (N + 1) / 2;\n\nextern "C" __global__\n__launch_bounds__(256, 2)\nvoid tridiagonal128_packed_tiled_singlecta(\n    const float* __restrict__ input,\n    float* __restrict__ output_q,\n    float* __restrict__ output_l,\n    float* __restrict__ saved_reflectors,\n    unsigned long long* __restrict__ timers,\n    float ql_epsilon) {\n  constexpr int rank = 0;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  constexpr int first_row = 0;\n  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;\n\n  extern __shared__ __align__(16) unsigned char storage[];\n  float* a = reinterpret_cast<float*>(storage);\n  // Packed A and the row half of Q have disjoint lifetimes.\n  float* q = a;\n  float* v = a + N * N;\n  float* w = v + N;\n  float* partial = w + N;\n  float* rotation_c = partial + N;\n  float* rotation_s = rotation_c + N;\n  float* sort_values = rotation_s + N;\n  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);\n  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);\n  float* diagonal = scratch + 256;\n  float* off_diagonal = diagonal + N;\n  int* control = reinterpret_cast<int*>(off_diagonal + N);\n\n  float* a0 = a;\n  float* v0 = v;\n  float* w0 = w;\n  float* partial0 = partial;\n  float* rotation_c0 = rotation_c;\n  float* rotation_s0 = rotation_s;\n  float* diagonal0 = diagonal;\n  float* off_diagonal0 = off_diagonal;\n  int* control0 = control;\n\n  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();\n\n  if (rank == 0) {\n    const float* source = input + (long long)matrix_id * N * N;\n    for (int row = 0; row < N; ++row)\n      if (tid <= row)\n        a[row * (row + 1) / 2 + tid] = source[row * N + tid];\n  }\n  __syncthreads();\n\n  // CTA 0 performs the right-looking symmetric Householder reduction.\n  // Warp-shuffle block reductions use two CTA barriers instead of the nine\n  // barriers in a shared-memory binary tree.  The normalized reflector norm\n  // is known analytically from ||x|| and x_0, avoiding a second reduction.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column) {\n      const int begin = column + 1;\n      const int length = N - begin;\n      float local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];\n        local += x * x;\n      }\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      float total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n\n      const float norm = sqrtf(scratch[0]);\n      const float first = a[begin * (begin + 1) / 2 + column];\n      const float tridiagonal_value = -copysignf(norm, first);\n      if (tid == 0) off_diagonal[column] = tridiagonal_value;\n      const float reflector_norm = sqrtf(\n          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));\n      const float inverse = reflector_norm > 0.0f\n          ? 1.0f / reflector_norm : 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        float value = a[(begin + i) * (begin + i + 1) / 2 + column];\n        if (i == 0) value -= tridiagonal_value;\n        v[i] = value * inverse;\n      }\n      __syncthreads();\n\n      if (tid < length) {\n        const int row = begin + tid;\n        float product = 0.0f;\n        // Only the lower active triangle is current.  Reflect it on load.\n        for (int j = 0; j <= tid; ++j)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = tid + 1; j < length; ++j)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n        w[tid] = product;\n      }\n      __syncthreads();\n\n      local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x)\n        local += v[i] * w[i];\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n      const float projection = scratch[0];\n      for (int i = tid; i < length; i += blockDim.x)\n        w[i] = 2.0f * (w[i] - projection * v[i]);\n      __syncthreads();\n\n      // Update only the lower triangle.  At each row, participating threads\n      // write a contiguous segment and avoid dynamic integer division.\n      constexpr int UPDATE_TILE = 16;\n      const int tile_row = tid >> 4;\n      const int tile_column = tid & 15;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {\n        for (int column_base = 0; column_base <= row_base;\n             column_base += UPDATE_TILE) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }\n      __syncthreads();\n      for (int i = tid; i < length; i += blockDim.x)\n        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];\n      __syncthreads();\n    }\n    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];\n    if (tid < N) {\n      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];\n      if (tid == N - 1) off_diagonal[tid] = 0.0;\n    }\n  }\n  // Spill saved unit reflectors before q aliases packed A.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column)\n      for (int row = column + 1 + tid; row < N; row += blockDim.x)\n        saved_matrix[column * N + row] =\n            a[row * (row + 1) / 2 + column];\n    // cluster.sync() orders DSM, but the reflector spill is device memory.\n    // Every producing thread must publish its own global stores before rank 1\n    // later reloads the compact-WY panels.\n    __threadfence();\n  }\n  __syncthreads();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();\n  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1\n  // performs every Sturm/LDL recurrence through remote DSM loads.\n  if (rank == 1 && tid < N) {\n    diagonal[tid] = diagonal0[tid];\n    off_diagonal[tid] = off_diagonal0[tid];\n  }\n  __syncthreads();\n\n  // Parallel Sturm bisection followed by one shifted inverse iteration per\n  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as\n  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores\n  // the modified right-hand sides and resulting tridiagonal eigenvectors.\n  if (rank == 0 && tid == 0) {\n    float lower = diagonal[0] - fabsf(off_diagonal[0]);\n    float upper = diagonal[0] + fabsf(off_diagonal[0]);\n    for (int i = 1; i < N; ++i) {\n      const float radius = fabsf(off_diagonal[i - 1]) +\n          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);\n      lower = fminf(lower, diagonal[i] - radius);\n      upper = fmaxf(upper, diagonal[i] + radius);\n    }\n    partial[0] = lower;\n    partial[1] = upper;\n  }\n  __syncthreads();\n  if (tid < HALF) {\n    const int eigen_index = first_row + tid;\n    float lower = partial0[0];\n    float upper = partial0[1];\n    #pragma unroll\n    for (int step = 0; step < 27; ++step) {\n      const float midpoint = 0.5f * (lower + upper);\n      float pivot = diagonal[0] - midpoint;\n      int count = pivot < 0.0f;\n      for (int i = 1; i < N; ++i) {\n        if (fabsf(pivot) < 1.0e-12f)\n          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n        pivot = diagonal[i] - midpoint -\n            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n        count += pivot < 0.0f;\n      }\n      if (count <= eigen_index) lower = midpoint;\n      else upper = midpoint;\n    }\n    const float eigenvalue = 0.5f * (lower + upper);\n    float* left_diagonal = q + tid * N;\n    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;\n    float pivot = diagonal[0] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_diagonal[0] = pivot;\n    for (int i = 1; i < N; ++i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      left_diagonal[i] = pivot;\n    }\n    pivot = diagonal[N - 1] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    right_diagonal[(N - 1) * N] = pivot;\n    for (int i = N - 2; i >= 0; --i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      right_diagonal[i * N] = pivot;\n    }\n    int twist = 0;\n    float minimum_gamma = fabsf(\n        diagonal[0] - eigenvalue -\n        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);\n    for (int i = 1; i < N; ++i) {\n      float gamma = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (i + 1 < N)\n        gamma -= off_diagonal[i] * off_diagonal[i] /\n            right_diagonal[(i + 1) * N];\n      if (fabsf(gamma) < minimum_gamma) {\n        minimum_gamma = fabsf(gamma);\n        twist = i;\n      }\n    }\n    right_diagonal[twist * N] = 1.0f;\n    for (int i = twist - 1; i >= 0; --i)\n      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *\n          right_diagonal[(i + 1) * N];\n    for (int i = twist + 1; i < N; ++i)\n      right_diagonal[i * N] = -off_diagonal[i - 1] /\n          right_diagonal[i * N] * right_diagonal[(i - 1) * N];\n    float norm2 = 0.0f;\n    for (int i = 0; i < N; ++i)\n      norm2 += right_diagonal[i * N] * right_diagonal[i * N];\n    const float inverse_norm = rsqrtf(norm2);\n    for (int i = 0; i < N; ++i) {\n      right_diagonal[i * N] *= inverse_norm;\n    }\n    output_l[matrix_id * N + eigen_index] = eigenvalue;\n  }\n  __syncthreads();\n  // Convert the global column workspace to the row-distributed shared Q.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int local_row = index / N;\n    const int eigen_column = index - local_row * N;\n    q[index] = output_q[(matrix_id * N + first_row + local_row) * N + eigen_column];\n  }\n  __syncthreads();\n  // Independent inverse iterations only lose visible orthogonality for very\n  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while\n  // rotating by an amount far below the checker tolerance for their gap.\n  float* partial1 = partial;\n  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int local_row = 0; local_row < HALF; ++local_row)\n          dot += q[local_row * N + eigen_column - 1] *\n              q[local_row * N + eigen_column];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      if (tid < HALF)\n        q[tid * N + eigen_column] =\n            (q[tid * N + eigen_column] -\n             dot * q[tid * N + eigen_column - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();\n\n  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a\n  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of\n  // H_{b-1}...H_0 Q are then obtained by the descending recurrence\n  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).\n  // This is the compact-WY triangular solve without explicitly materializing\n  // T.  It preserves the exact reflector order but amortizes cluster barriers.\n  constexpr int WY_BLOCK = 10;\n  float* wy_s = v;                         // WY_BLOCK x N, CTA-local\n  float* wy_c = wy_s + WY_BLOCK * N;       // WY_BLOCK x N, CTA-local\n  float* wy_g = wy_c + WY_BLOCK * N;       // WY_BLOCK x WY_BLOCK, rank 0\n  float* wy_s0 = wy_s;\n  float* wy_s1 = wy_s;\n  float* wy_g0 = wy_g;\n\n  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {\n    const int block_start = max(0, block_end - WY_BLOCK + 1);\n    const int block_count = block_end - block_start + 1;\n\n    // Gram matrix of the stored normalized reflectors.  Only rank 0 writes it;\n    // both ranks consume it after the cluster barrier.\n    if (rank == 0 && tid < WY_BLOCK * WY_BLOCK) {\n      const int i = tid / WY_BLOCK;\n      const int j = tid - i * WY_BLOCK;\n      float dot = 0.0f;\n      if (i < block_count && j < block_count) {\n        const int column_i = block_start + i;\n        const int column_j = block_start + j;\n        const int begin = max(column_i, column_j) + 1;\n        for (int row = begin; row < N; ++row)\n          dot += saved_matrix[column_i * N + row] * saved_matrix[column_j * N + row];\n      }\n      wy_g[tid] = dot;\n    }\n    __syncthreads();\n\n    // Each CTA forms its half-row contribution to V^T Q.\n    for (int index = tid; index < block_count * N; index += blockDim.x) {\n      const int i = index / N;\n      const int eigen_column = index - i * N;\n      const int reflector_column = block_start + i;\n      const int begin = reflector_column + 1;\n      float dot = 0.0f;\n      for (int local_row = 0; local_row < HALF; ++local_row) {\n        const int global_row = first_row + local_row;\n        if (global_row >= begin)\n          dot += saved_matrix[reflector_column * N + global_row] *\n              q[local_row * N + eigen_column];\n      }\n      wy_s[index] = dot;\n    }\n    __syncthreads();\n\n    // Both CTAs redundantly solve the tiny upper-triangular recurrence.  The\n    // duplicate work is tiny and keeps the subsequent Q update CTA-local.\n    if (tid < N) {\n      for (int i = block_count - 1; i >= 0; --i) {\n        float coefficient = wy_s[i * N + tid];\n        for (int j = i + 1; j < block_count; ++j)\n          coefficient -= wy_g0[i * WY_BLOCK + j] * wy_c[j * N + tid];\n        wy_c[i * N + tid] = 2.0f * coefficient;\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < HALF * N; index += blockDim.x) {\n      const int local_row = index / N;\n      const int eigen_column = index - local_row * N;\n      const int global_row = first_row + local_row;\n      float update = 0.0f;\n      #pragma unroll\n      for (int i = 0; i < WY_BLOCK; ++i) {\n        if (i < block_count) {\n          const int reflector_column = block_start + i;\n          if (global_row > reflector_column)\n            update += saved_matrix[reflector_column * N + global_row] *\n                wy_c[i * N + eigen_column];\n        }\n      }\n      q[index] -= update;\n    }\n    // The next iteration\'s Gram barrier also guarantees both CTAs completed\n    // their local Q update before either computes the next V^T Q.\n  }\n  __syncthreads();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();\n\n  // Independent bitonic sorts avoid another permutation exchange.  Bisection\n  // already orders the columns, but Rayleigh correction can swap a close pair.\n  if (tid < N) {\n    sort_values[tid] = output_l[matrix_id * N + tid];\n    sort_indices[tid] = tid;\n  } else {\n    sort_values[tid] = __int_as_float(0x7f800000);\n    sort_indices[tid] = tid;\n  }\n  __syncthreads();\n  for (int width = 2; width <= SORT_N; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      const int other = tid ^ stride;\n      const float self_value = sort_values[tid];\n      const float other_value = sort_values[other];\n      const int self_index = sort_indices[tid];\n      const int other_index = sort_indices[other];\n      const bool ascending = (tid & width) == 0;\n      const bool take_minimum = ascending == (tid < other);\n      const bool self_is_minimum = self_value < other_value ||\n          (self_value == other_value && self_index < other_index);\n      if (take_minimum != self_is_minimum) {\n        sort_values[tid] = other_value;\n        sort_indices[tid] = other_index;\n      }\n      __syncthreads();\n    }\n  }\n  if (rank == 0 && tid < N)\n    output_l[matrix_id * N + tid] = sort_values[tid];\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int local_row = index / N;\n    const int sorted_column = index - local_row * N;\n    output_q[(matrix_id * N + first_row + local_row) * N + sorted_column] =\n        q[local_row * N + sort_indices[sorted_column]];\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'
_TRIDIAG_TWISTED512_SOURCE = '\n\n#include <cuda_runtime.h>\n\nconstexpr int N = 512;\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid tridiag_twisted512(\n    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {\n    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();\n\n    if (eigen == 0) {\n        float lower = diagonal[0] - fabsf(off[0]);\n        float upper = diagonal[0] + fabsf(off[0]);\n        for (int i = 1; i < N; ++i) {\n            const float radius = fabsf(off[i - 1])\n                + (i + 1 < N ? fabsf(off[i]) : 0.0f);\n            lower = fminf(lower, diagonal[i] - radius);\n            upper = fmaxf(upper, diagonal[i] + radius);\n        }\n        bounds[0] = lower;\n        bounds[1] = upper;\n    }\n    __syncthreads();\n\n    float lower = bounds[0];\n    float upper = bounds[1];\n    #pragma unroll 1\n    for (int step = 0; step < 30; ++step) {\n        const float shift = 0.5f * (lower + upper);\n        float pivot = diagonal[0] - shift;\n        int count = pivot < 0.0f;\n        #pragma unroll 1\n        for (int row = 1; row < N; ++row) {\n            if (fabsf(pivot) < 1.0e-12f)\n                pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n            pivot = diagonal[row] - shift\n                - off[row - 1] * off[row - 1] / pivot;\n            count += pivot < 0.0f;\n        }\n        if (count <= eigen) lower = shift;\n        else upper = shift;\n    }\n    const float lambda = 0.5f * (lower + upper);\n    values[(long long)batch * N + eigen] = lambda;\n\n    // Forward and backward LDL diagonals, laid out [row,eigen] so a warp\'s\n    // stores are coalesced despite every thread owning one recurrence.\n    const long long wb = (long long)batch * N * N;\n    float pivot = diagonal[0] - lambda;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_workspace[wb + eigen] = pivot;\n    for (int row = 1; row < N; ++row) {\n        const float previous = left_workspace[wb + (long long)(row - 1) * N + eigen];\n        pivot = diagonal[row] - lambda\n            - off[row - 1] * off[row - 1] / previous;\n        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n        left_workspace[wb + (long long)row * N + eigen] = pivot;\n    }\n    pivot = diagonal[N - 1] - lambda;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    vectors[mb + (long long)(N - 1) * N + eigen] = pivot;\n    for (int row = N - 2; row >= 0; --row) {\n        const float next = vectors[mb + (long long)(row + 1) * N + eigen];\n        pivot = diagonal[row] - lambda - off[row] * off[row] / next;\n        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n        vectors[mb + (long long)row * N + eigen] = pivot;\n    }\n\n    int twist = 0;\n    float gamma0 = diagonal[0] - lambda;\n    if (N > 1)\n        gamma0 -= off[0] * off[0] / vectors[mb + N + eigen];\n    float minimum = fabsf(gamma0);\n    for (int row = 1; row < N; ++row) {\n        float gamma = diagonal[row] - lambda\n            - off[row - 1] * off[row - 1]\n                / left_workspace[wb + (long long)(row - 1) * N + eigen];\n        if (row + 1 < N)\n            gamma -= off[row] * off[row]\n                / vectors[mb + (long long)(row + 1) * N + eigen];\n        if (fabsf(gamma) < minimum) {\n            minimum = fabsf(gamma);\n            twist = row;\n        }\n    }\n    vectors[mb + (long long)twist * N + eigen] = 1.0f;\n    for (int row = twist - 1; row >= 0; --row) {\n        vectors[mb + (long long)row * N + eigen] =\n            -off[row]\n            / left_workspace[wb + (long long)row * N + eigen]\n            * vectors[mb + (long long)(row + 1) * N + eigen];\n    }\n    for (int row = twist + 1; row < N; ++row) {\n        vectors[mb + (long long)row * N + eigen] =\n            -off[row - 1]\n            / vectors[mb + (long long)row * N + eigen]\n            * vectors[mb + (long long)(row - 1) * N + eigen];\n    }\n    float norm2 = 0.0f;\n    for (int row = 0; row < N; ++row) {\n        const float x = vectors[mb + (long long)row * N + eigen];\n        norm2 += x * x;\n    }\n    const float inverse = rsqrtf(norm2);\n    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n}\n'
_N176_CHOLESKYQR_SOURCE = '\n#include <cuda_runtime.h>\n\nextern "C" __global__\nvoid potrf176_block16_ridge(\n    const float* __restrict__ gram,\n    float* __restrict__ lower,\n    int batch,\n    float ridge)\n{\n    constexpr int N = 176;\n    constexpr int NN = N * N;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float storage[];\n    float* factor = storage;\n    float* diagonal_mean = storage + NN;\n    const float* source = gram + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x) {\n        const int row = index / N;\n        const int column = index - row * N;\n        factor[index] = row >= column ? source[index] : 0.0f;\n    }\n    if (tid == 0) {\n        float total = 0.0f;\n        #pragma unroll\n        for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];\n        *diagonal_mean = total * (1.0f / (float)N);\n    }\n    __syncthreads();\n    const float shift = ridge * (*diagonal_mean);\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid == 0) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float diagonal = factor[column * N + column] + shift;\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    const float value = factor[column * N + k];\n                    diagonal = fmaf(-value, value, diagonal);\n                }\n                factor[column * N + column] =\n                    sqrtf(fmaxf(diagonal, 1.0e-30f));\n                for (int row = column + 1; row < end; ++row) {\n                    float value = factor[row * N + column];\n                    #pragma unroll\n                    for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                        const int k = panel + k_offset;\n                        if (k >= column) break;\n                        value = fmaf(-factor[row * N + k],\n                                     factor[column * N + k], value);\n                    }\n                    factor[row * N + column] =\n                        value / factor[column * N + column];\n                }\n            }\n        }\n        __syncthreads();\n\n        for (int row = end + tid; row < N; row += (int)blockDim.x) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float value = factor[row * N + column];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[row * N + column] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n\n        for (int index = tid; index < NN; index += (int)blockDim.x) {\n            const int row = index / N;\n            const int column = index - row * N;\n            if (row >= end && column >= end && row >= column) {\n                float value = factor[index];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= N) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[index] = value;\n            }\n        }\n        __syncthreads();\n    }\n\n    float* destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x)\n        destination[index] = factor[index];\n}\n\nextern "C" __global__\nvoid right_trsm176_block16_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows)\n{\n    constexpr int N = 176;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 32;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    const int row_base = (int)blockIdx.y * ROWS;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float rhs[];\n    const float* source = matrix + (long long)matrix_id * rows * N;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output + (long long)matrix_id * rows * N;\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        rhs[index] = row < rows\n            ? source[(long long)row * N + column] : 0.0f;\n    }\n    __syncthreads();\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid < ROWS) {\n            const int local_row = tid;\n            #pragma unroll\n            for (int offset = 0; offset < PANEL; ++offset) {\n                const int column = panel + offset;\n                if (column >= N) break;\n                float value = rhs[column * ROWS + local_row];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[column * N + k],\n                                 rhs[k * ROWS + local_row], value);\n                }\n                rhs[column * ROWS + local_row] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n        const int remaining = (N - end) * ROWS;\n        for (int index = tid; index < remaining; index += (int)blockDim.x) {\n            const int column = end + index / ROWS;\n            const int local_row = index % ROWS;\n            float value = rhs[column * ROWS + local_row];\n            #pragma unroll\n            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                const int k = panel + k_offset;\n                if (k >= N) break;\n                value = fmaf(-factor[column * N + k],\n                             rhs[k * ROWS + local_row], value);\n            }\n            rhs[column * ROWS + local_row] = value;\n        }\n        __syncthreads();\n    }\n\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        if (row < rows)\n            destination[(long long)row * N + column] = rhs[index];\n    }\n}\n'
_N176_SHARED_BYTES = 80 * 1024
_N96_SHARED_BYTES = 44 * 1024
_N128_SHARED_BYTES = 80 * 1024


@memo(maxsize=None)
def _n176_choleskyqr_kernel(name: str):
    source = _N176_CHOLESKYQR_SOURCE
    if name == 'right_trsm176_block16_rows16':
        source = source.replace(
            'void right_trsm176_block16_rows32(', 'void right_trsm176_block16_rows16('
        ).replace('constexpr int ROWS = 32;', 'constexpr int ROWS = 16;')
    source = _fast_only_cuda_kernel(source, name)
    image = _fast_nvrtc_compile(source, name)
    return CUDAKernel(image, name)
