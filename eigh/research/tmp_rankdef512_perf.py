"""GPU2-only research for homogeneous rankdef n512.

No submission edits and no auxiliary CUDA streams.  Candidate variants keep
all five projector squarings; they differ only in null-range CQR checkpoints.
"""

from __future__ import annotations

import gc
import statistics
import sys

import torch

sys.path.insert(0, "/home/zhongmingy/repos/eigh-submission")

import submission as s
from reference import check_implementation, generate_input
from research.tmp_rankdef_n96_blocked import blocked_n96, kernels as n96_kernels


_ROWS64_KERNELS = {}
_BLOCK_ROWS64_KERNELS = {}
_N96_KERNELS = None
_POTRF_VARIANTS = {}


@torch.no_grad()
def newton_orthogonalize(matrix: torch.Tensor, *, precision: str = "highest"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = matrix.mT @ matrix
    result = torch.baddbmm(matrix, matrix, gram, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision(previous)
    return result


@torch.no_grad()
def rankdef_best_blocked96(data: torch.Tensor):
    global _N96_KERNELS
    if _N96_KERNELS is None:
        _N96_KERNELS = n96_kernels()
    original = s._small_n96_eigh
    s._small_n96_eigh = lambda matrix: blocked_n96(
        matrix, _N96_KERNELS[0], _N96_KERNELS[1]
    )
    try:
        return rankdef_raw(
            data,
            loop_cqr=(False, True, True),
            positive_function=positive_power2,
        )
    finally:
        s._small_n96_eigh = original


def potrf_variant(n: int, panel: int):
    key = (n, panel)
    if key not in _POTRF_VARIANTS:
        original_names = {
            96: s._RANKDEF_POTRF96_NAME,
            128: s._E095_POTRF128_NAME,
            192: s._RANKDEF_POTRF192_NAME,
        }
        name = f"research_rankdef_potrf{n}_panel{panel}"
        source = (
            s._N160_PACKED_FULL_CHOLESKY_SOURCE
            .replace("constexpr int N = 160;", f"constexpr int N = {n};")
            .replace("constexpr int PANEL = 16;", f"constexpr int PANEL = {panel};")
            .replace("potrf160_packed_shared_full_output", name)
        )
        # The old specialized name is not present in the template; retain the
        # lookup only as documentation of which accessor this replaces.
        assert original_names[n]
        _POTRF_VARIANTS[key] = s.CUDAKernel(
            s._fast_nvrtc_compile(source, name), name
        )
    return _POTRF_VARIANTS[key]


@torch.no_grad()
def rankdef_best_potrf_panel(data: torch.Tensor, panel: int):
    originals = (
        s._rankdef_potrf96_kernel,
        s._e095_potrf128_kernel,
        s._rankdef_potrf192_kernel,
    )
    kernels_local = {
        n: potrf_variant(n, panel) for n in (96, 128, 192)
    }
    s._rankdef_potrf96_kernel = lambda: kernels_local[96]
    s._e095_potrf128_kernel = lambda: kernels_local[128]
    s._rankdef_potrf192_kernel = lambda: kernels_local[192]
    try:
        return rankdef_best_blocked96(data)
    finally:
        (
            s._rankdef_potrf96_kernel,
            s._e095_potrf128_kernel,
            s._rankdef_potrf192_kernel,
        ) = originals


def rows64_kernel(n: int):
    if n not in _ROWS64_KERNELS:
        name = f"research_rankdef_trsm{n}_rows64"
        source = (
            s._N160_FULL_CHOLESKY_SOURCE.replace(
                "constexpr int N = 160;", f"constexpr int N = {n};"
            ).replace("right_trsm160_rows64", name)
        )
        _ROWS64_KERNELS[n] = s.CUDAKernel(
            s._fast_nvrtc_compile(source, name), name
        )
    return _ROWS64_KERNELS[n]


@torch.no_grad()
def right_solve_rows64(matrix: torch.Tensor, lower: torch.Tensor):
    n = matrix.shape[-1]
    rows = matrix.shape[1]
    output = torch.empty_like(matrix)
    rows64_kernel(n).launch(
        (matrix.shape[0], (rows + 63) // 64, 1),
        (64, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=n * 64 * 4,
    )
    return output


def block_rows64_kernel(n: int):
    if n not in _BLOCK_ROWS64_KERNELS:
        name = f"research_rankdef_trsm{n}_block16_rows64"
        source = (
            s._N160_FULL_CHOLESKY_SOURCE.replace(
                "constexpr int N = 160;", f"constexpr int N = {n};"
            )
            .replace("right_trsm160_block16_rows32", name)
            .replace(
                "constexpr int ROWS = 32;\n    constexpr int PITCH = 33;",
                "constexpr int ROWS = 64;\n    constexpr int PITCH = 65;",
            )
        )
        _BLOCK_ROWS64_KERNELS[n] = s.CUDAKernel(
            s._fast_nvrtc_compile(source, name), name
        )
    return _BLOCK_ROWS64_KERNELS[n]


@torch.no_grad()
def right_solve_block_rows64(matrix: torch.Tensor, lower: torch.Tensor):
    n = matrix.shape[-1]
    rows = matrix.shape[1]
    output = torch.empty_like(matrix)
    block_rows64_kernel(n).launch(
        (matrix.shape[0], (rows + 63) // 64, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=n * 65 * 4,
    )
    return output


@torch.no_grad()
def complete_route_rows64(data: torch.Tensor):
    originals = (
        s._rankdef_right_solve96,
        s._rankdef_right_solve128,
        s._rankdef_right_solve192,
    )
    s._rankdef_right_solve96 = right_solve_rows64
    s._rankdef_right_solve128 = right_solve_rows64
    s._rankdef_right_solve192 = right_solve_rows64
    try:
        return s.custom_kernel(data)
    finally:
        (
            s._rankdef_right_solve96,
            s._rankdef_right_solve128,
            s._rankdef_right_solve192,
        ) = originals


@torch.no_grad()
def complete_route_block_rows64(data: torch.Tensor):
    originals = (
        s._rankdef_right_solve96,
        s._rankdef_right_solve128,
        s._rankdef_right_solve192,
    )
    s._rankdef_right_solve96 = right_solve_block_rows64
    s._rankdef_right_solve128 = right_solve_block_rows64
    s._rankdef_right_solve192 = right_solve_block_rows64
    try:
        return s.custom_kernel(data)
    finally:
        (
            s._rankdef_right_solve96,
            s._rankdef_right_solve128,
            s._rankdef_right_solve192,
        ) = originals


@torch.no_grad()
def rankdef_raw(
    data: torch.Tensor,
    *,
    initial_cqr: bool = True,
    loop_cqr=(True, True, True),
    positive_function=None,
):
    """Exact copy of the current root with configurable CQR checkpoints."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = data.shape
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        ratio = 10.0 ** (1.0 / 383.0)
        trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
        upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
        projector = eye - data / upper[:, None, None]
        for _ in range(5):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)

        null = projector[:, :, :128].clone()
        if initial_cqr:
            null = s._rankdef_cqr128(
                null, ridge=1.0e-6, gram_precision="highest"
            )
        null = s.normalize_columns_(projector @ null)
        for checkpoint in loop_cqr:
            null = projector @ null
            if checkpoint is True:
                null = s._rankdef_cqr128(
                    null, ridge=1.0e-7, gram_precision="high"
                )
            elif checkpoint == "newton":
                null = newton_orthogonalize(null)
            else:
                null = s.normalize_columns_(null)

        positive = s._rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        if positive_function is None:
            positive_function = s._rankdef_positive384_fast
        rotation, positive_values = positive_function(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        values = torch.cat(
            (torch.zeros((batch, 128), device=data.device), positive_values),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


def variant(name: str):
    if name == "baseline":
        return s._rankdef_eigh_512_guarded
    configurations = {
        "skip_initial": (False, (True, True, True)),
        "skip_loop0": (True, (False, True, True)),
        "skip_loop1": (True, (True, False, True)),
        "skip_loop2": (True, (True, True, False)),
    }
    initial, loop = configurations[name]
    return lambda data: rankdef_raw(data, initial_cqr=initial, loop_cqr=loop)


@torch.no_grad()
def root_split_slice(
    data: torch.Tensor, *, power2: bool = False, middle_cqr=True
):
    """Current n384 split with P@I replaced by an exact leading slice."""
    batch, n, _ = data.shape
    rank = 192
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    ratio = 10.0 ** (1.0 / 383.0)
    mean = 0.1 * (ratio**384 - 1.0) / ((ratio - 1.0) * 384.0)
    scale = trace_center / mean
    lower, upper = 0.1 * scale, scale
    center = 0.8081902783518025 * trace_center
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1.0e-20) * 1.2
    sign = ((data - center[:, None, None] * eye) / radius[:, None, None]).half()
    for _ in range(5):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = 0.5 * (eye - sign.float())

    # This is bitwise the mathematical P @ I[:, :, :rank], without GEMM.
    low = projector[:, :, :rank].contiguous()
    low = s._rankdef_cqr192(low, ridge=1.0e-6, gram_precision="highest")
    if power2:
        operator = projector @ projector
        for index in range(2):
            low = operator @ low
            low = s.normalize_columns_(low)
        low = projector @ low
        if middle_cqr is True:
            low = s._rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="high"
            )
        elif middle_cqr == "newton":
            low = newton_orthogonalize(low)
        else:
            low = s.normalize_columns_(low)
        for index in range(3):
            low = operator @ low
            if index == 2:
                low = s._rankdef_cqr192(
                    low, ridge=1.0e-6, gram_precision="highest"
                )
            else:
                low = s.normalize_columns_(low)
    else:
        for iteration in range(1, 12):
            low = projector @ low
            if iteration in (5, 11):
                low = s._rankdef_cqr192(
                    low,
                    ridge=1.0e-6,
                    gram_precision="high" if iteration == 5 else "highest",
                )
            else:
                low = s.normalize_columns_(low)
    high = s._rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, children


@torch.no_grad()
def child_split_slice(
    data: torch.Tensor,
    *,
    cqr_mask=(True, True, True),
):
    """Current n192 split with P^4@I replaced by an exact leading slice."""
    batch, n, _ = data.shape
    rank = 96
    parent_batch = batch // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    ratio = 10.0 ** (1.0 / 383.0)
    low_min, low_max = 0.1, 0.1 * ratio**191
    high_min, high_max = 0.1 * ratio**192, 1.0
    low_mean = 0.1 * (ratio**192 - 1.0) / ((ratio - 1.0) * 192.0)
    high_mean = high_min * (ratio**192 - 1.0) / ((ratio - 1.0) * 192.0)
    low_scale = trace_center[:parent_batch] / low_mean
    high_scale = trace_center[parent_batch:] / high_mean
    lower = torch.cat((low_min * low_scale, high_min * high_scale))
    upper = torch.cat((low_max * low_scale, high_max * high_scale))
    center = 0.9465730329220167 * trace_center
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1.0e-20) * 1.2
    sign = ((data - center[:, None, None] * eye) / radius[:, None, None]).half()
    for _ in range(4):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    operator = 0.5 * (eye - sign.float())
    operator = operator @ operator
    operator = operator @ operator
    low = operator[:, :, :rank].contiguous()
    low = s.normalize_columns_(low)
    for checkpoint in cqr_mask:
        low = operator @ low
        if checkpoint is True:
            low = s._rankdef_cqr96(
                low, ridge=1.0e-6, gram_precision="high"
            )
        elif checkpoint == "newton":
            low = newton_orthogonalize(low)
        else:
            low = s.normalize_columns_(low)
    high = s._rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    leaves = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, leaves


@torch.no_grad()
def positive_bmm(
    data: torch.Tensor,
    *,
    root_split=s._rankdef_positive384_root_split_one_sided,
    child_split=child_split_slice,
    sparse_rr: bool = True,
):
    """Current positive solver without zero-filled block-diagonal GEMMs."""
    batch = data.shape[0]
    root_basis, children = root_split(data)
    child_basis, leaves = child_split(children)
    leaf_vectors, leaf_values = s._small_n96_eigh(leaves)
    child_values = torch.cat(
        (leaf_values[: 2 * batch], leaf_values[2 * batch :]), dim=1
    )

    child_vectors = torch.empty_like(child_basis)
    torch.bmm(
        child_basis[:, :, :96],
        leaf_vectors[: 2 * batch],
        out=child_vectors[:, :, :96],
    )
    torch.bmm(
        child_basis[:, :, 96:],
        leaf_vectors[2 * batch :],
        out=child_vectors[:, :, 96:],
    )
    child_window = child_vectors[:, :, 88:104]
    child_local_values, child_rotation = torch.linalg.eigh(
        child_window.mT @ children @ child_window
    )
    child_vectors = child_vectors.clone()
    child_vectors[:, :, 88:104] = child_window @ child_rotation
    child_values = child_values.clone()
    child_values[:, 88:104] = child_local_values
    eye192 = torch.eye(192, device=data.device).expand(2 * batch, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    child_vectors = 0.5 * child_vectors @ (
        3.0 * eye192 - child_vectors.mT @ child_vectors
    )

    vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192]
    )
    torch.bmm(
        root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:]
    )
    root_window = vectors[:, :, 176:208]
    root_local_values, root_rotation = torch.linalg.eigh(
        root_window.mT @ data @ root_window
    )
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ root_rotation
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=1)
    values = values.clone()
    values[:, 176:208] = root_local_values
    eye384 = torch.eye(384, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye384 - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)

    if not sparse_rr:
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
        return vectors, values

    aq = data @ vectors
    rayleigh = vectors.mT @ aq
    values = rayleigh.diagonal(dim1=-2, dim2=-1)
    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    rows = rayleigh.gather(1, indices[:, :, None].expand(-1, -1, 384))
    local = rows.gather(2, indices[:, None, :].expand(-1, 16, -1))
    local_values, rotation = torch.linalg.eigh(local)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


def positive_slice(data: torch.Tensor):
    return positive_bmm(data, root_split=root_split_slice)


def positive_layout(data: torch.Tensor):
    return positive_bmm(data)


def positive_power2(data: torch.Tensor):
    return positive_bmm(data, root_split=lambda value: root_split_slice(value, power2=True))


def positive_power2_nosparse(data: torch.Tensor):
    return positive_bmm(
        data,
        root_split=lambda value: root_split_slice(value, power2=True),
        sparse_rr=False,
    )


def positive_power2_root_skipmid(data: torch.Tensor):
    return positive_bmm(
        data,
        root_split=lambda value: root_split_slice(
            value, power2=True, middle_cqr=False
        ),
    )


def positive_power2_root_newton(data: torch.Tensor):
    return positive_bmm(
        data,
        root_split=lambda value: root_split_slice(
            value, power2=True, middle_cqr="newton"
        ),
    )


def positive_power2_child_skip0(data: torch.Tensor):
    return positive_bmm(
        data,
        root_split=lambda value: root_split_slice(value, power2=True),
        child_split=lambda value: child_split_slice(
            value, cqr_mask=(False, True, True)
        ),
    )


def positive_power2_child_newton0(data: torch.Tensor):
    return positive_bmm(
        data,
        root_split=lambda value: root_split_slice(value, power2=True),
        child_split=lambda value: child_split_slice(
            value, cqr_mask=("newton", True, True)
        ),
    )


def positive_power2_both_skips(data: torch.Tensor):
    return positive_bmm(
        data,
        root_split=lambda value: root_split_slice(
            value, power2=True, middle_cqr=False
        ),
        child_split=lambda value: child_split_slice(
            value, cqr_mask=(False, True, True)
        ),
    )


@torch.no_grad()
def complete_route(data: torch.Tensor, raw_function):
    old = s._rankdef_eigh_512_guarded
    s._rankdef_eigh_512_guarded = raw_function
    try:
        return s.custom_kernel(data)
    finally:
        s._rankdef_eigh_512_guarded = old


@torch.no_grad()
def certify_rankdef_packed(
    data,
    vectors,
    values,
    windows=(),
    *,
    adaptive_gap_count=0,
    eigen_margin=0.975,
    residual_probe_count=0,
    residual_probe_threshold=0.0,
):
    """Same rankdef certificate, packing five skinny GEMMs into two."""
    if adaptive_gap_count or residual_probe_count != 16 or len(windows) != 4:
        raise ValueError("research packed certificate only supports rankdef512")
    batch, n, _ = data.shape
    index_chunks = []
    for numerator, denominator, left, right in windows:
        center = numerator * n // denominator
        index_chunks.append(
            torch.arange(
                max(0, center + left), min(n, center + right), device=data.device
            )
        )
    indices = torch.cat(index_chunks)
    selected = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    probes = s._rademacher_probes(n, 16, data.device)
    probe_rhs = probes[None].expand(batch, -1, -1)
    scaled_rhs = values[:, :, None] * probe_rhs
    q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
    compressed = q_products[:, :, :16]
    compressed_scaled = q_products[:, :, 16:]
    packed_rhs = torch.cat((probe_rhs, compressed, selected), dim=2)
    products = data @ packed_rhs
    source_probe = products[:, :, :16]
    compressed_residual = products[:, :, 16:32] - compressed_scaled
    residual = products[:, :, 32:] - selected * selected_values[:, None, :]

    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
    selected_count = selected.shape[-1]
    selected_eye = torch.eye(selected_count, device=data.device)
    orthogonality_score = (
        selected.mT @ selected - selected_eye
    ).abs().sum(dim=1).amax(dim=1)
    value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale[:, 0]
    probe_score = (
        compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )
    eps = torch.finfo(torch.float32).eps
    safe = (
        (eigen_score <= eigen_margin * 200.0 * n * eps)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= 0.975 * 100.0 * n * eps)
        & (probe_score <= residual_probe_threshold)
        & torch.isfinite(eigen_score)
        & torch.isfinite(orthogonality_score)
        & torch.isfinite(ordering_score)
        & torch.isfinite(probe_score)
    )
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
def complete_best_packed(data: torch.Tensor):
    old_raw = s._rankdef_eigh_512_guarded
    old_cert = s._certify_eigh_output
    s._rankdef_eigh_512_guarded = rankdef_best_blocked96
    s._certify_eigh_output = certify_rankdef_packed
    try:
        return s.custom_kernel(data)
    finally:
        s._rankdef_eigh_512_guarded = old_raw
        s._certify_eigh_output = old_cert


def benchmark(function, repeats: int = 9):
    output = function()
    torch.cuda.synchronize()
    del output
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def phase_profile(data: torch.Tensor):
    """Record the current guarded root at its mathematical boundaries."""
    records = []
    begin = torch.cuda.Event(enable_timing=True)
    begin.record()
    last = begin

    def mark(name):
        nonlocal last
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        records.append((name, last, event))
        last = event

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch, n, _ = data.shape
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    ratio = 10.0 ** (1.0 / 383.0)
    trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
    upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
    projector = eye - data / upper[:, None, None]
    mark("setup_projector")
    for index in range(5):
        projector = projector @ projector
        mark(f"projector_square_{index + 1}")
    projector = 0.5 * (projector + projector.mT)
    mark("projector_symmetrize")
    null = s._rankdef_cqr128(
        projector[:, :, :128].clone(),
        ridge=1.0e-6,
        gram_precision="highest",
    )
    mark("null_initial_cqr")
    null = s.normalize_columns_(projector @ null)
    mark("null_apply_normalize")
    for index in range(3):
        null = s._rankdef_cqr128(
            projector @ null,
            ridge=1.0e-7,
            gram_precision="high",
        )
        mark(f"null_apply_cqr_{index + 1}")
    positive = s._rankdef_householder_complement(null)
    mark("null_complement")
    projected = positive.mT @ data @ positive
    mark("positive_projection")
    rotation, positive_values = s._rankdef_positive384_fast(projected)
    mark("positive_solver384")
    vectors = torch.cat((null, positive @ rotation), dim=-1)
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    values = torch.cat(
        (torch.zeros((batch, 128), device=data.device), positive_values), dim=1
    )
    mark("root_backtransform_newton")
    torch.set_float32_matmul_precision(previous)
    output = s._certify_eigh_output(
        data,
        vectors,
        values,
        ((1, 4, -8, 9), (7, 16, -8, 9), (5, 8, -8, 9), (13, 16, -8, 9)),
        residual_probe_count=16,
        residual_probe_threshold=5.0e-3,
    )
    mark("certificate")
    last.synchronize()
    timings = {name: start.elapsed_time(end) for name, start, end in records}
    return output, timings


@torch.no_grad()
def build_positive_input(data: torch.Tensor):
    """Build the positive n384 projection exactly as the current root."""
    batch, n, _ = data.shape
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    ratio = 10.0 ** (1.0 / 383.0)
    trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
    upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
    projector = eye - data / upper[:, None, None]
    for _ in range(5):
        projector = projector @ projector
    projector = 0.5 * (projector + projector.mT)
    null = s._rankdef_cqr128(
        projector[:, :, :128].clone(), ridge=1.0e-6, gram_precision="highest"
    )
    null = s.normalize_columns_(projector @ null)
    for _ in range(3):
        null = s._rankdef_cqr128(
            projector @ null, ridge=1.0e-7, gram_precision="high"
        )
    positive = s._rankdef_householder_complement(null)
    return positive.mT @ data @ positive


@torch.no_grad()
def positive_phase_profile(data: torch.Tensor):
    outer_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    records = []
    first = torch.cuda.Event(enable_timing=True)
    first.record()
    last = first

    def mark(name):
        nonlocal last
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        records.append((name, last, event))
        last = event

    batch = data.shape[0]
    root_basis, children = s._rankdef_positive384_root_split_one_sided(data)
    mark("positive_root_split384")
    child_basis, leaves = s._rankdef_positive192_child_split_one_sided(children)
    mark("positive_child_split192")
    leaf_vectors, _ = s._small_n96_eigh(leaves)
    mark("positive_leaf_eigh96")

    child_block = torch.zeros_like(child_basis)
    child_block[:, :96, :96] = leaf_vectors[: 2 * batch]
    child_block[:, 96:, 96:] = leaf_vectors[2 * batch :]
    child_vectors = child_basis @ child_block
    mark("positive_child_zero_block_gemm")
    child_window = child_vectors[:, :, 88:104]
    _, child_rotation = torch.linalg.eigh(
        child_window.mT @ children @ child_window
    )
    child_vectors = child_vectors.clone()
    child_vectors[:, :, 88:104] = child_window @ child_rotation
    eye192 = torch.eye(192, device=data.device).expand(2 * batch, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    child_vectors = 0.5 * child_vectors @ (
        3.0 * eye192 - child_vectors.mT @ child_vectors
    )
    mark("positive_child_rr_newton")

    root_block = torch.zeros_like(root_basis)
    root_block[:, :192, :192] = child_vectors[:batch]
    root_block[:, 192:, 192:] = child_vectors[batch:]
    vectors = root_basis @ root_block
    mark("positive_root_zero_block_gemm")
    root_window = vectors[:, :, 176:208]
    _, root_rotation = torch.linalg.eigh(root_window.mT @ data @ root_window)
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ root_rotation
    eye384 = torch.eye(384, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye384 - vectors.mT @ vectors)
    mark("positive_root_rr_newton")
    torch.set_float32_matmul_precision(previous)

    aq = data @ vectors
    rayleigh = vectors.mT @ aq
    values = rayleigh.diagonal(dim1=-2, dim2=-1)
    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    rows = rayleigh.gather(1, indices[:, :, None].expand(-1, -1, 384))
    local = rows.gather(2, indices[:, None, :].expand(-1, 16, -1))
    local_values, rotation = torch.linalg.eigh(local)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    mark("positive_global_sparse_rr")
    last.synchronize()
    torch.set_float32_matmul_precision(outer_precision)
    return (vectors, values), {
        name: begin.elapsed_time(end) for name, begin, end in records
    }


@torch.no_grad()
def main():
    assert torch.cuda.current_device() == 0
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid) == "98a64eff-8576-c204-4c2a-bd1ded23cc72"
    assert properties.pci_bus_id == 0x9C
    print(
        f"verified_physical_gpu2 uuid={properties.uuid} "
        f"pci_bus_id=0x{properties.pci_bus_id:02x}",
        flush=True,
    )
    official = generate_input(640, 512, 0, 770003, "rankdef")
    # Compile and warm every baseline primitive before event attribution.
    warm, _ = phase_profile(official)
    torch.cuda.synchronize()
    del warm
    output, phases = phase_profile(official)
    print(f"phase_ms={phases}")
    print(f"phase_total_ms={sum(phases.values()):.6f}")
    print(f"phase_check={check_implementation(official, output)}", flush=True)
    del output

    positive_input = build_positive_input(official)
    warm_positive, _ = positive_phase_profile(positive_input)
    torch.cuda.synchronize()
    del warm_positive
    positive_output, positive_phases = positive_phase_profile(positive_input)
    print(f"positive_phase_ms={positive_phases}")
    print(f"positive_phase_total_ms={sum(positive_phases.values()):.6f}", flush=True)
    del positive_output, positive_input

    candidate_functions = {
        "baseline": variant("baseline"),
        "skip_loop0_positive_power2": lambda data: rankdef_raw(
            data,
            loop_cqr=(False, True, True),
            positive_function=positive_power2,
        ),
        "best_blocked96": rankdef_best_blocked96,
        "best_potrf_panel8": lambda data: rankdef_best_potrf_panel(data, 8),
        "best_potrf_panel32": lambda data: rankdef_best_potrf_panel(data, 32),
    }
    for name, function in candidate_functions.items():
        try:
            median, samples = benchmark(lambda: complete_route(official, function))
            output = complete_route(official, function)
            # Checking 16 official matrices is enough for this first screening;
            # the promotion candidate receives the full multi-seed campaign.
            good, message = check_implementation(
                official[:16], (output[0][:16], output[1][:16])
            )
            print(
                f"variant={name} median_ms={median:.6f} samples={samples} "
                f"check16={good} {message}",
                flush=True,
            )
            del output
        except Exception as error:
            print(f"variant={name} failure={type(error).__name__}: {error}", flush=True)
        gc.collect()

    try:
        median, samples = benchmark(lambda: complete_best_packed(official))
        output = complete_best_packed(official)
        good, message = check_implementation(
            official[:16], (output[0][:16], output[1][:16])
        )
        print(
            f"variant=best_packed_certificate median_ms={median:.6f} "
            f"samples={samples} check16={good} {message}",
            flush=True,
        )
    except Exception as error:
        print(
            f"variant=best_packed_certificate failure={type(error).__name__}: {error}",
            flush=True,
        )

    paired = {
        "baseline": lambda: complete_route(official, variant("baseline")),
        "blocked96": lambda: complete_route(official, rankdef_best_blocked96),
        "panel8": lambda: complete_route(
            official, lambda matrix: rankdef_best_potrf_panel(matrix, 8)
        ),
        "packed": lambda: complete_best_packed(official),
    }
    paired_samples = {name: [] for name in paired}
    names = tuple(paired)
    for repeat in range(16):
        shift = repeat % len(names)
        order = names[shift:] + names[:shift]
        if (repeat // len(names)) & 1:
            order = tuple(reversed(order))
        for name in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = paired[name]()
            end.record()
            end.synchronize()
            paired_samples[name].append(begin.elapsed_time(end))
            del output
    medians = {
        name: statistics.median(samples)
        for name, samples in paired_samples.items()
    }
    print(f"paired_samples_ms={paired_samples}")
    print(f"paired_medians_ms={medians}")
    print(
        "paired_speedups="
        + str(
            {
                name: medians["baseline"] / value
                for name, value in medians.items()
                if name != "baseline"
            }
        ),
        flush=True,
    )



if __name__ == "__main__":
    main()
