"""Cond2 analytic lowrank solver for mixed512 rankdef/nearrank rows."""

from __future__ import annotations

import torch

import submission as sub


RATIO = 10.0 ** (2.0 / 383.0)
LOWER = 0.01


def _geometric_mean(first: float, count: int) -> float:
    return first * (RATIO**count - 1.0) / ((RATIO - 1.0) * count)


@torch.no_grad()
def _root_split(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    mean = _geometric_mean(LOWER, 384)
    scale = trace_center / mean
    lower = LOWER * scale
    upper = scale
    midpoint = LOWER * RATIO ** (rank - 0.5)
    center = (midpoint / mean) * trace_center
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = ((data - center[:, None, None] * eye) / radius[:, None, None]).half()
    for _ in range(6):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = 0.5 * (eye - sign.float())
    low = projector[:, :, :rank].contiguous()
    low = sub._rankdef_cqr192(low, ridge=1.0e-6, gram_precision="highest")
    operator = projector @ projector
    for _ in range(2):
        low = sub.normalize_columns_(operator @ low)
    low = sub._rankdef_cqr192(
        projector @ low, ridge=1.0e-6, gram_precision="high"
    )
    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = sub._rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="highest"
            )
        else:
            low = sub.normalize_columns_(low)
    high = sub._rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, children


@torch.no_grad()
def _child_split(data: torch.Tensor):
    batch, n, _ = data.shape
    parent_batch = batch // 2
    rank = n // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    low_min = LOWER
    low_max = LOWER * RATIO ** (rank * 2 - 1)
    high_min = LOWER * RATIO ** (rank * 2)
    high_max = 1.0
    low_mean = _geometric_mean(low_min, n)
    high_mean = _geometric_mean(high_min, n)
    low_scale = trace_center[:parent_batch] / low_mean
    high_scale = trace_center[parent_batch:] / high_mean
    lower = torch.cat((low_min * low_scale, high_min * high_scale))
    upper = torch.cat((low_max * low_scale, high_max * high_scale))
    low_midpoint = (low_min * low_max) ** 0.5
    high_midpoint = (high_min * high_max) ** 0.5
    center = torch.cat(
        (
            (low_midpoint / low_mean) * trace_center[:parent_batch],
            (high_midpoint / high_mean) * trace_center[parent_batch:],
        )
    )
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = ((data - center[:, None, None] * eye) / radius[:, None, None]).half()
    for _ in range(5):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    operator = 0.5 * (eye - sign.float())
    operator = operator @ operator
    operator = operator @ operator
    low = sub.normalize_columns_(operator[:, :, :rank].contiguous())
    for _ in range(3):
        low = sub._rankdef_cqr96(
            operator @ low, ridge=1.0e-6, gram_precision="high"
        )
    high = sub._rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    leaves = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, leaves


@torch.no_grad()
def _positive384(data: torch.Tensor):
    batch = data.shape[0]
    root_basis, children = _root_split(data)
    child_basis, leaves = _child_split(children)
    leaf_vectors, _ = sub._e204_rankdef_n96_eigh(leaves)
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
    _, rotation = torch.linalg.eigh(child_window.mT @ children @ child_window)
    child_vectors[:, :, 88:104] = child_window @ rotation
    eye192 = torch.eye(192, device=data.device).expand(2 * batch, -1, -1)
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
    _, rotation = torch.linalg.eigh(root_window.mT @ data @ root_window)
    vectors[:, :, 176:208] = root_window @ rotation
    eye384 = torch.eye(384, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye384 - vectors.mT @ vectors)
    aq = data @ vectors
    rayleigh = vectors.mT @ aq
    values = rayleigh.diagonal(dim1=-2, dim2=-1)
    off = rayleigh - torch.diag_embed(values)
    indices = off.square().sum(dim=-1).topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    rows = rayleigh.gather(1, indices[:, :, None].expand(-1, -1, 384))
    local = rows.gather(2, indices[:, None, :].expand(-1, 16, -1))
    local_values, rotation = torch.linalg.eigh(local)
    vectors.scatter_(2, gather, selected @ rotation)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


@torch.no_grad()
def lowrank512(data: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = data.shape
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        trace_sum = _geometric_mean(LOWER, 384) * 384.0
        upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_sum
        projector = eye - data / upper[:, None, None]
        for _ in range(8):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)
        null = sub._rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )
        null = sub.normalize_columns_(projector @ null)
        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = sub.normalize_columns_(null)
            else:
                null = sub._rankdef_cqr128(
                    null, ridge=1.0e-7, gram_precision="high"
                )
        positive = sub._rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        rotation, positive_values = _positive384(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        values = torch.cat(
            (torch.zeros((batch, 128), device=data.device), positive_values), dim=1
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)
