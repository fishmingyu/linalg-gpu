"""Research-only E083 dense512 pass-removal experiments.

No input-derived dispatch is used here: each named variant is a uniform
algorithm tested against the complete batch.
"""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input


@torch.no_grad()
def split_variant(
    projected: torch.Tensor,
    *,
    sign_iters: int = 7,
    subspace_iters: int = 3,
    inner_newton: bool = True,
    inner_newton_precision: str = "highest",
    rayleigh: bool = True,
    boundary: bool = True,
):
    batch, n, _ = projected.shape
    rank = 160
    eye = torch.eye(n, device=projected.device).expand(batch, -1, -1)
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lanczos_median, lower, upper = sub._e188_fused_n320_lanczos3(projected)
    spectral_scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
    center = torch.where(
        (lower >= -1.0e-2 * spectral_scale) | (upper <= 1.0e-2 * spectral_scale),
        lanczos_median,
        trace_center,
    )
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1.0e-20) * 1.2
    sign = ((projected - center[:, None, None] * eye) / radius[:, None, None]).to(
        torch.float16
    )
    for _ in range(sign_iters):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_projector = 0.5 * (eye - sign.to(torch.float32))

    rows = torch.arange(n, device=projected.device)[:, None] + 0.5
    columns = torch.arange(n, device=projected.device)[None]
    dct = torch.cos(torch.pi * rows * columns / n) * 0.07905694150420949
    dct[:, 0] *= 0.7071067811865476
    low = dct[:, :rank].expand(batch, -1, -1).clone()
    low_operator = low_projector @ low_projector
    low_operator = low_operator @ low_operator
    orthogonalize = sub._e083_checkpoint_orthogonalizer160()
    for _ in range(subspace_iters):
        low = low_operator @ low
        low = orthogonalize(low)
    high = sub._rankdef_householder_complement(low)
    low_product = projected @ low
    high_product = projected @ high
    children = torch.empty(
        (2 * batch, rank, rank), device=projected.device, dtype=projected.dtype
    )
    torch.bmm(low.mT, low_product, out=children[:batch])
    torch.bmm(high.mT, high_product, out=children[batch:])
    cross_block = low.mT @ high_product
    child_vectors, child_values = sub._e107_eigh160(children)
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
        torch.full_like(denominator, 1.0e-8),
        torch.full_like(denominator, -1.0e-8),
    )
    denominator = torch.where(denominator.abs() >= 1.0e-8, denominator, signed_floor)
    correction = (cross / denominator).clamp(min=-0.05, max=0.05)
    original_low, original_high = low_vectors, high_vectors
    low_vectors = original_low - original_high @ correction.mT
    high_vectors = original_high + original_low @ correction
    vectors = torch.cat((low_vectors, high_vectors), dim=-1)
    values = torch.cat((low_values, high_values), dim=-1)

    if boundary:
        begin, end = rank - 16, rank + 16
        window = vectors[:, :, begin:end]
        local_values, rotation = torch.linalg.eigh(window.mT @ projected @ window)
        vectors[:, :, begin:end] = window @ rotation
        values[:, begin:end] = local_values
    if inner_newton:
        torch.set_float32_matmul_precision(
            "highest" if inner_newton_precision == "mixed" else inner_newton_precision
        )
        gram = vectors.mT @ vectors
        if inner_newton_precision == "mixed":
            torch.set_float32_matmul_precision("high")
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        torch.set_float32_matmul_precision("high")
    if rayleigh:
        values = (vectors * (projected @ vectors)).sum(dim=1)
    values, order = values.sort(dim=-1)
    vectors = sub._e160_gather_columns320(vectors, order)
    return vectors, values


@torch.no_grad()
def dense_variant(data: torch.Tensor, **kwargs):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        basis = data @ data[:, :, :320]
        basis = sub.normalize_columns_(basis)
        complete = sub.mixed_qr_active(basis.contiguous(), complete=True, module=None)
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ data @ top
        rotation, top_values = split_variant(projected, **kwargs)
        top = top @ rotation
        vectors, values = sub._e159_dense512_merge(top, tail, top_values)
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


VARIANTS = {
    "baseline": {},
    "no_inner_newton": {"inner_newton": False},
    "no_inner_newton_no_rayleigh": {"inner_newton": False, "rayleigh": False},
    "inner_newton_high": {"inner_newton_precision": "high"},
    "inner_newton_mixed": {"inner_newton_precision": "mixed"},
    "subspace2": {"subspace_iters": 2},
    "sign6": {"sign_iters": 6},
    "no_boundary": {"boundary": False},
    "subspace2_no_inner": {"subspace_iters": 2, "inner_newton": False},
}


def timed(fn, data: torch.Tensor, repeats: int) -> list[float]:
    fn(data)
    torch.cuda.synchronize()
    timings = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn(data)
        end.record()
        torch.cuda.synchronize()
        timings.append(begin.elapsed_time(end))
    return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=tuple(VARIANTS))
    parser.add_argument("--seed", type=int, default=1071)
    parser.add_argument("--cond", type=int, default=2)
    parser.add_argument("--batch", type=int, default=640)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    kwargs = VARIANTS[args.variant]
    data = generate_input(
        batch=args.batch, n=512, cond=args.cond, seed=args.seed, case="dense"
    )
    fn = lambda x: dense_variant(x, **kwargs)
    output = fn(data.clone())
    torch.cuda.synchronize()
    passed, message = check_implementation(data, output)
    print(f"passed={passed} {message}")
    measurements = timed(fn, data, args.repeats)
    print(
        f"variant={args.variant} seed={args.seed} cond={args.cond} batch={args.batch} "
        f"median_ms={statistics.median(measurements):.4f} timings={measurements}"
    )


if __name__ == "__main__":
    main()
