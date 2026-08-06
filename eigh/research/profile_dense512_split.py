"""Research-only phase profile of the E083 dense512/split320 route."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch

import submission as sub
from reference import generate_input


class Timeline:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.events: list[torch.cuda.Event] = []
        self.mark("begin")

    def mark(self, name: str) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.names.append(name)
        self.events.append(event)

    def report(self) -> None:
        torch.cuda.synchronize()
        total = self.events[0].elapsed_time(self.events[-1])
        print(f"total_ms={total:.4f}")
        for name, begin, end in zip(
            self.names[1:], self.events[:-1], self.events[1:]
        ):
            print(f"{name:35s} {begin.elapsed_time(end):9.4f} ms")


@torch.no_grad()
def profiled_split320(
    projected: torch.Tensor,
    timeline: Timeline,
    *,
    inner_newton: bool = True,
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
    timeline.mark("split_stats_init")
    for index in range(7):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        timeline.mark(f"sign_iter_{index}")
    low_projector = 0.5 * (eye - sign.to(torch.float32))
    timeline.mark("form_low_projector")

    rows = torch.arange(n, device=projected.device)[:, None] + 0.5
    columns = torch.arange(n, device=projected.device)[None]
    dct = torch.cos(torch.pi * rows * columns / n) * 0.07905694150420949
    dct[:, 0] *= 0.7071067811865476
    low = dct[:, :rank].expand(batch, -1, -1).clone()
    low_operator = low_projector @ low_projector
    timeline.mark("low_operator_square_1")
    low_operator = low_operator @ low_operator
    timeline.mark("low_operator_square_2")
    orthogonalize = sub._e083_checkpoint_orthogonalizer160()
    for index in range(3):
        low = low_operator @ low
        timeline.mark(f"subspace_apply_{index}")
        low = orthogonalize(low)
        timeline.mark(f"subspace_cqr_{index}")
    high = sub._rankdef_householder_complement(low)
    timeline.mark("householder_complement")
    low_product = projected @ low
    high_product = projected @ high
    timeline.mark("projected_products")
    children = torch.empty(
        (2 * batch, rank, rank), device=projected.device, dtype=projected.dtype
    )
    torch.bmm(low.mT, low_product, out=children[:batch])
    torch.bmm(high.mT, high_product, out=children[batch:])
    cross_block = low.mT @ high_product
    timeline.mark("children_and_cross")
    child_vectors, child_values = sub._e107_eigh160(children)
    timeline.mark("child_evd160")
    low_child = child_vectors[:batch]
    high_child = child_vectors[batch:]
    low_vectors = low @ low_child
    high_vectors = high @ high_child
    timeline.mark("child_backmultiply")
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
    timeline.mark("cross_correction")

    begin, end = rank - 16, rank + 16
    window = vectors[:, :, begin:end]
    local_values, rotation = torch.linalg.eigh(window.mT @ projected @ window)
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    timeline.mark("boundary32_evd")
    if inner_newton:
        torch.set_float32_matmul_precision("high")
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        timeline.mark("newton320")
    torch.set_float32_matmul_precision("high")
    values = (vectors * (projected @ vectors)).sum(dim=1)
    timeline.mark("rayleigh320")
    values, order = values.sort(dim=-1)
    vectors = sub._e160_gather_columns320(vectors, order)
    timeline.mark("sort_gather320")
    return vectors, values


@torch.no_grad()
def run(
    data: torch.Tensor,
    *,
    inner_newton: bool = True,
    outer_newton_steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, Timeline]:
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    timeline = Timeline()
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        basis = data @ data[:, :, :320]
        timeline.mark("outer_krylov_gemm")
        basis = sub.normalize_columns_(basis)
        timeline.mark("outer_normalize")
        complete = sub.mixed_qr_active(basis.contiguous(), complete=True, module=None)
        timeline.mark("outer_complete_qr")
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ data @ top
        timeline.mark("outer_projected320")
        rotation, top_values = profiled_split320(
            projected, timeline, inner_newton=inner_newton
        )
        top = top @ rotation
        timeline.mark("outer_backmultiply")
        vectors, values = sub._e159_dense512_merge(top, tail, top_values)
        timeline.mark("outer_merge")
        for step in range(outer_newton_steps):
            vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
            timeline.mark(f"outer_newton512_{step}")
        return vectors, values, timeline
    finally:
        torch.set_float32_matmul_precision(previous)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1071)
    parser.add_argument("--cond", type=int, default=2)
    parser.add_argument("--skip-inner-newton", action="store_true")
    args = parser.parse_args()
    data = generate_input(batch=640, n=512, cond=args.cond, seed=args.seed)
    sub.custom_kernel(data.clone())
    run(data.clone(), inner_newton=not args.skip_inner_newton)
    torch.cuda.synchronize()
    _, _, timeline = run(
        data.clone(), inner_newton=not args.skip_inner_newton
    )
    timeline.report()


if __name__ == "__main__":
    main()
