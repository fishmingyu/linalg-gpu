"""E1227: source-locked phase profile of the scored dense512 split320 DAG.

The script never changes production source.  It runs exclusively on the
default CUDA queue and uses synchronized wall-clock measurements for phases.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
OUTPUT = ROOT / "results/e1227_dense512_split320_profile.json"


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def timing(function, repeats: int = 12):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        output = function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - begin) / 1.0e6)
        del output
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


@contextlib.contextmanager
def capture_split_assets(assets):
    original_factory = sub._e083_checkpoint_orthogonalizer160
    original_complement = sub._rankdef_householder_complement
    original_leaf = sub._e107_eigh160

    def factory(*args, **kwargs):
        function = original_factory(*args, **kwargs)

        def orthogonalize(matrix):
            assets.setdefault("cqr_inputs", []).append(matrix.detach().clone())
            output = function(matrix)
            assets.setdefault("cqr_outputs", []).append(output.detach().clone())
            return output

        return orthogonalize

    def complement(matrix):
        assets["low_basis"] = matrix.detach().clone()
        output = original_complement(matrix)
        assets["high_basis"] = output.detach().clone()
        return output

    def leaf(matrix):
        assets["children"] = matrix.detach().clone()
        output = original_leaf(matrix)
        assets["child_vectors"] = output[0].detach().clone()
        assets["child_values"] = output[1].detach().clone()
        return output

    sub._e083_checkpoint_orthogonalizer160 = factory
    sub._rankdef_householder_complement = complement
    sub._e107_eigh160 = leaf
    try:
        yield {
            "factory": original_factory,
            "complement": original_complement,
            "leaf": original_leaf,
        }
    finally:
        sub._e083_checkpoint_orthogonalizer160 = original_factory
        sub._rankdef_householder_complement = original_complement
        sub._e107_eigh160 = original_leaf


@torch.no_grad()
def build_sign_assets(projected):
    batch, n, _ = projected.shape
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lanczos_median, lower, upper = sub._e188_fused_n320_lanczos3(projected)
    scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
    center = torch.where(
        (lower >= -1.0e-2 * scale) | (upper <= 1.0e-2 * scale),
        lanczos_median,
        trace_center,
    )
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1.0e-20) * 1.2
    shifted = sub._shift_scale_symmetric_half(projected, center, radius)
    cubic_inputs = []
    sign = shifted
    for _ in range(4):
        cubic_inputs.append(sign)
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    quintic_input = sign
    sign = sub._quintic_sign_corrected_step(sign)
    final_cubic_input = sign
    square = torch.bmm(sign, sign)
    sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector_input = sign
    projector = sub._e483_half_sign_projector(sign)
    operator_input0 = projector
    operator1 = projector @ projector
    operator_input1 = operator1
    operator = operator1 @ operator1
    rows = torch.arange(n, device=projected.device)[:, None] + 0.5
    columns = torch.arange(n, device=projected.device)[None]
    dct = torch.cos(torch.pi * rows * columns / n) * 0.07905694150420949
    dct[:, 0] *= 0.7071067811865476
    seed = dct[:, :160].expand(batch, -1, -1).clone()
    return {
        "trace_center": trace_center,
        "lanczos": (lanczos_median, lower, upper),
        "center": center,
        "radius": radius,
        "shifted": shifted,
        "cubic_inputs": cubic_inputs,
        "quintic_input": quintic_input,
        "final_cubic_input": final_cubic_input,
        "projector_input": projector_input,
        "operator_input0": operator_input0,
        "operator_input1": operator_input1,
        "operator": operator,
        "seed": seed,
    }


@torch.no_grad()
def cubic(value):
    square = torch.bmm(value, value)
    return torch.baddbmm(value, value, square, beta=1.5, alpha=-0.5)


@torch.no_grad()
def profile_kernels(projected):
    from torch.profiler import ProfilerActivity, profile

    output = sub._e083_split320(projected)
    del output
    torch.cuda.synchronize()
    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=False,
        with_stack=False,
    ) as profiler:
        output = sub._e083_split320(projected)
        torch.cuda.synchronize()
    del output
    aggregate = defaultdict(lambda: [0, 0.0])
    ordered = []
    for event in profiler.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        duration = float(event.device_time_total)
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += duration
        ordered.append({"name": event.name, "device_time_us": duration})
    rows = [
        {"name": name, "count": count, "device_time_us": duration}
        for name, (count, duration) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_us"], reverse=True)
    return {"top_kernels": rows[:100], "ordered": ordered}


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    basis = sub.normalize_columns_((data @ data[:, :, :320]).contiguous())
    complete = sub.mixed_qr_active(basis, complete=True, module=None)
    top = complete[:, :, :320]
    projected = top.mT @ data @ top
    assets = {}
    with capture_split_assets(assets) as original:
        split_output = sub._e083_split320(projected)
    sign_assets = build_sign_assets(projected)

    result = {
        "experiment": "E1227 current dense512 split320 phase profile",
        "source_sha256": observed,
        "default_queue_only": True,
        "checker_split_parent": list(
            check_implementation(projected, split_output)
        ),
        "timing": {},
    }
    t = result["timing"]
    t["split320_inclusive"] = timing(lambda: sub._e083_split320(projected))

    def bounds():
        trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        lanczos_median, lower, upper = sub._e188_fused_n320_lanczos3(projected)
        scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
        center = torch.where(
            (lower >= -1.0e-2 * scale) | (upper <= 1.0e-2 * scale),
            lanczos_median,
            trace_center,
        )
        radius = torch.maximum((lower - center).abs(), (upper - center).abs())
        return center, radius.clamp_min(1.0e-20) * 1.2

    t["bounds_lanczos_center"] = timing(bounds)
    t["shift_scale_half"] = timing(
        lambda: sub._shift_scale_symmetric_half(
            projected, sign_assets["center"], sign_assets["radius"]
        )
    )
    for index, value in enumerate(sign_assets["cubic_inputs"]):
        t[f"sign_cubic_{index}"] = timing(lambda value=value: cubic(value))
    t["sign_quintic"] = timing(
        lambda: sub._quintic_sign_corrected_step(sign_assets["quintic_input"])
    )
    t["sign_final_cubic"] = timing(
        lambda: cubic(sign_assets["final_cubic_input"])
    )
    t["half_sign_projector"] = timing(
        lambda: sub._e483_half_sign_projector(sign_assets["projector_input"])
    )
    t["projector_square_0"] = timing(
        lambda: sign_assets["operator_input0"] @ sign_assets["operator_input0"]
    )
    t["projector_square_1"] = timing(
        lambda: sign_assets["operator_input1"] @ sign_assets["operator_input1"]
    )
    low_inputs = [sign_assets["seed"]]
    for output in assets["cqr_outputs"]:
        low_inputs.append(output)
    for index, low in enumerate(low_inputs):
        t[f"range_apply_{index}"] = timing(
            lambda low=low: sign_assets["operator"] @ low
        )
    for index, matrix in enumerate(assets["cqr_inputs"]):
        checkpoint = index + 1
        ridge = 3.0e-7 if checkpoint == 1 else 1.0e-8
        solve = sub._e106_trsm160_half2 if checkpoint == 1 else sub._e083_trsm160

        def cqr(matrix=matrix, ridge=ridge, solve=solve):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            gram = matrix.mT @ matrix
            torch.set_float32_matmul_precision(previous)
            return solve(matrix, sub._e083_potrf160(gram, ridge))

        t[f"cqr160_{checkpoint}"] = timing(cqr)
    t["householder_complement"] = timing(
        lambda: original["complement"](assets["low_basis"])
    )
    low = assets["low_basis"]
    high = assets["high_basis"]
    low_product = projected @ low
    high_product = projected @ high
    t["child_product_low"] = timing(lambda: projected @ low)
    t["child_product_high"] = timing(lambda: projected @ high)
    t["child_gram_low"] = timing(lambda: low.mT @ low_product)
    t["child_gram_high"] = timing(lambda: high.mT @ high_product)
    t["cross_block"] = timing(lambda: low.mT @ high_product)
    t["children160_leaf"] = timing(lambda: original["leaf"](assets["children"]))

    child_vectors = assets["child_vectors"]
    child_values = assets["child_values"]
    batch = projected.shape[0]
    low_child, high_child = child_vectors[:batch], child_vectors[batch:]
    low_values, high_values = child_values[:batch], child_values[batch:]
    cross_block = low.mT @ high_product

    def child_recombine():
        low_vectors = low @ low_child
        high_vectors = high @ high_child
        cross = low_child.mT @ cross_block @ high_child
        denominator = high_values[:, None, :] - low_values[:, :, None]
        floor = torch.where(
            denominator >= 0.0,
            torch.full_like(denominator, 1.0e-8),
            torch.full_like(denominator, -1.0e-8),
        )
        denominator = torch.where(denominator.abs() >= 1.0e-8, denominator, floor)
        correction = (cross / denominator).clamp(min=-0.05, max=0.05)
        corrected_low = low_vectors - high_vectors @ correction.mT
        corrected_high = high_vectors + low_vectors @ correction
        return torch.cat((corrected_low, corrected_high), dim=-1)

    vectors = child_recombine()
    values = torch.cat((low_values, high_values), dim=-1)
    t["child_recombine_correction"] = timing(child_recombine)

    def boundary_rr():
        window = vectors[:, :, 156:164]
        rotation, local_values = sub._e945_n8_eigh(window.mT @ projected @ window)
        output = vectors.clone()
        output[:, :, 156:164] = window @ rotation
        output_values = values.clone()
        output_values[:, 156:164] = local_values
        return output, output_values

    boundary_vectors, _ = boundary_rr()
    t["boundary_rr8"] = timing(boundary_rr)

    def final_newton_rayleigh_sort():
        gram = boundary_vectors.mT @ boundary_vectors
        output = torch.baddbmm(
            boundary_vectors, boundary_vectors, gram, beta=1.5, alpha=-0.5
        )
        rayleigh = (output * (projected @ output)).sum(dim=1)
        rayleigh, order = rayleigh.sort(dim=-1)
        return sub._e160_gather_columns320(output, order), rayleigh

    t["final_newton_rayleigh_sort"] = timing(final_newton_rayleigh_sort)
    result["kernel_profile"] = profile_kernels(projected)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "checker_split_parent": result["checker_split_parent"],
        "timing": result["timing"],
        "top_kernels": result["kernel_profile"]["top_kernels"][:30],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
