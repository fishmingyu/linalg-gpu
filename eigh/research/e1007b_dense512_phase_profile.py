"""E1007b: source-locked dense512 phase and kernel profile.

Default CUDA queue, synchronized wall-clock timing, no source modification.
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
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007b_dense512_phase_profile_7417ba4a.json"


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for() -> torch.Tensor:
    return generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def timing(fn, repeats=12):
    for _ in range(3):
        output = fn()
        del output
    torch.cuda.synchronize()
    samples = [synchronized_ms(fn) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


@contextlib.contextmanager
def capture_assets(assets):
    originals = {
        "mixed_qr_active": sub.mixed_qr_active,
        "_e083_split320": sub._e083_split320,
        "_e083_checkpoint_orthogonalizer160": (
            sub._e083_checkpoint_orthogonalizer160
        ),
        "_rankdef_householder_complement": (
            sub._rankdef_householder_complement
        ),
        "_e107_eigh160": sub._e107_eigh160,
        "_e159_dense512_merge": sub._e159_dense512_merge,
    }

    def qr(matrix, *args, **kwargs):
        if matrix.shape[-2:] == (512, 320):
            assets["outer_qr_input"] = matrix.detach().clone()
        output = originals["mixed_qr_active"](matrix, *args, **kwargs)
        if matrix.shape[-2:] == (512, 320):
            assets["outer_complete"] = output.detach().clone()
        return output

    def split(matrix):
        assets["split320_input"] = matrix.detach().clone()
        output = originals["_e083_split320"](matrix)
        assets["split320_output"] = tuple(
            value.detach().clone() for value in output
        )
        return output

    def factory(*args, **kwargs):
        function = originals["_e083_checkpoint_orthogonalizer160"](
            *args, **kwargs
        )

        def orthogonalize(matrix):
            assets.setdefault("cqr160_inputs", []).append(
                matrix.detach().clone()
            )
            return function(matrix)

        return orthogonalize

    def complement(matrix):
        assets["complement_input"] = matrix.detach().clone()
        return originals["_rankdef_householder_complement"](matrix)

    def eigh160(matrix):
        assets["children160"] = matrix.detach().clone()
        output = originals["_e107_eigh160"](matrix)
        assets["children160_output"] = tuple(
            value.detach().clone() for value in output
        )
        return output

    def merge(top, tail, top_values):
        assets["merge_inputs"] = (
            top.detach().clone(),
            tail.detach().clone(),
            top_values.detach().clone(),
        )
        output = originals["_e159_dense512_merge"](
            top, tail, top_values
        )
        assets["pre_newton"] = tuple(
            value.detach().clone() for value in output
        )
        return output

    sub.mixed_qr_active = qr
    sub._e083_split320 = split
    sub._e083_checkpoint_orthogonalizer160 = factory
    sub._rankdef_householder_complement = complement
    sub._e107_eigh160 = eigh160
    sub._e159_dense512_merge = merge
    try:
        yield originals
    finally:
        for name, function in originals.items():
            setattr(sub, name, function)


@torch.no_grad()
def reduce_workspace(children):
    batch = children.shape[0]
    saved = torch.empty_like(children)
    diagonal = torch.empty(children.shape[:-1], device=children.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=children.device, dtype=torch.int64)
    sub._e102_reduce160_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (children, saved, diagonal, off_diagonal, timers),
        shared_mem=56 * 1024,
    )
    return saved, diagonal, off_diagonal, timers


@torch.no_grad()
def solve_workspace(workspace):
    saved, diagonal, off_diagonal, timers = workspace
    batch = saved.shape[0]
    vectors = torch.empty_like(saved)
    values = torch.empty_like(diagonal)
    sub._e107_solve160_kernel().launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return vectors, values


@torch.no_grad()
def profiler(data):
    from torch.profiler import ProfilerActivity, profile

    output = sub._e083_dense512_impl(data, safe_split=False)
    del output
    torch.cuda.synchronize()
    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=False,
        with_stack=False,
    ) as prof:
        output = sub._e083_dense512_impl(data, safe_split=False)
        torch.cuda.synchronize()
    del output
    aggregate = defaultdict(lambda: [0, 0.0])
    ordered = []
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        duration = float(event.device_time_total)
        ordered.append({"name": event.name, "device_time_us": duration})
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += duration
    rows = [
        {"name": name, "count": values[0], "device_time_us": values[1]}
        for name, values in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_us"], reverse=True)
    return {"top_kernels": rows[:100], "ordered": ordered}


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    data = matrix_for()
    assets = {}
    with capture_assets(assets) as original:
        output = sub._e083_dense512_impl(data, safe_split=False)
    result = {
        "experiment": "E1007b dense512 phase profile",
        "source_sha256": observed,
        "default_queue_only": True,
        "checker": list(check_implementation(data, output)),
        "asset_shapes": {},
        "timing": {},
        "profiler": None,
    }
    del output
    for key, value in assets.items():
        if isinstance(value, torch.Tensor):
            result["asset_shapes"][key] = list(value.shape)
        elif isinstance(value, list):
            result["asset_shapes"][key] = [list(item.shape) for item in value]
        elif isinstance(value, tuple):
            result["asset_shapes"][key] = [list(item.shape) for item in value]

    complete = assets["outer_complete"]
    top = complete[:, :, :320]
    result["timing"]["parent_impl"] = timing(
        lambda: sub._e083_dense512_impl(data, safe_split=False), 12
    )
    result["timing"]["parent_guarded"] = timing(
        lambda: sub._e083_dense512(data), 12
    )
    result["timing"]["outer_basis_build_normalize"] = timing(
        lambda: sub.normalize_columns_(
            (data @ data[:, :, :320]).contiguous()
        ),
        12,
    )
    result["timing"]["outer_complete_qr"] = timing(
        lambda: original["mixed_qr_active"](
            assets["outer_qr_input"], complete=True, module=None
        ),
        12,
    )
    result["timing"]["outer_projected"] = timing(
        lambda: top.mT @ data @ top, 12
    )
    result["timing"]["split320_inclusive"] = timing(
        lambda: original["_e083_split320"](assets["split320_input"]), 12
    )

    for index, matrix in enumerate(assets["cqr160_inputs"]):
        checkpoint = index + 1
        ridge = 3.0e-7 if checkpoint == 1 else 1.0e-8
        solve = sub._e106_trsm160_half2 if checkpoint == 1 else sub._e083_trsm160

        def cqr(matrix=matrix, ridge=ridge, solve=solve):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            gram = matrix.mT @ matrix
            torch.set_float32_matmul_precision(previous)
            return solve(matrix, sub._e083_potrf160(gram, ridge))

        result["timing"][f"cqr160_checkpoint_{checkpoint}"] = timing(cqr, 12)

    result["timing"]["householder_complement"] = timing(
        lambda: original["_rankdef_householder_complement"](
            assets["complement_input"]
        ),
        12,
    )
    children = assets["children160"]
    result["timing"]["children160_full"] = timing(
        lambda: original["_e107_eigh160"](children), 12
    )
    workspace = reduce_workspace(children)
    torch.cuda.synchronize()
    result["timing"]["children160_reduce"] = timing(
        lambda: reduce_workspace(children), 12
    )
    result["timing"]["children160_solve"] = timing(
        lambda: solve_workspace(workspace), 12
    )
    raw_vectors, _ = solve_workspace(workspace)
    result["timing"]["children160_replay"] = timing(
        lambda: sub._tensor_wy_backtransform_saved_(
            raw_vectors, workspace[0]
        ),
        12,
    )
    merge_inputs = assets["merge_inputs"]
    result["timing"]["merge"] = timing(
        lambda: original["_e159_dense512_merge"](*merge_inputs), 12
    )
    vectors, _ = assets["pre_newton"]

    def newton():
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram

    result["timing"]["final_newton"] = timing(newton, 12)
    result["timing"]["finite_guard"] = timing(
        lambda: sub._e083_finite_rows(*assets["pre_newton"]), 12
    )
    result["profiler"] = profiler(data)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "checker": result["checker"],
        "asset_shapes": result["asset_shapes"],
        "timing": result["timing"],
        "top_kernels": result["profiler"]["top_kernels"][:20],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
