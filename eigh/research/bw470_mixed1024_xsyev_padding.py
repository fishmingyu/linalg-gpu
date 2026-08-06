"""Pad mixed1024 exact35 to larger XsyevBatched launch batches.

All arms use the production BF16x9/ALG0 solver object and the default CUDA
queue.  Padding matrices are stable duplicates of exact inputs; only the
first 35 outputs are scattered back to their original parent positions.
Timing includes exact-input packing, padding copies, the solver, and the
production exact transpose scatter.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
TARGETS = (36, 40, 48, 56, 64, 72)
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_XSYEV = sub._xsyev_batched_inplace


@torch.no_grad()
def exact_group(data: torch.Tensor):
    route_flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    if route_flags != 16:
        raise RuntimeError(f"expected route 16, got {route_flags}")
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
        int(value) for value in torch.bincount(group, minlength=3).cpu().tolist()
    ]
    permutation = torch.argsort(group, stable=True)
    packed = data[permutation]
    ordinary = counts[0] + counts[1]
    return packed[ordinary:].contiguous(), permutation, ordinary, counts


@triton.jit
def _pad_exact_kernel(
    source,
    destination,
    source_count: tl.constexpr,
    target_count: tl.constexpr,
    MATRIX_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    destination_matrix = tl.program_id(0)
    element = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = element < MATRIX_ELEMENTS
    source_matrix = destination_matrix % source_count
    values = tl.load(
        source + source_matrix * MATRIX_ELEMENTS + element,
        mask=mask,
    )
    tl.store(
        destination + destination_matrix * MATRIX_ELEMENTS + element,
        values,
        mask=mask,
    )


def fill_padding(destination: torch.Tensor, source: torch.Tensor):
    count = source.shape[0]
    target = destination.shape[0]
    elements = source.shape[1] * source.shape[2]
    _pad_exact_kernel[(target, triton.cdiv(elements, 4096))](
        source,
        destination,
        source_count=count,
        target_count=target,
        MATRIX_ELEMENTS=elements,
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )


class ExactBranchRunner:
    def __init__(self, source, permutation, grouped_offset, targets):
        self.source = source
        self.permutation = permutation
        self.grouped_offset = grouped_offset
        self.buffers = {
            batch: torch.empty(
                (batch, source.shape[1], source.shape[2]),
                device=source.device,
                dtype=source.dtype,
            )
            for batch in targets
        }
        self.output_q = torch.empty(
            (permutation.shape[0], source.shape[1], source.shape[2]),
            device=source.device,
            dtype=source.dtype,
        )
        self.output_l = torch.empty(
            (permutation.shape[0], source.shape[1]),
            device=source.device,
            dtype=source.dtype,
        )

    @torch.no_grad()
    def run(self, target: int):
        scratch = self.buffers[target]
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        packed = torch.cuda.Event(True)
        solved = torch.cuda.Event(True)
        scattered = torch.cuda.Event(True)
        begin.record()
        fill_padding(scratch, self.source)
        packed.record()
        _, values = ORIGINAL_XSYEV(scratch)
        solved.record()
        sub._bw431_scatter_exact_transpose[
            (self.source.shape[0], 1024 // 32, 1024 // 32)
        ](
            scratch,
            values,
            self.permutation,
            self.output_q,
            self.output_l,
            grouped_offset=self.grouped_offset,
            N=1024,
            TILE=32,
            num_warps=8,
            num_stages=1,
        )
        scattered.record()
        scattered.synchronize()
        return {
            "total_ms": begin.elapsed_time(scattered),
            "pack_pad_ms": begin.elapsed_time(packed),
            "xsyev_ms": packed.elapsed_time(solved),
            "scatter_ms": solved.elapsed_time(scattered),
        }


def paired(runner: ExactBranchRunner, target: int, pairs: int):
    for batch in (35, target, target, 35):
        runner.run(batch)
    samples = {
        "batch35": {phase: [] for phase in ("total_ms", "pack_pad_ms", "xsyev_ms", "scatter_ms")},
        "padded": {phase: [] for phase in ("total_ms", "pack_pad_ms", "xsyev_ms", "scatter_ms")},
    }
    deltas = []
    for pair_index in range(pairs):
        arms = (("batch35", 35), ("padded", target))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, batch in arms:
            record = runner.run(batch)
            local[name] = record
            for phase, value in record.items():
                samples[name][phase].append(value)
        deltas.append(
            local["padded"]["total_ms"] - local["batch35"]["total_ms"]
        )
        print("target", target, pair_index, local, flush=True)
    baseline = statistics.median(samples["batch35"]["total_ms"])
    padded = statistics.median(samples["padded"]["total_ms"])
    midpoint = pairs // 2
    return {
        "target_batch": target,
        "pairs": pairs,
        "baseline_median_ms": baseline,
        "padded_median_ms": padded,
        "improvement_fraction": 1.0 - padded / baseline,
        "saving_ms": baseline - padded,
        "paired_delta_median_ms": statistics.median(deltas),
        "first_half_paired_delta_median_ms": statistics.median(
            deltas[:midpoint]
        ),
        "last_half_paired_delta_median_ms": statistics.median(
            deltas[midpoint:]
        ),
        "padded_faster_pairs": sum(delta < 0 for delta in deltas),
        "phase_medians_ms": {
            name: {
                phase: statistics.median(values)
                for phase, values in phases.items()
            }
            for name, phases in samples.items()
        },
        "phase_samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def branch_equivalence(source: torch.Tensor, target: int):
    baseline = source.clone()
    _, baseline_values = ORIGINAL_XSYEV(baseline)
    baseline_values = baseline_values[: source.shape[0]].clone()
    padded = torch.empty(
        (target, source.shape[1], source.shape[2]),
        device=source.device,
        dtype=source.dtype,
    )
    fill_padding(padded, source)
    _, padded_values = ORIGINAL_XSYEV(padded)
    padded_values = padded_values[: source.shape[0]].clone()
    candidate = (padded[: source.shape[0]].mT, padded_values)
    return {
        "vectors_max_abs": float(
            (baseline.mT - candidate[0]).abs().amax()
        ),
        "values_max_abs": float(
            (baseline_values - candidate[1]).abs().amax()
        ),
        "vectors_bit_exact": bool(torch.equal(baseline.mT, candidate[0])),
        "values_bit_exact": bool(torch.equal(baseline_values, candidate[1])),
        "checker": check_implementation(source, candidate),
    }


class PaddedXsyev:
    def __init__(self, target: int):
        self.target = target

    def __call__(self, matrix: torch.Tensor):
        count = matrix.shape[0]
        if matrix.shape[-1] != 1024 or count >= self.target:
            return ORIGINAL_XSYEV(matrix)
        padded = torch.empty(
            (self.target, 1024, 1024),
            device=matrix.device,
            dtype=matrix.dtype,
        )
        fill_padding(padded, matrix)
        _, values = ORIGINAL_XSYEV(padded)
        fill_padding(matrix, padded[:count])
        return matrix.mT, values[:count]


@contextmanager
def padded_patch(target):
    sub._xsyev_batched_inplace = PaddedXsyev(target)
    try:
        yield
    finally:
        sub._xsyev_batched_inplace = ORIGINAL_XSYEV


@torch.no_grad()
def parent(data, target=None):
    if target is None:
        return sub.custom_kernel(data)
    with padded_patch(target):
        return sub.custom_kernel(data)


def elapsed_parent(data, target=None):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = parent(data, target)
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def parent_pairs(data, target, pairs):
    for _ in range(3):
        parent(data)
        parent(data, target)
    samples = {"production": [], "padded": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production", None), ("padded", target))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, batch in arms:
            local[name] = elapsed_parent(data, batch)
            samples[name].append(local[name])
        deltas.append(local["padded"] - local["production"])
        print("parent", pair_index, local, flush=True)
    baseline = statistics.median(samples["production"])
    padded = statistics.median(samples["padded"])
    return {
        "pairs": pairs,
        "target_batch": target,
        "production_median_ms": baseline,
        "padded_median_ms": padded,
        "improvement_fraction": 1.0 - padded / baseline,
        "saving_ms": baseline - padded,
        "paired_delta_median_ms": statistics.median(deltas),
        "padded_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--targets", type=int, nargs="+", default=list(TARGETS)
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw470_mixed1024_xsyev_padding.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    source, permutation, grouped_offset, counts = exact_group(data)
    if source.shape[0] != 35:
        raise RuntimeError(f"expected exact35, got {source.shape[0]}")
    selected_targets = tuple(dict.fromkeys(args.targets))
    if any(target <= 35 for target in selected_targets):
        raise ValueError("padding targets must exceed 35")
    all_batches = (35, *selected_targets)
    runner = ExactBranchRunner(
        source, permutation, grouped_offset, all_batches
    )

    # Grow the one production handle once, cache requirements for every
    # batch, then compare all arms in the same capacity/workspace state.
    for batch in all_batches:
        print("warm_begin", batch, flush=True)
        warm_record = runner.run(batch)
        print("warm_end", batch, warm_record, flush=True)
    solver = sub._XSYEV_CACHE[(source.device.index, 1024)]
    curves = {}
    for target in selected_targets:
        record = paired(runner, target, args.pairs)
        record["equivalence"] = branch_equivalence(source, target)
        curves[str(target)] = record

    ranked = sorted(
        curves.items(), key=lambda item: item[1]["paired_delta_median_ms"]
    )
    best_target = int(ranked[0][0])
    best = ranked[0][1]
    exact_promotes = (
        best["improvement_fraction"] >= 0.03
        and best["paired_delta_median_ms"] <= -0.03 * best["baseline_median_ms"]
        and best["first_half_paired_delta_median_ms"] < 0.0
        and best["last_half_paired_delta_median_ms"] < 0.0
        and best["padded_faster_pairs"] >= 0.75 * args.pairs
        and best["equivalence"]["checker"][0]
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "solver_contract": "same production handle; BF16x9; ALG0; default queue",
        "counts": {"dense": counts[0], "repeated": counts[1], "exact": counts[2]},
        "targets": curves,
        "best": {"target": best_target, **best},
        "workspace": {
            "capacity": solver.capacity,
            "workspace_bytes_reserved": solver.workspace_bytes,
            "host_workspace_bytes_reserved": solver.host_workspace_bytes,
            "requirements_bytes": {
                str(batch): {
                    "device": solver.requirements[batch][0],
                    "host": solver.requirements[batch][1],
                }
                for batch in all_batches
            },
        },
        "kernel_timing_method": "CUDA events around pack/pad, Xsyev, and production scatter",
        "exact_stage_promotes_ge_3pct": exact_promotes,
        "parent": None,
        "rotations": [],
        "submission_modified": False,
    }

    if exact_promotes:
        result["parent"] = parent_pairs(data, best_target, args.parent_pairs)
        for global_seed in ROTATIONS:
            combined_seed = _combine(DECLARED_SEED, global_seed)
            local = generate_input(60, 1024, 2, combined_seed, "mixed")
            output = parent(local, best_target)
            result["rotations"].append(
                {
                    "global_seed": global_seed,
                    "combined_seed": combined_seed,
                    "checker": check_implementation(local, output),
                }
            )
            del local, output
        result["decision"] = (
            "promote for integration audit"
            if result["parent"]["paired_delta_median_ms"] < 0.0
            and all(row["checker"][0] for row in result["rotations"])
            else "close: exact padding win did not survive parent"
        )
    else:
        result["decision"] = "close: no padded exact stage is stably >=3% faster"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "best": result["best"],
        "workspace": result["workspace"],
        "parent": result["parent"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
