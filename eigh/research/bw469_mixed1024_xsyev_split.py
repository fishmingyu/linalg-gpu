"""Same-handle serial batch splitting for mixed1024 exact35 Xsyev.

The screen first measures the n1024 XsyevBatched batch-size curve and uses it
to rank all continuous two- and three-segment plans.  It then measures the
best predicted plans, required hand-picked splits, and stable profile groups.
Each call uses the production BF16x9/ALG0 solver object on the default queue.
Input cloning/packing is outside every timing event; segmented value saves and
origin restoration are inside because they are required by a real parent.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch

import reference as ref
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_XSYEV = sub._xsyev_batched_inplace


@torch.no_grad()
def exact_partition(data: torch.Tensor):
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
    exact = ~(dense | (repeated & ~dense))
    return exact


def elapsed_solver(matrix: torch.Tensor):
    scratch = matrix.clone()
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = ORIGINAL_XSYEV(scratch)
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output, scratch
    return value


@torch.no_grad()
def batch_curve(source: torch.Tensor, repeats: int):
    result = {}
    for batch in range(1, source.shape[0] + 1):
        matrix = source[:batch]
        # Query/cache this batch's workspace requirements before timing.
        elapsed_solver(matrix)
        samples = [elapsed_solver(matrix) for _ in range(repeats)]
        result[str(batch)] = {
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        print("curve", batch, result[str(batch)], flush=True)
    return result


def plan_name(segments, order_name="origin"):
    return f"{order_name}:" + "+".join(str(value) for value in segments)


def boundaries(segments):
    starts = [0]
    for value in segments:
        starts.append(starts[-1] + value)
    return starts


@torch.no_grad()
def timed_plan(source, segments, order=None):
    if order is None:
        scratch = source.clone()
    else:
        scratch = source.index_select(0, order).contiguous()
    saved_values = torch.empty(
        (source.shape[0], source.shape[-1]),
        device=source.device,
        dtype=source.dtype,
    )
    starts = boundaries(segments)
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    for first, last in zip(starts, starts[1:]):
        _, local_values = ORIGINAL_XSYEV(scratch[first:last])
        saved_values[first:last].copy_(local_values)
    if order is not None:
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        restored_matrix = scratch.index_select(0, inverse)
        restored_values = saved_values.index_select(0, inverse)
    else:
        restored_matrix = scratch
        restored_values = saved_values
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    output = (restored_matrix.mT, restored_values)
    return value, output


@torch.no_grad()
def paired_plan(source, segments, order, pairs):
    baseline_segments = (source.shape[0],)
    for local_segments, local_order in (
        (baseline_segments, None),
        (segments, order),
        (segments, order),
        (baseline_segments, None),
    ):
        _, output = timed_plan(source, local_segments, local_order)
        del output
    samples = {"batch35": [], "segmented": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("batch35", baseline_segments, None), ("segmented", segments, order))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, local_segments, local_order in arms:
            duration, output = timed_plan(
                source, local_segments, local_order
            )
            local[name] = duration
            samples[name].append(duration)
            del output
        deltas.append(local["segmented"] - local["batch35"])
        print("plan", plan_name(segments), pair_index, local, flush=True)
    baseline = statistics.median(samples["batch35"])
    segmented = statistics.median(samples["segmented"])
    midpoint = pairs // 2
    return {
        "segments": list(segments),
        "order_local": order.cpu().tolist() if order is not None else None,
        "pairs": pairs,
        "baseline_median_ms": baseline,
        "segmented_median_ms": segmented,
        "improvement_fraction": 1.0 - segmented / baseline,
        "saving_ms": baseline - segmented,
        "paired_delta_median_ms": statistics.median(deltas),
        "first_half_paired_delta_median_ms": statistics.median(
            deltas[:midpoint]
        ),
        "last_half_paired_delta_median_ms": statistics.median(
            deltas[midpoint:]
        ),
        "segmented_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def check_plan(source, segments, order=None):
    _, output = timed_plan(source, segments, order)
    return check_implementation(source, output)


def predicted_plans(curve, count):
    latency = {int(key): value["median_ms"] for key, value in curve.items()}
    baseline = latency[count]
    two = []
    for first in range(1, count):
        plan = (first, count - first)
        predicted = sum(latency[value] for value in plan)
        two.append(
            {
                "segments": list(plan),
                "predicted_ms": predicted,
                "predicted_improvement_fraction": 1.0 - predicted / baseline,
            }
        )
    three = []
    for first in range(1, count - 1):
        for second_end in range(first + 1, count):
            plan = (first, second_end - first, count - second_end)
            predicted = sum(latency[value] for value in plan)
            three.append(
                {
                    "segments": list(plan),
                    "predicted_ms": predicted,
                    "predicted_improvement_fraction": 1.0 - predicted / baseline,
                }
            )
    two.sort(key=lambda row: row["predicted_ms"])
    three.sort(key=lambda row: row["predicted_ms"])
    return two, three


def profile_candidates(exact_labels: torch.Tensor):
    # Preserve original order within every group.  The natural rare structured
    # groups in actual exact35 are clustered and rowscale; the complement is
    # kept as one stable-origin segment.
    clustered = exact_labels == ref._MIXED_PROFILES.index("clustered")
    rowscale = exact_labels == ref._MIXED_PROFILES.index("rowscale")
    other = ~(clustered | rowscale)

    def order_for(masks):
        indices = [
            torch.nonzero(mask, as_tuple=False)[:, 0] for mask in masks
        ]
        return torch.cat(indices), tuple(int(index.numel()) for index in indices)

    result = {}
    for name, masks in (
        ("profile_clustered_rest", (clustered, ~clustered)),
        ("profile_rowscale_rest", (rowscale, ~rowscale)),
        ("profile_structured_rest", (clustered | rowscale, other)),
        ("profile_clustered_rowscale_rest", (clustered, rowscale, other)),
    ):
        order, segments = order_for(masks)
        if all(value > 0 for value in segments):
            result[name] = (segments, order)
    return result


class SerialSplitXsyev:
    def __init__(self, segments):
        self.segments = tuple(segments)

    def __call__(self, matrix: torch.Tensor):
        if matrix.shape[-1] != 1024 or matrix.shape[0] != sum(self.segments):
            return ORIGINAL_XSYEV(matrix)
        values = torch.empty(
            (matrix.shape[0], 1024), device=matrix.device, dtype=matrix.dtype
        )
        starts = boundaries(self.segments)
        for first, last in zip(starts, starts[1:]):
            _, local_values = ORIGINAL_XSYEV(matrix[first:last])
            values[first:last].copy_(local_values)
        return matrix.mT, values


@contextmanager
def patched_split(segments):
    sub._xsyev_batched_inplace = SerialSplitXsyev(segments)
    try:
        yield
    finally:
        sub._xsyev_batched_inplace = ORIGINAL_XSYEV


@torch.no_grad()
def parent(data, segments=None):
    if segments is None:
        return sub.custom_kernel(data)
    with patched_split(segments):
        return sub.custom_kernel(data)


def elapsed_parent(data, segments=None):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = parent(data, segments)
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def parent_pairs(data, segments, pairs):
    for _ in range(3):
        parent(data)
        parent(data, segments)
    samples = {"production": [], "segmented": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production", None), ("segmented", segments))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, plan in arms:
            local[name] = elapsed_parent(data, plan)
            samples[name].append(local[name])
        deltas.append(local["segmented"] - local["production"])
        print("parent", pair_index, local, flush=True)
    baseline = statistics.median(samples["production"])
    segmented = statistics.median(samples["segmented"])
    return {
        "pairs": pairs,
        "segments": list(segments),
        "production_median_ms": baseline,
        "segmented_median_ms": segmented,
        "improvement_fraction": 1.0 - segmented / baseline,
        "saving_ms": baseline - segmented,
        "paired_delta_median_ms": statistics.median(deltas),
        "segmented_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curve-repeats", type=int, default=5)
    parser.add_argument("--screen-pairs", type=int, default=12)
    parser.add_argument("--confirm-pairs", type=int, default=32)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw469_mixed1024_xsyev_split.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    exact = exact_partition(data)
    source = data[exact].contiguous()
    if source.shape[0] != 35:
        raise RuntimeError(f"expected exact35, got {source.shape[0]}")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)[exact]

    # Establish capacity/workspace at b35 before every smaller-batch query.
    elapsed_solver(source)
    curve = batch_curve(source, args.curve_repeats)
    predicted_two, predicted_three = predicted_plans(curve, 35)

    continuous = {
        (17, 18), (12, 23), (8, 27),
        (18, 17), (23, 12), (27, 8),
    }
    continuous.update(tuple(row["segments"]) for row in predicted_two[:6])
    continuous.update(tuple(row["segments"]) for row in predicted_three[:8])
    # Include every curve-predicted non-regressing plan; if the curve says all
    # splits lose, the mandatory and DP-frontier plans above still run.
    continuous.update(
        tuple(row["segments"])
        for row in predicted_two + predicted_three
        if row["predicted_improvement_fraction"] >= 0.0
    )
    candidates = {
        plan_name(plan): (plan, None) for plan in sorted(continuous)
    }
    for name, value in profile_candidates(labels).items():
        candidates[name] = value

    screens = {}
    for name, (segments, order) in candidates.items():
        record = paired_plan(source, segments, order, args.screen_pairs)
        record["checker"] = check_plan(source, segments, order)
        screens[name] = record
        print("screen", name, json.dumps(record), flush=True)

    ranked = sorted(
        screens.items(), key=lambda item: item[1]["paired_delta_median_ms"]
    )
    best_name, best_screen = ranked[0]
    confirmed = None
    confirmed_name = None
    # A half-percent screen threshold avoids throwing away a noisy true 1%
    # candidate, while the confirmation below enforces the requested gate.
    if best_screen["improvement_fraction"] >= 0.005 and best_screen["checker"][0]:
        segments, order = candidates[best_name]
        confirmed = paired_plan(source, segments, order, args.confirm_pairs)
        confirmed["checker"] = check_plan(source, segments, order)
        confirmed_name = best_name
    isolated_promotes = bool(
        confirmed is not None
        and confirmed["improvement_fraction"] >= 0.01
        and confirmed["paired_delta_median_ms"] <= -0.01
        * confirmed["baseline_median_ms"]
        and confirmed["first_half_paired_delta_median_ms"] < 0.0
        and confirmed["last_half_paired_delta_median_ms"] < 0.0
        and confirmed["segmented_faster_pairs"] >= 0.75 * args.confirm_pairs
        and confirmed["checker"][0]
        and candidates[confirmed_name][1] is None
    )

    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "solver_contract": "production same handle; BF16x9; ALG0; serial default queue",
        "exact_original_indices": torch.nonzero(exact, as_tuple=False)[:, 0].cpu().tolist(),
        "exact_profiles": [ref._MIXED_PROFILES[int(v)] for v in labels.cpu().tolist()],
        "batch_curve": curve,
        "predicted_two_all": predicted_two,
        "predicted_three_all": predicted_three,
        "screened_plans": screens,
        "best_screen": {"name": best_name, **best_screen},
        "confirmed": (
            {"name": confirmed_name, **confirmed} if confirmed else None
        ),
        "isolated_promotes_ge_1pct": isolated_promotes,
        "parent": None,
        "rotations": [],
        "submission_modified": False,
    }

    if isolated_promotes:
        winning_segments = candidates[confirmed_name][0]
        result["parent"] = parent_pairs(
            data, winning_segments, args.parent_pairs
        )
        for global_seed in ROTATIONS:
            combined_seed = _combine(DECLARED_SEED, global_seed)
            local = generate_input(60, 1024, 2, combined_seed, "mixed")
            output = parent(local, winning_segments)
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
            else "close: isolated split did not survive parent"
        )
    else:
        result["decision"] = "close: no same-handle serial split is stably >=1% faster"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "best_screen": result["best_screen"],
        "confirmed": result["confirmed"],
        "parent": result["parent"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
