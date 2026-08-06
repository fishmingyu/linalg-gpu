"""Screen origin-preserving exact35 XsyevBatched matrix orders.

Every arm uses the integrated classifier, the same XsyevBatched handle and
parameters, and the default CUDA queue.  Only the order of the 35 exact
matrices changes; outputs are restored to their original exact-subset order
before checking.  This is an isolated solver screen and never edits the
production submission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


@torch.no_grad()
def exact_partition(data: torch.Tensor):
    route_flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    if route_flags != 16:
        raise RuntimeError(f"expected mixed repeated route 16, got {route_flags}")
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
    exact = ~(dense | repeated)
    return exact, stats


def stable_order(key: torch.Tensor, descending: bool = False):
    return torch.argsort(key, stable=True, descending=descending)


def interleave_extremes(sorted_order: torch.Tensor):
    count = sorted_order.numel()
    positions = []
    for index in range((count + 1) // 2):
        positions.append(index)
        if count - 1 - index != index:
            positions.append(count - 1 - index)
    position = torch.tensor(positions, device=sorted_order.device)
    return sorted_order[position]


def make_orders(stats: torch.Tensor, exact: torch.Tensor):
    local = stats[exact]
    trace = local[:, 0]
    frobenius_squared = local[:, 1].clamp_min(1.0e-30)
    dynamic = local[:, 3] / local[:, 2].clamp_min(1.0e-30)
    abs_ratio = (trace / frobenius_squared.sqrt()).abs()
    count = local.shape[0]
    original = torch.arange(count, device=local.device)
    dynamic_ascending = stable_order(dynamic)
    return {
        "original": original,
        "reverse_origin": original.flip(0),
        "dynamic_ascending": dynamic_ascending,
        "dynamic_descending": stable_order(dynamic, descending=True),
        "abs_ratio_ascending": stable_order(abs_ratio),
        "abs_ratio_descending": stable_order(abs_ratio, descending=True),
        "dynamic_interleave_low_high": interleave_extremes(dynamic_ascending),
    }, {
        "dynamic": dynamic,
        "abs_ratio": abs_ratio,
        "frobenius_squared": frobenius_squared,
    }


def elapsed_solver(ordered: torch.Tensor):
    # XsyevBatched overwrites its input.  Clone before the timing event, then
    # cold-flush every order identically so the event contains only Xsyev.
    scratch = ordered.clone()
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = sub._xsyev_batched_inplace(scratch)
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output, scratch
    return value


def summary(samples: dict[str, list[float]], deltas: list[float]):
    baseline = statistics.median(samples["baseline"])
    candidate = statistics.median(samples["candidate"])
    midpoint = len(deltas) // 2
    first_baseline = statistics.median(samples["baseline"][:midpoint])
    first_candidate = statistics.median(samples["candidate"][:midpoint])
    last_baseline = statistics.median(samples["baseline"][midpoint:])
    last_candidate = statistics.median(samples["candidate"][midpoint:])
    return {
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "paired_delta_median_ms": statistics.median(deltas),
        "paired_delta_fraction": statistics.median(deltas) / baseline,
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "first_half_improvement_fraction": 1.0 - first_candidate / first_baseline,
        "last_half_improvement_fraction": 1.0 - last_candidate / last_baseline,
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def paired(source: torch.Tensor, order: torch.Tensor, pairs: int):
    baseline_source = source
    candidate_source = source.index_select(0, order).contiguous()
    for _ in range(2):
        elapsed_solver(baseline_source)
        elapsed_solver(candidate_source)
    samples = {"baseline": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("baseline", baseline_source), ("candidate", candidate_source))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, matrix in arms:
            local[name] = elapsed_solver(matrix)
            samples[name].append(local[name])
        deltas.append(local["candidate"] - local["baseline"])
        print(pair_index, local, flush=True)
    return summary(samples, deltas)


@torch.no_grad()
def check_order(source: torch.Tensor, order: torch.Tensor):
    scratch = source.index_select(0, order).contiguous()
    q, values = sub._xsyev_batched_inplace(scratch)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    restored = (q.index_select(0, inverse), values.index_select(0, inverse))
    return check_implementation(source, restored)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw466_exact35_xsyev_order_screen.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    exact, stats = exact_partition(data)
    exact_indices = torch.nonzero(exact, as_tuple=False)[:, 0]
    source = data[exact].contiguous()
    if source.shape[0] != 35:
        raise RuntimeError(f"expected exact35, got {source.shape[0]}")
    orders, proxies = make_orders(stats, exact)
    labels = mixed_labels(60, 1024, ACTUAL_SEED)

    # Initialize the fixed n1024 handle/workspace before any arm is timed.
    warm = source.clone()
    sub._xsyev_batched_inplace(warm)
    torch.cuda.synchronize()
    del warm

    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "exact_count": int(source.shape[0]),
        "timing_scope": "XsyevBatched only; identical cold-L2 policy; input clone precedes event",
        "exact_original_indices": exact_indices.cpu().tolist(),
        "exact_profiles": [
            ref._MIXED_PROFILES[int(value)] for value in labels[exact].cpu().tolist()
        ],
        "proxies": {name: value.cpu().tolist() for name, value in proxies.items()},
        "variants": {},
        "promotion_rule": {
            "minimum_improvement_fraction": 0.005,
            "both_half_improvements_required": True,
            "minimum_faster_pair_fraction": 0.75,
        },
        "submission_modified": False,
    }
    for name, order in orders.items():
        if name == "original":
            continue
        print("variant", name, "order", order.cpu().tolist(), flush=True)
        record = paired(source, order, args.pairs)
        record["order_local"] = order.cpu().tolist()
        record["order_original_indices"] = exact_indices[order].cpu().tolist()
        record["checker"] = check_order(source, order)
        record["stable_ge_0p5"] = (
            record["improvement_fraction"] >= 0.005
            and record["first_half_improvement_fraction"] >= 0.005
            and record["last_half_improvement_fraction"] >= 0.005
            and record["candidate_faster_pairs"] >= 0.75 * args.pairs
        )
        result["variants"][name] = record
        print(name, json.dumps(record), flush=True)
    result["promoted_variants"] = [
        name for name, record in result["variants"].items()
        if record["stable_ge_0p5"] and record["checker"][0]
    ]
    result["decision"] = (
        "parent A/B required" if result["promoted_variants"]
        else "close: no isolated order clears stable 0.5% gate"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "promoted_variants": result["promoted_variants"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
