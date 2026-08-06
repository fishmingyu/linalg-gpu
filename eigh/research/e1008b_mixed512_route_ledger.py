"""E1008b: source-locked, route-inclusive timing ledger for mixed512."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1008b_mixed512_route_ledger_7417ba4a.json"
FUNCTIONS = (
    "_e153_fused_n512_stats",
    "_mixed512_eigh_scheduled",
    "_mixed512_owned_exact_packed",
    "_e212_mixed_lowrank512",
    "_e484_mixed_spectrum_pre",
    "mixed_dense_fast",
    "mixed_psd_rowscale_fused",
    "mixed_repeated_krylov_eigh",
    "_clustered512_eigh_qr",
    "_e208_dense1024_leaf_eigh",
    "_e484_mixed_spectrum_post",
    "_mixed512_rowscale_input_guard",
    "_e989_mixed512_route_scatter",
    "_certify_eigh_output",
)
TOP_LEVEL_SCHEDULED = (
    "_mixed512_owned_exact_packed",
    "_e212_mixed_lowrank512",
    "_e484_mixed_spectrum_pre",
    "mixed_dense_fast",
    "mixed_psd_rowscale_fused",
    "mixed_repeated_krylov_eigh",
    "_clustered512_eigh_qr",
    "_e208_dense1024_leaf_eigh",
    "_e484_mixed_spectrum_post",
    "_mixed512_rowscale_input_guard",
    "_e989_mixed512_route_scatter",
)


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@torch.no_grad()
def one_profile(data: torch.Tensor):
    records = []
    originals = {name: getattr(sub, name) for name in FUNCTIONS}
    depth = {"value": 0}
    for name, original in originals.items():
        @functools.wraps(original)
        def wrapper(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            shape = None
            if args and isinstance(args[0], torch.Tensor):
                shape = list(args[0].shape)
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((__name, local_depth, shape, begin, end))
            return output
        setattr(sub, name, wrapper)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    rows = [
        {
            "name": name,
            "depth": depth_value,
            "shape": shape,
            "ms": float(start.elapsed_time(stop)),
        }
        for name, depth_value, shape, start, stop in records
    ]
    return output, float(begin.elapsed_time(end)), rows


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed} from {sub.__file__}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA stream required")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    if hasattr(sub, "mixed_profile_masks"):
        masks = sub.mixed_profile_masks(data)
        route_counts = {name: int(mask.sum().item()) for name, mask in masks.items()}
    else:
        route_counts = {"note": "profile helper removed from minified submission"}
    for _ in range(4):
        output = sub.custom_kernel(data)
        del output
    torch.cuda.synchronize()
    parents = []
    samples = defaultdict(list)
    shapes = defaultdict(list)
    output = None
    raw_runs = []
    for _ in range(12):
        output, parent_ms, rows = one_profile(data)
        parents.append(parent_ms)
        raw_runs.append(rows)
        by_name = defaultdict(float)
        for row in rows:
            by_name[row["name"]] += row["ms"]
            if row["shape"] is not None and row["shape"] not in shapes[row["name"]]:
                shapes[row["name"]].append(row["shape"])
        for name in FUNCTIONS:
            samples[name].append(by_name[name])
    assert output is not None
    checker = list(check_implementation(data, output))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    scheduled = medians["_mixed512_eigh_scheduled"]
    top_sum = sum(medians[name] for name in TOP_LEVEL_SCHEDULED)
    result = {
        "experiment": "E1008b mixed512 route-inclusive timing ledger",
        "submission_sha256": observed,
        "submission_file": str(Path(sub.__file__).resolve()),
        "device": torch.cuda.get_device_name(),
        "default_queue_only": True,
        "declared_seed": 770001,
        "actual_seed": benchmark_input_seed(770001),
        "route_counts": route_counts,
        "checker": checker,
        "parent_ms": {
            "median": statistics.median(parents),
            "samples": parents,
        },
        "phases": {
            name: {
                "median_ms": medians[name],
                "samples_ms": samples[name],
                "shapes": shapes[name],
            }
            for name in FUNCTIONS
        },
        "scheduled_accounting": {
            "scheduled_median_ms": scheduled,
            "top_level_phase_sum_ms": top_sum,
            "unattributed_ms": scheduled - top_sum,
            "unattributed_includes": [
                "route ids/sort/index_select/count host read",
                "PSD full-Gram guard and possible repair",
                "rowscale assembly/sort/gather",
                "small cat/slice/materialization boundaries",
            ],
            "lowrank_certificate_is_nested_not_additive_ms": medians[
                "_certify_eigh_output"
            ],
        },
        "raw_runs": raw_runs,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "route_counts": route_counts,
        "checker": checker,
        "parent_median_ms": result["parent_ms"]["median"],
        "phase_medians_ms": medians,
        "scheduled_accounting": result["scheduled_accounting"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
