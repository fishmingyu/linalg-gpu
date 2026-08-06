"""E1578: refresh the lowrank86 nested phase ledger on E1574."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1578_current_lowrank_profile.json"
NAMES = (
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_householder_complement",
    "_e212_mixed_lowrank_root_split",
    "_e842_direct_n192_eigh",
    "_tensor_wy_backtransform_saved_",
    "_e212_mixed_positive384_eigh",
    "_certify_eigh_output",
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def route_group(data, category):
    stats = sub._e153_fused_n512_stats(data)
    route = torch.empty((data.shape[0],), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats, route, counts, batch=data.shape[0], BLOCK=1024,
        num_warps=8, num_stages=1,
    )
    indices = (route == category).nonzero().flatten()
    return data.index_select(0, indices).contiguous(), counts.cpu().tolist()


@torch.no_grad()
def one(lowrank):
    records = []
    originals = {}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            local_depth = depth["value"]
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    try:
        begin.record()
        output = sub._e212_mixed_lowrank512(lowrank)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return output, float(begin.elapsed_time(end)), [
        {
            "depth": local_depth,
            "name": name,
            "shape": shape,
            "ms": float(start.elapsed_time(stop)),
        }
        for local_depth, name, shape, start, stop in records
    ]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    lowrank, counts = route_group(data, 0)
    for _ in range(3):
        sub._e212_mixed_lowrank512(lowrank)
    torch.cuda.synchronize()
    totals = []
    grouped = defaultdict(list)
    shapes = defaultdict(list)
    rows = []
    output = None
    for _ in range(10):
        output, total, rows = one(lowrank)
        totals.append(total)
        per_name = defaultdict(float)
        for row in rows:
            per_name[row["name"]] += row["ms"]
            if row["shape"] is not None and row["shape"] not in shapes[row["name"]]:
                shapes[row["name"]].append(row["shape"])
        for name in NAMES:
            grouped[name].append(per_name[name])
    result = {
        "experiment": "E1578 current lowrank86 nested profile",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "route_counts": counts,
        "shape": list(lowrank.shape),
        "checker": list(check_implementation(lowrank, output)),
        "total": {"median_ms": statistics.median(totals), "samples_ms": totals},
        "phases": {
            name: {
                "median_ms": statistics.median(values),
                "samples_ms": values,
                "shapes": shapes[name],
            }
            for name, values in grouped.items()
        },
        "last_call_rows": rows,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "shape": result["shape"], "checker": result["checker"],
        "total_ms": result["total"]["median_ms"],
        "phases_ms": {name: row["median_ms"] for name, row in result["phases"].items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
