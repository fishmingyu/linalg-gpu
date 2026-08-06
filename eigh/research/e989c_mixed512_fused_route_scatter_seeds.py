"""Seed/count validation for E989c's terminal mixed512 scatter."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research import e989c_mixed512_fused_route_scatter as experiment


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e989c_mixed512_fused_route_scatter_seeds_bad6f6e3.json"
GLOBAL_SEEDS = (17, 5907, 99173, 20260703)


@torch.no_grad()
def main() -> None:
    sub = experiment.sub
    rows = []
    for global_seed in GLOBAL_SEEDS:
        seed = _combine(770001, global_seed)
        data = generate_input(640, 512, 2, seed, "mixed")
        route_flags, stats = sub._e154_fused_n512_route(data)

        route_ids = torch.empty(
            (data.shape[0],), device=data.device, dtype=torch.int32
        )
        counts_device = torch.zeros(
            (9,), device=data.device, dtype=torch.int32
        )
        sub._e185_mixed512_route_ids_kernel[(1,)](
            stats,
            route_ids,
            counts_device,
            batch=data.shape[0],
            BLOCK=1024,
            num_warps=8,
            num_stages=1,
        )
        counts = [int(value) for value in counts_device.cpu().tolist()]

        output = experiment.candidate_scheduler(data, stats)
        good, message = check_implementation(data, output)
        rows.append(
            {
                "global_seed": global_seed,
                "combined_seed": seed,
                "route_flags": int(route_flags),
                "counts": counts,
                "passed": bool(good),
                "message": message,
            }
        )
        print(global_seed, counts, good, flush=True)
        del data, output, stats
        torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(rows, indent=2) + "\n")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
