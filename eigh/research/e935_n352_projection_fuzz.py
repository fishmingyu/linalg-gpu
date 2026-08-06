"""E935: broad fuzz gate for E934's n352 second-projection deletion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e934_n352_skip_projection_wide_rr import patched


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    # Rotations exercise the exact benchmark distribution while the condition
    # sweep checks whether the dense classifier exposes the fast path outside
    # the scored cond=1 row.
    specs = []
    for rotation in range(64):
        specs.append((40, 1, _combine(123456, 1009 * rotation + 17), rotation))
    for cond in (0, 2, 4):
        for rotation in range(12):
            specs.append(
                (40, cond, _combine(123456 + cond, 7919 * rotation + 31), rotation)
            )
    for batch in (1, 7, 19, 63):
        for rotation in range(4):
            specs.append(
                (batch, 1, _combine(123456 + batch, 3571 * rotation + 47), rotation)
            )

    with patched(32):
        for index, (batch, cond, declared, rotation) in enumerate(specs):
            data = generate_input(
                batch,
                352,
                cond,
                benchmark_input_seed(declared),
                "dense",
            )
            output = sub.custom_kernel(data)
            torch.cuda.synchronize()
            check = list(check_implementation(data, output))
            rows.append(
                {
                    "index": index,
                    "batch": batch,
                    "cond": cond,
                    "rotation": rotation,
                    "declared_seed": declared,
                    "checker": check,
                }
            )
            if not check[0]:
                break

    result = {
        "experiment": "E935 E934 n352 projection-deletion fuzz",
        "submission_sha256": digest,
        "requested": len(specs),
        "completed": len(rows),
        "all_pass": len(rows) == len(specs) and all(row["checker"][0] for row in rows),
        "rows": rows,
    }
    path = ROOT / f"results/e935_n352_projection_fuzz_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
