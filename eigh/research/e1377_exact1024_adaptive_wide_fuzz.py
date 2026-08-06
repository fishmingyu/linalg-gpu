"""E1377 worker: four-lane wide fuzz for E1376 adaptive exact1024 Newton."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1376_exact1024_adaptive_second_newton as adaptive


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--lane", type=int, required=True)
parser.add_argument("--count", type=int, default=20)
args = parser.parse_args()

rows = []
for index in range(args.count):
    rotation = 1000 + args.lane + 4 * index
    cond = (1, 2, 4)[index % 3]
    batch = (31, 60)[(index // 3) % 2]
    declared = _combine(770002, rotation)
    data = generate_input(
        batch,
        1024,
        cond,
        benchmark_input_seed(declared),
        "mixed",
    )
    output = adaptive.parent(data, True)
    checker = list(check_implementation(data, output))
    row = {
        "rotation": rotation,
        "batch": batch,
        "cond": cond,
        "checker": checker,
        "risk_count": adaptive._LAST_RISK_COUNT,
        "exact_count": adaptive._LAST_EXACT_COUNT,
    }
    rows.append(row)
    print(json.dumps(row), flush=True)
    del output, data
    if not checker[0]:
        break

result = {
    "experiment": "E1377 exact1024 adaptive wide fuzz",
    "submission_sha256": adaptive.EXPECTED,
    "threshold": adaptive.THRESHOLD,
    "lane": args.lane,
    "passed": sum(bool(row["checker"][0]) for row in rows),
    "total": len(rows),
    "risk_cases": sum(row["risk_count"] > 0 for row in rows),
    "risk_rows": sum(max(row["risk_count"], 0) for row in rows),
    "rows": rows,
    "submission_modified": False,
}
path = ROOT / f"results/e1377_exact1024_adaptive_wide_fuzz_lane{args.lane}.json"
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("lane", "passed", "total", "risk_cases", "risk_rows")}), flush=True)
