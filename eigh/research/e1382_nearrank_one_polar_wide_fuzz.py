"""E1382 worker: four-lane wide fuzz for E1381 one-null-polar nearrank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reference import check_implementation
from research import e1379_nearrank_null_polar0_retest as base
from research import e1381_nearrank_one_null_polar as one


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--lane", type=int, required=True)
parser.add_argument("--count", type=int, default=20)
args = parser.parse_args()

base.CANDIDATE = one.CANDIDATE
rows = []
for index in range(args.count):
    rotation = 138200 + args.lane + 4 * index
    data = base.matrix(rotation)
    if index & 1:
        data = data[: 7 + (index % 3) * 4].contiguous()
    output, fallbacks = base.parent(data, True, audit=True)
    checker = list(check_implementation(data, output))
    row = {
        "rotation": rotation,
        "batch": int(data.shape[0]),
        "checker": checker,
        "fallback_batches": fallbacks,
    }
    rows.append(row)
    print(json.dumps(row), flush=True)
    del output, data
    if not checker[0]:
        break

result = {
    "experiment": "E1382 nearrank one-null-polar wide fuzz",
    "submission_sha256": one.EXPECTED,
    "lane": args.lane,
    "passed": sum(bool(row["checker"][0]) for row in rows),
    "total": len(rows),
    "fallback_cases": sum(bool(row["fallback_batches"]) for row in rows),
    "fallback_rows": sum(sum(row["fallback_batches"]) for row in rows),
    "rows": rows,
    "submission_modified": False,
}
path = ROOT / f"results/e1382_nearrank_one_polar_wide_fuzz_lane{args.lane}.json"
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("lane", "passed", "total", "fallback_cases", "fallback_rows")}), flush=True)
