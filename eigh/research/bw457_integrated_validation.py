"""Write the base-seed 39-case correctness record for BW457 integration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import submission as sub
from benchmarks.bench_eigh import OFFICIAL_TEST_CASES
from reference import check_implementation, generate_input


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/bw457_integrated_full39.json"),
    )
    args = parser.parse_args()
    rows = []
    for case in OFFICIAL_TEST_CASES:
        data = generate_input(
            case.batch, case.n, case.cond, case.seed, case.case
        )
        try:
            good, message = check_implementation(
                data, sub.custom_kernel(data.clone())
            )
        except Exception as error:
            good = False
            message = f"{type(error).__name__}: {error}"
        row = {
            "batch": case.batch,
            "n": case.n,
            "cond": case.cond,
            "seed": case.seed,
            "case": case.case,
            "status": "pass" if good else "fail",
            "correctness": bool(good),
            "message": message,
        }
        rows.append(row)
        print(
            f"{len(rows):02d}/{len(OFFICIAL_TEST_CASES)} "
            f"b{case.batch}_n{case.n}_{case.case}: {row['status']}",
            flush=True,
        )
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    passed = sum(row["correctness"] for row in rows)
    print(f"passed={passed}/{len(rows)} output={args.output}", flush=True)
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
