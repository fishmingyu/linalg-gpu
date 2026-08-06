from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

from eval import TestCase, _run_single_benchmark, _run_single_test


CORRECTNESS = [
    dict(batch=16, n=32, cond=2, seed=53124),
    dict(batch=16, n=64, cond=2, seed=53125),
    dict(batch=16, n=128, cond=2, seed=3321),
    dict(batch=8, n=256, cond=2, seed=94010),
    dict(batch=4, n=512, cond=2, seed=32523),
    dict(batch=2, n=1024, cond=2, seed=4327),
    dict(batch=1, n=2048, cond=2, seed=224466),
    dict(batch=8, n=128, cond=5, seed=1200, case="spectrum"),
    dict(batch=8, n=128, cond=5, seed=1201, case="diagonal"),
    dict(batch=32, n=32, cond=5, seed=1202, case="spectrum"),
    dict(batch=32, n=32, cond=5, seed=1203, case="diagonal"),
    dict(batch=16, n=64, cond=5, seed=1204, case="spectrum"),
    dict(batch=16, n=64, cond=5, seed=1205, case="diagonal"),
    dict(batch=4, n=256, cond=4, seed=32524, case="lowrank"),
    dict(batch=4, n=512, cond=4, seed=32525, case="rowscale"),
    dict(batch=4, n=512, cond=1, seed=32526, case="tridiagonal"),
    dict(batch=2, n=1024, cond=4, seed=4330, case="lowrank"),
]

BENCHMARKS = [
    dict(batch=4096, n=32, cond=2, seed=41032),
    dict(batch=1024, n=64, cond=2, seed=41064),
    dict(batch=256, n=128, cond=2, seed=41128),
    dict(batch=64, n=256, cond=2, seed=41256),
    dict(batch=16, n=512, cond=2, seed=41512),
    dict(batch=640, n=512, cond=2, seed=510512),
    dict(batch=4, n=1024, cond=2, seed=42024),
    dict(batch=60, n=1024, cond=2, seed=511024),
    dict(batch=2, n=2048, cond=2, seed=44048),
    dict(batch=8, n=2048, cond=2, seed=512048),
    dict(batch=1, n=4096, cond=2, seed=48096),
    dict(batch=2, n=4096, cond=2, seed=514096),
    dict(batch=1, n=8192, cond=2, seed=48192),
    dict(batch=1, n=16384, cond=2, seed=48284),
    dict(batch=1, n=32768, cond=2, seed=48368),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--max-cases", type=int, help="limit rows for a quick local run")
    parser.add_argument(
        "--no-recheck",
        action="store_true",
        help="match the official benchmark loop after its obligatory check",
    )
    args = parser.parse_args()
    if not args.correctness and not args.bench:
        parser.error("select --correctness, --bench, or both")
    rows = []
    if args.correctness:
        cases = CORRECTNESS[: args.max_cases] if args.max_cases else CORRECTNESS
        for index, case in enumerate(cases):
            good, message = _run_single_test(TestCase(case, str(case)))
            result = (good, message)
            print(index, result, flush=True)
            rows.append(
                {
                    "index": index,
                    **case,
                    "status": "pass" if good else "fail",
                    "correctness": good,
                    "message": message,
                }
            )
            if not good:
                raise RuntimeError(message)
    if args.bench:
        means = []
        bests = []
        cases = BENCHMARKS[: args.max_cases] if args.max_cases else BENCHMARKS
        for index, case in enumerate(cases):
            result = _run_single_benchmark(
                TestCase(case, str(case)),
                not args.no_recheck,
                args.repeats,
                10e9,
            )
            print(index, result, flush=True)
            if not hasattr(result, "mean"):
                raise RuntimeError(result)
            means.append(result.mean)
            bests.append(result.best)
            rows.append(
                {
                    "index": index,
                    **case,
                    "status": "pass",
                    "correctness": True,
                    **dataclasses.asdict(result),
                    "mean_ms": result.mean / 1e6,
                    "best_ms": result.best / 1e6,
                }
            )
        mean_geo = math.exp(sum(math.log(x) for x in means) / len(means))
        best_geo = math.exp(sum(math.log(x) for x in bests) / len(bests))
        print("mean_geomean_ns", mean_geo, flush=True)
        print("best_geomean_ns", best_geo, flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
