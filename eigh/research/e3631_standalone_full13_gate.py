"""Correctness and evaluator-style timing gate for the E3631 standalone."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval as eigh_eval
from research.e3568_combined_fp8_full13_gate import CASES, label
from utils import set_seed


CANDIDATE = ROOT / "research/candidates/e3631_r1_e3629_standalone.py"
OUTPUT = ROOT / "results/e3631_standalone_full13_r20.json"


def load_candidate() -> None:
    spec = importlib.util.spec_from_file_location("submission", CANDIDATE)
    if spec is None or spec.loader is None:
        raise ImportError(CANDIDATE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["submission"] = module
    spec.loader.exec_module(module)


def eval_case(case) -> eigh_eval.TestCase:
    batch, n, cond, kind, seed = case
    args = {"batch": batch, "n": n, "cond": cond, "seed": seed}
    if kind != "dense":
        args["case"] = kind
    return eigh_eval.TestCase(args=args, spec=label(case))


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", action="append")
    parser.add_argument("--prewarm-time-ns", type=float, default=5.0e8)
    parser.add_argument("--max-repeats", type=int, default=20)
    parser.add_argument("--max-time-ns", type=float, default=10.0e9)
    parser.add_argument("--json-out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    wanted = set(args.label or ())
    cases = [case for case in CASES if not wanted or label(case) in wanted]
    missing = wanted - {label(case) for case in cases}
    if missing:
        raise ValueError(f"unknown labels: {sorted(missing)}")

    load_candidate()
    set_seed(42)
    rows = []
    for index, case in enumerate(cases, 1):
        case_label = label(case)
        print(f"E3631 {index}/{len(cases)} {case_label}", flush=True)
        test = eval_case(case)
        warm = eigh_eval._run_single_benchmark(
            test,
            recheck=False,
            max_repeats=1000,
            max_time_ns=args.prewarm_time_ns,
        )
        if not isinstance(warm, eigh_eval.Stats):
            raise RuntimeError(f"prewarm/check failed {case_label}: {warm}")
        result = eigh_eval._run_single_benchmark(
            test,
            recheck=True,
            max_repeats=args.max_repeats,
            max_time_ns=args.max_time_ns,
        )
        if not isinstance(result, eigh_eval.Stats):
            raise RuntimeError(f"scored/check failed {case_label}: {result}")
        row = {
            "label": case_label,
            "batch": case[0],
            "n": case[1],
            "cond": case[2],
            "case": case[3],
            "seed": case[4],
            "correctness": True,
            "runs": result.runs,
            "mean_ns": result.mean,
            "std_ns": result.std,
            "err_ns": result.err,
            "best_ns": result.best,
            "worst_ns": result.worst,
            "mean_ms": result.mean / 1e6,
            "best_ms": result.best / 1e6,
            "worst_ms": result.worst / 1e6,
        }
        rows.append(row)
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n")
        print(
            f"  mean={row['mean_ms']:.4f} ms best={row['best_ms']:.4f} "
            f"runs={row['runs']}",
            flush=True,
        )
        torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "correct": len(rows),
                "total": len(cases),
                "geomean_ms": geomean([row["mean_ms"] for row in rows]),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
