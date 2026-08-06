from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml

import eval as eigh_eval
from utils import set_seed


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BenchCase:
    batch: int
    n: int
    cond: int
    seed: int
    case: str = "dense"

    @property
    def label(self) -> str:
        return f"b{self.batch}_n{self.n}_cond{self.cond}_{self.case}_s{self.seed}"


SMOKE_TEST_CASES = [
    BenchCase(2, 16, 1, 1001, "dense"),
    BenchCase(2, 16, 0, 1002, "rankdef"),
    BenchCase(2, 16, 0, 1003, "clustered"),
    BenchCase(2, 16, 1, 1004, "diagonal"),
    BenchCase(4, 16, 2, 1005, "mixed"),
    BenchCase(2, 16, 0, 1006, "lapack_dense_geometric_spectrum"),
]


def _load_official_cases(key: str) -> list[BenchCase]:
    config = yaml.safe_load((ROOT / "task.yml").read_text(encoding="utf-8"))
    return [
        BenchCase(
            batch=int(spec["batch"]),
            n=int(spec["n"]),
            cond=int(spec["cond"]),
            seed=int(spec["seed"]),
            case=str(spec.get("case", "dense")),
        )
        for spec in config[key]
    ]


OFFICIAL_TEST_CASES = _load_official_cases("tests")
OFFICIAL_BENCHMARK_CASES = _load_official_cases("benchmarks")
QUICK_BENCHMARK_CASES = OFFICIAL_BENCHMARK_CASES[:2]


def _parse_case(value: str) -> BenchCase:
    parts = value.split(",")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            "case must be 'batch,n,cond,case,seed', for example '4,512,2,mixed,123'"
        )
    batch, n, cond, case, seed = parts
    return BenchCase(int(batch), int(n), int(cond), int(seed), case)


def _select_cases(args: argparse.Namespace) -> list[BenchCase]:
    if args.case:
        return args.case
    suites = {
        "smoke-tests": SMOKE_TEST_CASES,
        "official-tests": OFFICIAL_TEST_CASES,
        "quick": QUICK_BENCHMARK_CASES,
        "official-benchmarks": OFFICIAL_BENCHMARK_CASES,
    }
    return suites[args.suite]


def _install_submission_module(path: Path) -> None:
    resolved = path.resolve()
    spec = importlib.util.spec_from_file_location("submission", resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load submission module from {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["submission"] = module
    spec.loader.exec_module(module)


def _to_eval_case(case: BenchCase) -> eigh_eval.TestCase:
    args: dict[str, int | str] = {
        "batch": case.batch,
        "n": case.n,
        "cond": case.cond,
        "seed": case.seed,
    }
    if case.case != "dense":
        args["case"] = case.case
    text = "; ".join(f"{key}: {value}" for key, value in args.items())
    return eigh_eval.TestCase(args=args, spec=text)


def _stats_row(case: BenchCase, stats: eigh_eval.Stats) -> dict[str, object]:
    return {
        "label": case.label,
        **asdict(case),
        "status": "pass",
        "correctness": True,
        "runs": stats.runs,
        "mean_ns": stats.mean,
        "std_ns": stats.std,
        "err_ns": stats.err,
        "best_ns": stats.best,
        "worst_ns": stats.worst,
        "mean_ms": stats.mean / 1.0e6,
        "best_ms": stats.best / 1.0e6,
        "worst_ms": stats.worst / 1.0e6,
    }


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for eigh evaluation")
    if args.submission_path is not None:
        _install_submission_module(args.submission_path)

    set_seed(args.seed)
    cases = _select_cases(args)
    # The official leaderboard performs a 0.5-second, no-recheck timing pass
    # over every case before collecting scored measurements.  This matters
    # for paths with many distinct GEMM shapes: one functional warmup leaves
    # lazy library/kernel state cold and can overstate latency by several ms.
    if args.mode == "benchmark" and args.leaderboard_prewarm:
        for case in cases:
            eigh_eval._run_single_benchmark(
                _to_eval_case(case),
                recheck=False,
                max_repeats=1000,
                max_time_ns=5.0e8,
            )
    rows: list[dict[str, object]] = []
    for case in cases:
        eval_case = _to_eval_case(case)
        try:
            if args.mode == "test":
                good, message = eigh_eval._run_single_test(eval_case)
                if not good:
                    raise RuntimeError(message)
                row = {
                    "label": case.label,
                    **asdict(case),
                    "status": "pass",
                    "correctness": True,
                    "message": message,
                }
                print(f"{case.label:60s} pass")
            else:
                result = eigh_eval._run_single_benchmark(
                    eval_case,
                    recheck=args.recheck,
                    max_repeats=args.max_repeats,
                    max_time_ns=args.max_time_ns,
                )
                if not isinstance(result, eigh_eval.Stats):
                    raise RuntimeError(str(result))
                row = _stats_row(case, result)
                print(
                    f"{case.label:60s} mean={row['mean_ms']:10.4f} ms "
                    f"best={row['best_ms']:10.4f} ms runs={result.runs:3d}"
                )
            rows.append(row)
        except Exception as exc:
            if not args.continue_on_error:
                raise
            rows.append(
                {
                    "label": case.label,
                    **asdict(case),
                    "status": "fail",
                    "correctness": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"{case.label:60s} failed: {type(exc).__name__}: {exc}")
        finally:
            torch.cuda.empty_cache()

    timed = [row for row in rows if "mean_ms" in row]
    if timed:
        geomean_ms = math.exp(sum(math.log(float(row["mean_ms"])) for row in timed) / len(timed))
        print(f"geomean_mean_ms={geomean_ms:.4f} over {len(timed)} successful cases")
    return rows


def _write_cases(path: Path, cases: list[BenchCase]) -> None:
    path.write_text("\n".join(_to_eval_case(case).spec for case in cases) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run eigh submissions with the official eval.py correctness and timing semantics."
    )
    parser.add_argument(
        "--suite",
        choices=("smoke-tests", "official-tests", "quick", "official-benchmarks"),
        default="quick",
    )
    parser.add_argument("--mode", choices=("test", "benchmark"), default="benchmark")
    parser.add_argument(
        "--case",
        action="append",
        type=_parse_case,
        help="Custom case as 'batch,n,cond,case,seed'. May be repeated.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-repeats", type=int, default=20)
    parser.add_argument("--max-time-ns", type=float, default=10e9)
    parser.add_argument(
        "--recheck",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Re-run the official correctness checker during timed iterations.",
    )
    parser.add_argument(
        "--leaderboard-prewarm",
        action="store_true",
        help=(
            "Run the same 0.5-second no-recheck prewarm pass used by the "
            "official leaderboard before scored measurements."
        ),
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--submission-path", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--write-cases", type=Path)
    args = parser.parse_args()

    cases = _select_cases(args)
    if args.write_cases is not None:
        _write_cases(args.write_cases, cases)

    rows = run(args)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
