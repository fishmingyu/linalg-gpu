"""Cross product fuzzing for a fixed shape over generators and seeds."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from reference import check_implementation, generate_input


DEFAULT_CASES = (
    "dense",
    "spectrum",
    "psd",
    "rankdef",
    "nearrank",
    "repeated",
    "clustered",
    "diagonal",
    "band",
    "rowscale",
    "mixed",
    "lapack_dense_even_spectrum",
    "lapack_dense_geometric_spectrum",
    "lapack_dense_clustered_spectrum",
    "lapack_random_symmetric",
    "lapack_band_even_spectrum",
)


def condition(case: str) -> int:
    if case == "dense":
        return 1
    if case in ("spectrum", "rowscale"):
        return 4
    if case in ("psd", "mixed"):
        return 2
    return 0


def load_kernel(path: Path):
    spec = importlib.util.spec_from_file_location("shape_fuzz_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.custom_kernel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, default=Path("submission.py"))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--cond-override", type=int)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    kernel = load_kernel(args.submission.resolve())
    failures = []
    cases = tuple(args.cases) if args.cases else DEFAULT_CASES
    total = len(cases) * len(args.seed)
    for case in cases:
        for seed in args.seed:
            cond = (
                args.cond_override
                if args.cond_override is not None
                else condition(case)
            )
            data = generate_input(args.batch, args.n, cond, seed, case)
            try:
                good, message = check_implementation(data, kernel(data.clone()))
            except Exception as exc:
                good = False
                message = f"{type(exc).__name__}: {exc}"
            if not good:
                row = {
                    "batch": args.batch,
                    "n": args.n,
                    "cond": cond,
                    "case": case,
                    "seed": seed,
                    "message": message,
                }
                failures.append(row)
                print("FAIL", json.dumps(row, sort_keys=True), flush=True)
        print(f"done n={args.n} case={case}", flush=True)
    result = {"passed": total - len(failures), "total": total, "failures": failures}
    print(json.dumps(result, sort_keys=True), flush=True)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
