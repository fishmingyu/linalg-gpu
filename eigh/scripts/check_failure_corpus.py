"""Run the consolidated historical failure corpus and trace exact fallbacks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import traceback
from typing import Any, Iterator

import torch

import submission
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache, set_seed


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "checkpoints" / "historical-failure-corpus.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def trace_system_eigh(calls: list[dict[str, Any]]) -> Iterator[None]:
    original = torch.linalg.eigh

    def wrapper(matrix, *args, **kwargs):
        caller = None
        for frame in reversed(traceback.extract_stack(limit=20)):
            if Path(frame.filename).name == "submission.py":
                caller = {"function": frame.name, "line": frame.lineno}
                break
        calls.append({"shape": list(matrix.shape), "caller": caller})
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield
    finally:
        torch.linalg.eigh = original


def run_case(spec: dict[str, Any]) -> dict[str, Any]:
    rotation = int(spec.get("rotation", 0))
    declared_seed = int(spec["base_seed"])
    if rotation:
        declared_seed = _combine(declared_seed, rotation)
    input_index = int(spec.get("benchmark_input_index", 0))
    actual_seed = benchmark_input_seed(declared_seed, input_index)
    data = generate_input(
        int(spec["batch"]),
        int(spec["n"]),
        int(spec["cond"]),
        actual_seed,
        str(spec.get("case", "dense")),
    )
    calls: list[dict[str, Any]] = []
    reason_events: list[dict[str, Any]] = []
    reason_ledger_active = hasattr(submission, "_certificate_reason_begin")
    if reason_ledger_active:
        submission._certificate_reason_begin()
    clear_l2_cache()
    begin = time.monotonic()
    try:
        with trace_system_eigh(calls):
            output = submission.custom_kernel(data.clone())
        torch.cuda.synchronize()
        checker = list(check_implementation(data, output))
    except Exception as error:
        torch.cuda.synchronize()
        checker = [False, f"{type(error).__name__}: {error}"]
    finally:
        if reason_ledger_active:
            reason_events = submission._certificate_reason_end()
    seconds = time.monotonic() - begin
    n = int(spec["n"])
    full_size = [
        call for call in calls
        if len(call["shape"]) == 3 and call["shape"][-2:] == [n, n]
    ]
    row = {
        "id": spec["id"],
        "declared_seed": declared_seed,
        "actual_seed": actual_seed,
        "benchmark_input_index": input_index,
        "checker": checker,
        "seconds": seconds,
        "system_eigh_calls": calls,
        "full_size_fallback_count": len(full_size),
        "full_size_fallback_shapes": [call["shape"] for call in full_size],
        "full_size_fallback_callers": [call["caller"] for call in full_size],
        "certificate_events": reason_events,
    }
    del data
    torch.cuda.empty_cache()
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    cases = corpus["cases"]
    if args.case_ids:
        wanted = set(args.case_ids)
        cases = [case for case in cases if case["id"] in wanted]
        missing = wanted - {case["id"] for case in cases}
        if missing:
            raise SystemExit(f"unknown corpus cases: {sorted(missing)}")
    set_seed(42)
    rows = []
    for spec in cases:
        row = run_case(spec)
        rows.append(row)
        print(
            json.dumps(
                {
                    "id": row["id"],
                    "passed": row["checker"][0],
                    "seconds": round(float(row["seconds"]), 4),
                    "full_size_fallback_count": row["full_size_fallback_count"],
                    "full_size_fallback_shapes": row["full_size_fallback_shapes"],
                    "full_size_fallback_callers": row["full_size_fallback_callers"],
                    "certificate_events": [
                        {
                            "stage": event["stage"],
                            "reason_counts": event["reason_counts"],
                            "fallback_count": event["fallback_count"],
                        }
                        for event in row["certificate_events"]
                        if event["rows"]
                    ],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    reason_counts: dict[str, int] = {}
    stage_fallback_rows: dict[str, int] = {}
    for row in rows:
        for event in row["certificate_events"]:
            for reason, count in event["reason_counts"].items():
                reason_counts[reason] = reason_counts.get(reason, 0) + int(count)
            if event["fallback_count"]:
                stage_fallback_rows[event["stage"]] = (
                    stage_fallback_rows.get(event["stage"], 0)
                    + int(event["fallback_count"])
                )
    payload = {
        "schema_version": 1,
        "corpus": str(args.corpus.resolve().relative_to(ROOT)),
        "corpus_sha256": sha256(args.corpus),
        "submission_sha256": sha256(ROOT / "submission.py"),
        "rows": rows,
        "summary": {
            "passed": sum(bool(row["checker"][0]) for row in rows),
            "total": len(rows),
            "rows_with_full_size_fallback": sum(
                row["full_size_fallback_count"] > 0 for row in rows
            ),
            "full_size_fallback_calls": sum(
                int(row["full_size_fallback_count"]) for row in rows
            ),
            "full_size_fallback_rows": sum(
                sum(int(shape[0]) for shape in row["full_size_fallback_shapes"])
                for row in rows
            ),
            "reason_counts": reason_counts,
            "stage_fallback_rows": stage_fallback_rows,
        },
    }
    print(json.dumps(payload["summary"], sort_keys=True), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if payload["summary"]["passed"] == payload["summary"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
