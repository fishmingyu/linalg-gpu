"""Audit guarded fallback parity, then run rankdef parent32.

The formal active-complete campaign passed strict output checks on actual plus
four rotations, but two rotations sent one of 640 rows to the existing exact
certificate fallback.  This continuation measures the same production route
and records parent32; it does not treat a functioning per-row safety guard as
an output-correctness failure.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import b200_one_sided_active_complete as exp


@torch.no_grad()
def call_counted(data, candidate):
    original = torch.linalg.eigh
    count = {"full_n512_calls": 0, "full_n512_rows": 0}

    def wrapper(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 512:
            count["full_n512_calls"] += 1
            count["full_n512_rows"] += int(matrix.shape[0])
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        if candidate:
            with exp.patched("rankdef512"):
                output = sub.custom_kernel(data)
        else:
            output = sub.custom_kernel(data)
        checker = check_implementation(data, output)
    finally:
        torch.linalg.eigh = original
    return checker, count


@torch.no_grad()
def main():
    environment = exp.assert_environment()
    cases = []
    for seed in (None, *exp.ROTATIONS):
        data = exp.matrix_for("rankdef512", seed=seed)
        production = call_counted(data, False)
        candidate = call_counted(data, True)
        cases.append(
            {
                "label": "actual" if seed is None else f"rotation_{seed}",
                "production": {"checker": production[0], "fallback": production[1]},
                "candidate": {"checker": candidate[0], "fallback": candidate[1]},
            }
        )
        print(
            f"{cases[-1]['label']} production={production[1]} "
            f"candidate={candidate[1]} check={candidate[0][0]}",
            flush=True,
        )
        del data

    actual = exp.matrix_for("rankdef512")
    parent32 = exp.paired(
        {
            "production": lambda: exp.parent(actual, "rankdef512", False),
            "candidate": lambda: exp.parent(actual, "rankdef512", True),
        },
        32,
    )
    all_strict = all(
        row["production"]["checker"][0] and row["candidate"]["checker"][0]
        for row in cases
    )
    result = {
        "experiment": "rankdef active-complete guarded fallback parity",
        "submission_sha256": exp.EXPECTED_HASH,
        "environment": environment,
        "cases": cases,
        "actual_and_four_rotations_strict": all_strict,
        "candidate_guarded_rows_across_rotations": sum(
            row["candidate"]["fallback"]["full_n512_rows"] for row in cases
        ),
        "production_guarded_rows_across_rotations": sum(
            row["production"]["fallback"]["full_n512_rows"] for row in cases
        ),
        "parent32": parent32,
        "decision": (
            "PROMOTE_GUARDED"
            if all_strict
            and parent32["median_paired_saving_ms"] >= 0.5
            and parent32["wins"] >= 24
            else "NO_GO_GUARD_AUDIT"
        ),
        "submission_sha256_at_finish": exp.source_hash(),
    }
    if result["submission_sha256_at_finish"] != exp.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during guard audit")
    output = ROOT / "results/b200_rankdef_active_complete_guard_audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "saving_ms": parent32["median_paired_saving_ms"],
                "wins": parent32["wins"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
