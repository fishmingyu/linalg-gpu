"""E1381: current-source one-null-polar robustness and parent A/B."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import submission as sub
from reference import check_implementation
from research import e1379_nearrank_null_polar0_retest as base


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = base.EXPECTED
OUTPUT = ROOT / "results/e1381_nearrank_one_null_polar.json"


def build_candidate():
    source = inspect.getsource(base.ORIGINAL).replace(
        "def nearrank1024_qr_candidate (",
        "def e1381_nearrank1024_qr_candidate (",
        1,
    )
    begin = source.index("    for _ in range (2 ):")
    end = source.index("    qr_seed =", begin)
    block = source[begin:end]
    if "gram =null .mT @null" not in block:
        raise RuntimeError("null polar anchor changed")
    source = source[:begin] + block.replace("range (2 )", "range (1 )", 1) + source[end:]
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e1381_nearrank1024_qr_candidate"]


CANDIDATE = build_candidate()


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    base.CANDIDATE = CANDIDATE
    checks = []
    for rotation in (None, *base.ROTATIONS):
        data = base.matrix(rotation)
        output, fallbacks = base.parent(data, True, audit=True)
        checker = list(check_implementation(data, output))
        row = {
            "rotation": rotation,
            "checker": checker,
            "fallback_batches": fallbacks,
        }
        checks.append(row)
        print(json.dumps(row), flush=True)
        del output, data
        if not checker[0]:
            break
    actual = base.matrix()
    timing = base.paired(actual, pairs=48) if all(row["checker"][0] for row in checks) else None
    result = {
        "experiment": "E1381 nearrank one null polar",
        "submission_sha256": EXPECTED,
        "checks": checks,
        "timing": timing,
        "decision": (
            "ADVANCE_TO_WIDE_FUZZ"
            if timing is not None
            and not checks[0]["fallback_batches"]
            and timing["paired_saving_median_ms"] >= 0.05
            and timing["wins"] >= 36
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"timing": timing, "decision": result["decision"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
