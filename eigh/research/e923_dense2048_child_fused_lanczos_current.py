"""E923: revalidate E868 child fused Lanczos on the current E912 source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e868_dense2048_child_two_probe_lanczos as exp


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"


def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    actual = None
    safe = True
    for rotation in exp.ROTATIONS:
        data = exp.matrix_for(rotation)
        if rotation is None:
            actual = data
        baseline = exp.run(data, False)
        candidate = exp.run(data, True)
        row_safe = bool(
            candidate["checker"][0]
            and candidate["finite"]
            and candidate["fallbacks"] == baseline["fallbacks"]
        )
        rows.append(
            {
                "rotation": rotation,
                "safe": row_safe,
                "baseline": baseline,
                "candidate": candidate,
            }
        )
        safe &= row_safe
        print(rotation, row_safe, baseline, candidate, flush=True)
        if not row_safe:
            break
    timing = exp.paired(actual, pairs=32) if safe else None
    decision = "NO_GO_CORRECTNESS"
    if timing is not None:
        decision = (
            "PROMOTE"
            if timing["paired_saving_median_ms"] >= 0.15
            and timing["wins"] >= 24
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E923 current-source dense2048 child fused Lanczos",
        "submission_sha256": digest,
        "rows": rows,
        "timing": timing,
        "decision": decision,
    }
    path = ROOT / "results/e923_dense2048_child_fused_lanczos_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
