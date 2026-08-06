"""E855 paired gate for the second fallback-neutral child schedule."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import e855_dense1024_quintic as exp
from reference import check_implementation


OUTPUT = ROOT / "results/e855_dense1024_child_qc_paired.json"


def main():
    start = exp.environment("e855_child_qc_start")
    data = exp.matrix_for()
    production, production_fallback = exp.audit(data, "production")
    candidate, candidate_fallback = exp.audit(data, "child_p5_qc")
    timing = exp.paired(data, "child_p5_qc", pairs=16)
    result = {
        "experiment": "E855 dense1024 child QC paired gate",
        "environment_start": start,
        "production_checker": list(check_implementation(data, production)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "production_fallback": production_fallback,
        "candidate_fallback": candidate_fallback,
        "fallback_parity": production_fallback == candidate_fallback,
        "timing": timing,
        "decision": (
            "GO"
            if timing["paired_saving_median_ms"] >= 0.5
            and timing["wins"] >= 12
            else "NO_GO_PARENT_GATE"
        ),
        "environment_finish": exp.environment("e855_child_qc_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
