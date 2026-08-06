"""E1006b final parent gate for deleting the LAPACK root CQR with fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reference import check_implementation
import submission as sub
from research import e1006b_lapack_root_cqr_screen as screen


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006b_lapack_root_delete_parent_5d7b5c06.json"


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def main():
    if digest() != EXPECTED:
        raise RuntimeError("source drift")
    data = screen.matrix_for()
    output, fallback = screen.call(data, "identity", audit=True)
    checker = list(check_implementation(data, output))
    del output
    timing = screen.paired_parent(data, "identity", 24)
    rotations = []
    safe = bool(
        checker[0]
        and timing["paired_saving_median_ms"] >= 0.35
        and timing["wins"] >= 18
    )
    if safe:
        for rotation in screen.ROTATIONS:
            local = screen.matrix_for(rotation)
            output, local_fallback = screen.call(local, "identity", audit=True)
            local_checker = list(check_implementation(local, output))
            row = {
                "rotation": rotation,
                "checker": local_checker,
                "fallback": local_fallback,
                "passed": bool(local_checker[0]),
            }
            rotations.append(row)
            safe &= row["passed"]
            del local, output
            if not safe:
                break
    result = {
        "experiment": "E1006b LAPACK root CQR deletion complete-parent gate",
        "source_sha256": EXPECTED,
        "actual_checker": checker,
        "actual_fallback": fallback,
        "parent_timing": timing,
        "rotations": rotations,
        "decision": (
            "PROMOTE" if safe and len(rotations) == len(screen.ROTATIONS)
            else "NO_GO"
        ),
        "source_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
