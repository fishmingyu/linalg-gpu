"""E1184: source-locked sweep of the B32 DSM readiness poll interval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from research import e1057_b32_publish_barrier as harness
from research import e1179_b32_chain_aligned_float4 as base
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "d6a457fb5bd5fca2907c39252215cd0dcebde8a551e78b51b90fd281958bbcd0"
SLEEP = int(sys.argv[1])
NAME = f"e1184_b32_poll_sleep_{SLEEP}"
OUTPUT = ROOT / f"results/e1184_b32_poll_sleep_{SLEEP}.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    old = "__nanosleep(64);"
    if text.count(old) != 2:
        raise RuntimeError(f"poll anchors {text.count(old)}")
    return text.replace(old, f"__nanosleep({SLEEP});")


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    base.NAME = NAME
    base.source = source
    base.kernel.cache_clear()
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    baseline = base.ORIGINAL(band)
    trial = base.chase(band)
    equality = {
        "matrix": bool((baseline[0] == trial[0]).all()),
        "reflectors": bool((baseline[1] == trial[1]).all()),
    }
    timing = harness.paired(
        lambda: base.ORIGINAL(band), lambda: base.chase(band), 32
    )
    result = {
        "experiment": f"E1184 B32 readiness poll sleep {SLEEP}",
        "submission_sha256": EXPECTED,
        "sleep_cycles": SLEEP,
        "equality": equality,
        "stage_timing": timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
