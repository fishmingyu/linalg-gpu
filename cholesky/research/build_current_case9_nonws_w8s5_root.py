"""Build a research-only case-9 ordinary-pipeline retune.

The formal champion source is read-only.  The candidate changes only the
n=2048 high-batch history launch from four warps/stage seven to eight
warps/stage five; the online-safe non-warp-specialized math remains intact.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "submission.py"
CANDIDATE = (
    ROOT / "research" / "candidate_current_case9_nonws_w8s5_root.py"
)
EXPECTED_BASE = (
    "59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560"
)


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise AssertionError((label, count))
    return source.replace(old, new, 1)


def main() -> None:
    payload = BASE.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_BASE:
        raise AssertionError(("base SHA", digest))
    source = payload.decode()
    source = replace_once(
        source,
        "tma_num_warps=2 if narrow_high_batch else 4, "
        "tma_pipeline_stages=2 if narrow_high_batch else 7 "
        "if size_class == 12 and data.shape[0] >= 8 else 3,",
        "tma_num_warps=2 if narrow_high_batch else 8 "
        "if size_class==12 and data.shape[0]>=8 else 4, "
        "tma_pipeline_stages=2 if narrow_high_batch else 5 "
        "if size_class == 12 and data.shape[0] >= 8 else 3,",
        "case9 launch tuning",
    )
    encoded = source.encode()
    if len(encoded) >= 1_000_000:
        raise AssertionError(("size", len(encoded)))
    CANDIDATE.write_bytes(encoded)
    print("base", digest)
    print("candidate", hashlib.sha256(encoded).hexdigest())
    print("size", len(encoded))
    print("path", CANDIDATE)


if __name__ == "__main__":
    main()
