"""Build research-only case-9 history-program variants on top of W8/S5."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "submission.py"
EXPECTED_BASE = (
    "59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560"
)
PROGRAMS = (132, 136, 139, 140, 144, 148)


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
    original = payload.decode()
    original = replace_once(
        original,
        "tma_num_warps=2 if narrow_high_batch else 4, "
        "tma_pipeline_stages=2 if narrow_high_batch else 7 "
        "if size_class == 12 and data.shape[0] >= 8 else 3,",
        "tma_num_warps=2 if narrow_high_batch else 8 "
        "if size_class==12 and data.shape[0]>=8 else 4, "
        "tma_pipeline_stages=2 if narrow_high_batch else 5 "
        "if size_class == 12 and data.shape[0] >= 8 else 3,",
        "case9 launch tuning",
    )
    for programs in PROGRAMS:
        source = replace_once(
            original,
            "packed_panel_history = pdl_jacobi128_owner "
            "and panel_history_tasks <= 2 * 139",
            "packed_panel_history = pdl_jacobi128_owner "
            f"and panel_history_tasks <= 2 * {programs}",
            f"packed threshold {programs}",
        )
        source = replace_once(
            source,
            "history_programs = min(139, panel_history_tasks)",
            f"history_programs = min({programs}, panel_history_tasks)",
            f"history programs {programs}",
        )
        encoded = source.encode()
        if len(encoded) >= 1_000_000:
            raise AssertionError((programs, len(encoded)))
        path = (
            ROOT
            / "research"
            / f"candidate_current_case9_nonws_w8s5_p{programs}_root.py"
        )
        path.write_bytes(encoded)
        print(
            programs,
            hashlib.sha256(encoded).hexdigest(),
            len(encoded),
            path,
        )


if __name__ == "__main__":
    main()
