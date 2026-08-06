"""Current-hash retest of dense512's pre-complete-QR normalization deletion.

This is deliberately the same single-site ablation as E694, now gated on the
current production hash.  The imported harness builds all probes from the
currently loaded implementation, so safe-split, outer finite retry, and exact
fallback masks are observed without changing their logic.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e694_dense512_drop_basis_normalize as base


EXPECTED_HASH = "d7a08ed8bd6ccf73496c8fbf61352eb0deec9790beab088ab71a9e80350dff63"
RESULT_PATH = ROOT / "results/e721_dense512_drop_pre_qr_normalize.json"
LOG_PATH = ROOT / "results/e721_dense512_drop_pre_qr_normalize.log"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main() -> None:
    base.EXPECTED_HASH = EXPECTED_HASH
    base.RESULT_PATH = RESULT_PATH
    original_stdout = sys.stdout
    with LOG_PATH.open("w") as log:
        sys.stdout = Tee(original_stdout, log)
        try:
            base.main()
            result = json.loads(RESULT_PATH.read_text())
            screens = result.get("screens", [])
            strict_finite = bool(
                len(screens) == 5
                and all(
                    row["production"]["strict"]
                    and row["production"]["all_finite"]
                    and row["candidate"]["strict"]
                    and row["candidate"]["all_finite"]
                    for row in screens
                )
            )
            masks_equal = bool(
                len(screens) == 5
                and all(row["all_trigger_sets_equal"] for row in screens)
            )
            parent = result.get("parent32")
            timing_gate = bool(
                parent is not None
                and parent["paired_saving_median_ms"] >= 0.3
                and parent["candidate_faster_pairs"] >= 20
            )
            result["experiment"] = (
                "E721 dense512 delete pre-complete-QR basis normalization"
            )
            result["current_hash_retest_of"] = (
                "E694 on 3404b42f; candidate scope unchanged"
            )
            result["expected_submission_sha256"] = EXPECTED_HASH
            result["actual_plus_four_strict_finite"] = strict_finite
            result["all_safe_retry_exact_fallback_masks_equal"] = masks_equal
            result["gate"] = {
                "actual_plus_four_strict_finite": strict_finite,
                "split_safe_dense_retry_exact_masks_equal": masks_equal,
                "parent_paired_saving_at_least_0_3ms": bool(
                    parent is not None
                    and parent["paired_saving_median_ms"] >= 0.3
                ),
                "parent_wins_at_least_20_of_32": bool(
                    parent is not None
                    and parent["candidate_faster_pairs"] >= 20
                ),
            }
            result["decision"] = (
                "PROMOTE"
                if strict_finite and masks_equal and timing_gate
                else "NO_GO_CORRECTNESS_OR_MASK"
                if not (strict_finite and masks_equal)
                else "NO_GO_PARENT_GATE"
            )
            RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
            print(
                "E721_FINAL",
                json.dumps(
                    {
                        "decision": result["decision"],
                        "strict_finite": strict_finite,
                        "masks_equal": masks_equal,
                        "parent32": parent,
                        "gate": result["gate"],
                        "result": str(RESULT_PATH),
                    },
                    indent=2,
                ),
                flush=True,
            )
        finally:
            sys.stdout = original_stdout


if __name__ == "__main__":
    main()
