"""Multi-seed correctness audit for E837's archive-isolated chain pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from reference import check_implementation
from research import e837_e838_chain_cpasync_double_buffer as experiment
from research import e837_chain_reflector_race_diagnostic as diagnostic


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e837_chain_rotations.json"
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


@torch.no_grad()
def main() -> None:
    environment = experiment.environment()
    results = []
    for rotation in ROTATIONS:
        matrix = experiment.matrix_for(rotation)
        band = experiment.common_band(matrix)
        # Give both kernels identical defined contents outside the reflector
        # domain they write.  This makes a full-workspace bitwise comparison
        # meaningful while preserving every kernel instruction and address.
        baseline = diagnostic.launch(
            band, experiment.base_kernel(), sentinel=12345.25
        )
        candidate = diagnostic.launch(
            band, experiment.kernel(), sentinel=12345.25
        )
        equality = experiment.equality(baseline, candidate)
        checker = list(
            check_implementation(matrix, experiment.parent(matrix, True))
        )
        local = {
            "rotation": rotation,
            "equality": equality,
            "checker": checker,
        }
        results.append(local)
        print(local, flush=True)
        if not (
            equality["tri"]
            and equality["ref"]
            and equality["ref_full_workspace"]
            and checker[0]
        ):
            break
    output = {
        "experiment": "E837 chain cp.async rotation audit",
        "archive_submission_sha256": experiment.LINEAGE_HASH,
        "active_submission_sha256_ignored": experiment.source_hash(),
        "device": environment,
        "results": results,
        "all_passed": len(results) == len(ROTATIONS)
        and all(
            item["equality"]["tri"]
            and item["equality"]["ref"]
            and item["equality"]["ref_full_workspace"]
            and item["checker"][0]
            for item in results
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
