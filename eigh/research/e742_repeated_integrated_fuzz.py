"""Secret-like seed fuzz for integrated repeated512 pivoted whitening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "1e6952cb6d844ec6d0f3b150e3cab388d596e3436bbb01ff217b6767cc34e161"
OUTPUT = ROOT / "results/e742_repeated_integrated_fuzz.json"
METRICS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_orthogonality_residual",
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def parse(message):
    result = {}
    for name in METRICS:
        match = re.search(rf"{name}=([0-9.eE+-]+)", message)
        result[name] = float(match.group(1)) if match else None
    return result


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    rows = []
    for index in range(32):
        declared = 770001 + 104729 * index
        matrix = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        mask = sub.mixed_profile_masks(matrix)["repeated"]
        local = matrix[mask].contiguous()
        output = sub.mixed_repeated_krylov_eigh(local, seed_width=40)
        checker = check_implementation(local, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        row = {
            "index": index,
            "declared_seed": declared,
            "count": int(local.shape[0]),
            "checker": checker,
            "finite": finite,
            "metrics": parse(checker[1]),
            "passed": bool(checker[0] and finite),
        }
        rows.append(row)
        print(row, flush=True)
        del output, local, matrix
    maxima = {
        name: max(row["metrics"][name] for row in rows)
        for name in METRICS
    }
    result = {
        "experiment": "E742 integrated repeated512 fuzz",
        "submission_sha256": source_hash(),
        "passed": sum(row["passed"] for row in rows),
        "count": len(rows),
        "worst_metrics": maxima,
        "rows": rows,
        "decision": "PASS" if all(row["passed"] for row in rows) else "FAIL",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "passed", "count", "worst_metrics", "decision"
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
