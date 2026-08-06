"""Secret-like pure repeated1024 fuzz after pivoted whitening integration."""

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


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
OUTPUT = ROOT / "results/e747_repeated1024_integrated_fuzz.json"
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
    for index in range(24):
        batch = 1 + index % 8
        seed = 912367 + 104729 * index
        matrix = generate_input(batch, 1024, 0, seed, "repeated")
        output = sub.mixed_repeated_krylov_eigh(matrix, seed_width=112)
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        row = {
            "index": index, "seed": seed, "batch": batch,
            "checker": checker, "finite": finite,
            "metrics": parse(checker[1]),
            "passed": bool(checker[0] and finite),
        }
        rows.append(row); print(row, flush=True)
        del output, matrix
    maxima = {
        name: max(row["metrics"][name] for row in rows)
        for name in METRICS
    }
    result = {
        "experiment": "E747 repeated1024 integrated fuzz",
        "submission_sha256": source_hash(),
        "passed": sum(row["passed"] for row in rows),
        "count": len(rows), "worst_metrics": maxima, "rows": rows,
        "decision": "PASS" if all(row["passed"] for row in rows) else "FAIL",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "passed", "count", "worst_metrics", "decision"
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
