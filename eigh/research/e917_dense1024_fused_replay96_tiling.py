"""E917: kill-screen wider column tiles for E916 fused n96 replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation
from research import e916_dense1024_fused_replay96 as exp


CONFIGS = ((32, 4), (32, 8), (64, 8))


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != exp.EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    exp.DOT_PRECISION = "tf32"
    results = {}
    for block_cols, num_warps in CONFIGS:
        name = f"bc{block_cols}_w{num_warps}"
        exp.BLOCK_COLS = block_cols
        exp.NUM_WARPS = num_warps
        data = exp.data_for()
        output = exp.parent(data, True)
        torch.cuda.synchronize()
        checker = check_implementation(data, output)
        print(name, checker, flush=True)
        exp.parent(data, False); exp.parent(data, True); torch.cuda.synchronize()
        samples = {False: [], True: []}; savings = []
        for pair in range(16):
            order = (False, True) if pair % 2 == 0 else (True, False)
            row = {}
            for candidate in order:
                row[candidate] = exp.elapsed(
                    lambda candidate=candidate: exp.parent(data, candidate)
                )
                samples[candidate].append(row[candidate])
            savings.append(row[False] - row[True])
        timing = {
            "median_ms": {str(k): statistics.median(v) for k, v in samples.items()},
            "median_paired_saving_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "savings_ms": savings,
        }
        checks = [{"rotation": None, "checker": list(checker)}]
        if checker[0] and timing["median_paired_saving_ms"] > 0.0:
            for rotation in exp.ROTATIONS:
                rotated = exp.data_for(rotation)
                rotated_output = exp.parent(rotated, True)
                torch.cuda.synchronize()
                rotated_check = check_implementation(rotated, rotated_output)
                checks.append(
                    {"rotation": rotation, "checker": list(rotated_check)}
                )
                if not rotated_check[0]:
                    break
        results[name] = {"checks": checks, "timing": timing}
        print(name, timing, flush=True)
    result = {
        "experiment": "E917 dense1024 fused replay96 tiling screen",
        "submission_sha256": digest,
        "results": results,
    }
    path = ROOT / "results/e917_dense1024_fused_replay96_tiling_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
