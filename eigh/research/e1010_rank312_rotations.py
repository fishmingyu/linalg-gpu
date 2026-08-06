"""E1010: broad correctness audit for the mixed512 rank-312 candidate.

The performance screen in e995c stopped before rotations because its original
promotion gate required a 0.5 ms parent saving.  At the current 8 ms target a
repeatable 0.4 ms row saving is worth auditing.  This script changes no
production source and runs only on the default CUDA queue.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e995c_mixed512_adaptive_rank312 as rank312


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53"
OUTPUT = ROOT / "results/e1010_rank312_rotations_c7ba2c2c.json"
ROTATIONS = (
    17,
    5907,
    99173,
    20260703,
    3,
    42,
    123,
    1729,
    271828,
    314159,
    8675309,
    104729,
)


def source_hash() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@torch.no_grad()
def main() -> None:
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest} from {sub.__file__}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("research audit must run on the default CUDA queue")

    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770001, rotation)
        data = generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        )
        output = rank312.call(data, True)
        torch.cuda.synchronize()
        checker = list(check_implementation(data, output))
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        rows.append(
            {
                "rotation": rotation,
                "declared_seed": declared,
                "actual_seed": benchmark_input_seed(declared),
                "checker": checker,
                "finite": finite,
                "passed": bool(checker[0] and finite),
            }
        )
        del data, output

    result = {
        "experiment": "E1010 mixed512 pooled dense/PSD rank312 rotations",
        "submission_sha256": digest,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "rows": rows,
        "summary": {
            "rotations": len(rows),
            "passed": sum(row["passed"] for row in rows),
            "all_passed": all(row["passed"] for row in rows),
        },
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
