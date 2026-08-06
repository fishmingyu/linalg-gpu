"""E1107: deterministic n512 chain staging with all async groups drained."""

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research.e1102_b32_n512_async_tile_stage import capture_band
import research.e850_mixed512_chain_cpasync as chain


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "352a5a5e9b0d45cae8fa6aee1c1aedf5fb101603b5628e24159f0cd3611df2f7"
OUTPUT = ROOT / "results/e1107_n512_chain_wait0.json"
NAME = "e1107_n512_chain_wait0"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = chain.candidate_source().replace(chain.NAME, NAME)
    anchor = 'asm volatile("cp.async.wait_group 1;" ::: "memory");'
    if source.count(anchor) != 2:
        raise RuntimeError(f"wait-group anchor count {source.count(anchor)}")
    return source.replace(
        anchor, 'asm volatile("cp.async.wait_group 0;" ::: "memory");', 1
    )


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    band = capture_band(data)
    reference = sub._e214_band32_to_tridiagonal_n512(band)[0]
    equality = []
    for _ in range(48):
        trial = chase(band)[0]
        difference = (reference - trial).abs()
        equality.append(
            {
                "equal": bool(torch.equal(reference, trial)),
                "differences": int((difference != 0).sum()),
                "max_abs": float(torch.nan_to_num(difference).amax()),
            }
        )
    all_equal = all(row["equal"] for row in equality)
    timing = None
    if all_equal:
        timing = paired(
            lambda: sub._e214_band32_to_tridiagonal_n512(band),
            lambda: chase(band),
            24,
        )
    result = {
        "experiment": "E1107 n512 chain wait_group 0",
        "submission_sha256": EXPECTED,
        "all_equal": all_equal,
        "equality": equality,
        "timing": timing,
        "submission_modified": digest() != EXPECTED,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
