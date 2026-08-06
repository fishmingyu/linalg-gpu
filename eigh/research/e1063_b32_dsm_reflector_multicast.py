"""E1063: multicast freshly produced B32 reflectors from rank-0 DSM."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1057_b32_publish_barrier as assets
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
NAME = "e1063_b32_continuous_dsm_reflector_multicast"
OUTPUT = ROOT / "results/e1063_b32_dsm_reflector_multicast.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def candidate_source():
    source, old_name = assets.production_source()
    source = source.replace(old_name, NAME, 1)
    old = """            cluster.sync();
            for (int index = tid; index < block_count * storage_band;
                 index += blockDim.x) {
                const int block = index / storage_band;
                const int item = index - block * storage_band;
                vectors[block][item] = reflectors[
                    reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band + item];
            }
            __syncthreads();"""
    new = """            cluster.sync();
            float* producer_vectors = cluster.map_shared_rank(
                &vectors[0][0], 0);
            for (int index = tid; index < block_count * storage_band;
                 index += blockDim.x) {
                vectors[0][index] = producer_vectors[index];
            }
            __syncthreads();"""
    if source.count(old) != 1:
        raise RuntimeError("reflector reload anchor changed")
    return source.replace(old, new, 1)


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    matrix = assets.matrix_for()
    band = route.common_band(matrix)
    old = ORIGINAL(band)
    new = chase(band)
    equality = {
        "matrix": bool(torch.equal(old[0], new[0])),
        "reflectors": bool(torch.equal(old[1], new[1])),
        "matrix_max_abs": float((old[0] - new[0]).abs().amax()),
        "reflectors_max_abs": float((old[1] - new[1]).abs().amax()),
    }
    timing = assets.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    result = {
        "experiment": "E1063 B32 DSM reflector multicast",
        "submission_sha256": digest,
        "equality": equality,
        "timing": timing,
        "decision": (
            "PROMOTE" if equality["matrix"] and equality["reflectors"]
            and timing["paired_saving_median_ms"] >= 0.05 else "NO_GO"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
