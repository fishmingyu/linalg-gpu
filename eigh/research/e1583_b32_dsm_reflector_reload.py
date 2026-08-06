"""E1583: reload rank0-produced B32 reflectors through DSM after the barrier."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e929_mixed1024_wavefront_b32 as route
from research.e1582_b32_flag_equivalent_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1583_b32_dsm_reflector_reload.json"
NAME = "e1583_b32_dsm_reflector_reload"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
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
            __syncthreads();
"""
    new = """            cluster.sync();
            float* vectors0 = cluster.map_shared_rank(&vectors[0][0], 0);
            for (int index = tid; index < block_count * storage_band;
                 index += blockDim.x) {
                const int block = index / storage_band;
                const int item = index - block * storage_band;
                vectors[block][item] = vectors0[index];
            }
            __syncthreads();
"""
    if source.count(old) != 1:
        raise RuntimeError(f"reload anchor count {source.count(old)}")
    return source.replace(old, new, 1)


@functools.cache
def main_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix):
    batch = matrix.shape[0]
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    main_kernel().launch((batch * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    sub._e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = route.matrix_for()
    band = route.common_band(data)
    reference = ORIGINAL(band)
    trial = candidate(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
    }

    def parent(enabled):
        with patched(enabled):
            return sub.custom_kernel(data)

    output = parent(True)
    checker = list(check_implementation(data, output))
    stage = None
    parent_timing = None
    if equality["matrix"] and equality["reflectors"] and checker[0]:
        stage = paired(lambda: ORIGINAL(band), lambda: candidate(band), 24)
        if stage["paired_saving_median_ms"] >= 0.10:
            parent_timing = paired(lambda: parent(False), lambda: parent(True), 24)
    result = {
        "experiment": "E1583 B32 DSM reflector reload",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "band_shape": list(band.shape),
        "equality": equality,
        "checker": checker,
        "stage": stage,
        "parent": parent_timing,
        "decision": (
            "CONTINUE_ROBUSTNESS" if parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.10
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
