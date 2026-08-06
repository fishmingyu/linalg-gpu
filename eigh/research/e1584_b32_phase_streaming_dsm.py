"""E1584: stream rank0 B32 reflectors into each update phase through DSM."""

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
OUTPUT = ROOT / "results/e1584_b32_phase_streaming_dsm.json"
NAME = "e1584_b32_phase_streaming_dsm"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    declaration = """    __shared__ volatile int ready[32];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;
    cluster.sync();
"""
    replacement = """    __shared__ volatile int ready[32];
    __shared__ volatile int produced[32];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    volatile int* produced0 = (volatile int*)cluster.map_shared_rank(
        (int*)produced, 0);
    float* vectors0 = cluster.map_shared_rank(&vectors[0][0], 0);
    if (tid < 32) {
        ready[tid] = 0;
        produced[tid] = 0;
    }
    cluster.sync();
"""
    if source.count(declaration) != 1:
        raise RuntimeError("shared publication anchor changed")
    source = source.replace(declaration, replacement, 1)

    begin = source.index("        } else {\n            if (rank == 0) {")
    end = source.index("\n        // Only rank 0 owns the prefix row/column.", begin)
    producer = source[begin:end]
    barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    first_publish = """        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
        if (tid == 0) atomicExch((int*)&produced0[0], epoch + 1);
"""
    if producer.count(barrier) != 4:
        raise RuntimeError(f"producer barrier count {producer.count(barrier)}")
    producer = producer.replace(barrier, first_publish, 1)
    tail = """            }
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
        }

            }
            cluster.sync();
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
        }
"""
    tail_new = """            }
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (tid == 0)
                atomicExch((int*)&produced0[block], epoch + 1);
        }

            }
        }
"""
    if producer.count(tail) != 1:
        raise RuntimeError("producer tail anchor changed")
    producer = producer.replace(tail, tail_new, 1)
    source = source[:begin] + producer + source[end:]

    phase_start = source.index("        for (int phase = 0; phase < 6; ++phase)")
    anchor = """            const int support_start = first_support + block * bandwidth;
            const int length = min(bandwidth, n - support_start);

            {
"""
    location = source.find(anchor, phase_start)
    if location < 0 or source.find(anchor, location + 1) >= 0:
        raise RuntimeError("phase staging anchor changed")
    streamed = """            const int support_start = first_support + block * bandwidth;
            const int length = min(bandwidth, n - support_start);

            if (diamond_second) {
                const bool load_next = block + 1 < block_count
                    && (strided || !quad || subgroup == 3);
                const int required = load_next ? block + 1 : block;
                if (local_warp == 0 && lane == 0) {
                    while (atomicAdd((int*)&produced0[required], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                __syncthreads();
                for (int item = local_warp * 32 + lane;
                     item < storage_band;
                     item += local_warps * 32) {
                    vectors[block][item] =
                        vectors0[block * storage_band + item];
                    if (load_next)
                        vectors[block + 1][item] =
                            vectors0[(block + 1) * storage_band + item];
                }
                __syncthreads();
            }

            {
"""
    source = source[:location] + source[location:].replace(anchor, streamed, 1)
    return source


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
        "matrix_finite": bool(torch.isfinite(trial[0]).all()),
        "reflectors_finite": bool(torch.isfinite(trial[1]).all()),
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
        if stage["paired_saving_median_ms"] >= 0.20:
            parent_timing = paired(lambda: parent(False), lambda: parent(True), 24)
    result = {
        "experiment": "E1584 B32 phase-streaming DSM",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "band_shape": list(band.shape),
        "equality": equality,
        "checker": checker,
        "stage": stage,
        "parent": parent_timing,
        "decision": (
            "CONTINUE_ROBUSTNESS" if parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.20
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
