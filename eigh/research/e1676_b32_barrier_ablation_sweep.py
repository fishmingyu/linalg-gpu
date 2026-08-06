"""E1676: isolate the six E1675 barrier removals one at a time."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "fe669bf9d951518e6ced2bcac1f1cb4b5c15386ab98d597c1f421d58e440b6ec"
OUTPUT = ROOT / "results/e1676_b32_barrier_ablation_sweep.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


TRANSFORMS = {
    "diagonal_end": (
        '''            }
            __syncthreads();

            if (block + 1 >= block_count) {''',
        '''            }

            if (block + 1 >= block_count) {''',
    ),
    "identity_tail": (
        '''                    }
                    __syncthreads();
                }
                if (diamond_first) {''',
        '''                    }
                }
                if (diamond_first) {''',
    ),
    "identity_prefence": (
        '''                if (diamond_first) {
                    __syncthreads();
                    __threadfence();''',
        '''                if (diamond_first) {
                    __threadfence();''',
    ),
    "identity_postatomic": (
        '''                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch + 1);
                    __syncthreads();
                }
                continue;''',
        '''                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch + 1);
                }
                continue;''',
    ),
    "cross_prefence": (
        '''            }
            __syncthreads();
            if (diamond_first) {
                __threadfence();''',
        '''            }
            if (diamond_first) {
                __threadfence();''',
    ),
    "cross_postatomic": (
        '''                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch + 1);
                __syncthreads();
            }
        }
        if (!diamond_first)''',
        '''                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch + 1);
            }
        }
        if (!diamond_first)''',
    ),
}


def candidate_source(label):
    name = f"e1676_b32_{label}"
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, name, 1
    )
    old, new = TRANSFORMS[label]
    if source.count(old) != 1:
        raise RuntimeError(f"E1676 {label} anchor changed: {source.count(old)}")
    return name, source.replace(old, new, 1)


@functools.cache
def kernel(label):
    name, source = candidate_source(label)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def chase(matrix, label=None):
    output = matrix
    reflectors = base.storage(matrix)
    (kernel(label) if label else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1), (output, matrix.shape[0])
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    reference = chase(band.clone())
    variants = {}
    for label in TRANSFORMS:
        trial = chase(band.clone(), label)
        torch.cuda.synchronize()
        equality = difference(reference, trial)
        timing = None
        if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
            timing = base.paired(
                lambda: chase(band.clone()),
                lambda label=label: chase(band.clone(), label),
                pairs=12,
            )
        variants[label] = {"equality": equality, "stage_ab": timing}
        print(label, variants[label], flush=True)
    result = {
        "experiment": "E1676 B32 barrier ablation sweep",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "variants": variants,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
