"""E1106: establish generic-store to cp.async visibility in the n512 chain."""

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
OUTPUT = ROOT / "results/e1106_n512_chain_proxy_fence.json"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source_for(name: str, thread_fence: bool) -> str:
    source = chain.candidate_source().replace(chain.NAME, name)
    anchor = "        cluster.sync();"
    if source.count(anchor) != 1:
        raise RuntimeError(f"cluster fence anchor count {source.count(anchor)}")
    before = "        __threadfence();\n" if thread_fence else ""
    after = '\n        asm volatile("fence.proxy.async.global;" ::: "memory");'
    return source.replace(anchor, before + anchor + after, 1)


@functools.cache
def kernel(thread_fence: bool):
    name = "e1106_n512_chain_proxy_full" if thread_fence else "e1106_n512_chain_proxy"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source_for(name, thread_fence), name), name
    )


@torch.no_grad()
def chase(matrix, thread_fence: bool):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64), device=matrix.device
    )
    kernel(thread_fence).launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def repeated_equality(matrix, reference, thread_fence: bool, repeats: int):
    rows = []
    for _ in range(repeats):
        trial = chase(matrix, thread_fence)[0]
        difference = (reference - trial).abs()
        rows.append(
            {
                "equal": bool(torch.equal(reference, trial)),
                "differences": int((difference != 0).sum()),
                "max_abs": float(torch.nan_to_num(difference).amax()),
            }
        )
    return rows


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    band = capture_band(data)
    reference = sub._e214_band32_to_tridiagonal_n512(band)[0]
    result = {
        "experiment": "E1106 n512 cp.async proxy visibility",
        "submission_sha256": EXPECTED,
        "variants": {},
    }
    for thread_fence in (False, True):
        label = "proxy_only" if not thread_fence else "thread_and_proxy"
        equality = repeated_equality(band, reference, thread_fence, 32)
        all_equal = all(row["equal"] for row in equality)
        timing = None
        if all_equal:
            timing = paired(
                lambda: sub._e214_band32_to_tridiagonal_n512(band),
                lambda f=thread_fence: chase(band, f),
                24,
            )
        result["variants"][label] = {
            "all_equal": all_equal,
            "equality": equality,
            "timing": timing,
        }
        print(label, all_equal, timing, flush=True)
    result["submission_modified"] = digest() != EXPECTED
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
