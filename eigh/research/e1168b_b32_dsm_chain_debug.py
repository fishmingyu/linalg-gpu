"""E1168b: compare assembled DSM chain tiles with their global counterparts."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route
from research import e1168_b32_distributed_chain_dsm as experiment


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = experiment.EXPECTED
OUTPUT = ROOT / "results/e1168b_b32_dsm_chain_debug.json"
NAME = "e1168b_b32_dsm_chain_debug"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = experiment.candidate_source().replace(experiment.NAME, NAME, 1)
    signature = r'''    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {'''
    signature_new = r'''    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    float* __restrict__ debug
) {'''
    if text.count(signature) != 1:
        raise RuntimeError(f"signature anchor {text.count(signature)}")
    text = text.replace(signature, signature_new, 1)
    consume = r'''                    dot += remote_chain[row * 32 + j] * h_column;'''
    compare = r'''                    const float dsm_value =
                        remote_chain[row * 32 + j];
                    const float global_value = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + previous_start + j];
                    if (batch == 0) {
                        const float error = fabsf(dsm_value - global_value);
                        const int category = row < 31
                            ? (j < 31 ? 0 : 1)
                            : (j < 31 ? 2 : 3);
                        atomicMax((int*)&debug[
                                      (output_column * 32 + block) * 4
                                      + category],
                                  __float_as_int(error));
                    }
                    dot += global_value * h_column;'''
    if text.count(consume) != 1:
        raise RuntimeError(f"consume anchor {text.count(consume)}")
    return text.replace(consume, compare, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    debug = torch.zeros((1024, 32, 4), device=matrix.device)
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors, debug),
    )
    return output, reflectors, debug


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    baseline = experiment.ORIGINAL(band)
    output, reflectors, debug = chase(band)
    block_max = debug.amax(dim=2)
    nonzero = torch.nonzero(block_max > 0.0, as_tuple=False)
    first = None
    if nonzero.numel():
        column, block = nonzero[0].tolist()
        first = {
            "column": column,
            "block": block,
            "max_abs": float(block_max[column, block]),
            "categories": debug[column, block].cpu().tolist(),
        }
    flat = block_max.flatten()
    values, indices = flat.topk(16)
    largest = [
        {
            "column": int(index // 32),
            "block": int(index % 32),
            "max_abs": float(value),
        }
        for value, index in zip(values.cpu(), indices.cpu())
        if value > 0
    ]
    result = {
        "experiment": "E1168b DSM/global chain tile comparison",
        "submission_sha256": EXPECTED,
        "matrix_bitwise_using_global": bool(torch.equal(baseline[0], output)),
        "reflectors_bitwise_using_global": bool(
            torch.equal(baseline[1], reflectors)
        ),
        "mismatching_column_blocks": int(nonzero.shape[0]),
        "first_mismatch": first,
        "largest": largest,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
