"""E1134: sweep warp ownership in the production rows32 tensor TRSM."""

import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "802cecc16ab1423bc4a6e106ce0e760c6664712ade4974b5f4cc0229056eb237"
OUTPUT = ROOT / "results/e1134_trsm256_rows32_warp_sweep.json"
WARPS = (8, 12, 16)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel(warps):
    name = f"e1134_right_trsm256_rows32_w{warps}"
    source = sub._E084_TENSOR_TRSM256_SOURCE.replace(
        "right_trsm256_wmma_tf32x1_w4", name, 1
    ).replace(
        "constexpr int WARPS = 4;", f"constexpr int WARPS = {warps};", 1
    ).replace(
        "__launch_bounds__(512, 1)",
        f"__launch_bounds__({warps * 32}, 1)",
        1,
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(matrix, lower, warps):
    batch, rows, _ = matrix.shape
    output = torch.empty_like(matrix)
    shared = (256 * 32 + warps * 3 * 256) * 4
    kernel(warps).launch(
        (batch, (rows + 31) // 32, 1), (warps * 32, 1, 1),
        (matrix, lower, output, batch, rows, 256, 0, 0, rows, 256, 0),
        shared_mem=shared,
    )
    return output


@torch.no_grad()
def baseline(matrix, lower):
    return sub._e084_trsm256_tensor_strided(
        matrix, lower, source_rows=matrix.shape[1], source_columns=256,
        row_offset=0, column_offset=0, rows=matrix.shape[1],
    )


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=24):
    for fn in (old, new, new, old):
        output = fn(); del output
    samples = {"base": [], "candidate": []}; savings = []
    for index in range(pairs):
        order = (("base", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn); samples[label].append(row[label])
        savings.append(row["base"] - row["candidate"])
    return {
        "base_median_ms": statistics.median(samples["base"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        16, 1024, 1, benchmark_input_seed(224466), "dense"
    )
    matrix = data[:, :, :256].contiguous()
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(old_precision)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lower = sub._e084_potrf256_strided(
        gram, scale, leading_dimension=256, row_offset=0,
        column_offset=0, ridge=1.0e-6,
    )
    reference = baseline(matrix, lower)
    screens = {}
    for warps in WARPS:
        trial = solve(matrix, lower, warps)
        timing = paired(
            lambda: baseline(matrix, lower),
            lambda warps=warps: solve(matrix, lower, warps),
        )
        screens[str(warps)] = {
            "bitwise": bool(torch.equal(reference, trial)),
            "max_abs": float((reference - trial).abs().amax()),
            "timing": timing,
        }
        print(warps, screens[str(warps)], flush=True)
    result = {
        "experiment": "E1134 TRSM256 rows32 warp sweep",
        "submission_sha256": EXPECTED,
        "screens": screens,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
