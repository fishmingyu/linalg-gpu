"""E1132: use x1's lower shared footprint to sweep wider POTRF CTAs."""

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
OUTPUT = ROOT / "results/e1132_potrf256_x1_warp_sweep.json"
WARPS = (16, 20, 24, 28, 31)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source(warps):
    old = sub._DENSE2048_POTRF256_X1_NAME
    name = f"e1132_dense2048_potrf256_tf32x1_w{warps}"
    code = sub._dense2048_potrf256_x1_source().replace(old, name, 1)
    code = code.replace(
        "constexpr int WARPS = 19;", f"constexpr int WARPS = {warps};", 1
    ).replace(
        "__launch_bounds__(608, 1)",
        f"__launch_bounds__({warps * 32}, 1)",
        1,
    )
    return code, name


@functools.cache
def kernel(warps):
    code, name = source(warps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(code, name), name)


@torch.no_grad()
def potrf(matrix, scale, warps):
    output = torch.empty(
        (matrix.shape[0], 256, 256), device=matrix.device, dtype=matrix.dtype
    )
    shared = (256 * 257 // 2 + 8 + warps * 3 * 256) * 4
    kernel(warps).launch(
        (matrix.shape[0], 1, 1),
        (warps * 32, 1, 1),
        (matrix, scale, output, matrix.shape[0], 256, 0, 0, 1.0e-6),
        shared_mem=shared,
    )
    return output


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
        32, 512, 1, benchmark_input_seed(224466), "dense"
    )
    rhs = data[:, :, :256].contiguous()
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = rhs.mT @ rhs
    torch.set_float32_matmul_precision(old_precision)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    reference = sub._dense2048_potrf256_x1(
        gram, scale, leading_dimension=256, row_offset=0,
        column_offset=0, ridge=1.0e-6,
    )
    screens = {}
    for warps in WARPS:
        trial = potrf(gram, scale, warps)
        timing = paired(
            lambda: sub._dense2048_potrf256_x1(
                gram, scale, leading_dimension=256, row_offset=0,
                column_offset=0, ridge=1.0e-6,
            ),
            lambda warps=warps: potrf(gram, scale, warps),
        )
        screens[str(warps)] = {
            "bitwise": bool(torch.equal(reference, trial)),
            "max_abs": float((reference - trial).abs().amax()),
            "timing": timing,
        }
        print(warps, screens[str(warps)], flush=True)
    result = {
        "experiment": "E1132 POTRF256 x1 wider-warp sweep",
        "submission_sha256": EXPECTED,
        "screens": screens,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
