"""Sweep CTA width for the integrated n320 two-color MGS solve."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.bw458_n320_parallel_mgs import capture_leaf, matrix_for
from utils import clear_l2_cache


@functools.cache
def solve_kernel(threads: int):
    warps = threads // 32
    name = f"bw461_n320_parallel_mgs_t{threads}"
    source = sub._e147_solve320_source().replace(
        sub._E147_SOLVE320_NAME, name
    )
    source = source.replace(
        "__launch_bounds__(512, 1)",
        f"__launch_bounds__({threads}, 1)",
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS stride template changed")
    source = source.replace(
        "local_eigen += 16", f"local_eigen += {2 * warps}", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def leaf(matrix: torch.Tensor, threads: int):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 320), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    sub._e147_reduce320_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    solve_kernel(threads).launch(
        (batch * 2, 1, 1),
        (threads, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def timed(function, repeats=9):
    function()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main() -> None:
    parent = matrix_for()
    leaves = capture_leaf(parent)
    reference = sub.owned_eigh_n320(leaves)
    rows = []
    for threads in (256, 384, 512, 768, 1024):
        try:
            median, samples, output = timed(
                lambda threads=threads: leaf(leaves, threads)
            )
            rows.append(
                {
                    "threads": threads,
                    "warps": threads // 32,
                    "median_ms": median,
                    "samples_ms": samples,
                    "value_max_abs_diff": float(
                        (output[1] - reference[1]).abs().amax()
                    ),
                    "vector_abs_max_diff": float(
                        (output[0].abs() - reference[0].abs()).abs().amax()
                    ),
                }
            )
        except Exception as error:
            rows.append({"threads": threads, "error": repr(error)})
            torch.cuda.synchronize()
    result = {
        "device": torch.cuda.get_device_name(),
        "shape": list(leaves.shape),
        "rows": rows,
        "parent_checker": check_implementation(parent, sub.custom_kernel(parent)),
    }
    path = Path("results/bw461_n320_parallel_launch_sweep.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
