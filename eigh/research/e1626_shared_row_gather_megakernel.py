"""E1626: coalesced global I/O via a persistent shared-row gather CTA."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1aef26cd4c7074b826dc190d4181ce929b6ec10f9e37edad1b9ad80f28957db1"
OUTPUT = ROOT / "results/e1626_shared_row_gather_megakernel.json"
NAME = "e1626_shared_row_gather_n2048"
SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(1024, 1)
void e1626_shared_row_gather_n2048(
    const float* __restrict__ source,
    const long long* __restrict__ order,
    float* __restrict__ output,
    int batch, int n, int row_groups) {
  const int matrix = blockIdx.x / row_groups;
  const int group = blockIdx.x - matrix * row_groups;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  __shared__ float row_buffer[2048];
  __shared__ int order_buffer[2048];
  const long long order_base = (long long)matrix * n;
  for (int column = tid; column < n; column += blockDim.x)
    order_buffer[column] = (int)order[order_base + column];
  __syncthreads();
  const long long matrix_base = (long long)matrix * n * n;
  for (int row = group; row < n; row += row_groups) {
    const long long row_base = matrix_base + (long long)row * n;
    for (int column = tid; column < n; column += blockDim.x)
      row_buffer[column] = source[row_base + column];
    __syncthreads();
    for (int column = tid; column < n; column += blockDim.x)
      output[row_base + column] = row_buffer[order_buffer[column]];
    __syncthreads();
  }
}
'''


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def shared_gather(source, order, groups, threads):
    batch, n, _ = source.shape
    output = torch.empty_like(source)
    kernel().launch((batch * groups, 1, 1), (threads, 1, 1),
                    (source, order, output, batch, n, groups))
    return output


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def compare(source, order, groups, threads, pairs=40):
    batch, n, _ = source.shape
    functions = {
        "triton": lambda: sub._e160_gather_columns(source, order),
        "shared": lambda: shared_gather(source, order, groups, threads),
    }
    outputs = {name: function() for name, function in functions.items()}
    bitwise = bool(torch.equal(outputs["triton"], outputs["shared"])); del outputs
    torch.cuda.synchronize(); samples = {name: [] for name in functions}; savings = []
    for index in range(pairs):
        sequence = tuple(functions) if index % 2 == 0 else tuple(reversed(functions)); row = {}
        for name in sequence:
            row[name] = elapsed(functions[name]); samples[name].append(row[name])
        savings.append(row["triton"] - row["shared"])
    return {"batch": batch, "n": n, "groups": groups, "threads": threads,
            "bitwise": bitwise,
            "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    rows = []; generator = torch.Generator(device="cuda").manual_seed(1626)
    geometries = ((640, 384), (60, 768), (32, 512), (16, 1024), (8, 2048))
    for batch, n in geometries:
        source = torch.randn((batch, n, n), device="cuda", generator=generator)
        order = torch.argsort(torch.randn((batch, n), device="cuda", generator=generator), dim=1)
        configs = ((4, 512), (8, 512), (16, 512), (32, 512)) if n < 2048 else ((16, 512), (32, 512), (64, 512), (128, 512))
        for groups, threads in configs:
            row = compare(source, order, groups, threads); rows.append(row); print(row, flush=True)
        del source, order
    result = {"experiment": "E1626 shared-row gather megakernel", "submission_sha256": digest,
              "rows": rows, "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(OUTPUT, flush=True)


if __name__ == "__main__": main()
