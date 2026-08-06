"""Compile and launch the E1494 t768 kernel with NVRTC line information."""

from __future__ import annotations

from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


def lineinfo_compile(source, name):
    arch = sub._fast_detect_arch()
    options = [
        f"--gpu-architecture={arch}",
        "-std=c++17",
        "-default-device",
        "--use_fast_math",
        "--generate-line-info",
    ]
    for directory in sub._fast_cuda_include_dirs():
        options.append(f"-I{directory}")
    return sub._fast_nvrtc_compile_ctypes(source, name, options)


sub._fast_nvrtc_compile = lineinfo_compile
from research import e1494_n176_dense_thread_sweep as candidate


@torch.no_grad()
def main():
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    work = candidate.allocate(data)
    candidate.launch(data, 768, work)
    torch.cuda.synchronize()
    candidate.launch(data, 768, work)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
