"""E1502: thread-count sweep for the current two-CTA n176 solve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1502_n176_solve_thread_sweep.json"
THREADS = (256, 320, 352, 384, 416, 448, 512, 640, 768)


def build(threads):
    name = f"e1502_solve176_t{threads}"
    source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 176;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 88;")
        .replace(sub._E107_SOLVE160_NAME, name)
        .replace("__launch_bounds__(384, 4)", f"__launch_bounds__({threads}, 1)")
        .replace("step < 24", "step < 23", 1)
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    source = source.replace(
        "local_eigen += 16", f"local_eigen += {2 * (threads // 32)}", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {threads: build(threads) for threads in THREADS}


@torch.no_grad()
def reduce(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data); values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data); diagonal = torch.empty_like(values); off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    torch.cuda.synchronize()
    return vectors, values, saved, diagonal, off, timers


@torch.no_grad()
def solve(work, threads):
    vectors, values, saved, diagonal, off, timers = work
    KERNELS[threads].launch(
        (vectors.shape[0] * 2, 1, 1), (threads, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return vectors, values


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    work = reduce(data)
    for threads in THREADS:
        for _ in range(4): solve(work, threads)
    torch.cuda.synchronize()
    samples = {threads: [] for threads in THREADS}
    for repeat in range(40):
        order = THREADS if not repeat & 1 else tuple(reversed(THREADS))
        for threads in order:
            samples[threads].append(elapsed(lambda threads=threads: solve(work, threads)))
    medians = {threads: statistics.median(values) for threads, values in samples.items()}
    checks = {}
    for threads in THREADS:
        solve(work, threads); torch.cuda.synchronize()
        vectors, values, saved, _, _, _ = work
        output = sub._tensor_wy_backtransform_saved_(vectors.clone(), saved)
        checks[str(threads)] = list(check_implementation(data, (output, values)))
    result = {
        "experiment": "E1502 n176 solve thread sweep",
        "submission_sha256": digest,
        "medians_ms": {str(key): value for key, value in medians.items()},
        "samples_ms": {str(key): value for key, value in samples.items()},
        "checks": checks,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
