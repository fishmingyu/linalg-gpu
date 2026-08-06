"""Overlap independent mixed512 band chase and n320 reduce/solve on one queue."""

from contextlib import contextmanager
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
EXPECTED = "d51ef4b58db2de2e3abf71a300e2f76145f15d323a8eee38d010ca0b915cfaff"
OUTPUT = ROOT / "results/e1030_mixed512_cross_route_pdl_stage_d51ef4b5.json"
BAND_NAME = "e1030_band32_n512_cluster8_signal"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_band_kernel():
    source = sub._e214_n512_cluster8_source().replace(
        sub._E214_N512_CLUSTER8_NAME, BAND_NAME
    )
    anchor = """    const int batch = blockIdx.x >> 3;
    const long long matrix_base"""
    signal = """    const int batch = blockIdx.x >> 3;
    if (tid == 0)
        asm volatile("griddepcontrol.launch_dependents;":::);
    const long long matrix_base"""
    if source.count(anchor) != 1:
        raise RuntimeError("band entry changed")
    source = source.replace(anchor, signal, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, BAND_NAME), BAND_NAME)


BAND = build_band_kernel()


@contextmanager
def capture_assets(holder):
    original_band = sub._e214_band32_to_tridiagonal_n512
    original_n320 = sub.owned_eigh_n320

    def band(matrix):
        if "band" not in holder:
            holder["band"] = matrix.detach().clone()
        return original_band(matrix)

    def n320(matrix):
        if "n320" not in holder:
            holder["n320"] = matrix.detach().clone()
        return original_n320(matrix)

    sub._e214_band32_to_tridiagonal_n512 = band
    sub.owned_eigh_n320 = n320
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original_band
        sub.owned_eigh_n320 = original_n320


def workspaces(band, n320):
    band_output = band.clone()
    reflectors = torch.empty(
        (band.shape[0], 512, 16, 64), device=band.device
    )
    batch = n320.shape[0]
    saved = torch.empty_like(n320)
    diagonal = torch.empty((batch, 320), device=n320.device)
    off = torch.empty_like(diagonal)
    vectors = torch.empty_like(n320)
    values = torch.empty_like(diagonal)
    timers = torch.zeros((batch, 5), device=n320.device, dtype=torch.int64)
    return band_output, reflectors, saved, diagonal, off, vectors, values, timers


@torch.no_grad()
def stage(band, n320, overlap):
    band_output, reflectors, saved, diagonal, off, vectors, values, timers = workspaces(
        band, n320
    )
    BAND.launch(
        (band.shape[0] * 8, 1, 1), (512, 1, 1),
        (band_output, reflectors),
    )
    launch = sub._e147_reduce320_kernel().launch_pdl if overlap else sub._e147_reduce320_kernel().launch
    launch(
        (n320.shape[0], 1, 1), (1024, 1, 1),
        (n320, saved, diagonal, off, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    launch = sub._e147_solve320_kernel().launch_pdl if overlap else sub._e147_solve320_kernel().launch
    launch(
        (n320.shape[0] * 2, 1, 1), (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return band_output, reflectors, saved, diagonal, off, vectors, values


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record(); value = fn(); end.record(); end.synchronize()
    del value
    return float(begin.elapsed_time(end))


def paired(a, b, repeats=30):
    for fn in (a, b, b, a):
        value = fn(); del value
    rows = []
    for index in range(repeats):
        order = (("serial", a), ("overlap", b))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(fn) for name, fn in order})
    savings = [row["serial"] - row["overlap"] for row in rows]
    return {
        "serial_median_ms": statistics.median(row["serial"] for row in rows),
        "overlap_median_ms": statistics.median(row["overlap"] for row in rows),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
    }


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    holder = {}
    with capture_assets(holder):
        sub.custom_kernel(data)
    band, n320 = holder["band"], holder["n320"]
    serial = stage(band, n320, False)
    overlap = stage(band, n320, True)
    torch.cuda.synchronize()
    differences = [float((a - b).abs().amax()) for a, b in zip(serial, overlap)]
    report = {
        "experiment": "E1030 mixed512 cross-route PDL stage",
        "submission_sha256": EXPECTED,
        "shapes": {"band": list(band.shape), "n320": list(n320.shape)},
        "max_differences": differences,
        "timing": paired(
            lambda: stage(band, n320, False),
            lambda: stage(band, n320, True),
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
