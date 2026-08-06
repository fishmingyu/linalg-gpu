"""Test default-queue PDL overlap of the exact B32 chase and repeated route."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1b004468da94bcc117a448388f40af1017acb536b80117650313c7b7967b8e1c"
OUTPUT = ROOT / "results/e1034_mixed1024_cross_route_pdl_stage_1b004468.json"
SIGNAL_NAME = "e1034_band32_n1024_cluster4_signal"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def production_chase_source():
    holder = {}
    original_compile = sub._fast_nvrtc_compile

    class Captured(Exception):
        pass

    def capture(source, name):
        if name != sub._E549_BAND32_N1024_CLUSTER4_NAME:
            raise RuntimeError(f"unexpected compile: {name}")
        holder["source"] = source
        raise Captured

    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel()
    except Captured:
        pass
    finally:
        sub._fast_nvrtc_compile = original_compile
    return holder["source"]


def build_signal_kernel():
    source = production_chase_source().replace(
        sub._E549_BAND32_N1024_CLUSTER4_NAME, SIGNAL_NAME, 1
    )
    anchor = """    const int batch = blockIdx.x / 4;
    const long long matrix_base"""
    signal = """    const int batch = blockIdx.x / 4;
    if (tid == 0)
        asm volatile("griddepcontrol.launch_dependents;":::);
    const long long matrix_base"""
    if source.count(anchor) != 1:
        raise RuntimeError("B32 entry template changed")
    source = source.replace(anchor, signal, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, SIGNAL_NAME), SIGNAL_NAME)


SIGNAL = build_signal_kernel()


@triton.jit
def _pdl_gate(value):
    item = tl.load(value)
    tl.store(value, item)


def packed_inputs(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    route = repeated.to(torch.int32) + 2 * clustered.to(torch.int32) + 3 * exact.to(torch.int32)
    counts = [int(value) for value in torch.bincount(route, minlength=4).cpu().tolist()]
    _, order = torch.sort(route)
    packed = data.index_select(0, order)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    return packed[starts[1]:starts[2]], packed[starts[3]:starts[4]], counts


def common_band(exact):
    native = sub._e549_native_band32_mask(exact)
    dense_input = exact[~native].contiguous()
    band_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense_input,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
        cluster_gram=True,
    )
    return torch.cat((reduced, band_input), dim=0)


def launch_chase(band, signal):
    output = band.clone()
    reflectors = torch.empty(
        (band.shape[0], 1024, 32, 64), device=band.device, dtype=torch.float32
    )
    kernel = SIGNAL if signal else sub._e549_band32_n1024_cluster4_kernel()
    kernel.launch(
        (band.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def stage(band, repeated, gate, overlap):
    chased = launch_chase(band, overlap)
    if overlap:
        _pdl_gate[(1,)](gate, num_warps=1, num_stages=1, launch_pdl=True)
    repeated_output = sub.mixed_repeated_krylov_eigh(repeated, seed_width=112)
    return chased, repeated_output


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, repeats=24):
    for fn in (base, candidate, candidate, base):
        fn()
    rows = []
    for index in range(repeats):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(fn) for name, fn in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
    }


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError(f"source drift: {source_hash()}")
    torch.set_grad_enabled(False)
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    repeated, exact, counts = packed_inputs(data)
    band = common_band(exact)
    gate = torch.zeros((), device=data.device)
    base = stage(band, repeated, gate, False)
    candidate = stage(band, repeated, gate, True)
    torch.cuda.synchronize()
    report = {
        "experiment": "E1034 mixed1024 B32/repeated cross-route PDL stage",
        "submission_sha256": EXPECTED,
        "counts": counts,
        "band_shape": list(band.shape),
        "max_differences": [
            float((left - right).abs().amax())
            for left_group, right_group in zip(base, candidate)
            for left, right in zip(left_group, right_group)
        ],
        "timing": paired(
            lambda: stage(band, repeated, gate, False),
            lambda: stage(band, repeated, gate, True),
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
