"""E1514: fill the 28-SM B32-main residency hole with clustered1024 work.

The exact31 lower-main launch has 124 one-CTA-per-SM blocks on 152 SMs.
Signal PDL at CTA entry, launch a tiny dependent gate, and run the independent
clustered4 specialist before mirror/tail.  This uses only the default queue;
the B32 arithmetic is source-identical apart from the programmatic signal.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1514_mixed1024_chase_clustered_pdl.json"
SIGNAL_NAME = "e1514_b32_lower_main_signal"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_signal_main():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, SIGNAL_NAME, 1
    )
    anchor = "    const int batch = blockIdx.x / 4;\n"
    replacement = anchor + '    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;":::);\n'
    if source.count(anchor) != 1:
        raise RuntimeError("B32 main batch anchor changed")
    source = source.replace(anchor, replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, SIGNAL_NAME), SIGNAL_NAME)


SIGNAL_MAIN = build_signal_main()


@triton.jit
def pdl_gate(value):
    item = tl.load(value)
    tl.store(value, item)


@torch.no_grad()
def route_groups(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    batch = data.shape[0]
    route = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts = torch.empty((4,), device=data.device, dtype=torch.int32)
    sub._e1240_mixed1024_route_ids_kernel[(1,)](
        stats,
        repeated,
        route,
        counts,
        batch=batch,
        STATS_STRIDE=stats.stride(0),
        BLOCK=triton.next_power_of_2(batch),
        num_warps=4,
        num_stages=1,
    )
    host_counts = [int(value) for value in counts.cpu().tolist()]
    _, order = torch.sort(route)
    packed = data.index_select(0, order)
    starts = [0]
    for count in host_counts:
        starts.append(starts[-1] + count)
    clustered = packed[starts[2]:starts[3]].contiguous()
    exact = packed[starts[3]:starts[4]].contiguous()
    return clustered, exact, host_counts


@torch.no_grad()
def make_band(exact):
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    band_input = exact[native].contiguous()
    if dense.shape[0]:
        reduced, _ = sub.dense_to_band32(
            dense,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
            cluster_gram=True,
        )
    else:
        reduced = dense
    return torch.cat((reduced, band_input), dim=0)


def launch_main(band, output, reflectors, signal):
    kernel = SIGNAL_MAIN if signal else sub._e1208_b32_main_kernel()
    kernel.launch(
        (band.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )


def launch_mirror_tail(output, reflectors):
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (output.shape[0], tiles, tiles), (32, 8, 1), (output, output.shape[0])
    )
    sub._e1208_b32_tail_kernel().launch(
        (output.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )


@torch.no_grad()
def stage(band, clustered, gate, overlap):
    output = band.clone()
    reflectors = torch.empty(
        (band.shape[0], 1024, 32, 64), device=band.device, dtype=torch.float32
    )
    launch_main(band, output, reflectors, overlap)
    if overlap:
        pdl_gate[(1,)](gate, num_warps=1, num_stages=1, launch_pdl=True)
        clustered_output = sub._e549_clustered1024(clustered)
        launch_mirror_tail(output, reflectors)
    else:
        launch_mirror_tail(output, reflectors)
        clustered_output = sub._e549_clustered1024(clustered)
    return (output, reflectors), clustered_output


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs=24):
    for function in (base, candidate, candidate, base):
        function()
    samples = {"base": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        savings.append(row["base"] - row["candidate"])
    return {
        "base_median_ms": statistics.median(samples["base"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError((current, default))
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    clustered, exact, counts = route_groups(data)
    band = make_band(exact)
    gate = torch.zeros((), device=data.device)
    base = stage(band, clustered, gate, False)
    candidate = stage(band, clustered, gate, True)
    torch.cuda.synchronize()
    differences = [
        float((left - right).abs().amax())
        for left_group, right_group in zip(base, candidate)
        for left, right in zip(left_group, right_group)
    ]
    clustered_check = check_implementation(clustered, candidate[1])
    timing = paired(
        lambda: stage(band, clustered, gate, False),
        lambda: stage(band, clustered, gate, True),
        24,
    )
    result = {
        "experiment": "E1514 mixed1024 B32-main/clustered PDL overlap",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "counts": counts,
        "band_shape": list(band.shape),
        "clustered_shape": list(clustered.shape),
        "max_differences": differences,
        "clustered_checker": list(clustered_check),
        "timing": timing,
        "decision": "CONTINUE_PARENT" if (
            max(differences) == 0.0
            and clustered_check[0]
            and timing["paired_saving_median_ms"] >= 0.30
            and timing["wins"] >= 18
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
