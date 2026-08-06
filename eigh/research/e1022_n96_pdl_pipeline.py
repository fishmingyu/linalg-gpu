"""Per-matrix-ready PDL overlap for the shared rankdef n96 exact leaf."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1017_n160_pdl_pipeline import add_reducer_protocol
from research.e1015_n320_pdl_pipeline import launch_pdl
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1022_n96_pdl_pipeline_78da4b49.json"
REDUCE_NAME = "e1022_rankdef_n96_reduce_pdl_ready"
SOLVE_NAME = "e1022_rankdef_n96_solve_pdl_ready"
ORIGINAL = sub._e204_rankdef_n96_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    reduce_source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=96,TRI=N*(N+1)/2,B=2;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(192,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<6?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=8,ROWS=24;")
    )
    reduce_source = add_reducer_protocol(reduce_source)
    solve_source = sub._e204_rankdef_n96_solve_source().replace(
        sub._E204_RANKDEF_N96_SOLVE_NAME, SOLVE_NAME
    )
    anchor = """  const int tid = threadIdx.x;
  constexpr int first_row = 0;"""
    wait = """  const int tid = threadIdx.x;
  if (tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  __syncthreads();
  constexpr int first_row = 0;"""
    if solve_source.count(anchor) != 1:
        raise RuntimeError("n96 solver entry changed")
    solve_source = solve_source.replace(anchor, wait, 1)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off = torch.empty_like(diagonal)
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1), (192, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E204_RANKDEF_N96_REDUCE_SHARED,
    )
    launch_pdl(
        SOLVE, (batch, 1, 1), (256, 1, 1),
        (diagonal, off, vectors, values, timers), sub._N96_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e204_rankdef_n96_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); value = fn(); end.record(); end.synchronize()
    del value
    return float(begin.elapsed_time(end))


def paired(fn0, fn1, repeats):
    for fn in (fn0, fn1, fn1, fn0):
        value = fn(); del value
    rows = []
    for index in range(repeats):
        order = (("base", fn0), ("candidate", fn1))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(fn) for name, fn in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "repeats": repeats,
    }


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def parent_case(batch, n, cond, seed, case):
    data = generate_input(batch, n, cond, benchmark_input_seed(seed), case)
    result = paired(lambda: parent(data, False), lambda: parent(data, True), 12)
    result["checker"] = list(check_implementation(data, parent(data, True)))
    return result


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    torch.manual_seed(1022)
    raw = torch.randn((2560, 96, 96), device="cuda")
    leaves = 0.5 * (raw + raw.mT)
    q0, l0 = ORIGINAL(leaves)
    q1, l1 = candidate(leaves)
    report = {
        "experiment": "E1022 n96 per-matrix-ready PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "leaf_diff": {
            "q_max": float((q0 - q1).abs().amax()),
            "l_max": float((l0 - l1).abs().amax()),
        },
        "leaf2560": paired(lambda: ORIGINAL(leaves), lambda: candidate(leaves), 20),
        "rankdef512": parent_case(640, 512, 0, 770003, "rankdef"),
        "dense1024": parent_case(60, 1024, 2, 75342, "dense"),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
