"""Per-matrix-ready PDL overlap for the shared n192 exact leaf."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1017_n160_pdl_pipeline import add_reducer_protocol, add_solver_protocol
from research.e1015_n320_pdl_pipeline import launch_pdl
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1018_n192_pdl_pipeline_78da4b49.json"
REDUCE_NAME = "e1018_reduce192_block2_pdl_ready"
SOLVE_NAME = "e1018_solve192_pdl_ready"
ORIGINAL = sub._e842_direct_n192_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    reduce_source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=192,TRI=N*(N+1)/2,B=2;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(384,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<12?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=16,ROWS=24;")
    )
    reduce_source = add_reducer_protocol(reduce_source)
    solve_source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 192;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 96;")
        .replace(sub._E107_SOLVE160_NAME, SOLVE_NAME)
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
    )
    if solve_source.count("step < 24") != 1:
        raise RuntimeError("n192 solve step changed")
    solve_source = solve_source.replace("step < 24", "step < 23", 1)
    solve_source = sub._parallelize_n176_adjacent_mgs(solve_source)
    solve_source = add_solver_protocol(solve_source)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


@torch.no_grad()
def candidate(matrix):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty(matrix.shape[:-1], device=matrix.device)
    off = torch.empty_like(diagonal)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1), (384, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=sub._E842_REDUCE192_SHARED,
    )
    launch_pdl(
        SOLVE, (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        sub._E842_SOLVE192_SHARED,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e842_direct_n192_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e842_direct_n192_eigh = ORIGINAL


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    value = fn()
    end.record()
    end.synchronize()
    del value
    return float(begin.elapsed_time(end))


def paired(fn0, fn1, repeats=16):
    for fn in (fn0, fn1, fn1, fn0):
        value = fn(); del value
    rows = []
    for index in range(repeats):
        order = (("base", fn0), ("candidate", fn1))
        if index & 1:
            order = order[::-1]
        row = {name: elapsed(fn) for name, fn in order}
        rows.append(row)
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


def benchmark_parent(batch, n, cond, seed, case):
    data = generate_input(batch, n, cond, benchmark_input_seed(seed), case)
    result = paired(lambda: parent(data, False), lambda: parent(data, True), 12)
    output = parent(data, True)
    result["checker"] = list(check_implementation(data, output))
    return result


def leaf_case(batch):
    raw = torch.randn((batch, 192, 192), device="cuda")
    matrix = 0.5 * (raw + raw.mT)
    q0, l0 = ORIGINAL(matrix)
    q1, l1 = candidate(matrix)
    return {
        "q_max": float((q0 - q1).abs().amax()),
        "l_max": float((l0 - l1).abs().amax()),
        "timing": paired(lambda: ORIGINAL(matrix), lambda: candidate(matrix), 20),
    }


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    torch.manual_seed(1018)
    report = {
        "experiment": "E1018 n192 per-matrix-ready PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "leaf172": leaf_case(172),
        "leaf240": leaf_case(240),
        "mixed512": benchmark_parent(640, 512, 2, 770001, "mixed"),
        "nearrank1024": benchmark_parent(60, 1024, 0, 770005, "nearrank"),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
