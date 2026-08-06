"""Per-matrix-ready PDL overlap for the LAPACK-even n128 leaf."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1017_n160_pdl_pipeline import add_reducer_protocol
from research.e1015_n320_pdl_pipeline import launch_pdl
from research.e1022_n96_pdl_pipeline import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1023_n128_pdl_pipeline_78da4b49.json"
REDUCE_NAME = "e1023_lapack_n128_reduce_pdl_ready"
SOLVE_NAME = "e1023_lapack_n128_solve_pdl_ready"
ORIGINAL = sub._e196_lapack_n128_leaf_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    reduce_source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=128,TRI=N*(N+1)/2,B=4;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(256,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<8?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=8,ROWS=32;")
    )
    reduce_source = add_reducer_protocol(reduce_source)
    solve_source = sub._e196_lapack_n128_solve_source().replace(
        sub._E196_N128_SOLVE_NAME, SOLVE_NAME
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
        raise RuntimeError("n128 solver entry changed")
    solve_source = solve_source.replace(anchor, wait, 1)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1), (256, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES,
    )
    launch_pdl(
        SOLVE, (batch, 1, 1), (256, 1, 1),
        (diagonal, off, vectors, values, timers), sub._N128_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(
        vectors, saved, factor_warps=2, block_cols=128
    ), values


@contextmanager
def patched(enabled):
    sub._e196_lapack_n128_leaf_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    torch.manual_seed(1023)
    raw = torch.randn((2560, 128, 128), device="cuda")
    leaves = 0.5 * (raw + raw.mT)
    q0, l0 = ORIGINAL(leaves)
    q1, l1 = candidate(leaves)
    data = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    parent_timing = paired(
        lambda: parent(data, False), lambda: parent(data, True), 12
    )
    parent_timing["checker"] = list(
        check_implementation(data, parent(data, True))
    )
    report = {
        "experiment": "E1023 n128 per-matrix-ready PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "leaf_diff": {
            "q_max": float((q0 - q1).abs().amax()),
            "l_max": float((l0 - l1).abs().amax()),
        },
        "leaf2560": paired(lambda: ORIGINAL(leaves), lambda: candidate(leaves), 20),
        "lapack_even512": parent_timing,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
