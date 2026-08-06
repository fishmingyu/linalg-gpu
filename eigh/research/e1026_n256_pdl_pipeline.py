"""Per-matrix-ready PDL overlap for the shared n256 leaf."""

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
OUTPUT = ROOT / "results/e1026_n256_pdl_pipeline_78da4b49.json"
REDUCE_NAME = "e1026_n256_reduce_pdl_ready"
SOLVE_NAME = "e1026_n256_solve26_pdl_ready"
ORIGINAL = sub._e208_dense1024_leaf_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    reduce_source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=256,TRI=N*(N+1)/2,B=4;",
        )
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(1024,1)")
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        .replace("float total=tid<24?scratch[tid]:0.f;", "float total=tid<32?scratch[tid]:0.f;")
        .replace("total=tid<24?scratch[tid]:0.f;", "total=tid<32?scratch[tid]:0.f;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=16,ROWS=64;")
    )
    reduce_source = add_reducer_protocol(reduce_source)
    solve_source = sub._e208_solve256_source().replace(
        sub._E208_SOLVE256_NAME, SOLVE_NAME
    )
    signature = """    float* __restrict__ values,
    float* __restrict__ left_workspace) {"""
    signature_pdl = """    float* __restrict__ values,
    float* __restrict__ left_workspace,
    unsigned long long* __restrict__ timers) {"""
    if solve_source.count(signature) != 1:
        raise RuntimeError("n256 solve signature changed")
    solve_source = solve_source.replace(signature, signature_pdl, 1)
    anchor = """    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;"""
    wait = """    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    if (eigen == 0) {
        volatile unsigned long long* ready = timers + batch * 5 + 4;
        while (*ready == 0ULL) __nanosleep(64);
    }
    __syncthreads();"""
    if solve_source.count(anchor) != 1:
        raise RuntimeError("n256 solve entry changed")
    solve_source = solve_source.replace(anchor, wait, 1)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


@torch.no_grad()
def candidate(leaves, final_newton=True):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, 256), device=leaves.device)
    off = torch.empty_like(diagonal)
    timers = torch.zeros((batch, 5), device=leaves.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1), (1024, 1, 1),
        (leaves, saved, diagonal, off, timers),
        shared_mem=sub._E208_REDUCE256_SHARED_BYTES,
    )
    vectors = torch.empty_like(leaves)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(leaves)
    launch_pdl(
        SOLVE, (batch, 1, 1), (256, 1, 1),
        (diagonal, off, vectors, values, workspace, timers), 0,
    )
    vectors = sub.repair_twisted256_adjacent(
        vectors, values, gap_threshold=1.0e-4
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if final_newton:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    return values, vectors


@contextmanager
def patched(enabled):
    sub._e208_dense1024_leaf_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e208_dense1024_leaf_eigh = ORIGINAL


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
    torch.manual_seed(1026)
    raw = torch.randn((240, 256, 256), device="cuda")
    leaves = 0.5 * (raw + raw.mT)
    v0, q0 = ORIGINAL(leaves)
    v1, q1 = candidate(leaves)
    report = {
        "experiment": "E1026 n256 per-matrix-ready PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "leaf_diff": {
            "q_max": float((q0 - q1).abs().amax()),
            "l_max": float((v0 - v1).abs().amax()),
        },
        "leaf240": paired(lambda: ORIGINAL(leaves), lambda: candidate(leaves), 20),
        "mixed1024": parent_case(60, 1024, 2, 770002, "mixed"),
        "dense2048": parent_case(8, 2048, 1, 224466, "dense"),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
