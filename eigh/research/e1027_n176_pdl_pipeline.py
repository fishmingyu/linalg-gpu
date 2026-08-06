"""Per-matrix-ready PDL overlap for the guarded n176 fast path."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1017_n160_pdl_pipeline import add_reducer_protocol, add_solver_protocol
from research.e1015_n320_pdl_pipeline import launch_pdl
from research.e1022_n96_pdl_pipeline import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1027_n176_pdl_pipeline_78da4b49.json"
REDUCE_NAME = "e1027_n176_reduce_pdl_ready"
SOLVE_NAME = "e1027_n176_solve23_pdl_ready"
ORIGINAL = sub._e185_fast_n176_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    reduce_source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME
    )
    reduce_source = add_reducer_protocol(reduce_source)
    solve_source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 176;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 88;")
        .replace(sub._E107_SOLVE160_NAME, SOLVE_NAME)
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
    )
    solve_source = solve_source.replace("step < 24", "step < 23", 1)
    solve_source = sub._parallelize_n176_adjacent_mgs(solve_source)
    solve_source = add_solver_protocol(solve_source)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


@torch.no_grad()
def candidate(data, *, output_guard=None):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    launch_pdl(
        SOLVE, (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        sub._E148_SOLVE176_SHARED_BYTES,
    )
    if output_guard is not None:
        sub._e185_n176_output_guard_kernel().launch(
            (1, 1, 1), (32, 1, 1), (values, output_guard, batch)
        )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e185_fast_n176_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e185_fast_n176_eigh = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    q0, l0 = parent(data, False)
    q1, l1 = parent(data, True)
    report = {
        "experiment": "E1027 n176 per-matrix-ready PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "output_diff": {
            "q_max": float((q0 - q1).abs().amax()),
            "l_max": float((l0 - l1).abs().amax()),
        },
        "parent": paired(lambda: parent(data, False), lambda: parent(data, True), 30),
        "checker": list(check_implementation(data, (q1, l1))),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
