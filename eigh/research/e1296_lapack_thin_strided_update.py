"""E1296: reuse E1294's bitwise first-panel update in LAPACK thin QR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research.e1294_lapack_root_strided_update import fused_update


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "b799964d8725256dc87a8bc2f1f8b4f7ca204b78427467cfa2f8e9124cc32a62"
OUTPUT = ROOT / "results/e1296_lapack_thin_strided_update.json"
ORIGINAL = sub._e1233_lapack_active256_thin
CONFIG = (64, 32, 4, 2)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(matrix: torch.Tensor) -> torch.Tensor:
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError("LAPACK thin active QR expects contiguous 512x256")
    source = matrix
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = sub._lapack_active256_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for index, width in enumerate((96, 96, 64)):
            panel_rows = 512 - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
            ).transpose(1, 2)
            panels[index].launch(
                (batch, 1, 1),
                ((width // 8) * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 64:
                t64.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=36864,
                )
            else:
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64],
                    triangular[:, 64:, 64:],
                    middle,
                    beta=0.0,
                    alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            nodes.append((offset, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width : 256]
                trailing_output = h[:, offset:, offset + width : 256]
                transformed = triangular @ (v32.mT @ trailing_input)
                if offset == 0:
                    fused_update(
                        trailing_input, v16, transformed, trailing_output, CONFIG
                    )
                else:
                    torch.baddbmm(
                        trailing_input,
                        v16,
                        transformed.half(),
                        beta=1.0,
                        alpha=-1.0,
                        out=trailing_output,
                        out_dtype=torch.float32,
                    )
            source = h
            offset += width
        q = torch.empty((batch, 512, 256), device=matrix.device)
        total = q.numel()
        sub._e1233_lapack_thin_identity_kernel[(triton.cdiv(total, 4096),)](
            q, total, BLOCK=4096, num_warps=8, num_stages=1
        )
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:]
            transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(
                active_q,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active_q,
            )
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched():
    sub._e1233_lapack_active256_thin = candidate
    try:
        yield
    finally:
        sub._e1233_lapack_active256_thin = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    if enabled:
        with patched():
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


@torch.no_grad()
def capture(data):
    values = []

    def wrapper(value):
        if not values:
            values.append(value.detach().clone())
        return ORIGINAL(value)

    sub._e1233_lapack_active256_thin = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e1233_lapack_active256_thin = ORIGINAL
    if len(values) != 1:
        raise RuntimeError(f"capture count {len(values)}")
    return values[0]


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    stage_input = capture(data)
    baseline = ORIGINAL(stage_input)
    trial = candidate(stage_input)
    stage_timing = paired(lambda: ORIGINAL(stage_input), lambda: candidate(stage_input), 32)
    output = parent(data, True)
    parent_checker = list(check_implementation(data, output))
    parent_timing = paired(
        lambda: parent(data, False), lambda: parent(data, True), 32
    )
    result = {
        "experiment": "E1296 LAPACK thin first strided trailing update",
        "submission_sha256": EXPECTED,
        "stage_shape": list(stage_input.shape),
        "max_abs": float((baseline - trial).abs().amax()),
        "stage_timing": stage_timing,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "decision": (
            "PROMOTE_TO_ROTATIONS"
            if parent_checker[0]
            and parent_timing["paired_saving_median_ms"] >= 0.05
            else "NO_GO_PARENT"
        ),
        "submission_modified": False,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
