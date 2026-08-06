"""E1290: use the existing direct T32 builder in LAPACK child completion."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "461c41702ae7cdae10f7dee32f05c0c76d123d3485908557ee5f84bb21be86da"
OUTPUT = ROOT / "results/e1290_lapack_child_direct_t32.json"
ORIGINAL = sub._lapack_child_active128_complete


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(matrix: torch.Tensor) -> torch.Tensor:
    batch, rows, active = matrix.shape
    if rows != 256 or active != 128 or not matrix.is_contiguous():
        raise ValueError("LAPACK child active completion expects contiguous 256x128")
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, 128), device=matrix.device)
    panels = sub._lapack_child_active128_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for panel, width in zip(panels, (96, 32)):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
            ).transpose(1, 2)
            panel.launch(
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
            if width == 96:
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
            else:
                sub._t32_kernel().launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=(32 * 32 * 2 + 16 * 16) * 4,
                )
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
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
        q = torch.empty(
            (batch, rows, rows), device=matrix.device, dtype=torch.float32
        )
        total = q.numel()
        sub._e162_batched_identity512_kernel[(triton.cdiv(total, 1024),)](
            q,
            total,
            N=rows,
            BLOCK=1024,
            num_warps=8,
            num_stages=1,
        )
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            if first and offset:
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(
                active_q,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active_q,
            )
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


# Keep Triton imported only in this research harness; production already owns
# the identity kernel and its dependency.
import triton


@contextmanager
def patched():
    sub._lapack_child_active128_complete = candidate
    try:
        yield
    finally:
        sub._lapack_child_active128_complete = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    if enabled:
        with patched():
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


@torch.no_grad()
def capture(data: torch.Tensor) -> torch.Tensor:
    values = []

    def wrapper(value):
        if not values:
            values.append(value.detach().clone())
        return ORIGINAL(value)

    sub._lapack_child_active128_complete = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._lapack_child_active128_complete = ORIGINAL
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
    base = ORIGINAL(stage_input)
    trial = candidate(stage_input)
    stage_difference = float((base - trial).abs().amax())
    stage_timing = paired(lambda: ORIGINAL(stage_input), lambda: candidate(stage_input), 32)
    output = parent(data, True)
    parent_checker = list(check_implementation(data, output))
    parent_timing = paired(
        lambda: parent(data, False), lambda: parent(data, True), 32
    )
    result = {
        "experiment": "E1290 LAPACK child direct T32",
        "submission_sha256": EXPECTED,
        "stage_shape": list(stage_input.shape),
        "stage_max_abs": stage_difference,
        "stage_timing": stage_timing,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "decision": (
            "PROMOTE_TO_ROTATIONS"
            if parent_checker[0]
            and parent_timing["paired_saving_median_ms"] >= 0.05
            else "NO_GO_PARENT"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
