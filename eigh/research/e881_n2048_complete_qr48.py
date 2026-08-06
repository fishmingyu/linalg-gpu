"""E881: end-to-end blocked n2048x1024 complete-QR stage gate.

Research-only.  It chains E880's numerically validated cluster2 48-column
panels, constructs compact-WY T blocks, applies them to the active trailing
columns, and replays the factors into the complete 2048-column Q.  The input
is the real dense2048 root low basis captured from the current submission.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e880_n2048_panel48_gate import source as panel48_source


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e881_n2048_complete_qr48_3d079df5.json"
EXPECTED = "3d079df5860a8c2c9da93643bea4b3d573b7350d506e51e4db5cd3e2e6c5b475"
N = 2048
ACTIVE = 1024
BLOCK = 48
OFFSETS = tuple(range(0, ACTIVE, BLOCK))


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def kernel_name(offset: int) -> str:
    return f"e881_qr2_gau_n2048_o{offset}"


def build_source() -> str:
    code = panel48_source()
    wrappers = []
    for offset in OFFSETS:
        if offset == 0:
            continue
        rows = N - offset
        width = min(BLOCK, ACTIVE - offset)
        wrappers.append(
            f'''\nextern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__({(width // 4) * 32}, 1)
void {kernel_name(offset)}(const float* input, float* output, float* tau,
                           float* v32, __half* v16) {{
  qr2_gau_panel_body<{rows}, {width}, {N}, 2>(input, output, tau, v32, v16);
}}
'''
        )
    return code + "".join(wrappers)


def kernels() -> dict[int, sub.CUDAKernel]:
    first_name = "e880_qr2_gau_n2048_p48"
    image = sub._fast_nvrtc_compile(build_source(), first_name)
    result = {0: sub.CUDAKernel(image, first_name)}
    result.update(
        {offset: sub.CUDAKernel(image, kernel_name(offset)) for offset in OFFSETS[1:]}
    )
    return result


def capture_root_low() -> torch.Tensor:
    original = sub._asymmetric_split_finish
    captured: dict[str, torch.Tensor] = {}

    def wrapped(matrix, eye, low_projector, low, **kwargs):
        output = original(matrix, eye, low_projector, low, **kwargs)
        if matrix.shape[-1] == N and "low" not in captured:
            captured["low"] = output[0][:, :, :ACTIVE].contiguous()
        return output

    sub._asymmetric_split_finish = wrapped
    try:
        data = generate_input(
            8, N, 1, benchmark_input_seed(224466), "dense"
        )
        output = sub.custom_kernel(data)
        del output, data
        torch.cuda.synchronize()
    finally:
        sub._asymmetric_split_finish = original
    if "low" not in captured:
        raise RuntimeError("failed to capture dense2048 root low basis")
    return captured["low"]


def make_t(v16: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    width = v16.shape[-1]
    gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
    lower = torch.tril(gram, diagonal=-1)
    lower.diagonal(dim1=-2, dim2=-1).copy_(tau.reciprocal())
    identity = torch.eye(width, device=v16.device).expand(v16.shape[0], -1, -1)
    return torch.linalg.solve_triangular(
        lower, identity, upper=False, unitriangular=False
    )


@torch.no_grad()
def complete_qr(
    matrix: torch.Tensor, panel_kernels: dict[int, sub.CUDAKernel]
) -> tuple[torch.Tensor, dict[str, float]]:
    batch = matrix.shape[0]
    h = torch.empty((batch, N, N), device=matrix.device)
    h[:, :, :ACTIVE] = matrix
    tau = torch.empty((batch, N), device=matrix.device)
    nodes: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    stage_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for offset in OFFSETS:
            rows = N - offset
            width = min(BLOCK, ACTIVE - offset)
            panel = h[:, offset:, offset : offset + width]
            panel_tau = tau[:, offset : offset + width]
            v32 = torch.empty(
                (batch, width, rows), device=matrix.device
            ).transpose(1, 2)
            v16 = torch.empty(
                (batch, width, rows), device=matrix.device, dtype=torch.float16
            ).transpose(1, 2)
            shared = (rows * (width // 2) + width) * 4 + width * 8
            threads = (width // 4) * 32
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            panel_kernels[offset].launch(
                (batch * 2, 1, 1),
                (threads, 1, 1),
                (panel, panel, panel_tau, v32, v16),
                shared_mem=shared,
            )
            triangular = make_t(v16, panel_tau)
            if offset + width < ACTIVE:
                trailing = h[:, offset:, offset + width : ACTIVE]
                transformed = triangular @ (v32.mT @ trailing)
                torch.baddbmm(
                    trailing,
                    v16,
                    transformed.half(),
                    beta=1.0,
                    alpha=-1.0,
                    out=trailing,
                    out_dtype=torch.float32,
                )
            end.record()
            stage_events.append((f"factor_update_{offset}", begin, end))
            nodes.append((offset, v32, triangular))

        result = torch.eye(N, device=matrix.device).expand(batch, -1, -1).clone()
        replay_begin = torch.cuda.Event(enable_timing=True)
        replay_end = torch.cuda.Event(enable_timing=True)
        replay_begin.record()
        first = True
        for offset, reflector, triangular in reversed(nodes):
            active = result[:, offset:, offset:]
            projection = reflector.mT if first else reflector.mT @ active
            active -= reflector @ (triangular.mT @ projection)
            first = False
        replay_end.record()
        replay_end.synchronize()
        phases = {
            name: float(begin.elapsed_time(end))
            for name, begin, end in stage_events
        }
        phases["replay"] = float(replay_begin.elapsed_time(replay_end))
        return result, phases
    finally:
        torch.set_float32_matmul_precision(previous)


def timed(
    matrix: torch.Tensor,
    panel_kernels: dict[int, sub.CUDAKernel],
    repeats: int = 7,
) -> tuple[list[float], list[dict[str, float]]]:
    for _ in range(2):
        output, _ = complete_qr(matrix, panel_kernels)
        del output
    torch.cuda.synchronize()
    samples, phases = [], []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output, local_phases = complete_qr(matrix, panel_kernels)
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        phases.append(local_phases)
        del output
    return samples, phases


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError("submission source changed; E881 is source locked")
    low = capture_root_low()
    panel_kernels = kernels()
    basis, phase = complete_qr(low, panel_kernels)
    identity = torch.eye(N, device=low.device)
    orthogonality = (basis.mT @ basis - identity).norm() / N**0.5
    low_q = basis[:, :, :ACTIVE]
    span = (low - low_q @ (low_q.mT @ low)).norm() / low.norm()
    samples, phases = timed(low, panel_kernels)
    median_phases = {
        name: statistics.median([row[name] for row in phases])
        for name in phases[0]
    }
    factor_update = sum(
        value for name, value in median_phases.items()
        if name.startswith("factor_update_")
    )
    result = {
        "experiment": "E881 blocked n2048x1024 complete QR stage gate",
        "source_sha256": EXPECTED,
        "input_shape": list(low.shape),
        "panel_width": BLOCK,
        "panel_count": len(OFFSETS),
        "cluster_ctas": 2,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "samples_ms": samples,
        "relative_orthogonality": float(orthogonality),
        "relative_low_span_residual": float(span),
        "representative_phases_ms": phase,
        "median_phase_ms": median_phases,
        "median_factor_update_sum_ms": factor_update,
        "median_replay_ms": median_phases["replay"],
        "gate": {
            "stage_target_ms": 6.5,
            "pass": statistics.median(samples) <= 6.5,
            "next": "cluster4 panel fusion" if statistics.median(samples) <= 8.0 else "close complete QR",
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
