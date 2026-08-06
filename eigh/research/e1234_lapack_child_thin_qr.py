"""E1234: replace selected LAPACK child CQR128 checkpoints by thin QR."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "30db6df4f40595e52714820c3755cd32246de0b65dc008c65782af75fd8ca01c"
OUTPUT = ROOT / "results/e1234_lapack_child_thin_qr.json"
ORIGINAL = sub._lapack_child_cqr128
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def thin_identity_kernel(output, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (256 * 128)
    row = element // 128
    column = element - row * 128
    tl.store(output + offsets, (row == column).to(tl.float32), mask=mask)


@torch.no_grad()
def thin_qr(matrix):
    batch, rows, active = matrix.shape
    if (rows, active) != (256, 128) or not matrix.is_contiguous():
        raise ValueError(matrix.shape)
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, 128), device=matrix.device)
    panels = sub._lapack_child_active128_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for panel, width in zip(panels, (96, 32)):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, panel_rows, dtype=torch.float16).transpose(1, 2)
            panel.launch(
                (batch, 1, 1), ((width // 8) * 32, 1, 1),
                (source[:, offset:, offset : offset + width],
                 h[:, offset:, offset : offset + width],
                 tau[:, offset : offset + width], v32, v16),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            if width == 96:
                triangular = torch.empty_like(gram)
                t96.launch(
                    (batch, 1, 1), (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
                    beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
                )
            else:
                padded_gram = torch.zeros((batch, 64, 64), device=matrix.device)
                padded_gram[:, :32, :32] = gram
                padded_tau = torch.zeros((batch, 64), device=matrix.device)
                padded_tau[:, :32] = tau[:, offset : offset + width]
                padded_triangular = torch.empty_like(padded_gram)
                t64.launch(
                    (batch, 1, 1), (512, 1, 1),
                    (padded_gram, padded_tau, padded_triangular, int(padded_tau.stride(0))),
                    shared_mem=36864,
                )
                triangular = padded_triangular[:, :32, :32]
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input, v16, transformed.half(), beta=1.0, alpha=-1.0,
                    out=trailing_output, out_dtype=torch.float32,
                )
            source = h
            offset += width
        q = torch.empty((batch, 256, 128), device=matrix.device)
        total = q.numel()
        thin_identity_kernel[(triton.cdiv(total, 4096),)](
            q, total, BLOCK=4096, num_warps=8, num_stages=1
        )
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:]
            transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(
                active_q, v32, transformed, beta=1.0, alpha=-1.0, out=active_q
            )
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(indices, audit=False):
    state = {"index": 0, "thin_calls": 0, "fallback_rows": 0}

    def wrapper(value):
        index = state["index"]
        state["index"] += 1
        if index in indices:
            state["thin_calls"] += 1
            return thin_qr(value.contiguous())
        return ORIGINAL(value)

    def safe(value):
        state["fallback_rows"] += int(value.shape[0])
        return ORIGINAL_SAFE(value)

    sub._lapack_child_cqr128 = wrapper
    if audit:
        sub._lapack_even_safe_solver = safe
    try:
        yield state
    finally:
        sub._lapack_child_cqr128 = ORIGINAL
        sub._lapack_even_safe_solver = ORIGINAL_SAFE


@torch.no_grad()
def run(data, indices, audit=False):
    with patched(indices, audit) as state:
        output = sub.custom_kernel(data)
    return output, dict(state)


def matrix(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def capture(data):
    values = []

    def wrapper(value):
        values.append(value.detach().clone())
        return ORIGINAL(value)

    sub._lapack_child_cqr128 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._lapack_child_cqr128 = ORIGINAL
    if len(values) != 2:
        raise RuntimeError(len(values))
    return values


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    inputs = capture(data)
    stages = {
        str(index): paired(
            lambda value=value: ORIGINAL(value),
            lambda value=value: thin_qr(value.contiguous()), 24,
        )
        for index, value in enumerate(inputs)
    }
    variants = {}
    for indices in ((0,), (1,), (0, 1)):
        output, calls = run(data, indices, True)
        checker = list(check_implementation(data, output))
        del output
        timing = None
        if checker[0] and calls["fallback_rows"] == 0:
            timing = paired(
                lambda: run(data, ())[0],
                lambda indices=indices: run(data, indices)[0], 24,
            )
        variants[str(indices)] = {
            "checker": checker, "calls": calls, "parent_timing": timing,
        }
        print(indices, variants[str(indices)], flush=True)
    eligible = [
        indices for indices in ((0,), (1,), (0, 1))
        if variants[str(indices)]["parent_timing"] is not None
        and variants[str(indices)]["parent_timing"]["paired_saving_median_ms"] >= 0.10
    ]
    winner = max(
        eligible,
        key=lambda indices: variants[str(indices)]["parent_timing"]["paired_saving_median_ms"],
        default=None,
    )
    rotations = []
    if winner is not None:
        for rotation in ROTATIONS:
            local = matrix(rotation)
            output, calls = run(local, winner, True)
            checker = list(check_implementation(local, output))
            rotations.append({"rotation": rotation, "checker": checker, "calls": calls})
            if not checker[0] or calls["fallback_rows"]:
                break
    result = {
        "experiment": "E1234 LAPACK child CQR128 to thin QR",
        "submission_sha256": EXPECTED,
        "stage_timing": stages,
        "variants": variants,
        "winner": list(winner) if winner is not None else None,
        "rotations": rotations,
        "decision": (
            "PROMOTE" if winner is not None and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] and row["calls"]["fallback_rows"] == 0 for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"winner": result["winner"], "rotations": rotations, "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
