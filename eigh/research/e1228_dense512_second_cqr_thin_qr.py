"""E1228: replace dense512 split320's second CQR160 by thin Householder QR.

The second checkpoint currently materializes Gram -> POTRF -> right TRSM and
costs about 1.27 ms.  This prototype uses two compact Householder panels and
replays only the required 160 columns of Q.  Production source is untouched.
"""

from __future__ import annotations

import contextlib
from functools import lru_cache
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
EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
OUTPUT = ROOT / "results/e1228_dense512_second_cqr_thin_qr.json"
ORIGINAL_FACTORY = sub._e083_checkpoint_orthogonalizer160
ORIGINAL_IMPL = sub._e083_dense512_impl
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


P0_NAME = "e1228_thin_qr320x160_p0_96"
P1_NAME = "e1228_thin_qr320x160_p1_64"


@lru_cache(maxsize=1)
def panel_kernels():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new = f'''__launch_bounds__(384, 1)
void {P0_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=320, COLS=96, N=160;'''
    source0 = sub._N512_GAU_PANEL_SOURCE
    if source0.count(p0_old) != 1:
        raise RuntimeError("p0 template drift")
    source0 = source0.replace(p0_old, p0_new, 1)
    source0 = source0.replace("input += batch * N * N;", "input += batch * 320 * 160;")
    source0 = source0.replace("output += batch * N * N;", "output += batch * 320 * 160;")
    source0 = source0.replace("tau += batch * N;", "tau += batch * 160;")
    image0 = sub._fast_nvrtc_compile(source0, P0_NAME)

    p1_old = '''__launch_bounds__(256, 1)
void qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=320, COLS=64, N=512;'''
    p1_new = f'''__launch_bounds__(256, 1)
void {P1_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=224, COLS=64, N=160;'''
    source1 = sub._N512_GAU_ACTIVE_SOURCE
    if source1.count(p1_old) != 1:
        raise RuntimeError("p1 template drift")
    source1 = source1.replace(p1_old, p1_new, 1)
    source1 = source1.replace("input += batch * N * N;", "input += batch * 320 * 160;")
    source1 = source1.replace("output += batch * N * N;", "output += batch * 320 * 160;")
    source1 = source1.replace("tau += batch * N;", "tau += batch * 160;")
    image1 = sub._fast_nvrtc_compile(source1, P1_NAME)
    return sub.CUDAKernel(image0, P0_NAME), sub.CUDAKernel(image1, P1_NAME)


@triton.jit
def thin_identity_kernel(output, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (320 * 160)
    row = element // 160
    column = element - row * 160
    tl.store(output + offsets, (row == column).to(tl.float32), mask=mask)


@torch.no_grad()
def thin_identity(batch, device):
    output = torch.empty((batch, 320, 160), device=device)
    total = output.numel()
    thin_identity_kernel[(triton.cdiv(total, 4096),)](
        output, total, BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def thin_qr320x160(matrix):
    if tuple(matrix.shape[1:]) != (320, 160) or not matrix.is_contiguous():
        raise ValueError(matrix.shape)
    batch = matrix.shape[0]
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, 160), device=matrix.device)
    panels = panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        offset = 0
        for panel, width in zip(panels, (96, 64)):
            rows = 320 - offset
            v32 = h.new_empty(batch, width, rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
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
                shared_mem=(rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 96:
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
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
                t64.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
            nodes.append((offset, v32, triangular))
            if offset + width < 160:
                trailing_input = source[:, offset:, offset + width :]
                trailing_output = h[:, offset:, offset + width :]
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
        q = thin_identity(batch, matrix.device)
        for offset, v32, triangular in reversed(nodes):
            active = q[:, offset:, offset:]
            transformed = triangular.mT @ (v32.mT @ active)
            torch.baddbmm(
                active, v32, transformed, beta=1.0, alpha=-1.0, out=active
            )
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(enabled, audit=False):
    calls = {"factory": 0, "orthogonalize": 0, "thin": 0, "safe_impl_rows": 0}

    def factory(*args, **kwargs):
        calls["factory"] += 1
        original = ORIGINAL_FACTORY(*args, **kwargs)

        def orthogonalize(matrix):
            calls["orthogonalize"] += 1
            if enabled and calls["orthogonalize"] == 2:
                calls["thin"] += 1
                return thin_qr320x160(matrix.contiguous())
            return original(matrix)

        return orthogonalize

    def impl(data, *, safe_split):
        if safe_split:
            calls["safe_impl_rows"] += int(data.shape[0])
        return ORIGINAL_IMPL(data, safe_split=safe_split)

    sub._e083_checkpoint_orthogonalizer160 = factory
    if audit:
        sub._e083_dense512_impl = impl
    try:
        yield calls
    finally:
        sub._e083_checkpoint_orthogonalizer160 = ORIGINAL_FACTORY
        sub._e083_dense512_impl = ORIGINAL_IMPL


@torch.no_grad()
def run(data, enabled, audit=False):
    with patched(enabled, audit) as calls:
        output = sub.custom_kernel(data)
    return output, dict(calls)


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def capture_second_cqr(data):
    captured = []

    def factory(*args, **kwargs):
        original = ORIGINAL_FACTORY(*args, **kwargs)
        count = 0

        def orthogonalize(value):
            nonlocal count
            count += 1
            if count == 2:
                captured.append(value.detach().clone())
            return original(value)

        return orthogonalize

    sub._e083_checkpoint_orthogonalizer160 = factory
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e083_checkpoint_orthogonalizer160 = ORIGINAL_FACTORY
    if len(captured) != 1:
        raise RuntimeError(f"capture count {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    checkpoint = capture_second_cqr(data)
    production = ORIGINAL_FACTORY(start_checkpoint=2)(checkpoint)
    candidate = thin_qr320x160(checkpoint.contiguous())
    identity = torch.eye(160, device=data.device)
    metrics = {
        "production_gram_max": float((production.mT @ production - identity).abs().amax()),
        "candidate_gram_max": float((candidate.mT @ candidate - identity).abs().amax()),
        "projector_max_difference": float(
            (production @ production.mT - candidate @ candidate.mT).abs().amax()
        ),
    }
    stage = paired(
        lambda: ORIGINAL_FACTORY(start_checkpoint=2)(checkpoint),
        lambda: thin_qr320x160(checkpoint.contiguous()),
        32,
    )
    output, calls = run(data, True, True)
    checker = list(check_implementation(data, output))
    del output
    parent = None
    rotations = []
    decision = "NO_GO_STAGE"
    if checker[0] and calls["safe_impl_rows"] == 0 and stage["paired_saving_median_ms"] >= 0.30:
        parent = paired(lambda: run(data, False)[0], lambda: run(data, True)[0], 32)
        decision = "NO_GO_PARENT"
        if parent["paired_saving_median_ms"] >= 0.25:
            decision = "PROMOTE_TO_ROTATIONS"
            for rotation in ROTATIONS:
                rotated = matrix(rotation)
                result, local_calls = run(rotated, True, True)
                check = list(check_implementation(rotated, result))
                rotations.append({
                    "rotation": rotation,
                    "checker": check,
                    "calls": local_calls,
                })
                if not check[0] or local_calls["safe_impl_rows"]:
                    decision = "NO_GO_ROTATION"
                    break
    result = {
        "experiment": "E1228 dense512 second CQR160 to thin Householder QR",
        "submission_sha256": EXPECTED,
        "metrics": metrics,
        "stage_timing": stage,
        "checker": checker,
        "calls": calls,
        "parent_timing": parent,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
