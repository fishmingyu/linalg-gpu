"""E1221: replace LAPACK root's intermediate CQR with compact thin QR.

The range checkpoint needs only an orthonormal 512x256 basis.  Production
forms a Gram, factors it, and right-solves.  The existing compact Householder
panels can instead factor the same basis, but their replay currently forms a
complete 512x512 Q.  This experiment replays only the first 256 columns.
"""

from contextlib import contextmanager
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
OUTPUT = ROOT / "results/e1221_lapack_root_thin_qr.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def _thin_identity_kernel(output, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (512 * 256)
    row = element // 256
    column = element - row * 256
    tl.store(output + offsets, (row == column).to(tl.float32), mask=mask)


def thin_identity(batch, device):
    output = torch.empty((batch, 512, 256), device=device)
    total = output.numel()
    _thin_identity_kernel[(triton.cdiv(total, 4096),)](
        output, total, BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def thin_qr(matrix):
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError(f"thin QR expects contiguous Bx512x256, got {matrix.shape}")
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
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
            else:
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
            nodes.append((offset, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width : 256]
                trailing_output = h[:, offset:, offset + width : 256]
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
def patched(enabled, audit=False):
    calls = {"root": 0, "fallback_rows": 0}

    def cqr(value, **kwargs):
        if value.shape[-2:] == (512, 256) and calls["root"] == 0:
            calls["root"] += 1
            if enabled:
                return thin_qr(value.contiguous())
        return ORIGINAL_CQR(value, **kwargs)

    def safe(value):
        calls["fallback_rows"] += int(value.shape[0])
        return ORIGINAL_SAFE(value)

    sub.cholesky_orthonormalize = cqr
    if audit:
        sub._lapack_even_safe_solver = safe
    try:
        yield calls
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._lapack_even_safe_solver = ORIGINAL_SAFE


@torch.no_grad()
def parent(data, enabled, audit=False):
    with patched(enabled, audit) as calls:
        output = sub.custom_kernel(data)
    return output, dict(calls)


def matrix(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def capture_root(data):
    captured = []

    def cqr(value, **kwargs):
        if value.shape[-2:] == (512, 256) and not captured:
            captured.append((value.detach().clone(), dict(kwargs)))
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if len(captured) != 1:
        raise RuntimeError(f"root capture count {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    root, kwargs = capture_root(data)
    old = ORIGINAL_CQR(root, **kwargs)
    new = thin_qr(root.contiguous())
    gram_error = float((new.mT @ new - torch.eye(256, device=new.device)).abs().amax())
    projector_error = float((old @ old.mT - new @ new.mT).abs().amax())
    stage = paired(
        lambda: ORIGINAL_CQR(root, **kwargs),
        lambda: thin_qr(root.contiguous()),
        32,
    )
    candidate, calls = parent(data, True, True)
    checker = list(check_implementation(data, candidate))
    del candidate
    parent_timing = None
    rotations = []
    decision = "NO_GO_STAGE"
    if (
        checker[0]
        and calls["fallback_rows"] == 0
        and stage["paired_saving_median_ms"] >= 0.35
    ):
        parent_timing = paired(
            lambda: parent(data, False)[0],
            lambda: parent(data, True)[0],
            32,
        )
        decision = "NO_GO_PARENT"
        if parent_timing["paired_saving_median_ms"] >= 0.30:
            decision = "PROMOTE_TO_ROTATIONS"
            for rotation in ROTATIONS:
                rotated = matrix(rotation)
                result, local_calls = parent(rotated, True, True)
                check = list(check_implementation(rotated, result))
                rotations.append(
                    {
                        "rotation": rotation,
                        "checker": check,
                        "fallback_rows": local_calls["fallback_rows"],
                    }
                )
                if not check[0] or local_calls["fallback_rows"]:
                    decision = "NO_GO_ROTATION"
                    break
    result = {
        "experiment": "E1221 LAPACK root intermediate CQR to thin QR",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "fallback_rows": calls["fallback_rows"],
        "thin_gram_max_abs": gram_error,
        "projector_max_abs": projector_error,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
