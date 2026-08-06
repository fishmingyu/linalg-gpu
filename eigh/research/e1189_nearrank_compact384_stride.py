"""E1189: compact physical stride for nearrank's outer 1024x384 QR."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8b3dc84981784625da841829bd5fe6577f7d367bb69380e2ef425ef2b345a28c"
OUTPUT = ROOT / "results/e1189_nearrank_compact384_stride.json"
LEFT_NAMES = tuple(f"e1189_qr1024x384_left_p{i}" for i in range(4))
RIGHT_NAMES = tuple(f"e1189_qr1024x384_right_p{i}" for i in range(4))
ORIGINAL = sub.compact_wy_orthogonalize_1024x384


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def panel_source(right):
    text = sub._n1024_rhh_direct_source(right)
    old_stride = "input += batch * N * N;"
    new_stride = "input += (long long)batch * 1024 * N;"
    old_output = "output += batch * N * N;"
    new_output = "output += (long long)batch * 1024 * N;"
    if text.count(old_stride) != 2 or text.count(old_output) != 2:
        raise RuntimeError("compact batch-stride template changed")
    text = text.replace(old_stride, new_stride).replace(old_output, new_output)
    names = RIGHT_NAMES if right else LEFT_NAMES
    for index, name in enumerate(names):
        rows = 1024 - index * 96
        old_name = sub._N1024_GAU_PANEL_NAMES[index]
        old_body = f"qr2_gau_panel_body<{rows}, 96, 1024, 4>"
        new_body = f"qr2_gau_panel_body<{rows}, 96, 384, 4>"
        if text.count(old_name) != 1 or text.count(old_body) != 1:
            raise RuntimeError(f"panel {index} template changed")
        text = text.replace(old_name, name, 1).replace(old_body, new_body, 1)
    return text


@functools.cache
def left_kernels():
    image = sub._fast_nvrtc_compile(panel_source(False), LEFT_NAMES[0])
    return tuple(sub.CUDAKernel(image, name) for name in LEFT_NAMES)


@functools.cache
def right_kernels():
    image = sub._fast_nvrtc_compile(panel_source(True), RIGHT_NAMES[0])
    return tuple(sub.CUDAKernel(image, name) for name in RIGHT_NAMES)


@torch.no_grad()
def leaf_factor(h, tau, index, offset, parent_v, parent_h, right):
    batch = h.shape[0]
    rows = 1024 - offset
    panel = h[:, offset:, offset : offset + 96]
    panel_tau = tau[:, offset : offset + 96]
    kernels = right_kernels() if right else left_kernels()
    kernels[index].launch(
        grid=(batch * 2, 1, 1),
        block=(384, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    if right:
        v = parent_v[:, 96:, 96:]
        vh = parent_h[:, 96:, 96:]
    else:
        v = parent_v[:, :, :96]
        vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.mT, vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        grid=(batch, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, triangular, int(tau.stride(0))],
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
    return v, vh, triangular


@torch.no_grad()
def factor_pair(h, tau, index, offset):
    batch = h.shape[0]
    rows = 1024 - offset
    v192 = torch.empty((batch, 192, rows), device=h.device).transpose(1, 2)
    h192 = torch.empty(
        (batch, 192, rows), device=h.device, dtype=torch.float16
    ).transpose(1, 2)
    v192.zero_()
    h192.zero_()
    v0, h0, t0 = leaf_factor(
        h, tau, index, offset, v192, h192, False
    )
    right_panel = h[:, offset:, offset + 96 : offset + 192]
    transformed = t0 @ (v0.mT @ right_panel)
    torch.baddbmm(
        right_panel,
        h0,
        transformed.half(),
        beta=1.0,
        alpha=-1.0,
        out=right_panel,
        out_dtype=torch.float32,
    )
    _, h1, t1 = leaf_factor(
        h, tau, index + 1, offset + 96, v192, h192, True
    )
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = (t1 @ cross.mT) @ t0
    t192 = torch.empty((batch, 192, 192), device=h.device)
    sub._n1024_rhh_t_kernel().launch(
        grid=(batch, 4, 1),
        block=(256, 1, 1),
        args=[t0, t1, bottom, t192],
    )
    if offset + 192 < 384:
        trailing = h[:, offset:, offset + 192 :384]
        transformed = t192 @ (v192.mT @ trailing)
        torch.baddbmm(
            trailing,
            h192,
            transformed.half(),
            beta=1.0,
            alpha=-1.0,
            out=trailing,
            out_dtype=torch.float32,
        )
    return v192, t192


@torch.no_grad()
def compact384(matrix):
    batch = matrix.shape[0]
    h = torch.empty((batch, 1024, 384), device=matrix.device)
    h.copy_(matrix)
    tau = torch.empty((batch, 384), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        first = factor_pair(h, tau, 0, 0)
        second = factor_pair(h, tau, 2, 192)
        result = sub._e392_batched_identity1024(batch, matrix.device)
        first_replay = True
        for offset, reflector, triangular in reversed(
            ((0, first[0], first[1]), (192, second[0], second[1]))
        ):
            if offset:
                active = result[:, offset:, offset:]
                projection = (
                    reflector.mT
                    if first_replay
                    else reflector.mT @ active
                )
            else:
                active = result
                projection = reflector.mT @ active
            transformed = triangular.mT @ projection
            torch.baddbmm(
                active,
                reflector,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active,
            )
            first_replay = False
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def candidate(
    module,
    matrix,
    *,
    complete=False,
    newton_steps=2,
    newton_precision="highest",
    paired_replay=False,
):
    if (
        module is None
        and matrix.shape[-2:] == (1024, 384)
        and complete
        and newton_steps == 0
        and paired_replay is True
    ):
        return compact384(matrix)
    return ORIGINAL(
        module,
        matrix,
        complete=complete,
        newton_steps=newton_steps,
        newton_precision=newton_precision,
        paired_replay=paired_replay,
    )


@contextmanager
def patched(value):
    sub.compact_wy_orthogonalize_1024x384 = candidate if value else ORIGINAL
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_seed(data):
    captured = []

    def capture(module, matrix, **kwargs):
        captured.append(matrix.detach().clone())
        return ORIGINAL(module, matrix, **kwargs)

    sub.compact_wy_orthogonalize_1024x384 = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    seed = capture_seed(data)
    baseline = ORIGINAL(
        None, seed, complete=True, newton_steps=0, paired_replay=True
    )
    trial = compact384(seed)
    equality = {
        "seed_shape": list(seed.shape),
        "basis": bool(torch.equal(baseline, trial)),
        "max_abs": float((baseline - trial).abs().amax()),
        "nonfinite": int((~torch.isfinite(trial)).sum()),
    }
    checker = list(check_implementation(data, parent(data, True)))
    stage = paired(
        lambda: ORIGINAL(
            None, seed, complete=True, newton_steps=0, paired_replay=True
        ),
        lambda: compact384(seed),
        24,
    )
    parent_timing = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.08:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 32
        )
    result = {
        "experiment": "E1189 compact physical stride n1024x384 QR",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
