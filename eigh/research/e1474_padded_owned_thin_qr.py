"""E1474: pad 1024x528->576 and 512x264->320 for owned thin QR."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1472_oversampled_choleskyqr_oracle as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1474_padded_owned_thin_qr.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_THIN = base.thin


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def root_left6():
    image = sub._fast_nvrtc_compile(
        sub._n1024_rhh_direct_source(False), "qr2_n1024_rhh_direct_left"
    )
    return tuple(sub.CUDAKernel(image, name)
                 for name in sub._N1024_GAU_PANEL_NAMES[:6])


@lru_cache(maxsize=1)
def root_right6():
    image = sub._fast_nvrtc_compile(
        sub._n1024_rhh_direct_source(True), "qr2_n1024_rhh_direct_right"
    )
    return tuple(sub.CUDAKernel(image, name)
                 for name in sub._N1024_GAU_PANEL_NAMES[:6])


@lru_cache(maxsize=1)
def root_tail128_kernels():
    image = sub._fast_nvrtc_compile(
        sub._N1024_GAU_PANEL_SOURCE, sub._N1024_GAU_PANEL_NAMES[4]
    )
    return tuple(sub.CUDAKernel(image, sub._N1024_GAU_PANEL_NAMES[index])
                 for index in (4, 5))


def root_leaf_factor(h, tau, index, offset, parent_v, parent_h, right):
    batch = int(h.shape[0])
    rows = 1024 - int(offset)
    panel = h[:, offset:, offset:offset + 96]
    panel_tau = tau[:, offset:offset + 96]
    kernels = root_right6() if right else root_left6()
    kernels[index].launch(
        grid=(batch * 2, 1, 1), block=(384, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    if right:
        v, vh = parent_v[:, 96:, 96:], parent_h[:, 96:, 96:]
    else:
        v, vh = parent_v[:, :, :96], parent_h[:, :, :96]
    gram = torch.bmm(v.transpose(1, 2), v)
    tt = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        grid=(batch, 1, 1), block=(512, 1, 1), shared_mem=36864,
        args=[gram, panel_tau, tt, int(tau.stride(0))],
    )
    mid = torch.bmm(gram[:, 64:, :64], tt[:, :64, :64])
    torch.baddbmm(
        tt[:, 64:, :64], tt[:, 64:, 64:], mid,
        beta=0.0, alpha=-1.0, out=tt[:, 64:, :64],
    )
    return v, vh, tt


def root_factor_pair(h, tau, index, offset, active_cols):
    batch, rows = h.shape[0], 1024 - offset
    v192 = h.new_empty(batch, 192, rows).transpose(1, 2)
    h192 = h.new_empty(batch, 192, rows, dtype=torch.float16).transpose(1, 2)
    v0, h0, t0 = root_leaf_factor(
        h, tau, index, offset, v192, h192, False
    )
    right_panel = h[:, offset:, offset + 96:offset + 192]
    transformed = t0 @ (v0.mT @ right_panel)
    torch.baddbmm(
        right_panel, v0, transformed, beta=1.0, alpha=-1.0,
        out=right_panel,
    )
    v1, h1, t1 = root_leaf_factor(
        h, tau, index + 1, offset + 96, v192, h192, True
    )
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = (t1 @ cross.mT) @ t0
    t192 = torch.empty((batch, 192, 192), device=h.device)
    sub._n1024_rhh_t_kernel().launch(
        grid=(batch, 4, 1), block=(256, 1, 1),
        args=[t0, t1, bottom, t192],
    )
    if offset + 192 < active_cols:
        trailing = h[:, offset:, offset + 192:active_cols]
        transformed = t192 @ (v192.mT @ trailing)
        torch.baddbmm(
            trailing, v192, transformed, beta=1.0, alpha=-1.0,
            out=trailing,
        )
    return v192, t192


def root_factor128(h, tau, index, offset, active_cols):
    batch, rows, width = h.shape[0], 1024 - offset, 128
    panel = h[:, offset:, offset:offset + width]
    panel_tau = tau[:, offset:offset + width]
    v32 = h.new_empty(batch, width, rows).transpose(1, 2)
    v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
    root_tail128_kernels()[index - 4].launch(
        grid=(batch * 2, 1, 1), block=(256, 1, 1),
        shared_mem=(rows * 64 + width) * 4 + width * 8,
        args=[panel, panel, panel_tau, v32, v16],
    )
    gram = torch.bmm(v32.mT, v32)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[0].launch(
        grid=(batch * 2, 1, 1), block=(512, 1, 1), shared_mem=36864,
        args=[gram, panel_tau, triangular, int(tau.stride(0))],
    )
    middle = torch.bmm(gram[:, 64:, :64], triangular[:, :64, :64])
    torch.baddbmm(
        triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
        beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
    )
    if offset + width < active_cols:
        trailing = h[:, offset:, offset + width:active_cols]
        transformed = triangular @ (v32.mT @ trailing)
        torch.baddbmm(
            trailing, v32, transformed, beta=1.0, alpha=-1.0,
            out=trailing,
        )
    return v32, triangular


@torch.no_grad()
def root_qr528(matrix):
    batch = matrix.shape[0]
    filler = sub._rademacher_probes(1024, 112, matrix.device)
    padded = torch.cat((matrix, filler[None].expand(batch, -1, -1)), -1)
    h = torch.empty((batch, 1024, 1024), device=matrix.device)
    h[:, :, :640] = padded
    tau = torch.empty((batch, 1024), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    nodes = [
        (0, *root_factor_pair(h, tau, 0, 0, 640)),
        (192, *root_factor_pair(h, tau, 2, 192, 640)),
        (384, *root_factor128(h, tau, 4, 384, 640)),
        (512, *root_factor128(h, tau, 5, 512, 640)),
    ]
    eye = torch.eye(1024, device=matrix.device)[:, :640]
    result = eye[None].expand(batch, -1, -1).clone()
    for offset, reflector, triangular in reversed(nodes):
        active = result[:, offset:, :]
        transformed = triangular.mT @ (reflector.mT @ active)
        torch.baddbmm(
            active, reflector, transformed, beta=1.0, alpha=-1.0,
            out=active,
        )
    torch.set_float32_matmul_precision(previous)
    return result[:, :, :528].contiguous()


@torch.no_grad()
def child_qr264(matrix):
    batch = matrix.shape[0]
    filler = sub._rademacher_probes(512, 56, matrix.device)
    padded = torch.cat((matrix, filler[None].expand(batch, -1, -1)), -1)
    return sub.mixed_qr_active(
        padded.contiguous(), complete=True, module=None
    )[:, :, :264].contiguous()


def thin(matrix, config):
    if config == "system":
        return torch.linalg.qr(matrix, mode="reduced")[0]
    if config == "padded":
        if matrix.shape[-2:] == (1024, 528):
            return root_qr528(matrix)
        if matrix.shape[-2:] == (512, 264):
            return child_qr264(matrix)
    raise ValueError((config, matrix.shape))


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    parent_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    rows = []
    base.thin = thin
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    try:
        for root_config, child_config in (
            ("padded", "system"), ("system", "padded"),
            ("padded", "padded"),
        ):
            root = base.build_root(root_config)
            child = base.build_child(child_config)
            try:
                output = base.run(exact, root, child, random_mask, parent_codes)
                whole = list(check_implementation(exact, output))
                groups = []
                for profile in sorted(set(profiles)):
                    indices = torch.tensor(
                        [i for i, value in enumerate(profiles)
                         if value == profile], device=exact.device,
                    )
                    groups.append({
                        "profile": profile,
                        "checker": list(check_implementation(
                            exact.index_select(0, indices),
                            (output[0].index_select(0, indices),
                             output[1].index_select(0, indices)),
                        )),
                    })
                del output
                samples = [elapsed(lambda: base.run(
                    exact, root, child, random_mask, parent_codes
                )) for _ in range(5)] if whole[0] else []
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                whole, groups, samples, error = (
                    [False, "exception"], [], [], repr(caught)
                )
            row = {
                "root_thin": root_config, "child_thin": child_config,
                "whole_checker": whole, "profile_checks": groups,
                "samples_ms": samples,
                "median_ms": statistics.median(samples) if samples else None,
                "error": error,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        base.thin = ORIGINAL_THIN
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1474 padded owned thin QR",
        "submission_sha256": EXPECTED, "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
