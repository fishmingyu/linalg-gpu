"""E889: true active-row n768x384 complete Householder QR.

Production pads the n768 positive-range completion to 1024 rows and makes all
four cluster2 panels process a structural 256-row zero tail.  This research
prototype instantiates the same panel/T/replay algorithm at N=768 with row
counts 768, 672, 576, and 480.  submission.py is monkey-patched only in this
process.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896"
OUTPUT = ROOT / "results/e889_nearrank_active768_qr_c2a2cdf3.json"
ORIGINAL = sub._nearrank_complete_qr768
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
N = 768
ACTIVE = 384
PANEL = 96


def direct_source(right: bool) -> tuple[str, tuple[str, ...]]:
    code = sub._n1024_rhh_direct_source(right)
    side = "r" if right else "l"
    names = tuple(f"e889_n768_{side}_p{i}" for i in range(4))
    rows = (768, 672, 576, 480)
    old_rows = (1024, 928, 832, 736)
    for index, (old_row, row, name) in enumerate(zip(old_rows, rows, names)):
        old_name = f"qr2_gau_n1024_p{index}"
        if code.count(old_name) != 1:
            raise RuntimeError(f"missing wrapper {old_name}")
        code = code.replace(old_name, name, 1)
        old = f"qr2_gau_panel_body<{old_row}, 96, 1024, 4>"
        new = f"qr2_gau_panel_body<{row}, 96, 768, 4>"
        if code.count(old) != 1:
            raise RuntimeError(f"missing template {old}")
        code = code.replace(old, new, 1)
    return code, names


def panel_kernels(right: bool):
    code, names = direct_source(right)
    image = sub._fast_nvrtc_compile(code, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


LEFT = None
RIGHT = None


def get_panels(right: bool):
    global LEFT, RIGHT
    if right:
        if RIGHT is None:
            RIGHT = panel_kernels(True)
        return RIGHT
    if LEFT is None:
        LEFT = panel_kernels(False)
    return LEFT


@torch.no_grad()
def leaf_factor(h, tau, index, offset, parent_v, parent_h, right):
    batch = h.shape[0]
    rows = N - offset
    panel = h[:, offset:, offset : offset + PANEL]
    panel_tau = tau[:, offset : offset + PANEL]
    get_panels(right)[index].launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 48 + PANEL) * 4 + PANEL * 8,
    )
    if right:
        v = parent_v[:, PANEL:, PANEL:]
        vh = parent_h[:, PANEL:, PANEL:]
    else:
        v = parent_v[:, :, :PANEL]
        vh = parent_h[:, :, :PANEL]
    gram = torch.bmm(vh.mT, vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        (batch, 1, 1),
        (512, 1, 1),
        (gram, panel_tau, triangular, int(tau.stride(0))),
        shared_mem=36864,
    )
    middle = torch.bmm(
        gram[:, 64:, :64], triangular[:, :64, :64]
    )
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
    rows = N - offset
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
    v1, h1, t1 = leaf_factor(
        h, tau, index + 1, offset + 96, v192, h192, True
    )
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = (t1 @ cross.mT) @ t0
    t192 = torch.empty((batch, 192, 192), device=h.device)
    sub._n1024_rhh_t_kernel().launch(
        (batch, 4, 1),
        (256, 1, 1),
        (t0, t1, bottom, t192),
    )
    if offset + 192 < ACTIVE:
        trailing = h[:, offset:, offset + 192 : ACTIVE]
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
    return (offset, v192, t192), (
        (offset, v0, t0),
        (offset + 96, v1, t1),
    )


@torch.no_grad()
def active_complete(low: torch.Tensor) -> torch.Tensor:
    batch = low.shape[0]
    h = torch.empty((batch, N, N), device=low.device)
    h[:, :, :ACTIVE] = low
    tau = torch.empty((batch, N), device=low.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        first = factor_pair(h, tau, 0, 0)
        second = factor_pair(h, tau, 2, 192)
        result = torch.eye(N, device=low.device).expand(batch, -1, -1).clone()
        first_replay = True
        for offset, reflector, triangular in reversed(first[1] + second[1]):
            active = result[:, offset:, offset:] if offset else result
            projection = (
                reflector.mT
                if first_replay and offset
                else reflector.mT @ active
            )
            active -= reflector @ (triangular.mT @ projection)
            first_replay = False
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled):
    sub._nearrank_complete_qr768 = active_complete if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._nearrank_complete_qr768 = ORIGINAL


def matrix(rotation=None):
    seed = benchmark_input_seed(770005) if rotation is None else _combine(770005, rotation)
    return generate_input(60, 1024, 0, seed, "nearrank")


@torch.no_grad()
def call(data, enabled, audit=False):
    exact = []

    def eigh(value, *args, **kwargs):
        if value.shape[-1] == 1024:
            exact.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(enabled):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(data, enabled):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _ = call(data, enabled)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main():
    if hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest() != EXPECTED:
        raise RuntimeError("source drift")
    # Compile before timing.
    get_panels(False)
    get_panels(True)
    data = matrix()
    base, base_exact = call(data, False, True)
    trial, trial_exact = call(data, True, True)
    actual = {
        "baseline_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, trial)),
        "baseline_exact": base_exact,
        "candidate_exact": trial_exact,
    }
    del base, trial
    safe = bool(
        actual["baseline_checker"][0]
        and actual["candidate_checker"][0]
        and sum(trial_exact) <= sum(base_exact)
    )
    samples = {"production": [], "candidate": []}
    savings = []
    if safe:
        for enabled in (False, True, True, False) * 2:
            output, _ = call(data, enabled)
            del output
        torch.cuda.synchronize()
        for pair in range(24):
            order = (("production", False), ("candidate", True))
            if pair & 1:
                order = tuple(reversed(order))
            local = {}
            for label, enabled in order:
                value = elapsed(data, enabled)
                samples[label].append(value)
                local[label] = value
            savings.append(local["production"] - local["candidate"])
    timing = {
        "production_median_ms": statistics.median(samples["production"]) if savings else None,
        "candidate_median_ms": statistics.median(samples["candidate"]) if savings else None,
        "paired_saving_median_ms": statistics.median(savings) if savings else None,
        "wins": sum(value > 0 for value in savings),
        "pairs": len(savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }
    rotations = []
    if safe and statistics.median(savings) >= 0.4:
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output, exact = call(rotated, True, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(rotated, output)),
                "exact": exact,
            }
            rotations.append(row)
            safe &= bool(row["checker"][0] and not exact)
            del rotated, output
            if not safe:
                break
    decision = bool(
        safe and timing["paired_saving_median_ms"] >= 0.4
        and timing["wins"] >= 18 and len(rotations) == len(ROTATIONS)
    )
    result = {
        "experiment": "E889 active n768 complete QR",
        "source_sha256": EXPECTED,
        "actual": actual,
        "timing": timing,
        "rotations": rotations,
        "decision": "PROMOTE" if decision else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
