"""E876: oversampled Chebyshev null filter + active160 Ritz split."""
from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e654_mixed512_outer_active128 import compact_panel_source
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e876_rankdef_oversampled_null_ca34738d.json"
ORIGINAL = sub._rankdef_eigh_512_guarded
ORIGINAL_EIGH = torch.linalg.eigh
PANEL_NAMES = ("e876_active160_p0_96", "e876_active160_p1_64")
LOCAL_PANEL_NAME = "e876_local160_active32"
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def panel_kernels():
    source, names = compact_panel_source(
        512,
        160,
        (
            (0, 512, 96, PANEL_NAMES[0]),
            (1, 416, 64, PANEL_NAMES[1]),
        ),
    )
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


@functools.cache
def local32_panel_kernel():
    source, names = compact_panel_source(
        160, 32, ((0, 160, 32, LOCAL_PANEL_NAME),)
    )
    image = sub._fast_nvrtc_compile(source, names[0])
    return sub.CUDAKernel(image, names[0])


@torch.no_grad()
def dependency(v32, tau, width):
    gram = v32.mT @ v32
    triangular = torch.empty_like(gram)
    if width == 96:
        t96 = sub._n352_gau_t_kernels()[1]
        t96.launch(
            (gram.shape[0], 1, 1), (512, 1, 1),
            (gram, tau, triangular, int(tau.stride(0))),
            shared_mem=36864,
        )
        middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
        torch.baddbmm(
            triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
            beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
        )
    else:
        sub._active352_t64_kernel().launch(
            (gram.shape[0], 1, 1), (512, 1, 1),
            (gram, tau, triangular, int(tau.stride(0))),
            shared_mem=36864,
        )
    return triangular


@torch.no_grad()
def active160_complete(matrix):
    batch, rows, active = matrix.shape
    if (rows, active) != (512, 160) or not matrix.is_contiguous():
        raise ValueError(matrix.shape)
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, active), device=matrix.device)
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for panel, width in zip(panel_kernels(), (96, 64)):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
            ).transpose(1, 2)
            panel.launch(
                (batch, 1, 1), ((width // 8) * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32, v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            triangular = dependency(
                v32, tau[:, offset : offset + width], width
            )
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input, v32, transformed,
                    beta=1.0, alpha=-1.0, out=trailing_output,
                )
            source = h
            offset += width

        q = sub._e162_batched_identity512(batch, matrix.device)
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            transformed = (
                triangular.mT @ v32.mT
                if first and offset
                else triangular.mT @ (v32.mT @ active_q)
            )
            torch.baddbmm(
                active_q, v32, transformed,
                beta=1.0, alpha=-1.0, out=active_q,
            )
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def local_active32_complete(matrix):
    """Stable complete QR of a batch of 160x32 positive-range samples."""
    batch, rows, active = matrix.shape
    if (rows, active) != (160, 32) or not matrix.is_contiguous():
        raise ValueError(matrix.shape)
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, active), device=matrix.device)
    v32 = h.new_empty(batch, active, rows).transpose(1, 2)
    v16 = h.new_empty(
        batch, active, rows, dtype=torch.float16
    ).transpose(1, 2)
    local32_panel_kernel().launch(
        (batch, 1, 1), (128, 1, 1),
        (matrix, h, tau, v32, v16),
        shared_mem=(rows * active + active) * 4 + active * 8,
    )
    raw = v32.mT @ v32
    gram = torch.zeros((batch, 64, 64), device=matrix.device)
    padded_tau = torch.zeros((batch, 64), device=matrix.device)
    gram[:, :32, :32] = raw
    padded_tau[:, :32] = tau
    triangular = torch.empty_like(gram)
    sub._active352_t64_kernel().launch(
        (batch, 1, 1), (512, 1, 1),
        (gram, padded_tau, triangular, int(padded_tau.stride(0))),
        shared_mem=36864,
    )
    triangular = triangular[:, :32, :32]
    q = torch.empty((batch, rows, rows), device=matrix.device)
    total = q.numel()
    sub._e162_batched_identity512_kernel[(sub.triton.cdiv(total, 1024),)](
        q, total, N=rows, BLOCK=1024, num_warps=8, num_stages=1
    )
    transformed = triangular.mT @ (v32.mT @ q)
    torch.baddbmm(q, v32, transformed, beta=1.0, alpha=-1.0, out=q)
    return q


@torch.no_grad()
def filtered_seed(data, upper, degree):
    batch, n, _ = data.shape
    seed = torch.eye(n, device=data.device)[:, :160].expand(
        batch, -1, -1
    ).clone()

    def apply(value):
        return (11.0 / 9.0) * value - (20.0 / 9.0) * (
            data @ value
        ) / upper[:, None, None]

    previous = seed
    current = apply(seed)
    for _ in range(2, degree + 1):
        following = 2.0 * apply(current) - previous
        previous, current = current, following
    return sub.normalize_columns_(current)


@torch.no_grad()
def candidate(data, degree, filter_precision="highest"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(filter_precision)
    try:
        batch = data.shape[0]
        ratio = 10.0 ** (1.0 / 383.0)
        trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
        upper = data.diagonal(dim1=-2, dim2=-1).sum(-1) / trace_constant
        filtered = filtered_seed(data, upper, degree)
        full = active160_complete(filtered.contiguous())
        torch.set_float32_matmul_precision("highest")
        active = full[:, :, :160]
        projected160 = active.mT @ data @ active
        projected160 = 0.5 * (projected160 + projected160.mT)
        probes = sub._rademacher_probes(160, 32, data.device)
        positive_sample = projected160 @ probes
        local = local_active32_complete(positive_sample.contiguous())
        extra_positive = active @ local[:, :, :32]
        null = active @ local[:, :, 32:]
        positive = torch.cat((extra_positive, full[:, :, 160:]), dim=-1)

        projected = positive.mT @ data @ positive
        projected = 0.5 * (projected + projected.mT)
        torch.set_float32_matmul_precision("high")
        rotation, positive_values = sub._rankdef_positive384_fast(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (torch.zeros((batch, 128), device=data.device), positive_values),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(variant):
    sub._rankdef_eigh_512_guarded = (
        ORIGINAL if variant is None
        else lambda data: candidate(data, variant[0], variant[1])
    )
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def parent(matrix, variant, audit=False):
    exact = []

    def wrapper(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = wrapper
    try:
        with patched(variant):
            output = sub.custom_kernel(matrix)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, variant, pairs=16):
    base = lambda: parent(matrix, None)[0]
    trial = lambda: parent(matrix, variant)[0]
    for fn in (base, trial, trial, base):
        out = fn(); del out
    torch.cuda.synchronize()
    bs, cs, savings = [], [], []
    for index in range(pairs):
        order = (("base", base), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        bs.append(row["base"]); cs.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "pairs": pairs,
        "base_median_ms": statistics.median(bs),
        "candidate_median_ms": statistics.median(cs),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "base_samples_ms": bs,
        "candidate_samples_ms": cs,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    actual = matrix_for()
    base, base_exact = parent(actual, None, True)
    base_check = check_implementation(actual, base)
    result = {
        "experiment": "E876 oversampled Chebyshev null160 Ritz split",
        "source_hash": observed,
        "baseline_check": base_check,
        "baseline_exact_batches": base_exact,
        "variants": {},
    }
    for degree, precision in (
        (12, "high"), (14, "high"), (16, "high"), (18, "high")
    ):
        error = None
        try:
            trial, exact = parent(actual, (degree, precision), True)
            check = check_implementation(actual, trial)
            finite = bool(torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all())
            del trial
        except Exception as exc:
            error = repr(exc); exact = []; check = (False, error); finite = False
        fallback_nonregression = sum(exact) <= sum(base_exact)
        safe = bool(check[0] and finite and fallback_nonregression)
        entry = {
            "actual_check": check, "finite": finite,
            "exact_batches": exact, "fallback_parity": exact == base_exact,
            "fallback_nonregression": fallback_nonregression,
            "error": error, "rotations": [], "safe_actual": safe,
        }
        print(
            f"degree={degree} precision={precision} actual={check[0]} "
            f"fallback={base_exact}/{exact}",
            flush=True,
        )
        if safe:
            for rotation in ROTATIONS:
                matrix = matrix_for(rotation)
                b, be = parent(matrix, None, True)
                t, te = parent(matrix, (degree, precision), True)
                bc = check_implementation(matrix, b)
                tc = check_implementation(matrix, t)
                row = {
                    "rotation": rotation,
                    "baseline_check": bc, "candidate_check": tc,
                    "baseline_exact_batches": be,
                    "candidate_exact_batches": te,
                    "fallback_parity": be == te,
                    "fallback_nonregression": sum(te) <= sum(be),
                }
                row["passed"] = bool(
                    bc[0] and tc[0] and row["fallback_nonregression"]
                )
                entry["rotations"].append(row)
                safe &= row["passed"]
                print(
                    f"  rotation={rotation} pass={row['passed']} "
                    f"fallback={be}/{te}", flush=True,
                )
                del b, t, matrix
                if not safe:
                    break
        entry["safe"] = safe
        entry["precision"] = precision
        entry["parent_timing"] = (
            paired(actual, (degree, precision)) if safe else None
        )
        if entry["parent_timing"]:
            print(entry["parent_timing"], flush=True)
        result["variants"][f"{degree}_{precision}"] = entry
    winners = [
        degree for degree, entry in result["variants"].items()
        if entry["safe"] and entry["parent_timing"]
        and entry["parent_timing"]["paired_saving_median_ms"] >= 0.75
        and entry["parent_timing"]["wins"] >= 12
    ]
    result["winners"] = winners
    result["decision"] = "PROMOTE" if winners else "NO_GO"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], winners, flush=True)


if __name__ == "__main__":
    main()
