"""E918: screen 8-column/warp DSM Householder panels for dense1024."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
ORIGINAL_LEAF = sub._n1024_rhh_leaf_factor
ROWS = (1024, 928, 832, 736)
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def vec8_source(right):
    source = sub._n1024_rhh_direct_source(right)
    side = "right" if right else "left"
    names = []
    for index, rows in enumerate(ROWS):
        old_name = f"qr2_gau_n1024_p{index}"
        new_name = f"e918_vec8_{side}_p{index}"
        names.append(new_name)
        wrapper = (
            f'__launch_bounds__(384, 1)\nvoid {old_name}'
        )
        replacement = (
            f'__launch_bounds__(192, 1)\nvoid {new_name}'
        )
        if wrapper not in source:
            raise RuntimeError(f"wrapper source drift: {old_name}")
        source = source.replace(wrapper, replacement, 1)
        body = f"qr2_gau_panel_body<{rows}, 96, 1024, 4>"
        if body not in source:
            raise RuntimeError(f"body source drift: {body}")
        source = source.replace(
            body, f"qr2_gau_panel_body<{rows}, 96, 1024, 8>", 1
        )
    return source, tuple(names)


@cache
def vec8_kernels(right):
    source, names = vec8_source(right)
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


def candidate_leaf(h, tau, index, offset, parent_v, parent_h, right):
    batch = int(h.shape[0])
    rows = sub.N1024 - int(offset)
    panel = h[:, offset:, offset : offset + 96]
    panel_tau = tau[:, offset : offset + 96]
    kernels = vec8_kernels(right)
    kernels[index].launch(
        grid=(batch * 2, 1, 1),
        block=(192, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    if right:
        v = parent_v[:, 96:, 96:]
        vh = parent_h[:, 96:, 96:]
    else:
        v = parent_v[:, :, :96]
        vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.transpose(1, 2), vh, out_dtype=torch.float32)
    tt = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        grid=(batch, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, tt, int(tau.stride(0))],
    )
    mid = torch.bmm(gram[:, 64:, :64], tt[:, :64, :64])
    torch.baddbmm(
        tt[:, 64:, :64],
        tt[:, 64:, 64:],
        mid,
        beta=0.0,
        alpha=-1.0,
        out=tt[:, 64:, :64],
    )
    return v, vh, tt


@contextmanager
def patched(candidate):
    sub._n1024_rhh_leaf_factor = candidate_leaf if candidate else ORIGINAL_LEAF
    try:
        yield
    finally:
        sub._n1024_rhh_leaf_factor = ORIGINAL_LEAF


def data_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared))


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        data = data_for(rotation)
        output = parent(data, True)
        torch.cuda.synchronize()
        checker = check_implementation(data, output)
        checks.append({"rotation": rotation, "checker": list(checker)})
        print(rotation, checker, flush=True)
        if not checker[0]:
            break
    timing = None
    if len(checks) == 7 and all(row["checker"][0] for row in checks):
        data = data_for()
        parent(data, False); parent(data, True); torch.cuda.synchronize()
        samples = {False: [], True: []}; savings = []
        for pair in range(24):
            order = (False, True) if pair % 2 == 0 else (True, False)
            row = {}
            for candidate in order:
                row[candidate] = elapsed(
                    lambda candidate=candidate: parent(data, candidate)
                )
                samples[candidate].append(row[candidate])
            savings.append(row[False] - row[True])
        timing = {
            "median_ms": {str(k): statistics.median(v) for k, v in samples.items()},
            "median_paired_saving_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "samples_ms": {str(k): v for k, v in samples.items()},
            "savings_ms": savings,
        }
        print(timing, flush=True)
    result = {
        "experiment": "E918 dense1024 DSM Householder panel vec8",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
    }
    path = ROOT / "results/e918_dense1024_panel_vec8_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
