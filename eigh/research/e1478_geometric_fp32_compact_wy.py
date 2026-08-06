"""E1478: FP32 compact-WY construction to eliminate geometric full Newton."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1476_geometric_structured_completion_repair as common
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = common.EXPECTED
OUTPUT = ROOT / "results/e1478_geometric_fp32_compact_wy.json"
ORIGINAL = sub._active352_completion


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def t96(v, tau):
    batch = v.shape[0]
    gram = torch.bmm(v.mT, v)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        (batch, 1, 1), (512, 1, 1),
        (gram, tau, triangular, int(tau.stride(0))), shared_mem=36864,
    )
    middle = torch.bmm(gram[:, 64:, :64], triangular[:, :64, :64])
    torch.baddbmm(
        triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
        beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
    )
    return triangular


def root_leaf(h, tau, index, offset, parent_v, parent_h, right):
    batch, rows = int(h.shape[0]), 1024 - int(offset)
    panel = h[:, offset:, offset:offset + 96]
    panel_tau = tau[:, offset:offset + 96]
    kernels = (sub._n1024_rhh_right_kernels() if right
               else sub._n1024_rhh_left_kernels())
    kernels[index].launch(
        grid=(batch * 2, 1, 1), block=(384, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    v = parent_v[:, 96:, 96:] if right else parent_v[:, :, :96]
    return v, t96(v, panel_tau)


def accurate_first_pair(h, tau, index, offset, active_cols):
    batch, rows = h.shape[0], 1024 - offset
    v192 = h.new_empty(batch, 192, rows).transpose(1, 2)
    h192 = h.new_empty(batch, 192, rows, dtype=torch.float16).transpose(1, 2)
    v0, t0 = root_leaf(h, tau, index, offset, v192, h192, False)
    right = h[:, offset:, offset + 96:offset + 192]
    transformed = t0 @ (v0.mT @ right)
    torch.baddbmm(right, v0, transformed, beta=1.0, alpha=-1.0, out=right)
    v1, t1 = root_leaf(h, tau, index + 1, offset + 96,
                       v192, h192, True)
    cross = v0[:, 96:, :].mT @ v1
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
    return v192, t192, ()


def active_leaf96(h, tau, parent_v, parent_h):
    batch, rows = h.shape[0], 832
    panel = h[:, 192:, 192:288]
    panel_tau = tau[:, 192:288]
    sub._active352_left_kernel().launch(
        (batch * 2, 1, 1), (384, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
    )
    v = parent_v[:, :, :96]
    return v, t96(v, panel_tau)


def active_leaf64(h, tau, parent_v, parent_h):
    batch, rows = h.shape[0], 736
    panel = h[:, 288:, 288:352]
    panel_tau = tau[:, 288:352]
    sub._active352_right_kernel().launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 32 + 64) * 4 + 64 * 8,
    )
    v = parent_v[:, 96:, 96:160]
    gram = torch.bmm(v.mT, v)
    triangular = torch.empty_like(gram)
    sub._active352_t64_kernel().launch(
        (batch, 1, 1), (512, 1, 1),
        (gram, panel_tau, triangular, int(tau.stride(0))),
        shared_mem=3 * 64 * 64 * 4,
    )
    return v, triangular


def accurate_second_pair(h, tau):
    batch, rows = h.shape[0], 832
    v160 = torch.zeros((batch, 160, rows), device=h.device).transpose(1, 2)
    h160 = torch.zeros((batch, 160, rows), device=h.device,
                       dtype=torch.float16).transpose(1, 2)
    v0, t0 = active_leaf96(h, tau, v160, h160)
    right = h[:, 192:, 288:352]
    transformed = t0 @ (v0.mT @ right)
    torch.baddbmm(right, v0, transformed, beta=1.0, alpha=-1.0, out=right)
    v1, t1 = active_leaf64(h, tau, v160, h160)
    cross = v0[:, 96:, :].mT @ v1
    bottom = (t1 @ cross.mT) @ t0
    t160 = torch.empty((batch, 160, 160), device=h.device)
    sub._active352_t160_kernel().launch(
        (batch, 1, 1), (256, 1, 1),
        (t0, t1, bottom, t160, batch),
    )
    return v160, t160


def build(first_accurate, second_accurate, replay_precision):
    source = inspect.getsource(ORIGINAL)
    name = (f"e1478_active352_f{int(first_accurate)}s{int(second_accurate)}_"
            f"{replay_precision}")
    source = source.replace("def _active352_completion ", f"def {name} ", 1)
    if first_accurate:
        source = source.replace("_factor_pair (None ,h ,tau ,0 ,0 ,352 )",
                                "accurate_first_pair (h ,tau ,0 ,0 ,352 )", 1)
    if second_accurate:
        source = source.replace("_active352_factor_pair160 (h ,tau )",
                                "accurate_second_pair (h ,tau )", 1)
    anchor = "        result =_e392_batched_identity1024"
    if replay_precision == "highest":
        source = source.replace(
            anchor,
            '        torch .set_float32_matmul_precision ("highest")\n' + anchor,
            1,
        )
    newton = """        gram =result .mT @result 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        result =result @gram 
"""
    source = source.replace(newton, "", 1)
    namespace = dict(sub.__dict__)
    namespace.update(accurate_first_pair=accurate_first_pair,
                     accurate_second_pair=accurate_second_pair)
    exec(source, namespace)
    return namespace[name]


@contextmanager
def patched(function):
    sub._active352_completion = function
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


def parent(matrix, function=None):
    if function is None:
        return sub.custom_kernel(matrix)
    with patched(function):
        return sub.custom_kernel(matrix)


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
    actual = common.matrix_for()
    rows = []
    for first in (False, True):
        for second in (False, True):
            if not first and not second:
                continue
            for replay in ("high", "highest"):
                function = build(first, second, replay)
                output = parent(actual, function)
                check = list(check_implementation(actual, output))
                rotations = []
                if check[0]:
                    for rotation in (17, 5907, 99173, 20260703):
                        matrix = common.matrix_for(rotation)
                        candidate = parent(matrix, function)
                        rotations.append({"rotation": rotation,
                                          "checker": list(check_implementation(matrix, candidate))})
                        if not rotations[-1]["checker"][0]:
                            break
                viable = check[0] and all(x["checker"][0] for x in rotations)
                samples = [elapsed(lambda: parent(actual, function))
                           for _ in range(7)] if viable else []
                row = {"first_fp32": first, "second_fp32": second,
                       "replay": replay, "checker": check,
                       "rotations": rotations, "samples_ms": samples,
                       "median_ms": statistics.median(samples) if samples else None}
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    baseline = [elapsed(lambda: parent(actual)) for _ in range(9)]
    OUTPUT.write_text(json.dumps({
        "experiment": "E1478 geometric FP32 compact-WY",
        "submission_sha256": EXPECTED,
        "baseline_samples_ms": baseline,
        "baseline_median_ms": statistics.median(baseline),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
