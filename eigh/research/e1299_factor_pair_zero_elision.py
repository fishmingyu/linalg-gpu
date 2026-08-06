"""E1299: test eliding fully-overwritten factor-pair workspace zeroes.

The 96-column panel producers write their complete structural reflector
regions, including the zeros above each right-hand panel.  If that invariant
is true, clearing the full FP32/FP16 192-column workspaces before both panel
launches is pure memory traffic.  This experiment source-locks E1297, checks
isolated stages and full parents, and never edits submission.py.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4"
OUTPUT = ROOT / "results/e1304_factor_pair_zero_elision_retest.json"
ORIGINAL_PAIR = sub._factor_pair
ORIGINAL_PAIR768 = sub._e1186_qr768_factor_pair
ORIGINAL_COMPACT = sub.compact_wy_orthogonalize_1024x384
ORIGINAL_QR768 = sub._nearrank_complete_qr768


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def factor_pair(module, h, tau, index: int, offset: int, active_cols: int):
    batch = h.shape[0]
    rows = 1024 - offset
    v192 = torch.empty((batch, 192, rows), device=h.device).transpose(1, 2)
    h192 = torch.empty(
        (batch, 192, rows), device=h.device, dtype=torch.float16
    ).transpose(1, 2)
    v192.zero_()
    h192.zero_()
    leaf_factor = (
        sub._n1024_rhh_leaf_factor
        if module is None
        else module._n1024_rhh_leaf_factor
    )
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
    t_kernel = (
        sub._n1024_rhh_t_kernel
        if module is None
        else module._n1024_rhh_t_kernel
    )
    t_kernel().launch(
        grid=(batch, 4, 1),
        block=(256, 1, 1),
        args=[t0, t1, bottom, t192],
    )
    if offset + 192 < active_cols:
        trailing = h[:, offset:, offset + 192 : active_cols]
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
    return v192, t192, (
        (offset, v0, t0),
        (offset + 96, v1, t1),
    )


@torch.no_grad()
def factor_pair768(h, tau, index: int, offset: int):
    batch = h.shape[0]
    rows = 768 - offset
    v192 = torch.empty((batch, 192, rows), device=h.device).transpose(1, 2)
    h192 = torch.empty(
        (batch, 192, rows), device=h.device, dtype=torch.float16
    ).transpose(1, 2)
    v192.zero_()
    h192.zero_()
    v0, h0, t0 = sub._e1186_qr768_leaf_factor(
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
    _, h1, t1 = sub._e1186_qr768_leaf_factor(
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
        trailing = h[:, offset:, offset + 192 : 384]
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


@contextmanager
def patched(value):
    sub._factor_pair = ORIGINAL_PAIR if value else factor_pair
    sub._e1186_qr768_factor_pair = ORIGINAL_PAIR768 if value else factor_pair768
    try:
        yield
    finally:
        sub._factor_pair = ORIGINAL_PAIR
        sub._e1186_qr768_factor_pair = ORIGINAL_PAIR768


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_inputs(data):
    compact = []
    inner = []

    def capture_compact(module, matrix, **kwargs):
        compact.append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL_COMPACT(module, matrix, **kwargs)

    def capture_inner(matrix):
        inner.append(matrix.detach().clone())
        return ORIGINAL_QR768(matrix)

    sub.compact_wy_orthogonalize_1024x384 = capture_compact
    sub._nearrank_complete_qr768 = capture_inner
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL_COMPACT
        sub._nearrank_complete_qr768 = ORIGINAL_QR768
    return compact, inner


@torch.no_grad()
def compact_stage(seed, kwargs, value):
    with patched(value):
        return ORIGINAL_COMPACT(None, seed, **kwargs)


@torch.no_grad()
def inner_stage(seed, value):
    with patched(value):
        return ORIGINAL_QR768(seed)


def equality(left, right):
    if isinstance(left, tuple):
        return {
            "q": bool(torch.equal(left[0], right[0])),
            "l": bool(torch.equal(left[1], right[1])),
            "q_max_abs": float((left[0] - right[0]).abs().amax()),
            "l_max_abs": float((left[1] - right[1]).abs().amax()),
        }
    return {
        "equal": bool(torch.equal(left, right)),
        "max_abs": float((left - right).abs().amax()),
        "nonfinite": int((~torch.isfinite(right)).sum()),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    cases = {
        "dense1024": generate_input(
            60, 1024, 2, benchmark_input_seed(75342), "dense"
        ),
        "nearrank1024": generate_input(
            60, 1024, 0, benchmark_input_seed(770005), "nearrank"
        ),
    }
    result = {
        "experiment": "E1299 factor-pair workspace zero elision",
        "submission_sha256": EXPECTED,
        "cases": {},
    }
    for name, data in cases.items():
        compact, inner = capture_inputs(data)
        row = {
            "captured_compact": len(compact),
            "captured_inner": len(inner),
            "stages": [],
        }
        for index, (seed, kwargs) in enumerate(compact):
            old = compact_stage(seed, kwargs, False)
            new = compact_stage(seed, kwargs, True)
            stage = {
                "name": f"compact_{index}",
                "shape": list(seed.shape),
                "kwargs": kwargs,
                "equality": equality(old, new),
            }
            del old, new
            if stage["equality"]["equal"]:
                stage["timing"] = paired(
                    lambda seed=seed, kwargs=kwargs: compact_stage(
                        seed, kwargs, False
                    ),
                    lambda seed=seed, kwargs=kwargs: compact_stage(
                        seed, kwargs, True
                    ),
                    20,
                )
            row["stages"].append(stage)
        for index, seed in enumerate(inner):
            old = inner_stage(seed, False)
            new = inner_stage(seed, True)
            stage = {
                "name": f"inner768_{index}",
                "shape": list(seed.shape),
                "equality": equality(old, new),
            }
            del old, new
            if stage["equality"]["equal"]:
                stage["timing"] = paired(
                    lambda seed=seed: inner_stage(seed, False),
                    lambda seed=seed: inner_stage(seed, True),
                    20,
                )
            row["stages"].append(stage)
        old = parent(data, False)
        new = parent(data, True)
        row["parent_equality"] = equality(old, new)
        row["checker"] = list(check_implementation(data, new))
        del old, new
        if (
            row["checker"][0]
            and row["parent_equality"]["q"]
            and row["parent_equality"]["l"]
        ):
            row["parent_timing"] = paired(
                lambda data=data: parent(data, False),
                lambda data=data: parent(data, True),
                32,
            )
        result["cases"][name] = row
        print(name, json.dumps(row, indent=2), flush=True)
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
