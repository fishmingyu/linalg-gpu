"""E915: detailed phase profile of dense1024 compact-WY factor pairs."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
ORIGINAL_PAIR = sub._factor_pair
RECORDS = []


def event():
    return torch.cuda.Event(enable_timing=True)


def profiled_pair(module, h, tau, index, offset, active_cols):
    batch = h.shape[0]
    rows = 1024 - offset
    marks = [event() for _ in range(12)]
    marks[0].record()
    v192 = torch.empty((batch, 192, rows), device=h.device).transpose(1, 2)
    h192 = torch.empty(
        (batch, 192, rows), device=h.device, dtype=torch.float16
    ).transpose(1, 2)
    v192.zero_()
    h192.zero_()
    marks[1].record()
    leaf_factor = sub._n1024_rhh_leaf_factor if module is None else module._n1024_rhh_leaf_factor
    v0, h0, t0 = leaf_factor(h, tau, index, offset, v192, h192, False)
    marks[2].record()
    right_panel = h[:, offset:, offset + 96 : offset + 192]
    inner = v0.mT @ right_panel
    marks[3].record()
    transformed = t0 @ inner
    marks[4].record()
    torch.baddbmm(
        right_panel,
        h0,
        transformed.half(),
        beta=1.0,
        alpha=-1.0,
        out=right_panel,
        out_dtype=torch.float32,
    )
    marks[5].record()
    v1, h1, t1 = leaf_factor(h, tau, index + 1, offset + 96, v192, h192, True)
    marks[6].record()
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    marks[7].record()
    middle = t1 @ cross.mT
    marks[8].record()
    bottom = middle @ t0
    marks[9].record()
    t192 = torch.empty((batch, 192, 192), device=h.device)
    t_kernel = sub._n1024_rhh_t_kernel if module is None else module._n1024_rhh_t_kernel
    t_kernel().launch(
        grid=(batch, 4, 1),
        block=(256, 1, 1),
        args=[t0, t1, bottom, t192],
    )
    marks[10].record()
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
    marks[11].record()
    RECORDS.append(
        {
            "offset": offset,
            "marks": marks,
            "names": (
                "alloc_zero",
                "leaf_left",
                "right_inner",
                "right_t",
                "right_apply",
                "leaf_right",
                "cross",
                "bottom_left",
                "bottom_right",
                "assemble_t192",
                "trailing_update",
            ),
        }
    )
    return v192, t192, ((offset, v0, t0), (offset + 96, v1, t1))


@contextmanager
def patched():
    sub._factor_pair = profiled_pair
    try:
        yield
    finally:
        sub._factor_pair = ORIGINAL_PAIR


def resolve(row):
    marks = row["marks"]
    return {
        "offset": row["offset"],
        "milliseconds": {
            name: float(marks[index].elapsed_time(marks[index + 1]))
            for index, name in enumerate(row["names"])
        },
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342))
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    runs = []
    for repeat in range(11):
        RECORDS.clear()
        clear_l2_cache()
        with patched():
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        rows = [resolve(row) for row in RECORDS]
        runs.append(rows)
        print(repeat, check_implementation(data, output), rows, flush=True)

    series = {}
    for rows in runs:
        for row in rows:
            for phase, value in row["milliseconds"].items():
                series.setdefault((row["offset"], phase), []).append(value)
    medians = {repr(key): statistics.median(values) for key, values in series.items()}
    result = {
        "experiment": "E915 dense1024 factor-pair phase profile",
        "submission_sha256": digest,
        "runs": runs,
        "medians_ms": medians,
    }
    path = ROOT / "results/e915_dense1024_factor_pair_phase_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"medians_ms": medians}, indent=2), flush=True)


if __name__ == "__main__":
    main()
