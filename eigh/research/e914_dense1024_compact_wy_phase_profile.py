"""E914: launch-boundary profile of the active dense1024 compact-WY factor."""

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
ORIGINAL_LEAF = sub._n1024_rhh_leaf_factor
ORIGINAL_PAIR = sub._factor_pair
ORIGINAL_TAIL = sub._dense1024_qr_tail128_factor
ORIGINAL_COMPACT = sub.compact_wy_orthogonalize_1024x384
RECORDS = []


def event():
    return torch.cuda.Event(enable_timing=True)


def profiled_leaf(h, tau, index, offset, parent_v, parent_h, right):
    marks = [event() for _ in range(6)]
    marks[0].record()
    batch = int(h.shape[0])
    rows = sub.N1024 - int(offset)
    panel = h[:, offset:, offset : offset + 96]
    panel_tau = tau[:, offset : offset + 96]
    kernels = sub._n1024_rhh_right_kernels() if right else sub._n1024_rhh_left_kernels()
    kernels[index].launch(
        grid=(batch * 2, 1, 1),
        block=(384, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    marks[1].record()
    if right:
        v = parent_v[:, 96:, 96:]
        vh = parent_h[:, 96:, 96:]
    else:
        v = parent_v[:, :, :96]
        vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.transpose(1, 2), vh, out_dtype=torch.float32)
    marks[2].record()
    tt = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        grid=(batch, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, tt, int(tau.stride(0))],
    )
    marks[3].record()
    mid = torch.bmm(gram[:, 64:, :64], tt[:, :64, :64])
    marks[4].record()
    torch.baddbmm(
        tt[:, 64:, :64],
        tt[:, 64:, 64:],
        mid,
        beta=0.0,
        alpha=-1.0,
        out=tt[:, 64:, :64],
    )
    marks[5].record()
    RECORDS.append(
        {
            "kind": "leaf",
            "index": index,
            "offset": offset,
            "right": right,
            "marks": marks,
            "names": ("panel", "gram", "t_diag", "t_mid", "t_bottom"),
        }
    )
    return v, vh, tt


def profiled_pair(*args, **kwargs):
    begin, end = event(), event()
    begin.record()
    output = ORIGINAL_PAIR(*args, **kwargs)
    end.record()
    RECORDS.append(
        {
            "kind": "pair",
            "offset": args[4] if len(args) > 4 else kwargs["offset"],
            "marks": (begin, end),
            "names": ("total",),
        }
    )
    return output


def profiled_tail(*args, **kwargs):
    begin, end = event(), event()
    begin.record()
    output = ORIGINAL_TAIL(*args, **kwargs)
    end.record()
    RECORDS.append(
        {"kind": "tail", "marks": (begin, end), "names": ("total",)}
    )
    return output


def profiled_compact(*args, **kwargs):
    begin, end = event(), event()
    begin.record()
    output = ORIGINAL_COMPACT(*args, **kwargs)
    end.record()
    RECORDS.append(
        {"kind": "compact", "marks": (begin, end), "names": ("total",)}
    )
    return output


@contextmanager
def patched():
    sub._n1024_rhh_leaf_factor = profiled_leaf
    sub._factor_pair = profiled_pair
    sub._dense1024_qr_tail128_factor = profiled_tail
    sub.compact_wy_orthogonalize_1024x384 = profiled_compact
    try:
        yield
    finally:
        sub._n1024_rhh_leaf_factor = ORIGINAL_LEAF
        sub._factor_pair = ORIGINAL_PAIR
        sub._dense1024_qr_tail128_factor = ORIGINAL_TAIL
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL_COMPACT


def resolve(records):
    output = []
    for record in records:
        marks = record.pop("marks")
        record["milliseconds"] = {
            name: float(marks[index].elapsed_time(marks[index + 1]))
            for index, name in enumerate(record.pop("names"))
        }
        output.append(record)
    return output


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342))
    sub.custom_kernel(data)
    torch.cuda.synchronize()

    runs = []
    for repeat in range(9):
        RECORDS.clear()
        clear_l2_cache()
        with patched():
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        checker = check_implementation(data, output)
        rows = resolve([dict(row) for row in RECORDS])
        runs.append(rows)
        print(repeat, checker, rows, flush=True)

    keys = {}
    for rows in runs:
        for row in rows:
            identity = (row["kind"], row.get("offset"), row.get("index"), row.get("right"))
            for phase, value in row["milliseconds"].items():
                keys.setdefault((*identity, phase), []).append(value)
    medians = {
        repr(key): statistics.median(values) for key, values in keys.items()
    }
    result = {
        "experiment": "E914 dense1024 compact-WY phase profile",
        "submission_sha256": digest,
        "runs": runs,
        "medians_ms": medians,
    }
    path = ROOT / "results/e914_dense1024_compact_wy_phase_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"medians_ms": medians}, indent=2), flush=True)


if __name__ == "__main__":
    main()
