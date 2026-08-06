"""E995d: current-source audit of one-launch persistent n176 replay."""

from __future__ import annotations

import contextlib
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
from research import _tmp_gpu3_n176_opt as prototype
from utils import clear_l2_cache


EXPECTED_HASH = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e995d_n176_persistent_replay_e33fa851.json"
ORIGINAL = sub._tensor_wy_backtransform_saved_


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for():
    return generate_input(
        40, 176, 1, benchmark_input_seed(423011), "dense"
    )


@torch.no_grad()
def capture(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    torch.cuda.synchronize()
    return vectors, saved, values


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timing(function, repeats=30):
    for _ in range(4):
        function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


@contextlib.contextmanager
def variant(columns: int | None):
    if columns is None:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL
    else:
        def replay(vectors, saved, **kwargs):
            if vectors.shape[-1] == 176:
                return prototype.persistent_replay(
                    vectors, saved, columns=columns
                )
            return ORIGINAL(vectors, saved, **kwargs)
        sub._tensor_wy_backtransform_saved_ = replay
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL


@torch.no_grad()
def parent(data, columns):
    with variant(columns):
        return sub.custom_kernel(data)


def paired(data, columns, pairs=30):
    for local in (None, columns, columns, None):
        parent(data, local)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for index in range(pairs):
        order = (None, columns) if not index & 1 else (columns, None)
        row = {local: elapsed(lambda local=local: parent(data, local)) for local in order}
        base.append(row[None]); candidate.append(row[columns])
        savings.append(row[None] - row[columns])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix_for()
    vectors, saved, values = capture(data)
    reference = ORIGINAL(vectors.clone(), saved)
    torch.cuda.synchronize()
    rows = {
        "tensor": {
            "timing": timing(lambda: ORIGINAL(vectors.clone(), saved))
        }
    }
    for columns in (4, 8, 16, 32):
        output = prototype.persistent_replay(
            vectors.clone(), saved, columns=columns
        )
        maximum = float((reference - output).abs().amax())
        local_checker = list(check_implementation(data, (output, values)))
        stage = timing(
            lambda columns=columns: prototype.persistent_replay(
                vectors.clone(), saved, columns=columns
            )
        )
        rows[str(columns)] = {
            "max_abs_vs_tensor": maximum,
            "checker": local_checker,
            "timing": stage,
        }
        print(columns, rows[str(columns)], flush=True)
    passing = [
        columns for columns in (4, 8, 16, 32)
        if rows[str(columns)]["checker"][0]
    ]
    selected = min(
        passing,
        key=lambda columns: rows[str(columns)]["timing"]["median_ms"],
        default=None,
    )
    parent_timing = None
    parent_checker = None
    if selected is not None:
        output = parent(data, selected)
        parent_checker = list(check_implementation(data, output))
        if parent_checker[0]:
            parent_timing = paired(data, selected)
    decision = (
        "PROMOTE"
        if parent_timing
        and parent_timing["paired_saving_median_ms"] >= 0.03
        and parent_timing["wins"] >= 24
        else "NO_GO"
    )
    result = {
        "experiment": "E995d n176 one-launch persistent replay",
        "submission_sha256": digest,
        "variants": rows,
        "selected": selected,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
