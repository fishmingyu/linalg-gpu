"""E1658: one grouped Triton launch for n352's two diagonal children."""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1658_n352_grouped_diagonal_children.json"
ORIGINAL = sub._e202_n352_low_only_split
ROTATIONS = (17, 5907, 99173, 20260703)
CONFIGS = (
    (64, 64, 8, 3, "tf32"),
    (64, 32, 4, 3, "tf32"),
    (32, 64, 4, 3, "tf32"),
    (64, 32, 8, 3, "tf32"),
    (64, 64, 8, 3, "tf32x3"),
)


@triton.jit
def _grouped_diagonal_children(
    left,
    basis,
    output,
    batch: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PRECISION: tl.constexpr,
):
    child_batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    high = child_batch >= batch
    matrix = child_batch - tl.where(high, batch, 0)
    offset = tl.where(high, 176, 0)
    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in tl.range(0, 352, BLOCK_K, num_stages=3):
        inner = start + tl.arange(0, BLOCK_K)
        a = tl.load(
            left
            + matrix * 352 * 352
            + (offset + rows[:, None]) * 352
            + inner[None, :],
            mask=(rows[:, None] < 176) & (inner[None, :] < 352),
            other=0.0,
        )
        b = tl.load(
            basis
            + matrix * 352 * 352
            + inner[:, None] * 352
            + offset
            + cols[None, :],
            mask=(inner[:, None] < 352) & (cols[None, :] < 176),
            other=0.0,
        )
        accumulator += tl.dot(a, b, input_precision=PRECISION)
    tl.store(
        output
        + child_batch * 176 * 176
        + rows[:, None] * 176
        + cols[None, :],
        accumulator,
        mask=(rows[:, None] < 176) & (cols[None, :] < 176),
    )


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def grouped(left, basis, config):
    block_m, block_n, warps, stages, precision = config
    batch = left.shape[0]
    output = torch.empty(
        (batch * 2, 176, 176), device=left.device, dtype=left.dtype
    )
    _grouped_diagonal_children[
        (batch * 2, triton.cdiv(176, block_m), triton.cdiv(176, block_n))
    ](
        left,
        basis,
        output,
        batch=batch,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=32,
        PRECISION=precision,
        num_warps=warps,
        num_stages=stages,
    )
    return output


def build_candidate(config):
    source = inspect.getsource(ORIGINAL).replace(
        "def _e202_n352_low_only_split (",
        "def e1658_n352_low_only_split (",
        1,
    )
    old = '''    transformed =basis .mT @data @basis 
    torch .set_float32_matmul_precision (previous )
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
'''
    new = '''    left =basis .mT @data 
    children =e1658_grouped_children (left ,basis )
    torch .set_float32_matmul_precision (previous )
'''
    if source.count(old) != 1:
        raise RuntimeError("n352 transformed-child anchor changed")
    namespace = dict(sub.__dict__)
    namespace["e1658_grouped_children"] = (
        lambda left, basis, value=config: grouped(left, basis, value)
    )
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1658_n352_low_only_split"]


@contextmanager
def patched(candidate):
    sub._e202_n352_low_only_split = candidate or ORIGINAL
    try:
        yield
    finally:
        sub._e202_n352_low_only_split = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, candidate, pairs=20):
    for value in (None, candidate, candidate, None):
        output = parent(data, value)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (None, candidate) if pair % 2 == 0 else (candidate, None)
        local = {}
        for value in order:
            label = "candidate" if value is candidate else "production"
            local[label] = elapsed(lambda item=value: parent(data, item))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def matrix_for(rotation=None):
    declared = 123456 if rotation is None else _combine(123456, rotation)
    return generate_input(
        40, 352, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    actual = matrix_for()
    production = parent(actual, None)
    rows = []
    candidates = []
    for config in CONFIGS:
        candidate = build_candidate(config)
        output = parent(actual, candidate)
        checker = list(check_implementation(actual, output))
        difference = {
            "vectors_max_abs": float((production[0] - output[0]).abs().amax()),
            "values_max_abs": float((production[1] - output[1]).abs().amax()),
        }
        timing = paired(actual, candidate) if checker[0] else None
        row = {
            "config": list(config),
            "checker": checker,
            "difference": difference,
            "parent_ab": timing,
        }
        rows.append(row)
        candidates.append(candidate)
        print(json.dumps(row), flush=True)
    passing = [
        (row["parent_ab"]["paired_saving_median_ms"], index)
        for index, row in enumerate(rows)
        if row["checker"][0] and row["parent_ab"] is not None
    ]
    best_saving, best_index = max(passing, default=(-1.0, -1))
    rotations = []
    if best_index >= 0 and best_saving >= 0.04:
        best = candidates[best_index]
        for rotation in ROTATIONS:
            data = matrix_for(rotation)
            output = parent(data, best)
            rotations.append(
                {
                    "rotation": rotation,
                    "checker": list(check_implementation(data, output)),
                }
            )
    result = {
        "experiment": "E1658 n352 grouped diagonal children",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "variants": rows,
        "best_index": best_index,
        "best_paired_saving_ms": best_saving,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if best_saving >= 0.04
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
