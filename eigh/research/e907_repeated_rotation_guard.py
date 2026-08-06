"""E907: fuse repeated512 Sylvester rotation construction and risk guard."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import linecache
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "428b7090da7c84e76cbc885ecd706aa91ba39281ce7c9a11f2b1ca54b415e53d"
ORIGINAL = sub.mixed_repeated_krylov_eigh


@triton.jit
def _rotation_guard_kernel(
    projected,
    values,
    rotation,
    risk,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    chunk = tl.program_id(1)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N * N
    row = linear // N
    column = linear - row * N
    projected_value = tl.load(
        projected + batch * N * N + linear, mask=mask, other=0.0
    )
    row_value = tl.load(
        values + batch * N + row, mask=mask, other=0.0
    )
    column_value = tl.load(
        values + batch * N + column, mask=mask, other=0.0
    )
    cross_group = row // 32 != column // 32
    delta = column_value - row_value
    value = tl.where(mask & cross_group, projected_value / delta, 0.0)
    tl.store(rotation + batch * N * N + linear, value, mask=mask)
    hit = tl.max(
        tl.where(mask & (tl.abs(value) > 0.05), 1, 0), axis=0
    )
    tl.atomic_or(risk + batch, hit)


@torch.no_grad()
def fused_rotation(projected, values):
    batch, n, _ = projected.shape
    rotation = torch.empty_like(projected)
    risk = torch.zeros(
        (batch,), device=projected.device, dtype=torch.int32
    )
    block = 4096
    _rotation_guard_kernel[(batch, triton.cdiv(n * n, block))](
        projected,
        values,
        rotation,
        risk,
        N=n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return rotation, risk != 0


source = inspect.getsource(ORIGINAL).replace(
    "def mixed_repeated_krylov_eigh(", "def candidate_repeated(", 1
)
old_rotation = '''        group = torch.arange(n, device=data.device) // width
        cross_group = group[:, None] != group[None, :]
        delta = values[:, None, :] - values[:, :, None]
        safe_delta = torch.where(cross_group[None], delta, 1.0)
        rotation = torch.where(
            cross_group[None], projected / safe_delta, 0.0
        )
        rotation = 0.5 * (rotation - rotation.mT)'''
new_rotation = '''        rotation, repeated_risk = _fused_rotation(
            projected, values
        )'''
if source.count(old_rotation) != 1:
    raise RuntimeError("repeated rotation source anchor changed")
source = source.replace(old_rotation, new_rotation, 1)
old_return = '''    torch.set_float32_matmul_precision(previous)
    return vectors, values'''
new_return = '''    torch.set_float32_matmul_precision(previous)
    if (
        n == 512
        and seed_width == 40
        and bool(repeated_risk.any().item())
    ):
        exact_values, exact_vectors = torch.linalg.eigh(
            data[repeated_risk].contiguous()
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[repeated_risk] = exact_vectors
        values[repeated_risk] = exact_values
    return vectors, values'''
if source.count(old_return) != 1:
    raise RuntimeError("repeated return source anchor changed")
source = source.replace(old_return, new_return, 1)
namespace = dict(sub.__dict__)
namespace["_fused_rotation"] = fused_rotation
generated_filename = "<e907_fused_repeated_rotation_guard>"
linecache.cache[generated_filename] = (
    len(source), None, source.splitlines(True), generated_filename
)
exec(compile(source, generated_filename, "exec"), namespace)
CANDIDATE = namespace["candidate_repeated"]


@contextmanager
def patched(candidate):
    sub.mixed_repeated_krylov_eigh = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL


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


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    for candidate in (False, True):
        output = parent(actual, candidate)
        print("actual", candidate, check_implementation(actual, output))
        del output
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for pair in range(16):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            local[candidate] = elapsed(
                lambda candidate=candidate: parent(actual, candidate)
            )
            samples[candidate].append(local[candidate])
        savings.append(local[False] - local[True])
    failing = generate_input(
        640,
        512,
        2,
        benchmark_input_seed(_combine(770001, 314159265)),
        "mixed",
    )
    checks = {}
    for candidate in (False, True):
        output = parent(failing, candidate)
        torch.cuda.synchronize()
        checks[str(candidate)] = list(check_implementation(failing, output))
        del output
    result = {
        "experiment": "E907 fused repeated512 rotation guard",
        "submission_sha256": digest,
        "timing": {
            "median_ms": {
                str(key): statistics.median(value)
                for key, value in samples.items()
            },
            "samples_ms": {str(k): v for k, v in samples.items()},
            "paired_savings_ms": savings,
            "median_paired_saving_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0 for value in savings),
        },
        "failing_rotation_checks": checks,
    }
    path = ROOT / "results/e907_repeated_rotation_guard_428b7090.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
