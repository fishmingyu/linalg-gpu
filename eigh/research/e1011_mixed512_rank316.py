"""E1011: rank-316 screen for the pooled mixed512 dense/PSD route.

Rank 312 is fast but loses numerically meaningful directions on rotated
mixed batches.  Rank 316 is the next reducer-friendly size (divisible by the
four-reflector panel width) and drops only four columns from production.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e995c_mixed512_adaptive_rank312 as r312
from research import e980_dense512_n312_tf32_replay as replay_impl
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53"
OUTPUT = ROOT / "results/e1011_mixed512_rank316_c7ba2c2c.json"
N = 316
TRI = N * (N + 1) // 2
REDUCE_NAME = "e1011_reduce316_block4"
SOLVE_NAME = "e1011_solve316_cluster2"
REDUCE_SHARED = (TRI + 2 * 4 * N + N + 32 + 2 * 4) * 4
SOLVE_SHARED = (TRI + 5 * N + 16) * 4
ORIGINAL = sub.mixed_dense_fast
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729, 271828, 314159, 8675309, 104729)


def source_hash() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@sub.memo(maxsize=1)
def reduce_kernel():
    source = sub._e147_reduce320_source()
    source = source.replace(
        "constexpr int N=320,TRI=N*(N+1)/2,B=4;",
        "constexpr int N=316,TRI=N*(N+1)/2,B=4;",
    ).replace(sub._E147_REDUCE320_NAME, REDUCE_NAME)
    if "N=320" in source:
        raise RuntimeError("unreplaced n320 reduction anchor")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, REDUCE_NAME), REDUCE_NAME)


@sub.memo(maxsize=1)
def solve_kernel():
    source = (
        sub._e147_solve320_source()
        .replace("constexpr int N = 320;", "constexpr int N = 316;")
        .replace("constexpr int HALF = 160;", "constexpr int HALF = 158;")
        .replace(sub._E147_SOLVE320_NAME, SOLVE_NAME)
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS anchor changed")
    source = source.replace("local_eigen += 16", "local_eigen += 32", 1)
    if "N = 320" in source or "HALF = 160" in source:
        raise RuntimeError("unreplaced n320 solve anchor")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, SOLVE_NAME), SOLVE_NAME)


@torch.no_grad()
def owned(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, N), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    reduce_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=REDUCE_SHARED,
    )
    solve_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=SOLVE_SHARED,
    )
    return replay_impl.replay(vectors, saved), values


@torch.no_grad()
def merge(top: torch.Tensor, tail: torch.Tensor, top_values: torch.Tensor):
    batch = top.shape[0]
    values = torch.empty((batch, 512), device=top.device)
    counts = torch.empty((batch,), device=top.device, dtype=torch.int32)
    r312._merge_values[(batch,)](
        top_values, values, counts, R=N, num_warps=8, num_stages=1
    )
    vectors = torch.empty((batch, 512, 512), device=top.device)
    r312._merge_vectors[(triton.cdiv(vectors.numel(), 1024),)](
        top,
        tail,
        counts,
        vectors,
        vectors.numel(),
        tail.stride(0),
        tail.stride(1),
        R=N,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


@torch.no_grad()
def candidate(data: torch.Tensor, *, hybrid_solver=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = sub.normalize_columns_(data @ data[:, :, :N])
        padded = torch.empty((batch, n, 320), device=data.device)
        padded[:, :, :N] = basis
        padded[:, :, N:] = torch.eye(n, device=data.device)[:, N:320]
        complete = sub.mixed_qr_active(padded.contiguous(), complete=True, module=None)
        top = complete[:, :, :N]
        tail = complete[:, :, N:]
        rotation, top_values = owned(top.mT @ data @ top)
        vectors, values = merge(top @ rotation, tail, top_values)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled: bool):
    sub.mixed_dense_fast = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL


@torch.no_grad()
def call(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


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


def paired(old, new, pairs):
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {name: elapsed(function) for name, function in order}
        base.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest} from {sub.__file__}")
    data = mixed()
    unified = r312.capture_unified(data)
    stage_output = candidate(unified)
    stage_checker = list(check_implementation(unified, stage_output))
    del stage_output
    stage_timing = paired(lambda: ORIGINAL(unified), lambda: candidate(unified), 16)
    output = call(data, True)
    full_checker = list(check_implementation(data, output))
    del output
    parent_timing = paired(lambda: call(data, False), lambda: call(data, True), 20)

    rotations = []
    if stage_checker[0] and full_checker[0] and parent_timing["paired_saving_median_ms"] > 0.1:
        for rotation in ROTATIONS:
            rotated = mixed(rotation)
            output = call(rotated, True)
            checker = list(check_implementation(rotated, output))
            rotations.append(
                {
                    "rotation": rotation,
                    "checker": checker,
                    "finite": bool(
                        torch.isfinite(output[0]).all().item()
                        and torch.isfinite(output[1]).all().item()
                    ),
                }
            )
            del rotated, output

    result = {
        "experiment": "E1011 mixed512 pooled dense/PSD rank316",
        "submission_sha256": digest,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "stage_checker": stage_checker,
        "stage_timing": stage_timing,
        "full_checker": full_checker,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "all_rotations_passed": bool(rotations) and all(
            row["checker"][0] and row["finite"] for row in rotations
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
