"""Shard the pooled mixed512 n320 tridiagonal solve across more CTAs."""

from __future__ import annotations

import contextlib
import functools
import hashlib
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
ORIGINAL = sub.owned_eigh_n320
ORIGINAL_DENSE_FAST = sub.mixed_dense_fast


@functools.cache
def sharded_kernel(shards: int):
    threads = 320 // shards
    name = f"e632_tridiag320_s23_split{shards}"
    source = (
        sub._e208_solve256_source()
        .replace("constexpr int N = 256;", "constexpr int N = 320;")
        .replace("__launch_bounds__(256, 1)", f"__launch_bounds__({threads}, 1)")
        .replace("step < 26", "step < 23")
        .replace(sub._E208_SOLVE256_NAME, name)
    )
    old = '''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];
    __syncthreads();

    if (eigen == 0) {'''
    new = f'''    constexpr int SHARDS = {shards};
    constexpr int EIGEN_PER_SHARD = {threads};
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {{
        diagonal[item] = diagonal_input[(long long)batch * N + item];
        off[item] = off_input[(long long)batch * N + item];
    }}
    __syncthreads();

    if (threadIdx.x == 0) {{'''
    if source.count(old) != 1:
        raise RuntimeError("n320 shard anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def candidate(matrix: torch.Tensor, shards: int, repair_gap: float):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, 320), device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    sub._e147_reduce320_kernel().launch(
        (batch, 1, 1), (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(matrix)
    threads = 320 // shards
    sharded_kernel(shards).launch(
        (batch * shards, 1, 1), (threads, 1, 1),
        (diagonal, off_diagonal, vectors, values, workspace),
    )
    if repair_gap >= 0.0:
        vectors = sub.repair_twisted320(vectors, values, gap=repair_gap)
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def patched(config: tuple[int, float] | None):
    sub.owned_eigh_n320 = (
        ORIGINAL if config is None
        else lambda matrix: candidate(matrix, config[0], config[1])
    )
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL


def stage(data: torch.Tensor, config):
    with patched(config):
        return sub.mixed_dense_fast(data)


def parent(data: torch.Tensor, config):
    with patched(config):
        return sub.custom_kernel(data)


def timed(function, repeats=8):
    function(); torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


def paired_parent(data: torch.Tensor, config, pairs=32):
    parent(data, None); parent(data, config); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (None, config) if pair % 2 == 0 else (config, None)
        local = {}
        for selected in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent(data, selected)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (old if selected is None else new).append(value)
            local["old" if selected is None else "new"] = value
            del output
        savings.append(local["old"] - local["new"])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


def audit(config=(5, 1.0e-3)):
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770001, global_seed)
        rotated = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        output = parent(rotated, config)
        print(
            f"rotation={global_seed} check={check_implementation(rotated, output)}",
            flush=True,
        )
    print(f"parent_paired={paired_parent(data, config)}", flush=True)


@contextlib.contextmanager
def patched_dense_only(dense_count: int):
    def split_solver(matrix: torch.Tensor):
        dense_vectors, dense_values = candidate(
            matrix[:dense_count].contiguous(), 5, -1.0
        )
        if dense_count == matrix.shape[0]:
            return dense_vectors, dense_values
        psd_vectors, psd_values = ORIGINAL(
            matrix[dense_count:].contiguous()
        )
        return (
            torch.cat((dense_vectors, psd_vectors), dim=0),
            torch.cat((dense_values, psd_values), dim=0),
        )
    sub.owned_eigh_n320 = split_solver
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL


def parent_dense_only(data: torch.Tensor, enabled: bool):
    if not enabled:
        return sub.custom_kernel(data)
    dense_count = int(sub.mixed_profile_masks(data)["dense"].sum().item())
    with patched_dense_only(dense_count):
        return sub.custom_kernel(data)


def paired_dense_only(data: torch.Tensor, pairs=32):
    parent_dense_only(data, False); parent_dense_only(data, True)
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent_dense_only(data, enabled)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (new if enabled else old).append(value)
            local[enabled] = value
            del output
        savings.append(local[False] - local[True])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


def audit_dense_only():
    actual = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    print(
        f"actual={check_implementation(actual, parent_dense_only(actual, True))}",
        flush=True,
    )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770001, global_seed)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        print(
            f"rotation={global_seed} "
            f"check={check_implementation(data, parent_dense_only(data, True))}",
            flush=True,
        )
    print(f"paired={paired_dense_only(actual)}", flush=True)


@torch.no_grad()
def raw_leaf_two_outer_newton(data: torch.Tensor, *, hybrid_solver=None):
    with patched((5, -1.0)):
        vectors, values = ORIGINAL_DENSE_FAST(
            data, hybrid_solver=hybrid_solver
        )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@contextlib.contextmanager
def patched_raw_two_newton(enabled: bool):
    sub.mixed_dense_fast = raw_leaf_two_outer_newton if enabled else ORIGINAL_DENSE_FAST
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL_DENSE_FAST


def parent_raw_two_newton(data: torch.Tensor, enabled: bool):
    with patched_raw_two_newton(enabled):
        return sub.custom_kernel(data)


def paired_raw_two_newton(data: torch.Tensor, pairs=32):
    parent_raw_two_newton(data, False); parent_raw_two_newton(data, True)
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent_raw_two_newton(data, enabled)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (new if enabled else old).append(value)
            local[enabled] = value
            del output
        savings.append(local[False] - local[True])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


def audit_raw_two_newton():
    actual = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    print(
        f"actual={check_implementation(actual, parent_raw_two_newton(actual, True))}",
        flush=True,
    )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770001, global_seed)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        print(
            f"rotation={global_seed} "
            f"check={check_implementation(data, parent_raw_two_newton(data, True))}",
            flush=True,
        )
    print(f"paired={paired_raw_two_newton(actual)}", flush=True)


@contextlib.contextmanager
def patched_dense_two_newton(dense_count: int, enabled: bool):
    if not enabled:
        yield
        return

    @torch.no_grad()
    def fast(data: torch.Tensor, *, hybrid_solver=None):
        with patched_dense_only(dense_count):
            vectors, values = ORIGINAL_DENSE_FAST(
                data, hybrid_solver=hybrid_solver
            )
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
        return vectors, values

    sub.mixed_dense_fast = fast
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL_DENSE_FAST


def parent_dense_two_newton(data: torch.Tensor, enabled: bool):
    dense_count = int(sub.mixed_profile_masks(data)["dense"].sum().item())
    with patched_dense_two_newton(dense_count, enabled):
        return sub.custom_kernel(data)


def paired_dense_two_newton(data: torch.Tensor, pairs=32):
    parent_dense_two_newton(data, False); parent_dense_two_newton(data, True)
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent_dense_two_newton(data, enabled)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (new if enabled else old).append(value)
            local[enabled] = value
            del output
        savings.append(local[False] - local[True])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


def audit_dense_two_newton():
    actual = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    print(
        f"actual={check_implementation(actual, parent_dense_two_newton(actual, True))}",
        flush=True,
    )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770001, global_seed)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        print(
            f"rotation={global_seed} "
            f"check={check_implementation(data, parent_dense_two_newton(data, True))}",
            flush=True,
        )
    print(f"paired={paired_dense_two_newton(actual)}", flush=True)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    masks = sub.mixed_profile_masks(data)
    pooled = data[masks["dense"] | masks["psd"]].contiguous()
    print(f"pooled_shape={tuple(pooled.shape)}", flush=True)
    passing = []
    for config in (None, (4, 1.0e-3), (5, 1.0e-3),
                   (4, 2.5e-3), (5, 2.5e-3)):
        try:
            median, samples = timed(lambda c=config: stage(pooled, c))
            output = stage(pooled, config)
            check = check_implementation(pooled, output)
            print(
                f"config={config} median={median:.6f} samples={samples} "
                f"check={check}", flush=True,
            )
            if config is not None and check[0]:
                passing.append(config)
        except Exception as error:
            torch.cuda.synchronize()
            print(f"config={config} ERROR {type(error).__name__}: {error}")
    for config in passing:
        output = parent(data, config)
        print(
            f"parent_config={config} check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
