"""True one-sided complete-QR root split for pure dense1024."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_FINISH = sub._asymmetric_split_finish
QR_MODULE = None


@functools.cache
def local_tail128_kernel():
    name = sub._N1024_GAU_PANEL_NAMES[4]
    image = sub._fast_nvrtc_compile(sub._N1024_GAU_PANEL_SOURCE, name)
    return sub.CUDAKernel(image, name)


@torch.no_grad()
def local_recursive_factor(h, tau, index, offset, width):
    if (index, offset, width) != (4, 384, 128):
        raise ValueError((index, offset, width))
    batch = h.shape[0]
    rows = 1024 - offset
    panel = h[:, offset:, offset : offset + width]
    panel_tau = tau[:, offset : offset + width]
    v32 = h.new_empty(batch, width, rows).transpose(1, 2)
    v16 = h.new_empty(
        batch, width, rows, dtype=torch.float16
    ).transpose(1, 2)
    local_tail128_kernel().launch(
        grid=(batch * 2, 1, 1),
        block=(256, 1, 1),
        shared_mem=(rows * 64 + width) * 4 + width * 8,
        args=[panel, panel, panel_tau, v32, v16],
    )
    gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[0].launch(
        grid=(batch * 2, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, triangular, int(tau.stride(0))],
    )
    middle = torch.bmm(
        gram[:, 64:, :64], triangular[:, :64, :64]
    )
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        middle,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    return v32, v16, triangular


class LocalQR:
    _n1024_rhh_leaf_factor = staticmethod(sub._n1024_rhh_leaf_factor)
    _n1024_rhh_t_kernel = staticmethod(sub._n1024_rhh_t_kernel)
    _n1024_recursive_factor = staticmethod(local_recursive_factor)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 75342
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared))


@torch.no_grad()
def complete_finish(
    matrix,
    eye,
    low_projector,
    low,
    *,
    range_iterations,
    reorthogonalize_every,
    orthogonalize_fn,
    power_range_iteration,
    high_iterations,
    direct_complement,
    normalize_high,
):
    if (
        matrix.shape[-1] != 1024
        or range_iterations != 6
        or reorthogonalize_every != 3
        or power_range_iteration
    ):
        return ORIGINAL_FINISH(
            matrix,
            eye,
            low_projector,
            low,
            range_iterations=range_iterations,
            reorthogonalize_every=reorthogonalize_every,
            orthogonalize_fn=orthogonalize_fn,
            power_range_iteration=power_range_iteration,
            high_iterations=high_iterations,
            direct_complement=direct_complement,
            normalize_high=normalize_high,
        )

    for iteration in range(range_iterations):
        low = low_projector @ low
        checkpoint = (iteration + 1) % reorthogonalize_every == 0
        if not checkpoint:
            sub.normalize_columns_(low)
            continue
        if iteration + 1 < range_iterations:
            low = orthogonalize_fn(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )
            continue

        # Keep the final CQR that protects rare ill-conditioned projector
        # ranges, then use Householder QR only to construct the complement.
        # This still removes the separate high-projector application,
        # low/high cross projection, and high CQR.
        low = orthogonalize_fn(
            low,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            inverse_precision="highest",
        )
        basis = sub.compact_wy_orthogonalize_1024x384(
            QR_MODULE,
            low.contiguous(),
            complete=True,
            newton_steps=0,
        )
        rank = low.shape[-1]
        transformed = basis.mT @ matrix @ basis
        children = torch.cat(
            (
                transformed[:, :rank, :rank],
                transformed[:, rank:, rank:],
            ),
            dim=0,
        ).contiguous()
        return basis, children
    raise AssertionError("unreachable")


def clone_split():
    source = inspect.getsource(ORIGINAL_SPLIT)
    source = source.replace(
        "def spectral_split_fast_cholesky(",
        "def e667_spectral_split_fast_cholesky(",
        1,
    )
    if source.count("return _asymmetric_split_finish(") != 1:
        raise RuntimeError("asymmetric finish anchor changed")
    source = source.replace(
        "return _asymmetric_split_finish(",
        "return complete_finish(",
        1,
    )
    namespace = dict(sub.__dict__)
    namespace["complete_finish"] = complete_finish
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e667_spectral_split_fast_cholesky"]


CANDIDATE_SPLIT = clone_split()


@contextlib.contextmanager
def variant(candidate):
    sub.spectral_split_fast_cholesky = (
        CANDIDATE_SPLIT if candidate else ORIGINAL_SPLIT
    )
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False)
    new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new)) if index % 2 == 0 else (("new", new), ("old", old))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        production.append(row["old"]); trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "production_ms": statistics.median(production),
        "candidate_ms": statistics.median(trial),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": trial,
    }


@torch.no_grad()
def main():
    global QR_MODULE
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    QR_MODULE = LocalQR()
    seeds = (
        None,
        17,
        5907,
        99173,
        20260703,
        1,
        2,
        3,
        31,
        255,
        1024,
        65535,
        65536,
        99991,
        424242,
    )
    checks = []
    for seed in seeds:
        matrix = matrix_for(seed)
        output = parent(matrix, True)
        checker = check_implementation(matrix, output)
        checks.append({"seed": seed, "checker": checker})
        print(seed, checker, flush=True)
        if not checker[0]:
            break
    timing = None
    if len(checks) == len(seeds) and all(row["checker"][0] for row in checks):
        timing = paired(matrix_for())
        print(timing, flush=True)
    result = {
        "experiment": "E667 dense1024 true one-sided complete-QR root",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "parent32": timing,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e667_dense1024_root_complete_qr.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
