"""Combine two independently validated mixed512 reductions.

Research-only candidate:

* factor only the active rank-320 dense range instead of padding it to 384;
* use the existing n192 CQR specialization for the rank-170 clustered range.

The homogeneous clustered route is intentionally unchanged.  The n192 CQR
variant is used only by the heterogeneous scheduler, where the clustered
subgroup is small and the padded kernel has lower latency.
"""

from __future__ import annotations

import inspect
import statistics
from contextlib import contextmanager

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e405_dense_active320_qr import candidate as dense_candidate
from utils import clear_l2_cache


_SOURCE = inspect.getsource(sub._clustered512_eigh_qr)
_SOURCE = _SOURCE.replace(
    "def _clustered512_eigh_qr(", "def clustered_cqr192(", 1
)
_OLD = '''    low = cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )'''
_NEW = '''    # Pad to the existing n192 specialization.  The extra coordinate
    # columns stabilize the Gram factorization; only the first rank columns
    # define the low eigenspace passed to the authoritative Householder QR.
    coordinates = torch.eye(n, device=data.device).expand(
        batch, -1, -1
    )[:, :, rank:192]
    low = _rankdef_cqr192(
        torch.cat((low, coordinates), dim=2),
        ridge=1.0e-6,
        gram_precision="highest",
    )[:, :, :rank]'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("clustered CQR block changed")
_SOURCE = _SOURCE.replace(_OLD, _NEW, 1)
_NAMESPACE = {}
exec(_SOURCE, sub.__dict__, _NAMESPACE)
clustered_cqr192 = _NAMESPACE["clustered_cqr192"]


@contextmanager
def patched(*, dense: bool, clustered: bool):
    old_dense = sub.mixed_dense_fast
    old_clustered = sub._clustered512_eigh_qr
    if dense:
        sub.mixed_dense_fast = dense_candidate
    if clustered:
        sub._clustered512_eigh_qr = clustered_cqr192
    try:
        yield
    finally:
        sub.mixed_dense_fast = old_dense
        sub._clustered512_eigh_qr = old_clustered


def solve(data: torch.Tensor, kind: str):
    with patched(
        dense=kind in ("dense", "combined"),
        clustered=kind in ("clustered", "combined"),
    ):
        return sub.custom_kernel(data)


def custom_kernel(data: torch.Tensor):
    return solve(data, "combined")


@torch.no_grad()
def timed_parent(data: torch.Tensor, repeats: int = 12) -> dict:
    kinds = ("production", "dense", "clustered", "combined")
    for kind in kinds:
        output = solve(data, kind)
        del output
    torch.cuda.synchronize()
    samples = {kind: [] for kind in kinds}
    for repeat in range(repeats):
        order = kinds if repeat % 2 == 0 else tuple(reversed(kinds))
        for kind in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = solve(data, kind)
            end.record()
            end.synchronize()
            samples[kind].append(begin.elapsed_time(end))
            del output
    rows = {}
    for kind in kinds:
        rows[kind] = {
            "median_ms": statistics.median(samples[kind]),
            "minimum_ms": min(samples[kind]),
            "samples_ms": samples[kind],
        }
    base = rows["production"]["median_ms"]
    for kind in kinds[1:]:
        rows[kind]["saving_ms"] = base - rows[kind]["median_ms"]
    return rows


@torch.no_grad()
def main() -> None:
    actual_seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, actual_seed, "mixed")
    print("actual_timing", timed_parent(data), flush=True)
    output = custom_kernel(data)
    print("actual_check", check_implementation(data, output), flush=True)

    for global_seed in (17, 5907, 99173, 20260703, 900001):
        seed = benchmark_input_seed(_combine(770001, global_seed))
        rotated = generate_input(640, 512, 2, seed, "mixed")
        output = custom_kernel(rotated)
        print(
            "rotation",
            global_seed,
            seed,
            check_implementation(rotated, output),
            flush=True,
        )


if __name__ == "__main__":
    main()
