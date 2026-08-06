"""Nested phase profile for the current actual-seed mixed512 scheduler."""

from __future__ import annotations

import functools

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


NAMES = (
    "_e154_fused_n512_route",
    "_mixed512_eigh_scheduled",
    "_mixed512_owned_exact_packed",
    "_e214_band32_to_tridiagonal_n512",
    "_e187_mixed_tridiag24_kernel",
    "_e211_mixed_spectrum512",
    "_e212_mixed_lowrank512",
    "_e212_mixed_positive384_eigh",
    "_e212_mixed_lowrank_root_split",
    "_e212_mixed_lowrank_child_split",
    "_e204_rankdef_n96_eigh",
    "dense_to_band32",
    "_e095_band32_reduce",
    "_e095_repair_cluster128",
    "_band16_repair_twisted512",
    "_e095_band32_backtransform",
    "_e243_band32_sparse_wy_replay",
    "dense_panel_backtransform",
    "mixed_dense_fast",
    "mixed_repeated_krylov_eigh",
    "clustered_eigh_512",
    "_clustered512_eigh_qr",
    "mixed_psd_rowscale_fused",
    "mixed_qr_active",
    "owned_eigh_n256",
    "_e208_dense1024_leaf_eigh",
    "band32_to_tridiagonal",
    "tridiag_twisted256",
    "repair_twisted256_adjacent",
    "band32_backtransform_n256",
    "_e084_cholesky_orthonormalize256",
    "_e084_cholesky_orthonormalize512",
    "cholesky_orthonormalize",
    "_mixed512_rowscale_input_guard",
)


@torch.no_grad()
def main() -> None:
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    records = []
    originals = {}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = tuple(args[0].shape) if args and hasattr(args[0], "shape") else None
            local_depth = depth["value"]
            depth["value"] += 1
            begin.record()
            result = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return result

        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    sub.custom_kernel(data)
    end.record()
    end.synchronize()
    print(f"actual_seed={seed} total_ms={begin.elapsed_time(end):.6f}")
    for d, name, shape, start, stop in records:
        print(
            f"{'  ' * d}{name:38s} shape={str(shape):22s} "
            f"{start.elapsed_time(stop):9.4f} ms"
        )
    for name, original in originals.items():
        setattr(sub, name, original)


if __name__ == "__main__":
    main()
