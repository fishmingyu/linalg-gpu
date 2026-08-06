"""Research-only CUDA-event phase profile for E184 1024 routes."""

from __future__ import annotations

import argparse
import functools

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


GEOMETRIC_NAMES = (
    "_e094_fused_n1024_route",
    "is_lapack_geometric_1024",
    "_lowrank_geometric352_eigh",
    "cholesky_orthonormalize",
    "block_inverse_triangular_solve",
    "compact_wy_orthogonalize_1024x384",
    "_e209_geometric_magnitude_split_n352",
    "_e202_n352_symmetric_sign",
    "_e202_n352_symmetric_square",
    "_e202_n352_cqr176",
    "_e202_n352_child176_eigh",
    "owned_eigh_n352",
    "dense_to_band32",
    "_e150_band32_to_tridiagonal_n352",
    "tridiag_twisted352",
    "band32_backtransform_n352",
    "dense_panel_backtransform",
    "_merge_geometric352_output",
    "_certify_geometric_output",
)

NEARRANK_NAMES = (
    "_e094_fused_n1024_route",
    "_nearrank1024_eigh",
    "nearrank1024_qr_candidate",
    "cholesky_orthonormalize",
    "block_inverse_triangular_solve",
    "compact_wy_orthogonalize_1024x384",
    "nearrank_positive768_candidate",
    "spectral_split_fast_cholesky",
    "_certify_eigh_output",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("geometric", "nearrank"))
    args = parser.parse_args()
    if args.case == "geometric":
        case = "lapack_dense_geometric_spectrum"
        declared_seed = 780007
        names = GEOMETRIC_NAMES
    else:
        case = "nearrank"
        declared_seed = 770005
        names = NEARRANK_NAMES

    seed = benchmark_input_seed(declared_seed)
    print(f"declared_seed={declared_seed} evaluator_seed={seed}")
    data = generate_input(60, 1024, 0, seed, case)
    sub.custom_kernel(data.clone())
    torch.cuda.synchronize()

    records: list[tuple[str, tuple[int, ...] | None, torch.cuda.Event, torch.cuda.Event]] = []
    originals = {}
    for name in names:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*fn_args, __name=name, __original=original, **fn_kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = (
                tuple(fn_args[0].shape)
                if fn_args and hasattr(fn_args[0], "shape")
                else None
            )
            start.record()
            result = __original(*fn_args, **fn_kwargs)
            end.record()
            records.append((__name, shape, start, end))
            return result

        setattr(sub, name, wrapped)

    total_start = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    total_start.record()
    sub.custom_kernel(data.clone())
    total_end.record()
    torch.cuda.synchronize()

    print(f"total_ms={total_start.elapsed_time(total_end):.4f}")
    for index, (name, shape, start, end) in enumerate(records):
        print(
            f"{index:02d} {name:42s} shape={str(shape):22s} "
            f"{start.elapsed_time(end):9.4f} ms"
        )

    for name, original in originals.items():
        setattr(sub, name, original)


if __name__ == "__main__":
    main()
