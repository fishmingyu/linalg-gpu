"""Research-only CUDA-event phase profile for E185 homogeneous n512 routes."""

from __future__ import annotations

import argparse
import functools

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


NAMES = {
    "rankdef": (
        "_e154_fused_n512_route",
        "_rankdef_eigh_512_guarded",
        "_rankdef_cqr128",
        "_rankdef_positive384_fast",
        "_rankdef_positive384_root_split_one_sided",
        "_rankdef_positive192_child_split_one_sided",
        "_rankdef_cqr192",
        "_rankdef_cqr96",
        "_rankdef_householder_complement",
        "_small_n96_eigh",
        "_certify_eigh_output",
    ),
    "lapack": (
        "_e154_fused_n512_route",
        "_lapack_even_guarded_fast",
        "_lapack_even_fast_solver",
        "reuse_zero_root_split",
        "mixed_qr_active",
        "cholesky_orthonormalize",
        "_lapack_child_cqr128",
        "_rankdef_householder_complement",
        "_lapack_even_child_one_sided256",
        "_e196_lapack_n128_leaf_eigh",
        "_tensor_wy_backtransform_saved_",
        "_small_n128_eigh",
        "_certify_eigh_output",
    ),
    "dense": (
        "_e154_fused_n512_route",
        "_e083_dense512",
        "_e083_split320",
        "mixed_qr_active",
        "stochastic_lanczos_stats",
        "_e083_potrf160",
        "_e106_trsm160_half2",
        "_e083_trsm160",
        "_rankdef_householder_complement",
        "_e107_eigh160",
        "_tensor_wy_backtransform_saved_",
        "_certify_eigh_output",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=tuple(NAMES))
    args = parser.parse_args()
    if args.case == "rankdef":
        spec = dict(batch=640, n=512, cond=0, seed=770003, case="rankdef")
    elif args.case == "lapack":
        spec = dict(
            batch=640,
            n=512,
            cond=0,
            seed=780001,
            case="lapack_dense_even_spectrum",
        )
    else:
        spec = dict(batch=640, n=512, cond=2, seed=1029, case="dense")
    declared_seed = spec["seed"]
    spec["seed"] = benchmark_input_seed(declared_seed)
    print(f"declared_seed={declared_seed} evaluator_seed={spec['seed']}")
    data = generate_input(**spec)
    sub.custom_kernel(data.clone())
    torch.cuda.synchronize()

    records: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
    originals = {}
    for name in NAMES[args.case]:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*fn_args, __name=name, __original=original, **fn_kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = __original(*fn_args, **fn_kwargs)
            end.record()
            records.append((__name, start, end))
            return result

        setattr(sub, name, wrapped)

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    sub.custom_kernel(data.clone())
    end.record()
    torch.cuda.synchronize()
    print(f"total_ms={begin.elapsed_time(end):.4f}")
    for index, (name, start, finish) in enumerate(records):
        print(f"{index:02d} {name:46s} {start.elapsed_time(finish):9.4f} ms")

    for name, original in originals.items():
        setattr(sub, name, original)


if __name__ == "__main__":
    main()
