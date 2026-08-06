"""Research-only nearrank1024 recursive range-iteration sweep."""

from __future__ import annotations

import argparse

import torch

import eval as eigh_eval
import submission as sub
from reference import check_implementation, generate_input


@torch.no_grad()
def positive768(
    matrix: torch.Tensor,
    *,
    split_fn=None,
    low_precision_sign: bool = False,
    root_range: int,
    child_range: int,
    grand_range: int,
    grand_boundary: int = 0,
):
    split_fn = sub.spectral_split_fast_cholesky if split_fn is None else split_fn
    batch, n, _ = matrix.shape
    rank = n // 2
    basis, children = split_fn(
        matrix,
        range_iterations=root_range,
        sign_iterations=6,
        reorthogonalize_every=5,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.8086,
        block_inverse_precision="highest",
        low_precision_sign=low_precision_sign,
    )
    child_batch, child_n, _ = children.shape
    child_rank = child_n // 2
    child_basis, grandchildren = split_fn(
        children,
        range_iterations=child_range,
        sign_iterations=9,
        reorthogonalize_every=4,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.9465730329220167,
        block_inverse_precision="highest",
        power_range_iteration=True,
        low_precision_sign=low_precision_sign,
    )
    grand_batch, grand_n, _ = grandchildren.shape
    grand_rank = grand_n // 2
    grand_basis, leaves = split_fn(
        grandchildren,
        range_iterations=grand_range,
        sign_iterations=9,
        reorthogonalize_every=4,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.9860,
        block_inverse_precision="highest",
        power_range_iteration=True,
        low_precision_sign=low_precision_sign,
    )
    leaf_values, leaf_vectors = torch.linalg.eigh(leaves)
    grand_vectors = torch.cat(
        (
            grand_basis[:, :, :grand_rank] @ leaf_vectors[:grand_batch],
            grand_basis[:, :, grand_rank:] @ leaf_vectors[grand_batch:],
        ),
        dim=-1,
    )
    grand_values = torch.cat(
        (leaf_values[:grand_batch], leaf_values[grand_batch:]), dim=-1
    )
    if grand_boundary:
        begin = grand_rank - grand_boundary
        end = grand_rank + grand_boundary
        window = grand_vectors[:, :, begin:end]
        local_matrix = window.mT @ grandchildren @ window
        if grand_boundary == 12:
            rotation, local_values = sub._small_n24_eigh(local_matrix)
        else:
            local_values, rotation = torch.linalg.eigh(local_matrix)
        grand_vectors = grand_vectors.clone()
        grand_values = grand_values.clone()
        grand_vectors[:, :, begin:end] = window @ rotation
        grand_values[:, begin:end] = local_values
    child_vectors = torch.cat(
        (
            child_basis[:, :, :child_rank] @ grand_vectors[:child_batch],
            child_basis[:, :, child_rank:] @ grand_vectors[child_batch:],
        ),
        dim=-1,
    )
    child_values = torch.cat(
        (grand_values[:child_batch], grand_values[child_batch:]), dim=-1
    )
    vectors = torch.cat(
        (
            basis[:, :, :rank] @ child_vectors[:batch],
            basis[:, :, rank:] @ child_vectors[batch:],
        ),
        dim=-1,
    )
    values = torch.cat(
        (child_values[:batch], child_values[batch:]), dim=-1
    )
    begin, end = rank - 8, rank + 8
    window = vectors[:, :, begin:end]
    local_values, rotation = torch.linalg.eigh(window.mT @ matrix @ window)
    vectors = vectors.clone()
    values = values.clone()
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=int, default=10)
    parser.add_argument("--child", type=int, default=24)
    parser.add_argument("--grand", type=int, default=20)
    parser.add_argument("--grand-boundary", type=int, default=0)
    parser.add_argument("--seed", type=int, default=770005)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()

    sub.nearrank_positive768_candidate = lambda matrix, split_fn=None, low_precision_sign=False: positive768(
        matrix,
        split_fn=split_fn,
        low_precision_sign=low_precision_sign,
        root_range=args.root,
        child_range=args.child,
        grand_range=args.grand,
        grand_boundary=args.grand_boundary,
    )
    case_args = {
        "batch": 60,
        "n": 1024,
        "cond": 0,
        "case": "nearrank",
        "seed": args.seed,
    }
    data = generate_input(**case_args)
    raw = sub._nearrank1024_eigh(
        data.clone(), low_precision_projector=False, low_precision_sign=True
    )
    torch.cuda.synchronize()
    print("raw", check_implementation(data, raw))
    output = sub.custom_kernel(data.clone())
    torch.cuda.synchronize()
    good, message = check_implementation(data, output)
    print("guarded", good, message)
    if args.bench and good:
        spec = "; ".join(f"{key}: {value}" for key, value in case_args.items())
        stats = eigh_eval._run_single_benchmark(
            eigh_eval.TestCase(args=case_args, spec=spec),
            recheck=False,
            max_repeats=8,
            max_time_ns=2.0e9,
        )
        print(stats)
        if isinstance(stats, eigh_eval.Stats):
            print(f"mean_ms={stats.mean / 1e6:.4f} best_ms={stats.best / 1e6:.4f}")


if __name__ == "__main__":
    main()
