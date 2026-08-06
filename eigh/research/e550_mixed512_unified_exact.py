"""Feasibility screen for a unified one-product-TF32 mixed512 exact wave.

All dense-like profiles share dense->B32, while native-band rows enter at the
common chase.  Repeated and two-cluster rows stay outside this experiment.
"""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def timed(function, repeats=5):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def polar(vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(512, device=vectors.device).expand(
        vectors.shape[0], -1, -1
    )
    for _ in range(2):
        vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    return vectors


@torch.no_grad()
def solve(dense: torch.Tensor, band_input: torch.Tensor):
    reduced, panels = sub.dense_to_band32(
        dense, precision="tf32", save_panels=True
    )
    common = torch.cat((reduced, band_input), dim=0)
    tri, reflectors = sub._e214_band32_to_tridiagonal_n512(common)
    count = common.shape[0]
    vectors = torch.empty_like(common)
    values = torch.empty((count, 512), device=common.device)
    workspace = torch.empty_like(common)
    sub._tridiag_twisted512_kernel().launch(
        (count, 1, 1),
        (512, 1, 1),
        (tri, vectors, values, workspace),
    )
    vectors = polar(vectors)
    vectors = sub._e243_band32_sparse_wy_replay(vectors, reflectors)
    dense_count = dense.shape[0]
    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(),
        panels,
        precision="highest",
    )
    return (
        torch.cat((dense_vectors, vectors[dense_count:]), dim=0),
        values,
    )


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    labels = mixed_labels(640, 512, seed)
    masks = sub.mixed_profile_masks(data)
    band = masks["band"]
    outside = masks["repeated"] | masks["clustered"]
    dense_like = ~(band | outside)
    dense = data[dense_like].contiguous()
    native_band = data[band].contiguous()
    matrix = torch.cat((dense, native_band), dim=0)
    local_labels = torch.cat((labels[dense_like], labels[band]), dim=0)
    print(
        f"dense_like={dense.shape[0]} band={native_band.shape[0]} "
        f"outside={int(outside.sum())}",
        flush=True,
    )

    reduced, panels = sub.dense_to_band32(
        dense, precision="tf32", save_panels=True
    )
    common = torch.cat((reduced, native_band), dim=0)
    tri, reflectors = sub._e214_band32_to_tridiagonal_n512(common)
    count = common.shape[0]
    tri_vectors = torch.empty_like(common)
    tri_values = torch.empty((count, 512), device=common.device)
    workspace = torch.empty_like(common)
    sub._tridiag_twisted512_kernel().launch(
        (count, 1, 1),
        (512, 1, 1),
        (tri, tri_vectors, tri_values, workspace),
    )
    phases = (
        (
            "dense_to_band",
            lambda: sub.dense_to_band32(
                dense, precision="tf32", save_panels=True
            ),
        ),
        (
            "band_to_tri",
            lambda: sub._e214_band32_to_tridiagonal_n512(common),
        ),
        ("polar", lambda: polar(tri_vectors)),
        (
            "sparse_replay",
            lambda: sub._e243_band32_sparse_wy_replay(
                tri_vectors, reflectors
            ),
        ),
        (
            "dense_replay",
            lambda: sub.dense_panel_backtransform(
                tri_vectors[: dense.shape[0]].contiguous(),
                panels,
                precision="highest",
            ),
        ),
        ("complete", lambda: solve(dense, native_band)),
    )
    for name, function in phases:
        median, samples = timed(function)
        print(f"phase={name:14s} median={median:.4f} samples={samples}")

    output = solve(dense, native_band)
    print(f"whole_check={check_implementation(matrix, output)}", flush=True)
    vectors, values = output
    for index, profile in enumerate(ref._MIXED_PROFILES):
        group = local_labels == index
        if bool(group.any()):
            profile_check = check_implementation(
                matrix[group].contiguous(),
                (
                    vectors[group].contiguous(),
                    values[group].contiguous(),
                ),
            )
            print(
                f"profile={profile:10s} count={int(group.sum())} "
                f"check={profile_check}",
                flush=True,
            )


if __name__ == "__main__":
    main()
