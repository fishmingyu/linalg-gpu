"""Research-only scan of n352 clustered band chase variants on GPU1.

This file monkeypatches submission at runtime; it never changes submission.py.
"""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input


def cluster_source(cluster: int, solo_blocks: int = 0) -> tuple[str, str]:
    if cluster == 2:
        base = sub._e150_n352_cluster2_source()
        old = sub._E150_N352_CLUSTER2_NAME
        if not solo_blocks:
            return base, old
        threshold = 352 - 2 - solo_blocks * 32
        name = f"tmp_n352_cluster2_solo_b{solo_blocks}"
        source = base.replace(old, name).replace(
            "    for (int output_column = 0; output_column < n - 2; ++output_column) {",
            "    for (int output_column = 0; output_column < n - 2; ++output_column) {\n"
            f"        if (output_column == {threshold} && rank != 0) return;",
        ).replace(
            "        for (int block = rank; block < block_count; block += 2) {",
            f"        const int block_step = output_column >= {threshold} ? 1 : 2;\n"
            "        for (int block = rank; block < block_count; block += block_step) {",
        ).replace(
            "        cluster.sync();\n    }\n}",
            f"        if (output_column < {threshold}) cluster.sync();\n"
            "        else __syncthreads();\n    }\n}",
        )
        return source, name
    base = sub._e150_n352_cluster2_source()
    old = sub._E150_N352_CLUSTER2_NAME
    name = f"tmp_n352_cluster{cluster}"
    source = (
        base.replace(f"__cluster_dims__(2, 1, 1)", f"__cluster_dims__({cluster}, 1, 1)")
        .replace(old, name)
        .replace("const int batch = blockIdx.x >> 1;", f"const int batch = blockIdx.x / {cluster};")
        .replace("for (int block = rank; block < block_count; block += 2)",
                 f"for (int block = rank; block < block_count; block += {cluster})")
    )
    return source, name


def make_kernel(cluster: int, solo_blocks: int = 0):
    if cluster == 2 and not solo_blocks:
        return sub._e150_n352_cluster2_kernel()
    source, name = cluster_source(cluster, solo_blocks)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def make_reduce(cluster: int, kernel):
    @torch.no_grad()
    def reduce(matrix: torch.Tensor, *, threads: int = 1024):
        output = matrix.clone()
        reflectors = torch.zeros(
            (matrix.shape[0], 352, 11, 64),
            device=matrix.device,
            dtype=torch.float32,
        )
        kernel.launch(
            (matrix.shape[0] * cluster, 1, 1),
            (threads, 1, 1),
            (output, reflectors),
        )
        return output, reflectors
    return reduce


def event_ms(fn, warmup: int = 3, repeat: int = 12) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(begin.elapsed_time(end))
    return times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", type=int, choices=(2, 4, 8), required=True)
    parser.add_argument("--threads", type=int, choices=(128, 256, 512, 768, 1024), default=1024)
    parser.add_argument("--seed", type=int, default=780007)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--solo-blocks", type=int, default=0)
    args = parser.parse_args()

    data = generate_input(60, 1024, 0, args.seed,
                          "lapack_dense_geometric_spectrum")
    # Obtain the real projected matrices once.  The temporary leaf capture
    # avoids duplicating the low-rank parent implementation here.
    projected = []
    original_leaf = sub.owned_eigh_n352

    def capture(matrix):
        projected.append(matrix.clone())
        return original_leaf(matrix)

    sub.owned_eigh_n352 = capture
    sub.custom_kernel(data.clone())
    sub.owned_eigh_n352 = original_leaf
    matrix = projected[0]

    kernel = make_kernel(args.cluster, args.solo_blocks)
    candidate_reduce = make_reduce(args.cluster, kernel)
    base_tri, base_refl = sub._e150_band32_to_tridiagonal_n352(
        sub.dense_to_band32(matrix, precision="tf32x3")[0], threads=1024
    )
    band = sub.dense_to_band32(matrix, precision="tf32x3")[0]
    cand_tri, cand_refl = candidate_reduce(band, threads=args.threads)
    torch.cuda.synchronize()
    print("tri_exact", torch.equal(base_tri, cand_tri),
          "tri_max", (base_tri - cand_tri).abs().max().item())
    print("refl_exact", torch.equal(base_refl, cand_refl),
          "refl_max", (base_refl - cand_refl).abs().max().item())
    kt = event_ms(lambda: candidate_reduce(band, threads=args.threads))
    print("kernel_ms", kt, "median", statistics.median(kt), "min", min(kt))

    if args.full:
        sub._e150_band32_to_tridiagonal_n352 = (
            lambda matrix, **_: candidate_reduce(matrix, threads=args.threads)
        )
        output = sub.custom_kernel(data.clone())
        print("check", check_implementation(data, output))
        ft = event_ms(lambda: sub.custom_kernel(data.clone()), warmup=2, repeat=12)
        print("full_ms", ft, "median", statistics.median(ft), "min", min(ft))


if __name__ == "__main__":
    main()
