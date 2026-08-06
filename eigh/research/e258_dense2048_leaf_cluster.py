"""Choose the n512 band-chase cluster size for dense2048's batch32 leaves."""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def cluster_kernel(cluster_size: int):
    shift = {2: 1, 4: 2, 8: 3, 16: 4}[cluster_size]
    name = f"research_band32_n512_cluster{cluster_size}_serial"
    source = (
        sub._e150_n352_cluster2_source()
        .replace("constexpr int n = 352;", "constexpr int n = 512;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 16;")
        .replace(
            "__cluster_dims__(2, 1, 1)",
            f"__cluster_dims__({cluster_size}, 1, 1)",
        )
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x >> {shift};",
        )
        .replace("block += 2", f"block += {cluster_size}")
        .replace(sub._E150_N352_CLUSTER2_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce_cluster(matrix, cluster_size):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel = cluster_kernel(cluster_size)
    if cluster_size > 8:
        kernel.set_attribute(14, 1)
    kernel.launch(
        (matrix.shape[0] * cluster_size, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function, repeats=9, warmup=2):
    for _ in range(warmup):
        value = function()
        del value
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


@torch.no_grad()
def main() -> None:
    data = generate_input(32, 512, 1, 1234567, "dense")
    band, panels = sub.dense_to_band32(data, precision="tf32")
    variants = (
        ("cluster1", lambda: sub._e095_band32_reduce(band, cluster2=False)),
        ("cluster2", lambda: reduce_cluster(band, 2)),
        ("cluster4", lambda: reduce_cluster(band, 4)),
        ("cluster8_serial", lambda: reduce_cluster(band, 8)),
        ("cluster8_dual", lambda: sub._e214_band32_to_tridiagonal_n512(band)),
        ("cluster16", lambda: reduce_cluster(band, 16)),
    )
    rows = []
    for name, function in variants:
        median, samples, reduced = timed(function)
        rows.append((median, name, reduced))
        print(f"{name:15s} median_ms={median:.6f} samples={samples}", flush=True)

    for median, name, (tri, reflectors) in sorted(rows)[:3]:
        vectors = torch.empty_like(data)
        values = torch.empty((32, 512), device=data.device)
        workspace = torch.empty_like(data)
        sub._tridiag_twisted512_kernel().launch(
            (32, 1, 1),
            (512, 1, 1),
            (tri, vectors, values, workspace),
        )
        vectors = sub._e095_band32_backtransform(vectors, reflectors)
        vectors = sub.dense_panel_backtransform(vectors, panels, precision="highest")
        good, message = check_implementation(data, (vectors, values))
        print(
            f"check {name:15s} reduction_ms={median:.6f} correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
