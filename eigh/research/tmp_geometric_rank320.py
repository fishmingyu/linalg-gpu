"""Research-only rank-320 variant of the LAPACK geometric 1024 route."""

from __future__ import annotations

import argparse

import torch

import eval as eigh_eval
import submission as sub
from reference import check_implementation, generate_input


def make_twostage320():
    old = sub._E150_N352_CLUSTER2_NAME
    name = "tmp_geometric_band32_n320_cluster2"
    source = (
        sub._e150_n352_cluster2_source()
        .replace(old, name)
        .replace("constexpr int n = 352;", "constexpr int n = 320;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 10;")
    )
    kernel = sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)

    @torch.no_grad()
    def solve(matrix: torch.Tensor):
        band, panels = sub.dense_to_band32(matrix, precision="tf32x3")
        tri = band.clone()
        reflectors = torch.zeros(
            (matrix.shape[0], 320, 10, 64),
            device=matrix.device,
            dtype=torch.float32,
        )
        kernel.launch(
            (matrix.shape[0] * 2, 1, 1),
            (1024, 1, 1),
            (tri, reflectors),
        )
        vectors, values = sub.tridiag_twisted320(tri)
        vectors = sub.band32_backtransform_n320(vectors, reflectors)
        vectors = sub.dense_panel_backtransform(
            vectors, panels, precision="highest"
        )
        return vectors, values

    return solve


@torch.no_grad()
def lowrank_geometric320(
    data: torch.Tensor,
    *,
    rank: int = 320,
    padded_solve: bool = False,
    expand_before_second: bool = False,
    tail_rayleigh: bool = False,
):
    batch, n, _ = data.shape
    padded_rank = 384
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    basis = eye[:, :, :rank].clone()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        basis = sub.cholesky_orthonormalize(
            basis,
            passes=1,
            ridge=3.0e-6,
            final_ridge=1.0e-7,
            inverse_precision="high",
        )
        final_rank = 352 if expand_before_second else rank
        if expand_before_second:
            expanded = torch.empty(
                (batch, n, final_rank), device=data.device, dtype=torch.float32
            )
            expanded[:, :, :rank] = basis
            expanded[:, :, rank:final_rank] = eye[:, :, rank:final_rank]
            basis = expanded
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        seed = torch.empty(
            (batch, n, padded_rank), device=data.device, dtype=torch.float32
        )
        seed[:, :, :final_rank] = basis
        seed[:, :, final_rank:] = eye[:, :, final_rank:padded_rank]
        full_basis = sub.compact_wy_orthogonalize_1024x384(
            None, seed, complete=True, newton_steps=1, newton_precision="high"
        )
        solve_rank = 352 if padded_solve or expand_before_second else rank
        basis = full_basis[:, :, :solve_rank]
        complement = full_basis[:, :, solve_rank:]
        projected = basis.mT @ data @ basis
        if padded_solve or expand_before_second:
            rotation, dominant_values = sub.owned_eigh_n352(projected)
        else:
            rotation, dominant_values = sub.owned_eigh_n320(projected)
        dominant_values, order = dominant_values.sort(dim=1)
        rotation = rotation.gather(
            2, order[:, None, :].expand(-1, solve_rank, -1)
        )
        dominant = basis @ rotation
        if tail_rayleigh:
            complement_values = (
                complement * (data @ complement)
            ).sum(dim=1)
            vectors = torch.cat((dominant, complement), dim=-1)
            values = torch.cat((dominant_values, complement_values), dim=-1)
            values, order = values.sort(dim=-1)
            vectors = vectors.gather(
                2, order[:, None, :].expand(-1, n, -1)
            )
            return vectors, values
        return sub._merge_geometric352_output(
            complement, dominant, dominant_values
        )
    finally:
        torch.set_float32_matmul_precision(previous)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=780007)
    parser.add_argument("--batch", type=int, default=60)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--padded-solve", action="store_true")
    parser.add_argument("--rank", type=int, default=320)
    parser.add_argument("--expand-before-second", action="store_true")
    parser.add_argument("--twostage", action="store_true")
    parser.add_argument("--tail-rayleigh", action="store_true")
    args = parser.parse_args()

    if args.twostage:
        sub.owned_eigh_n320 = make_twostage320()
    sub._lowrank_geometric352_eigh = lambda data: lowrank_geometric320(
        data,
        rank=args.rank,
        padded_solve=args.padded_solve,
        expand_before_second=args.expand_before_second,
        tail_rayleigh=args.tail_rayleigh,
    )
    case_args = {
        "batch": args.batch,
        "n": 1024,
        "cond": 0,
        "case": "lapack_dense_geometric_spectrum",
        "seed": args.seed,
    }
    data = generate_input(**case_args)
    torch.cuda.synchronize()
    output = sub.custom_kernel(data.clone())
    torch.cuda.synchronize()
    good, message = check_implementation(data, output)
    print(f"correct={good} {message}")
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
