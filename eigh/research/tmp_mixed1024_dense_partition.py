"""Research-only mixed1024 dense/repeated/exact partition prototype."""

from __future__ import annotations

import argparse

import torch

import eval as eigh_eval
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def mixed1024_partition(data: torch.Tensor, repeated: torch.Tensor):
    row_energy = data.square().sum(dim=-1)
    trace = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    frobenius_squared = row_energy.sum(dim=-1).clamp_min(1.0e-30)
    dynamic = row_energy.amax(dim=-1) / row_energy.amin(dim=-1).clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    repeated = repeated & ~dense
    exact = ~(dense | repeated)
    print(
        f"counts dense={int(dense.sum())} repeated={int(repeated.sum())} "
        f"exact={int(exact.sum())}"
    )

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    if bool(dense.any().item()):
        dense_vectors, dense_values = sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True
        )
        vectors[dense], values[dense] = dense_vectors, dense_values
    if bool(repeated.any().item()):
        repeated_vectors, repeated_values = sub.mixed_repeated_krylov_eigh(
            data[repeated].contiguous(), seed_width=112
        )
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        eye = torch.eye(1024, device=data.device).expand(
            repeated_vectors.shape[0], -1, -1
        )
        repeated_vectors = 0.5 * repeated_vectors @ (
            3.0 * eye - repeated_vectors.mT @ repeated_vectors
        )
        torch.set_float32_matmul_precision(previous)
        vectors[repeated], values[repeated] = repeated_vectors, repeated_values
    if bool(exact.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(data[exact].contiguous())
        vectors[exact], values[exact] = exact_vectors, exact_values
    return vectors, values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--declared-seed", type=int, default=770002)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    sub._mixed_1024_repeated_partitioned = mixed1024_partition
    declared_args = {
        "batch": 60,
        "n": 1024,
        "cond": 2,
        "case": "mixed",
        "seed": args.declared_seed,
    }
    direct_args = dict(declared_args)
    direct_args["seed"] = benchmark_input_seed(args.declared_seed)
    print(
        f"declared_seed={args.declared_seed} "
        f"evaluator_seed={direct_args['seed']}"
    )
    data = generate_input(**direct_args)
    output = sub.custom_kernel(data.clone())
    torch.cuda.synchronize()
    good, message = check_implementation(data, output)
    print(f"correct={good} {message}")
    if args.bench and good:
        spec = "; ".join(
            f"{key}: {value}" for key, value in declared_args.items()
        )
        stats = eigh_eval._run_single_benchmark(
            eigh_eval.TestCase(args=declared_args, spec=spec),
            recheck=False,
            max_repeats=8,
            max_time_ns=2.0e9,
        )
        print(stats)
        if isinstance(stats, eigh_eval.Stats):
            print(f"mean_ms={stats.mean / 1e6:.4f} best_ms={stats.best / 1e6:.4f}")


if __name__ == "__main__":
    main()
