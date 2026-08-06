"""End-to-end stacking test for XsyevBatched in mixed1024 exact fallback.

Unlike BW419's conservative isolated test, the exact partition here is a
fresh packed tensor and is passed to cuSOLVER in-place.  This removes the
extra reset clone while preserving the original benchmark input for checking.
Only ``_mixed_1024_repeated_partitioned`` is patched during candidate calls;
other system eigensolves and certificates are untouched.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw419_cusolver_syevj1024 import CuSolverXsyevBatched
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
GLOBAL_ROTATIONS = (17, 5907, 99173, 20260703)


class SolverCache:
    def __init__(self, stream: int):
        self.stream = stream
        self.solvers: dict[int, CuSolverXsyevBatched] = {}

    def get(self, matrix: torch.Tensor) -> CuSolverXsyevBatched:
        batch = matrix.shape[0]
        solver = self.solvers.get(batch)
        if solver is None:
            solver = CuSolverXsyevBatched(self.stream)
            solver.set_math_mode(2)  # FP32 emulated BF16x9
            solver.prepare(matrix, 0)  # CUSOLVERDN_SYEVBATCHED ALG_0
            self.solvers[batch] = solver
        return solver

    def metadata(self):
        return {
            str(batch): {
                "math_mode": solver.math_mode,
                "algo": solver.algo,
                "workspace_bytes": solver.workspace_bytes,
                "host_workspace_bytes": solver.host_workspace_bytes,
                "bound_stream": solver.bound_stream,
            }
            for batch, solver in self.solvers.items()
        }

    def close(self):
        for solver in self.solvers.values():
            solver.close()
        self.solvers.clear()


class CandidatePartition:
    def __init__(self, cache: SolverCache):
        self.cache = cache
        self.last_exact_count = 0
        self.last_solver: CuSolverXsyevBatched | None = None

    @torch.no_grad()
    def __call__(
        self,
        data: torch.Tensor,
        repeated: torch.Tensor,
        stats: torch.Tensor,
    ):
        trace = stats[:, 0]
        frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
        dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
        ratio = trace / frobenius_squared.sqrt()
        dense = (
            (dynamic > 1.0e3)
            & (dynamic < 1.0e6)
            & (ratio.abs() < 0.5)
        )
        repeated = repeated & ~dense
        exact = ~(dense | repeated)
        vectors = torch.empty_like(data)
        values = torch.empty(data.shape[:-1], device=data.device)
        if bool(dense.any().item()):
            q, l = sub._dense_1024_specialized(
                data[dense].contiguous(), low_precision_sign=True
            )
            vectors[dense], values[dense] = q, l
        if bool(repeated.any().item()):
            repeated_data = data[repeated].contiguous()
            q, l = sub.mixed_repeated_krylov_eigh(
                repeated_data, seed_width=112
            )
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            eye = torch.eye(1024, device=data.device).expand(
                repeated_data.shape[0], -1, -1
            )
            q = 0.5 * q @ (3.0 * eye - q.mT @ q)
            torch.set_float32_matmul_precision(previous)
            vectors[repeated], values[repeated] = q, l
        self.last_exact_count = int(exact.sum().item())
        self.last_solver = None
        if self.last_exact_count:
            # Boolean indexing creates a fresh contiguous packed tensor.  It
            # is safe for the in-place cuSOLVER overwrite; no second clone.
            exact_data = data[exact].contiguous()
            solver = self.cache.get(exact_data)
            q, l = solver.run_inplace(exact_data)
            vectors[exact], values[exact] = q, l
            self.last_solver = solver
        return vectors, values

    def info(self) -> list[int]:
        if self.last_solver is None:
            return []
        torch.cuda.synchronize()
        return self.last_solver.info.cpu().tolist()


def run_custom_with_patch(
    data: torch.Tensor,
    candidate: CandidatePartition | None,
):
    original = sub._mixed_1024_repeated_partitioned
    if candidate is not None:
        sub._mixed_1024_repeated_partitioned = candidate
    try:
        return sub.custom_kernel(data)
    finally:
        sub._mixed_1024_repeated_partitioned = original


def paired_ab(
    data: torch.Tensor,
    candidate: CandidatePartition,
    *,
    pairs: int,
) -> dict[str, Any]:
    for _ in range(2):
        run_custom_with_patch(data, None)
        run_custom_with_patch(data, candidate)
    torch.cuda.synchronize()
    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    candidate_output = None
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for use_candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run_custom_with_patch(
                data, candidate if use_candidate else None
            )
            end.record()
            end.synchronize()
            sample = begin.elapsed_time(end)
            if use_candidate:
                candidate_samples.append(sample)
                candidate_output = output
            else:
                baseline_samples.append(sample)
    baseline_ms = statistics.median(baseline_samples)
    candidate_ms = statistics.median(candidate_samples)
    info = candidate.info()
    return {
        "pairs": pairs,
        "order": "AB/BA alternating",
        "baseline_ms": baseline_ms,
        "baseline_samples_ms": baseline_samples,
        "candidate_ms": candidate_ms,
        "candidate_samples_ms": candidate_samples,
        "speedup": baseline_ms / candidate_ms,
        "improvement_fraction": 1.0 - candidate_ms / baseline_ms,
        "exact_count": candidate.last_exact_count,
        "info": info,
        "info_all_zero": all(value == 0 for value in info),
        "checker": check_implementation(data, candidate_output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument(
        "--json-out", type=Path,
        default=Path("results/bw424_xsyev_exact35_parent.json"),
    )
    args = parser.parse_args()
    stream = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if stream != default:
        raise RuntimeError("BW424 requires current/default stream identity")
    cache = SolverCache(stream)
    candidate = CandidatePartition(cache)
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "stream": {
            "current": stream,
            "default": default,
            "secondary_stream_created": False,
        },
        "configuration": {
            "api": "cusolverDnXsyevBatched",
            "math_mode": "CUSOLVER_FP32_EMULATED_BF16X9_MATH",
            "algo": "CUSOLVER_ALG_0",
            "inplace_fresh_exact_pack": True,
        },
    }
    try:
        actual_data = generate_input(
            60, 1024, 2, ACTUAL_SEED, "mixed"
        )
        result["actual_parent_ab"] = paired_ab(
            actual_data, candidate, pairs=args.pairs
        )
        print(f"actual={result['actual_parent_ab']}", flush=True)

        rotations = []
        all_correct = bool(result["actual_parent_ab"]["checker"][0])
        all_info_zero = bool(result["actual_parent_ab"]["info_all_zero"])
        for global_seed in GLOBAL_ROTATIONS:
            combined_seed = _combine(DECLARED_SEED, global_seed)
            data = generate_input(
                60, 1024, 2, combined_seed, "mixed"
            )
            output = run_custom_with_patch(data, candidate)
            torch.cuda.synchronize()
            checker = check_implementation(data, output)
            info = candidate.info()
            row = {
                "global_seed": global_seed,
                "combined_seed": combined_seed,
                "exact_count": candidate.last_exact_count,
                "info": info,
                "info_all_zero": all(value == 0 for value in info),
                "checker": checker,
            }
            rotations.append(row)
            all_correct &= bool(checker[0])
            all_info_zero &= bool(row["info_all_zero"])
            print(f"rotation={row}", flush=True)
        result["rotations"] = rotations
        result["solver_cache"] = cache.metadata()
        parent_gain = result["actual_parent_ab"]["improvement_fraction"]
        promote = parent_gain >= 0.01 and all_correct and all_info_zero
        result["decision"] = {
            "parent_improvement_fraction": parent_gain,
            "minimum_improvement_fraction": 0.01,
            "all_correct": all_correct,
            "all_info_zero": all_info_zero,
            "promote": promote,
        }
        if promote:
            result["integration"] = {
                "exact_branch": (
                    "exact_data = data[exact].contiguous(); "
                    "q, l = _xsyev_batched_inplace(exact_data); "
                    "vectors[exact], values[exact] = q, l"
                ),
                "helper": (
                    "module-level lazy cuSOLVER handle bound to current/default "
                    "stream; math mode BF16x9; SYEVBATCHED ALG_0; cache W, info, "
                    "and device workspace by (batch,n,dtype,device); interpret "
                    "column-major output as exact_data.mT"
                ),
                "do_not_patch": (
                    "torch.linalg.eigh globally; only replace the exact branch "
                    "inside _mixed_1024_repeated_partitioned"
                ),
            }
    finally:
        cache.close()

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
