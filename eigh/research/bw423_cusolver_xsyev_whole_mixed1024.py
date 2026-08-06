"""Whole-batch cuSOLVER XsyevBatched for actual mixed1024.

This extends BW419 from the exact35 remainder to all sixty matrices, deleting
the dense/repeated/exact partition if the library call is fast enough.  The
input clone is included because XsyevBatched overwrites A and the evaluator's
checker still needs the original matrix.  Handle, workspace, values, info and
scratch buffers are reused on PyTorch's default/current stream.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw419_cusolver_syevj1024 import CuSolverXsyevBatched
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


def timed(
    function: Callable[[], Any], *, repeats: int, warmup: int = 2
) -> tuple[float, list[float], Any]:
    output = None
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def torch_whole(data: torch.Tensor):
    values, vectors = torch.linalg.eigh(data)
    return vectors, values


def paired_direct_ab(
    data: torch.Tensor,
    solver: CuSolverXsyevBatched,
    *,
    pairs: int,
) -> dict[str, Any]:
    scratch = torch.empty_like(data)

    def run(candidate: bool):
        if candidate:
            scratch.copy_(data)
            return solver.run_inplace(scratch)
        return sub.custom_kernel(data)

    for _ in range(2):
        run(False)
        run(True)
    torch.cuda.synchronize()
    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    candidate_output = None
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run(candidate)
            end.record()
            end.synchronize()
            sample = begin.elapsed_time(end)
            if candidate:
                candidate_samples.append(sample)
                candidate_output = output
            else:
                baseline_samples.append(sample)
    baseline = statistics.median(baseline_samples)
    candidate = statistics.median(candidate_samples)
    return {
        "pairs": pairs,
        "order": "AB/BA alternating",
        "baseline_ms": baseline,
        "baseline_samples_ms": baseline_samples,
        "candidate_ms": candidate,
        "candidate_samples_ms": candidate_samples,
        "speedup": baseline / candidate,
        "checker": check_implementation(data, candidate_output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument(
        "--json-out", type=Path,
        default=Path("results/bw423_cusolver_xsyev_whole_mixed1024.json"),
    )
    args = parser.parse_args()
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("BW423 requires current/default stream identity")
    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "batch": 60,
        "n": 1024,
        "stream": {
            "current": current_stream,
            "default": default_stream,
            "secondary_stream_created": False,
        },
    }

    current_ms, current_samples, current_output = timed(
        lambda: sub.custom_kernel(data), repeats=args.repeats
    )
    result["current_custom"] = {
        "median_ms": current_ms,
        "samples_ms": current_samples,
        "checker": check_implementation(data, current_output),
    }
    torch_ms, torch_samples, torch_output = timed(
        lambda: torch_whole(data), repeats=args.repeats
    )
    result["torch_whole"] = {
        "median_ms": torch_ms,
        "samples_ms": torch_samples,
        "checker": check_implementation(data, torch_output),
    }
    route_ms, route_samples, _ = timed(
        lambda: sub._e094_fused_n1024_route(data),
        repeats=args.repeats,
    )
    result["route_overhead"] = {
        "median_ms": route_ms,
        "samples_ms": route_samples,
    }
    print(
        f"current={current_ms:.4f} torch={torch_ms:.4f} "
        f"route={route_ms:.4f}",
        flush=True,
    )

    solver = CuSolverXsyevBatched(current_stream)
    result["library"] = {
        "path": solver.path,
        "bound_stream": solver.bound_stream,
        "default_math_mode": solver.math_mode,
    }
    candidates: list[tuple[str, float, int, int]] = []
    try:
        for math_label, math_mode in (
            ("default", 1),
            ("bf16x9", 2),
        ):
            solver.set_math_mode(math_mode)
            for algo in (0, 1):
                workspace = solver.prepare(data, algo)
                scratch = torch.empty_like(data)

                def call():
                    scratch.copy_(data)
                    return solver.run_inplace(scratch)

                label = f"{math_label}_alg{algo}"
                try:
                    median, samples, output = timed(
                        call, repeats=args.repeats
                    )
                    torch.cuda.synchronize()
                    info = solver.info.cpu().tolist()
                    checker = check_implementation(data, output)
                    row = {
                        "status": "ok",
                        "math_mode": solver.math_mode,
                        "algo": algo,
                        **workspace,
                        "median_ms": median,
                        "samples_ms": samples,
                        "info_all_zero": all(value == 0 for value in info),
                        "info": info,
                        "checker": checker,
                    }
                    if checker[0] and row["info_all_zero"]:
                        candidates.append(
                            (label, median, algo, solver.math_mode)
                        )
                except Exception as error:
                    row = {
                        "status": "error",
                        "math_mode": solver.math_mode,
                        "algo": algo,
                        **workspace,
                        "error": repr(error),
                    }
                result[label] = row
                print(f"{label}: {row}", flush=True)

        best = min(candidates, key=lambda item: item[1]) if candidates else None
        result["decision"] = {
            "valid_candidates": candidates,
            "best": best,
            "promotion_gate_ms": 84.0,
            "promote": bool(best and best[1] < 84.0),
        }
        if best and best[1] < 84.0:
            _, _, algo, math_mode = best
            solver.set_math_mode(math_mode)
            solver.prepare(data, algo)
            result["direct_parent_ab"] = paired_direct_ab(
                data, solver, pairs=args.pairs
            )
            print(f"parent={result['direct_parent_ab']}", flush=True)
        else:
            result["parent_skipped"] = (
                "no correct whole60 XsyevBatched candidate below 84 ms"
            )
    finally:
        solver.close()

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
