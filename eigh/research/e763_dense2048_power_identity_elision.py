"""Elide P^k times an identity-column seed in dense2048 power ranges.

The first power-range application is exactly ``operator[:, :, :rank]``.
Production currently materializes it through a dense GEMM.  This harness
monkey-patches only the selected dense2048 recursion levels, uses the default
CUDA stream, and never edits ``submission.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
RESULT = ROOT / "results/e763_dense2048_power_identity_elision.json"
ORIGINAL = sub._asymmetric_split_finish
MODES = {
    "root": {2048},
    "root_child": {2048, 1024},
    "all": {2048, 1024, 512},
}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix() -> torch.Tensor:
    return generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )


def build_candidate(sizes: set[int]):
    @torch.no_grad()
    def candidate(
        matrix: torch.Tensor,
        eye: torch.Tensor,
        low_projector: torch.Tensor,
        low: torch.Tensor,
        *,
        range_iterations: int,
        reorthogonalize_every: int,
        orthogonalize_fn,
        power_range_iteration: bool,
        high_iterations: int,
        direct_complement: bool,
        normalize_high: bool,
        complete_qr: bool = False,
        skip_final_low_cqr: bool = False,
    ):
        n = matrix.shape[-1]
        if (
            n not in sizes
            or not power_range_iteration
            or complete_qr
            or range_iterations < reorthogonalize_every
        ):
            return ORIGINAL(
                matrix,
                eye,
                low_projector,
                low,
                range_iterations=range_iterations,
                reorthogonalize_every=reorthogonalize_every,
                orthogonalize_fn=orthogonalize_fn,
                power_range_iteration=power_range_iteration,
                high_iterations=high_iterations,
                direct_complement=direct_complement,
                normalize_high=normalize_high,
                complete_qr=complete_qr,
                skip_final_low_cqr=skip_final_low_cqr,
            )

        operator = low_projector
        power = 1
        while power < reorthogonalize_every:
            operator = operator @ operator
            power *= 2
        applications = range_iterations // reorthogonalize_every
        for application in range(applications):
            if application == 0:
                # operator @ I[:, :rank] is its leading column slice.
                low = operator[:, :, : low.shape[-1]].contiguous()
            else:
                low = operator @ low
            low = orthogonalize_fn(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )

        batch, n, rank = low.shape
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        if direct_complement:
            high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
            high = torch.baddbmm(
                high,
                low,
                low.mT @ high,
                beta=1.0,
                alpha=-1.0,
            )
        else:
            high_projector = eye - low_projector
            high = eye[:, :, rank:].clone()
            torch.set_float32_matmul_precision(previous)
            for _ in range(high_iterations):
                high = high_projector @ high
                if normalize_high:
                    sub.normalize_columns_(high)
            torch.set_float32_matmul_precision("highest")
            high -= low @ (low.mT @ high)
        torch.set_float32_matmul_precision(previous)
        high = orthogonalize_fn(
            high,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            inverse_precision="highest",
        )
        basis = torch.cat((low, high), dim=-1)
        transformed = basis.mT @ matrix @ basis
        children = torch.cat(
            (
                transformed[:, :rank, :rank],
                transformed[:, rank:, rank:],
            ),
            dim=0,
        ).contiguous()
        return basis, children

    return candidate


@contextlib.contextmanager
def patched(mode: str | None):
    if mode is not None:
        sub._asymmetric_split_finish = build_candidate(MODES[mode])
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL


@torch.no_grad()
def call(data: torch.Tensor, mode: str | None):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(data: torch.Tensor, mode: str | None) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call(data, mode)
    end.record()
    end.synchronize()
    result = float(begin.elapsed_time(end))
    del output
    return result


def paired(data: torch.Tensor, mode: str, pairs: int = 8) -> dict:
    call(data, None)
    call(data, mode)
    torch.cuda.synchronize()
    production = []
    candidate = []
    deltas = []
    for pair in range(pairs):
        order = (None, mode) if pair % 2 == 0 else (mode, None)
        local = {}
        for selected in order:
            name = "production" if selected is None else "candidate"
            local[name] = elapsed(data, selected)
        production.append(local["production"])
        candidate.append(local["candidate"])
        deltas.append(local["production"] - local["candidate"])
    return {
        "production_ms": statistics.median(production),
        "candidate_ms": statistics.median(candidate),
        "paired_saving_ms": statistics.median(deltas),
        "wins": sum(delta > 0.0 for delta in deltas),
        "pairs": pairs,
        "production_samples_ms": production,
        "candidate_samples_ms": candidate,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("E763 requires the default CUDA stream")
    data = matrix()
    result = {
        "experiment": "dense2048 power-range identity seed elision",
        "source_hash": EXPECTED_HASH,
        "stream": {"current": current, "default": default},
        "modes": {},
    }
    for mode in MODES:
        output = call(data, mode)
        good, message = check_implementation(data, output)
        row = {"checker": [bool(good), message]}
        if good:
            row["parent8"] = paired(data, mode)
        result["modes"][mode] = row
        print(mode, row, flush=True)
    result["source_hash_after"] = source_hash()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    if result["source_hash_after"] != EXPECTED_HASH:
        raise RuntimeError("source drift after E763")


if __name__ == "__main__":
    main()
