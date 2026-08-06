"""BW429: sequence-aware elimination of dense1024 n512 CQR checkpoints.

The dense1024 root invokes ``_e084_cholesky_orthonormalize512`` exactly three
times.  This research-only audit replaces call 2 or call 3 with one of:

* column normalization;
* one Newton--Schulz orthogonality correction; or
* application of the immediately preceding CQR factor (skipping Gram/POTRF).

All other calls and paths remain production-identical.  Every variant is
checked and cold-paired on the actual dense1024 parent.  Only a correct
variant with at least 3% parent speedup proceeds to dense2048, nearrank1024,
and four deterministic dense1024 rotation checks.  ``submission.py`` is never
edited.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DENSE_SPEC = ("dense1024", 60, 1024, 2, 75342, "dense")
EXTENDED_SPECS = (
    ("dense2048", 8, 2048, 1, 224466, "dense"),
    ("nearrank1024", 60, 1024, 0, 770005, "nearrank"),
)
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)


@dataclass(frozen=True)
class Variant:
    target_call: int
    replacement: str

    @property
    def name(self) -> str:
        return f"call{self.target_call}_{self.replacement}"


VARIANTS = tuple(
    Variant(call, replacement)
    for call in (2, 3)
    for replacement in ("normalize", "newton", "reuse_factor")
)


class SequenceAdapter:
    def __init__(self, variant: Variant, coverage: dict[str, Any] | None):
        self.variant = variant
        self.coverage = coverage
        self.call_index = 0
        self.previous_factors = None

    @torch.no_grad()
    def production_with_factor_capture(self, matrix: torch.Tensor, **kwargs):
        passes = int(kwargs.get("passes", 2))
        ridge = float(kwargs.get("ridge", 1.0e-5))
        final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
        gram_precision = kwargs.get("gram_precision", "highest")
        result = matrix
        factors = None
        for pass_index in range(passes):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(gram_precision)
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
            pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
            factors = sub._e084_factor512(gram, pass_ridge)
            result = sub._e084_solve512(result, factors)
        self.previous_factors = factors
        return result

    @torch.no_grad()
    def __call__(self, matrix: torch.Tensor, **kwargs):
        self.call_index += 1
        call = self.call_index
        if self.coverage is not None:
            self.coverage.setdefault("calls", []).append(
                {
                    "index": call,
                    "shape": list(matrix.shape),
                    "gram_precision": kwargs.get("gram_precision", "highest"),
                    "targeted": call == self.variant.target_call,
                }
            )

        if call != self.variant.target_call:
            if self.variant.replacement == "reuse_factor" and call < self.variant.target_call:
                return self.production_with_factor_capture(matrix, **kwargs)
            return SequenceAdapter.original(matrix, **kwargs)

        if self.variant.replacement == "normalize":
            return sub.normalize_columns_(matrix)
        if self.variant.replacement == "newton":
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(kwargs.get("gram_precision", "high"))
            gram = matrix.mT @ matrix
            torch.set_float32_matmul_precision(previous)
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            return matrix @ gram
        if self.variant.replacement == "reuse_factor":
            if self.previous_factors is None:
                raise RuntimeError("requested factor reuse before a production CQR call")
            return sub._e084_solve512(matrix, self.previous_factors)
        raise ValueError(self.variant.replacement)


SequenceAdapter.original = sub._e084_cholesky_orthonormalize512


@contextlib.contextmanager
def patched(
    variant: Variant, coverage: dict[str, Any] | None = None
) -> Iterator[SequenceAdapter]:
    original = sub._e084_cholesky_orthonormalize512
    SequenceAdapter.original = original
    adapter = SequenceAdapter(variant, coverage)
    sub._e084_cholesky_orthonormalize512 = adapter
    try:
        yield adapter
    finally:
        sub._e084_cholesky_orthonormalize512 = original


def matrix_for(spec):
    _, batch, n, cond, declared_seed, case = spec
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


@torch.no_grad()
def candidate_call(
    matrix: torch.Tensor,
    variant: Variant,
    coverage: dict[str, Any] | None = None,
):
    with patched(variant, coverage):
        return sub.custom_kernel(matrix)


def elapsed(matrix: torch.Tensor, variant: Variant | None) -> float:
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = (
        sub.custom_kernel(matrix)
        if variant is None
        else candidate_call(matrix, variant)
    )
    end.record()
    end.synchronize()
    duration = start.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired_parent(
    matrix: torch.Tensor, variant: Variant, pairs: int
) -> dict[str, Any]:
    for _ in range(2):
        sub.custom_kernel(matrix)
        candidate_call(matrix, variant)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (None, variant) if pair % 2 == 0 else (variant, None)
        local = {}
        for selected in order:
            name = "production" if selected is None else "candidate"
            sample = elapsed(matrix, selected)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
    baseline = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "production_median_ms": baseline,
        "candidate_median_ms": candidate,
        "speedup": baseline / candidate,
        "reduction_percent": 100.0 * (1.0 - candidate / baseline),
        "median_paired_delta_ms": statistics.median(deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def check_parent(matrix: torch.Tensor, variant: Variant) -> dict[str, Any]:
    coverage: dict[str, Any] = {}
    try:
        output = candidate_call(matrix, variant, coverage)
        good, message = check_implementation(matrix, output)
        return {
            "passed": bool(good),
            "message": message,
            "coverage": coverage,
            "error": None,
        }
    except Exception as error:
        return {
            "passed": False,
            "message": "candidate raised",
            "coverage": coverage,
            "error": repr(error),
        }


@torch.no_grad()
def rotation_checks(variant: Variant) -> list[dict[str, Any]]:
    rows = []
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(DENSE_SPEC[4], global_seed)
        actual = benchmark_input_seed(declared)
        matrix = generate_input(60, 1024, 2, actual, "dense")
        checker = check_parent(matrix, variant)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "actual_seed": actual,
            "checker": checker,
        }
        rows.append(row)
        print("rotation", variant.name, global_seed, checker["passed"], flush=True)
        del matrix
    return rows


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "# BW429 dense1024 CQR checkpoint ablation",
        "",
        "| Variant | Checker | Production ms | Candidate ms | Reduction | Gate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in result["dense1024_sweep"].items():
        timing = row["timing"]
        lines.append(
            f"| {name} | {'PASS' if row['checker']['passed'] else 'FAIL'} | "
            f"{timing['production_median_ms']:.4f} | "
            f"{timing['candidate_median_ms']:.4f} | "
            f"{timing['reduction_percent']:.2f}% | "
            f"{'PASS' if row['eligible'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"Decision: {result['decision']}",
            "",
            "Checker passes with near-backend residuals or more than three "
            "observed CQR calls indicate parent recovery, not a valid "
            "fast-path checkpoint deletion.",
            "",
        ]
    )
    if result.get("extended"):
        lines.extend(
            [
                "## Extended winner validation",
                "",
                "| Parent | Checker | Speedup | Reduction |",
                "|---|---:|---:|---:|",
            ]
        )
        for label, row in result["extended"]["parents"].items():
            timing = row["timing"]
            lines.append(
                f"| {label} | {'PASS' if row['checker']['passed'] else 'FAIL'} | "
                f"{timing['speedup']:.4f} | {timing['reduction_percent']:.2f}% |"
            )
        lines.append("")
    return "\n".join(lines)


@torch.no_grad()
def evaluate(pairs: int) -> dict[str, Any]:
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("BW429 requires the default CUDA stream")
    matrix = matrix_for(DENSE_SPEC)
    sub.custom_kernel(matrix)
    torch.cuda.synchronize()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current_stream, "default": default_stream},
        "actual_dense1024_seed": benchmark_input_seed(DENSE_SPEC[4]),
        "pairs": pairs,
        "dense1024_sweep": {},
        "submission_modified": False,
    }
    eligible = []
    for variant in VARIANTS:
        checker = check_parent(matrix, variant)
        # Timing even failed variants documents the mathematical/performance tradeoff.
        timing = paired_parent(matrix, variant, pairs)
        passes_gate = bool(checker["passed"] and timing["speedup"] >= 1.03)
        row = {
            "target_call": variant.target_call,
            "replacement": variant.replacement,
            "checker": checker,
            "timing": timing,
            "eligible": passes_gate,
        }
        result["dense1024_sweep"][variant.name] = row
        if passes_gate:
            eligible.append((timing["speedup"], variant))
        print(
            variant.name,
            "checker",
            checker["passed"],
            "speedup",
            timing["speedup"],
            "gate",
            passes_gate,
            flush=True,
        )
    del matrix

    if not eligible:
        result["winner"] = None
        result["extended"] = None
        result["decision"] = (
            "close: no call2/call3 checkpoint replacement passed checker and 3%"
        )
        return result

    _, winner = max(eligible, key=lambda item: item[0])
    result["winner"] = winner.name
    extended = {"parents": {}, "rotations": rotation_checks(winner)}
    for spec in EXTENDED_SPECS:
        label = spec[0]
        local_matrix = matrix_for(spec)
        checker = check_parent(local_matrix, winner)
        timing = paired_parent(local_matrix, winner, pairs)
        extended["parents"][label] = {
            "checker": checker,
            "timing": timing,
        }
        print("extended", label, checker["passed"], timing["speedup"], flush=True)
        del local_matrix
    result["extended"] = extended
    rotations_good = all(
        row["checker"]["passed"] for row in extended["rotations"]
    )
    parents_good = all(
        row["checker"]["passed"] for row in extended["parents"].values()
    )
    result["decision"] = (
        "winner survived extended checker audit"
        if rotations_good and parents_good
        else "close: winner failed an extended checker"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw429_cqr_checkpoint_ablation.json",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=ROOT / "research" / "bw429_cqr_checkpoint_ledger.md",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW429 requires at least seven cold pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.ledger.write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"winner": result["winner"], "decision": result["decision"]}, indent=2))
    print(f"wrote {args.output} and {args.ledger}", flush=True)


if __name__ == "__main__":
    main()
