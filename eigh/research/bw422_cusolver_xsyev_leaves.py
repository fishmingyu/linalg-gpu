"""BW422: cuSOLVER XsyevBatched audit on real parent leaf batches.

This experiment captures the exact leaf matrices produced by the production
parents and compares their owned leaf eigensolvers with CUDA 13.2
``cusolverDnXsyevBatched`` ALG_0/ALG_1 in default math mode.  Each cuSOLVER
runner caches its handle, output buffers, workspace, and overwrite scratch;
the scratch copy remains inside every timed call.

Only the default PyTorch CUDA stream is used.  Run with
``CUDA_VISIBLE_DEVICES=2`` to reserve physical GPU 2 for this audit.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path
from typing import Any, Callable, Iterator

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw419_cusolver_syevj1024 import CuSolverXsyevBatched
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("dense512", 640, 512, 2, 1029, "dense", ("_e107_eigh160",)),
    (
        "dense1024",
        60,
        1024,
        2,
        75342,
        "dense",
        ("_e208_dense1024_leaf_eigh",),
    ),
    (
        "rankdef512",
        640,
        512,
        0,
        770003,
        "rankdef",
        ("_e204_rankdef_n96_eigh", "_small_n96_eigh"),
    ),
    (
        "lapack512",
        640,
        512,
        0,
        780001,
        "lapack_dense_even_spectrum",
        ("_e196_lapack_n128_leaf_eigh", "_small_n128_eigh"),
    ),
)

# Production's n256 leaf is the sole leaf in this audit whose return order is
# (values, vectors).  Every adapter must preserve this convention.
VALUES_VECTORS = {"_e208_dense1024_leaf_eigh"}


class CachedXsyevLeaf:
    """Shape-specialized XsyevBatched call with all allocations cached."""

    def __init__(self, matrix: torch.Tensor, algo: int, stream: int):
        self.shape = tuple(matrix.shape)
        self.algo = algo
        self.math_mode = 1  # CUSOLVER_DEFAULT_MATH
        self.solver = CuSolverXsyevBatched(stream)
        self.solver.set_math_mode(self.math_mode)
        self.workspace = self.solver.prepare(matrix, algo)
        self.scratch = torch.empty_like(matrix)

    def __call__(self, matrix: torch.Tensor):
        if tuple(matrix.shape) != self.shape:
            raise ValueError(
                f"cached Xsyev shape {self.shape} cannot serve {tuple(matrix.shape)}"
            )
        self.scratch.copy_(matrix)
        return self.solver.run_inplace(self.scratch)

    def info_summary(self) -> dict[str, Any]:
        torch.cuda.synchronize()
        info = self.solver.info
        nonzero = int(torch.count_nonzero(info).item())
        return {
            "all_zero": nonzero == 0,
            "nonzero_count": nonzero,
            "min": int(info.min().item()),
            "max": int(info.max().item()),
        }

    def close(self):
        self.solver.close()


def normalize_output(symbol: str, output):
    if symbol in VALUES_VECTORS:
        values, vectors = output
        return vectors, values
    return output


def production_call(symbol: str, matrix: torch.Tensor):
    return normalize_output(symbol, getattr(sub, symbol)(matrix))


@contextlib.contextmanager
def capture_symbols(
    symbols: tuple[str, ...], captured: dict[str, torch.Tensor]
) -> Iterator[None]:
    originals: dict[str, Callable[..., Any]] = {}
    for symbol in symbols:
        original = getattr(sub, symbol)
        originals[symbol] = original

        def replacement(data, *args, _symbol=symbol, _original=original, **kwargs):
            if _symbol not in captured:
                captured[_symbol] = data.detach().clone()
            return _original(data, *args, **kwargs)

        setattr(sub, symbol, replacement)
    try:
        yield
    finally:
        for symbol, original in originals.items():
            setattr(sub, symbol, original)


@torch.no_grad()
def capture_real_leaves() -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    captured: dict[str, torch.Tensor] = {}
    metadata: dict[str, Any] = {}
    for label, batch, n, cond, declared_seed, case, symbols in CASES:
        matrix = generate_input(
            batch, n, cond, benchmark_input_seed(declared_seed), case
        )
        before = set(captured)
        with capture_symbols(symbols, captured):
            output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        newly_captured = sorted(set(captured) - before)
        metadata[label] = {
            "declared_seed": declared_seed,
            "actual_seed": benchmark_input_seed(declared_seed),
            "case": case,
            "candidate_symbols": list(symbols),
            "captured_symbols": newly_captured,
            "captured_shapes": {
                symbol: list(captured[symbol].shape) for symbol in newly_captured
            },
        }
        print(f"capture {label}: {metadata[label]}", flush=True)
        del output, matrix
    return captured, metadata


def elapsed(call: Callable[[], Any]) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


def paired_leaf(
    production: Callable[[], Any],
    candidate: Callable[[], Any],
    pairs: int,
) -> dict[str, Any]:
    # Warm allocation pools and compiled kernels outside measurement.
    for _ in range(2):
        production()
        candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "xsyev": []}
    paired_deltas: list[float] = []
    for pair in range(pairs):
        order = ("production", "xsyev") if pair % 2 == 0 else (
            "xsyev",
            "production",
        )
        pair_samples: dict[str, float] = {}
        for name in order:
            duration = elapsed(production if name == "production" else candidate)
            samples[name].append(duration)
            pair_samples[name] = duration
        paired_deltas.append(pair_samples["xsyev"] - pair_samples["production"])
    baseline = statistics.median(samples["production"])
    xsyev = statistics.median(samples["xsyev"])
    return {
        "production_median_ms": baseline,
        "xsyev_median_ms": xsyev,
        "speedup": baseline / xsyev,
        "relative_change_percent": 100.0 * (xsyev / baseline - 1.0),
        "median_paired_delta_ms": statistics.median(paired_deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
        "input_copy_included_for_xsyev": True,
    }


def checker_json(matrix: torch.Tensor, output) -> dict[str, Any]:
    good, message = check_implementation(matrix, output)
    return {"passed": bool(good), "message": message}


@torch.no_grad()
def scan_leaf(
    symbol: str,
    matrix: torch.Tensor,
    stream: int,
    pairs: int,
) -> dict[str, Any]:
    production_output = production_call(symbol, matrix)
    production_checker = checker_json(matrix, production_output)
    del production_output
    row: dict[str, Any] = {
        "symbol": symbol,
        "shape": list(matrix.shape),
        "n": matrix.shape[-1],
        "batch": matrix.shape[0],
        "production_output_order": (
            "values_vectors" if symbol in VALUES_VECTORS else "vectors_values"
        ),
        "production_checker": production_checker,
        "algorithms": {},
    }
    valid: list[tuple[float, int]] = []
    for algo in (0, 1):
        runner = CachedXsyevLeaf(matrix, algo, stream)
        try:
            candidate_output = runner(matrix)
            candidate_checker = checker_json(matrix, candidate_output)
            info = runner.info_summary()
            timing = paired_leaf(
                lambda: production_call(symbol, matrix),
                lambda: runner(matrix),
                pairs,
            )
            algo_row = {
                "status": "ok",
                "algo": algo,
                "math_mode": runner.math_mode,
                "math_mode_name": "CUSOLVER_DEFAULT_MATH",
                **runner.workspace,
                "checker": candidate_checker,
                "info": info,
                "timing": timing,
            }
            if candidate_checker["passed"] and info["all_zero"]:
                valid.append((float(timing["speedup"]), algo))
        except Exception as error:
            algo_row = {"status": "error", "error": repr(error)}
        finally:
            runner.close()
        row["algorithms"][f"alg{algo}"] = algo_row
        print(
            f"leaf {symbol} n={matrix.shape[-1]} alg={algo}: {algo_row}",
            flush=True,
        )
    if valid:
        best_speedup, best_algo = max(valid)
        row["best"] = {
            "algo": best_algo,
            "speedup": best_speedup,
            "parent_gate": best_speedup >= 1.10,
        }
    else:
        row["best"] = None
    return row


@contextlib.contextmanager
def parent_adapter(
    symbol: str,
    runner: CachedXsyevLeaf,
    coverage: dict[str, int] | None = None,
) -> Iterator[None]:
    original = getattr(sub, symbol)

    def replacement(matrix: torch.Tensor):
        if coverage is not None:
            coverage[symbol] = coverage.get(symbol, 0) + 1
        vectors, values = runner(matrix)
        if symbol in VALUES_VECTORS:
            return values, vectors
        return vectors, values

    setattr(sub, symbol, replacement)
    try:
        yield
    finally:
        setattr(sub, symbol, original)


def paired_parent(
    matrix: torch.Tensor,
    symbol: str,
    runner: CachedXsyevLeaf,
    pairs: int,
) -> dict[str, Any]:
    def baseline():
        return sub.custom_kernel(matrix)

    def candidate():
        with parent_adapter(symbol, runner):
            return sub.custom_kernel(matrix)

    return paired_leaf(baseline, candidate, pairs)


@torch.no_grad()
def parent_ab(
    label: str,
    symbol: str,
    leaf: torch.Tensor,
    algo: int,
    stream: int,
    pairs: int,
) -> dict[str, Any]:
    case_row = next(row for row in CASES if row[0] == label)
    _, batch, n, cond, declared_seed, case, _ = case_row
    matrix = generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )
    runner = CachedXsyevLeaf(leaf, algo, stream)
    coverage: dict[str, int] = {}
    try:
        with parent_adapter(symbol, runner, coverage):
            output = sub.custom_kernel(matrix)
        checker = checker_json(matrix, output)
        del output
        row: dict[str, Any] = {
            "symbol": symbol,
            "algo": algo,
            "math_mode": 1,
            "coverage": coverage,
            "checker": checker,
            "adaptable": coverage.get(symbol, 0) > 0,
        }
        if checker["passed"] and row["adaptable"]:
            row["timing"] = paired_parent(matrix, symbol, runner, pairs)
        else:
            row["timing"] = "skipped: parent adapter not covered or checker failed"
        return row
    finally:
        runner.close()
        del matrix


@torch.no_grad()
def evaluate(pairs: int) -> dict[str, Any]:
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError(
            f"BW422 requires default stream, got {current_stream} != {default_stream}"
        )
    captured, capture_metadata = capture_real_leaves()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "visible_device_index": torch.cuda.current_device(),
        "stream": {
            "current": current_stream,
            "default": default_stream,
            "secondary_stream_created": False,
        },
        "api": "cusolverDnXsyevBatched CUDA_R_32F",
        "math_mode": "CUSOLVER_DEFAULT_MATH",
        "pairs": pairs,
        "captures": capture_metadata,
        "leaf_curve": {},
        "parent_ab": {},
    }
    for symbol, matrix in sorted(
        captured.items(), key=lambda item: item[1].shape[-1]
    ):
        result["leaf_curve"][symbol] = scan_leaf(
            symbol, matrix, current_stream, pairs
        )

    symbol_to_label = {
        symbol: label for label, *_, symbols in CASES for symbol in symbols
    }
    promoted = []
    for symbol, row in result["leaf_curve"].items():
        best = row["best"]
        if best is None or not best["parent_gate"]:
            continue
        label = symbol_to_label[symbol]
        promoted.append(symbol)
        result["parent_ab"][label] = parent_ab(
            label,
            symbol,
            captured[symbol],
            int(best["algo"]),
            current_stream,
            pairs,
        )
        print(f"parent {label}: {result['parent_ab'][label]}", flush=True)

    result["decision"] = {
        "leaf_promotion_threshold": 1.10,
        "promoted_symbols": promoted,
        "parent_tests_run": sorted(result["parent_ab"]),
        "curve_only": not promoted,
        "submission_modified": False,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw422_cusolver_xsyev_leaves.json",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW422 requires at least seven cold AB/BA pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
