"""BW426: CUDA 13 XsyevBatched for mixed512's actual exact subgroup.

The experiment captures the contiguous ``unknown``/exact slice passed by the
production mixed512 scheduler.  It compares the full owned exact stage
(dense-to-B32, tridiagonal solve/repair, and both reflector replays),
``torch.linalg.eigh``, and cuSOLVER XsyevBatched ALG_0 with Blackwell's FP32
BF16x9 emulation math.  cuSOLVER's destructive input and all workspace are
cached; the fresh packed-input copy is included in every timed call.

If the isolated cuSOLVER stage is at least 5% faster, the experiment replaces
the outputs of the lowrank and spectrum complete solvers with slices from one
combined Xsyev call, then runs a full mixed512 parent A/B plus four
deterministic rotation checks.  It never edits ``submission.py`` and requires
PyTorch's default CUDA stream.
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw419_cusolver_syevj1024 import CuSolverXsyevBatched
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770001
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)


class CachedXsyev512:
    """One cached BF16x9 ALG_0 XsyevBatched instance and overwrite scratch."""

    def __init__(self, matrix: torch.Tensor, stream: int):
        self.shape = tuple(matrix.shape)
        self.algo = 0
        self.math_mode = 2  # CUSOLVER_FP32_EMULATED_BF16X9_MATH
        self.solver = CuSolverXsyevBatched(stream)
        self.solver.set_math_mode(self.math_mode)
        self.workspace = self.solver.prepare(matrix, self.algo)
        self.scratch = torch.empty_like(matrix)

    def __call__(self, matrix: torch.Tensor):
        if tuple(matrix.shape) != self.shape:
            raise ValueError(
                f"prepared Xsyev shape {self.shape} != {tuple(matrix.shape)}"
            )
        # XsyevBatched overwrites A.  This device-to-device copy represents
        # the fresh contiguous packed exact slice required by the parent.
        self.scratch.copy_(matrix)
        return self.solver.run_inplace(self.scratch)  # vectors, values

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


@torch.no_grad()
def current_exact_complete(matrix: torch.Tensor, lowrank_count: int):
    """Run the two production n512 complete solvers on their packed slices."""
    lowrank = matrix[:lowrank_count]
    spectrum = matrix[lowrank_count:]
    lowrank_output = sub._e212_mixed_lowrank512(lowrank)
    spectrum_output = sub._e211_mixed_spectrum512(spectrum)
    return (
        torch.cat((lowrank_output[0], spectrum_output[0]), dim=0),
        torch.cat((lowrank_output[1], spectrum_output[1]), dim=0),
    )


@torch.no_grad()
def torch_exact(matrix: torch.Tensor):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@contextlib.contextmanager
def capture_exact_call(storage: dict[str, torch.Tensor]) -> Iterator[None]:
    original_lowrank = sub._e212_mixed_lowrank512
    original_spectrum = sub._e211_mixed_spectrum512

    def lowrank_replacement(matrix: torch.Tensor):
        if "lowrank" not in storage:
            storage["lowrank"] = matrix.detach().clone()
        return original_lowrank(matrix)

    def spectrum_replacement(matrix: torch.Tensor):
        if "spectrum" not in storage:
            storage["spectrum"] = matrix.detach().clone()
        return original_spectrum(matrix)

    sub._e212_mixed_lowrank512 = lowrank_replacement
    sub._e211_mixed_spectrum512 = spectrum_replacement
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = original_lowrank
        sub._e211_mixed_spectrum512 = original_spectrum


@torch.no_grad()
def capture_actual_exact(data: torch.Tensor) -> dict[str, Any]:
    storage: dict[str, Any] = {}
    with capture_exact_call(storage):
        output = sub.custom_kernel(data)
    torch.cuda.synchronize()
    del output
    if "lowrank" not in storage or "spectrum" not in storage:
        raise RuntimeError("mixed512 parent did not call both exact n512 solvers")
    storage["exact"] = torch.cat(
        (storage["lowrank"], storage["spectrum"]), dim=0
    )
    storage["lowrank_count"] = storage["lowrank"].shape[0]
    storage["spectrum_count"] = storage["spectrum"].shape[0]
    return storage


def checker_json(matrix: torch.Tensor, output) -> dict[str, Any]:
    good, message = check_implementation(matrix, output)
    return {"passed": bool(good), "message": message}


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


def paired(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    pairs: int,
) -> dict[str, Any]:
    for _ in range(2):
        baseline()
        candidate()
    torch.cuda.synchronize()
    samples = {"current": [], "candidate": []}
    paired_delta: list[float] = []
    for pair in range(pairs):
        order = ("current", "candidate") if pair % 2 == 0 else (
            "candidate",
            "current",
        )
        local: dict[str, float] = {}
        for name in order:
            duration = elapsed(baseline if name == "current" else candidate)
            samples[name].append(duration)
            local[name] = duration
        paired_delta.append(local["candidate"] - local["current"])
    current_ms = statistics.median(samples["current"])
    candidate_ms = statistics.median(samples["candidate"])
    return {
        "current_median_ms": current_ms,
        "candidate_median_ms": candidate_ms,
        "speedup": current_ms / candidate_ms,
        "relative_change_percent": 100.0 * (candidate_ms / current_ms - 1.0),
        "median_paired_delta_ms": statistics.median(paired_delta),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@contextlib.contextmanager
def xsyev_exact_parent_adapter(
    xsyev_output,
    lowrank_count: int,
    coverage: dict[str, int] | None = None,
) -> Iterator[None]:
    """Return slices of one combined Xsyev call from both exact branches.

    Xsyev directly diagonalizes the original n512 matrices, so all internal
    lowrank/spectrum split, leaf repair, and basis replay stages are
    mathematically redundant.  Every non-exact route remains unchanged.
    """
    original_lowrank = sub._e212_mixed_lowrank512
    original_spectrum = sub._e211_mixed_spectrum512
    vectors, values = xsyev_output

    def lowrank_replacement(matrix: torch.Tensor):
        if coverage is not None:
            coverage["lowrank_calls"] = coverage.get("lowrank_calls", 0) + 1
            coverage["lowrank_rows"] = coverage.get("lowrank_rows", 0) + int(
                matrix.shape[0]
            )
        if matrix.shape[0] != lowrank_count:
            raise ValueError("mixed512 lowrank route count changed")
        return vectors[:lowrank_count], values[:lowrank_count]

    def spectrum_replacement(matrix: torch.Tensor):
        if coverage is not None:
            coverage["spectrum_calls"] = coverage.get("spectrum_calls", 0) + 1
            coverage["spectrum_rows"] = coverage.get("spectrum_rows", 0) + int(
                matrix.shape[0]
            )
        if matrix.shape[0] != vectors.shape[0] - lowrank_count:
            raise ValueError("mixed512 spectrum route count changed")
        return vectors[lowrank_count:], values[lowrank_count:]

    sub._e212_mixed_lowrank512 = lowrank_replacement
    sub._e211_mixed_spectrum512 = spectrum_replacement
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = original_lowrank
        sub._e211_mixed_spectrum512 = original_spectrum


def candidate_parent(
    data: torch.Tensor,
    exact: torch.Tensor,
    lowrank_count: int,
    runner: CachedXsyev512,
    coverage: dict[str, int] | None = None,
):
    # The input batch is fixed during paired timing.  ``exact`` is the real
    # contiguous route capture from that same tensor; scratch.copy_ below is
    # still performed for every call and is inside the timed region.
    xsyev_output = runner(exact)
    with xsyev_exact_parent_adapter(xsyev_output, lowrank_count, coverage):
        return sub.custom_kernel(data)


@torch.no_grad()
def parent_experiment(
    data: torch.Tensor,
    exact: torch.Tensor,
    lowrank_count: int,
    stream: int,
    pairs: int,
) -> dict[str, Any]:
    runner = CachedXsyev512(exact, stream)
    coverage: dict[str, int] = {}
    try:
        candidate_output = candidate_parent(
            data, exact, lowrank_count, runner, coverage
        )
        checker = checker_json(data, candidate_output)
        del candidate_output
        row: dict[str, Any] = {
            "coverage": coverage,
            "checker": checker,
            "owned_split_repair_replay_deleted_for_xsyev_exact": True,
            "all_non_exact_paths_unchanged": True,
        }
        if (
            checker["passed"]
            and coverage.get("lowrank_calls", 0) > 0
            and coverage.get("spectrum_calls", 0) > 0
        ):
            row["timing"] = paired(
                lambda: sub.custom_kernel(data),
                lambda: candidate_parent(
                    data, exact, lowrank_count, runner
                ),
                pairs,
            )
        else:
            row["timing"] = "skipped: adapted parent checker or coverage failed"
        return row
    finally:
        runner.close()


@torch.no_grad()
def rotation_checks(stream: int) -> list[dict[str, Any]]:
    rows = []
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(DECLARED_SEED, global_seed)
        actual = benchmark_input_seed(declared)
        data = generate_input(640, 512, 2, actual, "mixed")
        capture = capture_actual_exact(data)
        exact = capture["exact"]
        runner = CachedXsyev512(exact, stream)
        coverage: dict[str, int] = {}
        try:
            output = candidate_parent(
                data,
                exact,
                int(capture["lowrank_count"]),
                runner,
                coverage,
            )
            checker = checker_json(data, output)
            rows.append(
                {
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "actual_seed": actual,
                    "exact_batch": exact.shape[0],
                    "lowrank_batch": capture["lowrank_count"],
                    "spectrum_batch": capture["spectrum_count"],
                    "coverage": coverage,
                    "checker": checker,
                    "info": runner.info_summary(),
                }
            )
            del output
        finally:
            runner.close()
            del data
        print(f"rotation {global_seed}: {rows[-1]}", flush=True)
    return rows


@torch.no_grad()
def evaluate(leaf_pairs: int, parent_pairs: int) -> dict[str, Any]:
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError(
            f"BW426 requires default stream, got {current_stream} != {default_stream}"
        )

    data = generate_input(640, 512, 2, ACTUAL_SEED, "mixed")
    capture = capture_actual_exact(data)
    exact = capture["exact"]
    lowrank_count = int(capture["lowrank_count"])
    runner = CachedXsyev512(exact, current_stream)
    try:
        current_output = current_exact_complete(exact, lowrank_count)
        torch_output = torch_exact(exact)
        xsyev_output = runner(exact)
        standalone = {
            "current_owned_complete": checker_json(exact, current_output),
            "torch_linalg_eigh": checker_json(exact, torch_output),
            "xsyev_bf16x9_alg0": checker_json(exact, xsyev_output),
        }
        del current_output, torch_output, xsyev_output

        torch_timing = paired(
            lambda: current_exact_complete(exact, lowrank_count),
            lambda: torch_exact(exact),
            leaf_pairs,
        )
        xsyev_timing = paired(
            lambda: current_exact_complete(exact, lowrank_count),
            lambda: runner(exact),
            leaf_pairs,
        )
        info = runner.info_summary()
        leaf_promote = bool(
            standalone["xsyev_bf16x9_alg0"]["passed"]
            and info["all_zero"]
            and xsyev_timing["speedup"] >= 1.05
        )
        result: dict[str, Any] = {
            "device": torch.cuda.get_device_name(),
            "visible_device_index": torch.cuda.current_device(),
            "stream": {
                "current": current_stream,
                "default": default_stream,
                "secondary_stream_created": False,
            },
            "declared_seed": DECLARED_SEED,
            "actual_seed": ACTUAL_SEED,
            "capture": {
                "exact_shape": list(exact.shape),
                "lowrank_shape": list(capture["lowrank"].shape),
                "spectrum_shape": list(capture["spectrum"].shape),
                "source": (
                    "real _e212_mixed_lowrank512 and "
                    "_e211_mixed_spectrum512 parent calls"
                ),
            },
            "xsyev": {
                "api": "cusolverDnXsyevBatched CUDA_R_32F",
                "algo": 0,
                "math_mode": 2,
                "math_mode_name": "CUSOLVER_FP32_EMULATED_BF16X9_MATH",
                **runner.workspace,
                "info": info,
                "cached_workspace": True,
                "cached_overwrite_scratch": True,
                "fresh_input_copy_timed": True,
                "output_order": "vectors_values",
            },
            "standalone_checker": standalone,
            "leaf_timing": {
                "torch_vs_current": torch_timing,
                "xsyev_vs_current": xsyev_timing,
            },
            "promotion_gate": {
                "required_speedup": 1.05,
                "observed_speedup": xsyev_timing["speedup"],
                "promote": leaf_promote,
            },
            "submission_modified": False,
        }
    finally:
        runner.close()

    if result["promotion_gate"]["promote"]:
        result["parent_ab"] = parent_experiment(
            data, exact, lowrank_count, current_stream, parent_pairs
        )
        result["rotation_checks"] = rotation_checks(current_stream)
        result["decision"] = (
            "promoted to full parent audit; inspect parent timing and rotations"
        )
    else:
        result["parent_ab"] = "skipped: isolated Xsyev speedup below 5% or invalid"
        result["rotation_checks"] = "skipped with parent gate"
        result["decision"] = "close: Xsyev did not clear isolated 5% gate"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--leaf-pairs", type=int, default=9)
    parser.add_argument("--parent-pairs", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw426_xsyev_mixed512_exact.json",
    )
    args = parser.parse_args()
    if args.leaf_pairs < 7:
        raise ValueError("BW426 requires at least seven cold leaf pairs")
    if args.parent_pairs < 16:
        raise ValueError("promoted BW426 parent requires at least 16 pairs")
    result = evaluate(args.leaf_pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
