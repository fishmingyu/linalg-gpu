"""E934: trade n352's second high projection for a wider local RR window."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
WIDTHS = (24, 32, 40, 48, 64)
ORIGINAL_SPLIT = sub._e202_n352_low_only_split
ORIGINAL_SOLVER = sub._e202_small_n352_eigh


def build_split():
    source = inspect.getsource(ORIGINAL_SPLIT).replace(
        "def _e202_n352_low_only_split(", "def e934_split(", 1
    )
    old = '''    # A second projection is required for rotation-robust cross-block
    # separation.  Omitting it saved one skinny GEMM but produced rare
    # 220--240 scaled eigen residuals outside the checker gate.
    high = torch.baddbmm(
        high, low, low.mT @ high, beta=1.0, alpha=-1.0
    )
'''
    if source.count(old) != 1:
        raise RuntimeError("n352 second-projection anchor changed")
    source = source.replace(old, "", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e934_split"]


CANDIDATE_SPLIT = build_split()


@torch.no_grad()
def candidate_solver(
    data: torch.Tensor,
    *,
    lanczos_stats=None,
    width: int,
):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        if lanczos_stats is None:
            lanczos_stats = sub._e096_fused_lanczos3(
                data, steps=3, probes=1
            )
        basis, children = CANDIDATE_SPLIT(data, lanczos_stats)
        child_vectors, child_values = sub._e202_n352_child176_eigh(children)
        vectors = torch.empty_like(data)
        torch.bmm(
            basis[:, :, :rank],
            child_vectors[:batch],
            out=vectors[:, :, :rank],
        )
        torch.bmm(
            basis[:, :, rank:],
            child_vectors[batch:],
            out=vectors[:, :, rank:],
        )
        values = torch.cat(
            (child_values[:batch], child_values[batch:]), dim=-1
        )

        begin = rank - width // 2
        end = begin + width
        window = vectors[:, :, begin:end]
        projected = window.mT @ data @ window
        if width == 24:
            rotation, local_values = sub._small_n24_eigh(projected)
        elif width == 32:
            rotation, local_values = sub._small_jacobi_eigh(projected)
        else:
            local_values, rotation = torch.linalg.eigh(projected)
        vectors[:, :, begin:end] = window @ rotation
        values[:, begin:end] = local_values
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(
            vectors, vectors, gram, beta=1.5, alpha=-0.5
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(width: int | None):
    if width is None:
        sub._e202_small_n352_eigh = ORIGINAL_SOLVER
    else:
        def replacement(data, *, lanczos_stats=None):
            return candidate_solver(
                data, lanczos_stats=lanczos_stats, width=width
            )
        sub._e202_small_n352_eigh = replacement
    try:
        yield
    finally:
        sub._e202_small_n352_eigh = ORIGINAL_SOLVER


def parent(data, width):
    with patched(width):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    inputs = []
    for rotation in (None, *ROTATIONS):
        declared = 123456 if rotation is None else _combine(123456, rotation)
        inputs.append(
            (
                rotation,
                generate_input(
                    40,
                    352,
                    1,
                    benchmark_input_seed(declared),
                    "dense",
                ),
            )
        )

    screens = []
    passing = []
    for width in WIDTHS:
        checks = []
        for rotation, data in inputs:
            output = parent(data, width)
            torch.cuda.synchronize()
            checks.append(
                {
                    "rotation": rotation,
                    "checker": list(check_implementation(data, output)),
                }
            )
        all_pass = all(row["checker"][0] for row in checks)
        screens.append({"width": width, "all_pass": all_pass, "checks": checks})
        if all_pass:
            passing.append(width)

    timing = []
    data = inputs[0][1]
    for width in passing:
        parent(data, None)
        parent(data, width)
        torch.cuda.synchronize()
        baseline, candidate, savings = [], [], []
        for pair in range(20):
            order = (None, width) if pair % 2 == 0 else (width, None)
            local = {}
            for current in order:
                label = "baseline" if current is None else "candidate"
                local[label] = elapsed(lambda w=current: parent(data, w))
                (baseline if current is None else candidate).append(local[label])
            savings.append(local["baseline"] - local["candidate"])
        timing.append(
            {
                "width": width,
                "baseline_median_ms": statistics.median(baseline),
                "candidate_median_ms": statistics.median(candidate),
                "median_paired_saving_ms": statistics.median(savings),
                "candidate_wins": sum(value > 0 for value in savings),
                "baseline_samples_ms": baseline,
                "candidate_samples_ms": candidate,
                "paired_savings_ms": savings,
            }
        )

    result = {
        "experiment": "E934 n352 skip second projection plus wider RR",
        "submission_sha256": digest,
        "screens": screens,
        "timing": timing,
    }
    path = ROOT / f"results/e934_n352_skip_projection_wide_rr_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
