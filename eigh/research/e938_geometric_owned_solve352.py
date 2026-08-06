"""E938: replace geometric CQR352's system TRSM by two owned n176 solves."""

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


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"
ORIGINAL = sub._e470_geometric_cqr352
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


@torch.no_grad()
def solve176(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    batch, rows, rank = matrix.shape
    if rank != 176 or not matrix.is_contiguous():
        raise ValueError("E938 owned solve requires contiguous rank176 RHS")
    output = torch.empty_like(matrix)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, (rows + 15) // 16, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return output


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _e470_geometric_cqr352(", "def e938_geometric_cqr352(", 1
    )
    old = '''        # The Gram tensor is dead after the Schur factor.  Reuse it for the
        # full lower factor; solve_triangular(upper=False) ignores the
        # untouched top-right quadrant.
        _e475_assemble_geometric_lower_kernel[
            (batch, 3, triton.cdiv(elements, 4096))
        ](
            lower00,
            lower10,
            lower11,
            gram,
            elements=elements,
            BLOCK=4096,
            num_warps=8,
            num_stages=1,
        )
        return torch.linalg.solve_triangular(
            gram, matrix.mT, upper=False
        ).mT
'''
    new = '''        # Solve X L^T=A in two dependent 176-column panels.  Reuse the
        # fixed-shape owned n176 kernel and keep the coupling update in GEMM.
        left = solve176(matrix[:, :, :176].contiguous(), lower00)
        right_source = torch.baddbmm(
            matrix[:, :, 176:].contiguous(),
            left,
            lower10.mT,
            beta=1.0,
            alpha=-1.0,
        )
        right = solve176(right_source, lower11)
        return torch.cat((left, right), dim=2)
'''
    if source.count(old) != 1:
        raise RuntimeError("geometric CQR352 final-solve anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["solve176"] = solve176
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e938_geometric_cqr352"]


CANDIDATE = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub._e470_geometric_cqr352 = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e470_geometric_cqr352 = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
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
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    captured = []

    def capture(matrix):
        if not captured:
            captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e470_geometric_cqr352 = capture
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e470_geometric_cqr352 = ORIGINAL
    matrix = captured[0]
    reference = ORIGINAL(matrix)
    candidate_output = CANDIDATE(matrix)
    torch.cuda.synchronize()
    local_difference = {
        "max_abs": float((candidate_output - reference).abs().max()),
        "mean_abs": float((candidate_output - reference).abs().mean()),
        "candidate_gram_l1": float(
            (candidate_output.mT @ candidate_output - torch.eye(352, device=data.device))
            .abs()
            .sum(dim=1)
            .amax()
        ),
    }

    checks = []
    for rotation in (None, *ROTATIONS):
        declared = 780007 if rotation is None else _combine(780007, rotation)
        rotated = generate_input(
            60,
            1024,
            0,
            benchmark_input_seed(declared),
            "lapack_dense_geometric_spectrum",
        )
        output = parent(rotated, True)
        torch.cuda.synchronize()
        checks.append(
            {
                "rotation": rotation,
                "checker": list(check_implementation(rotated, output)),
            }
        )

    def paired(functions, pairs):
        samples = {name: [] for name in functions}
        savings = []
        names = tuple(functions)
        for pair in range(pairs):
            order = names if pair % 2 == 0 else tuple(reversed(names))
            local = {}
            for name in order:
                local[name] = elapsed(functions[name])
                samples[name].append(local[name])
            savings.append(local[names[0]] - local[names[1]])
        return {
            "median_ms": {
                name: statistics.median(values) for name, values in samples.items()
            },
            "samples_ms": samples,
            "paired_savings_ms": savings,
            "median_paired_saving_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0.0 for value in savings),
        }

    ORIGINAL(matrix)
    CANDIDATE(matrix)
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    isolated = paired(
        {"baseline": lambda: ORIGINAL(matrix), "candidate": lambda: CANDIDATE(matrix)},
        24,
    )
    parent_timing = paired(
        {"baseline": lambda: parent(data, False), "candidate": lambda: parent(data, True)},
        24,
    )
    result = {
        "experiment": "E938 geometric CQR352 two-panel owned solve",
        "submission_sha256": digest,
        "local_difference": local_difference,
        "checks": checks,
        "isolated_timing": isolated,
        "parent_timing": parent_timing,
    }
    path = ROOT / f"results/e938_geometric_owned_solve352_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
