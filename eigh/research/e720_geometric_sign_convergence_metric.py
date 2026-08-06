"""Correlate staged-sign fixed-point residuals with known failing rows."""

from __future__ import annotations

import contextlib, hashlib, json
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e718_geometric_staged_sign import make_sign

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL = sub._e202_n352_symmetric_sign
CANDIDATE = make_sign(1.90, 13, 2)
ROTATIONS = (None, 7919, 3, 987654321)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@contextlib.contextmanager
def capture_sign(storage):
    def wrapped(sign, steps):
        output = CANDIDATE(sign, steps)
        storage.append(output.clone())
        return output
    sub._e202_n352_symmetric_sign = wrapped
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = ORIGINAL


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    rows = []
    for rotation in ROTATIONS:
        matrix = matrix_for(rotation)
        captured = []
        with capture_sign(captured):
            output = sub.custom_kernel(matrix)
        check = check_implementation(matrix, output)
        sign = captured[0]
        following = ORIGINAL(sign.clone(), 1)
        delta = (following.float() - sign.float()).abs()
        square = sub._e202_n352_symmetric_square(sign).float()
        identity = torch.eye(352, device=sign.device)
        fixed = (square - identity).abs()
        metrics = {
            "delta_amax": delta.amax(dim=(-2, -1)),
            "delta_mean": delta.mean(dim=(-2, -1)),
            "fixed_l1": fixed.sum(dim=2).amax(dim=1),
            "fixed_amax": fixed.amax(dim=(-2, -1)),
            "trace_abs": sign.float().diagonal(
                dim1=-2, dim2=-1
            ).sum(dim=1).abs(),
            "projector_trace_error": (
                176.0
                - 0.5 * (
                    352.0
                    - sign.float().diagonal(
                        dim1=-2, dim2=-1
                    ).sum(dim=1)
                )
            ).abs(),
        }
        metric_rows = {}
        for name, values in metrics.items():
            order = values.argsort(descending=True)[:8]
            metric_rows[name] = {
                "max": float(values.max()),
                "median": float(values.median()),
                "top": [
                    [int(index), float(values[index])] for index in order
                ],
            }
        row = {"rotation": rotation, "check": check, "metrics": metric_rows}
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
        del matrix, output, sign, following, square
    result = {
        "experiment": "E720 geometric sign convergence metric",
        "source_hash": source_hash(), "rows": rows,
    }
    (ROOT / "results/e720_geometric_sign_convergence_metric.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
