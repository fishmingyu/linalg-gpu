"""E948: width and scale ledger for the dense512 final boundary certificate."""

from __future__ import annotations

import hashlib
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


EXPECTED_HASH = "dbac0241f0924d352f9850eee4771bb2a183c6f1c57c390b889720d85aa3e164"
RESULT = ROOT / "results/e948_dense512_boundary_certificate_tiling_dbac0241.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)


@torch.no_grad()
def scores(data, vectors, values, begin, end):
    selected = vectors[:, :, begin:end]
    selected_values = values[:, begin:end]
    residual = data @ selected - selected * selected_values[:, None, :]
    residual_l1 = residual.abs().sum(dim=1).amax(dim=1)
    residual_l2 = residual.square().sum(dim=1).sqrt().amax(dim=1)
    matrix_l1 = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    value_max = values.abs().amax(dim=1).clamp_min(1.0e-30)
    value_frob = values.square().sum(dim=1).sqrt().clamp_min(1.0e-30)
    return {
        "checker_l1": residual_l1 / matrix_l1,
        "l1_sqrt_n_lmax": residual_l1 / (512.0**0.5 * value_max),
        "l2_lmax": residual_l2 / value_max,
        "l2_frob": residual_l2 / value_frob,
    }


def elapsed(function, repeats=24):
    values = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        values.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(values), "samples_ms": values}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    actual_tensors = None
    for rotation in (None, *ROTATIONS):
        declared = 1029 if rotation is None else _combine(1029, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "dense"
        )
        vectors, values = sub.custom_kernel(data)
        local = scores(data, vectors, values, 356, 357)
        check = list(check_implementation(data, (vectors, values)))
        row = {
            "rotation": rotation,
            "checker": check,
            "maxima": {name: float(score.max()) for name, score in local.items()},
            "q999": {
                name: float(torch.quantile(score, 0.999))
                for name, score in local.items()
            },
        }
        rows.append(row)
        print(
            f"rotation={rotation} pass={check[0]} "
            f"scores={row['maxima']}",
            flush=True,
        )
        if rotation is None:
            actual_tensors = (data, vectors, values)

    data, vectors, values = actual_tensors
    variants = {}
    for name, begin, end in (
        ("width1", 356, 357),
        ("width2", 355, 357),
        ("width4", 354, 358),
        ("width8", 352, 360),
    ):
        scores(data, vectors, values, begin, end)
        variants[name] = elapsed(
            lambda b=begin, e=end: scores(data, vectors, values, b, e)
        )
    result = {
        "experiment": "E948 dense512 boundary certificate tiling",
        "submission_sha256": digest,
        "rows": rows,
        "isolated_timing": variants,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
