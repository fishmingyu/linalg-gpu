"""Record every system eigensolver call reached by the official Full13 paths."""

from __future__ import annotations

import json

import torch

import submission as sub
from benchmarks.bench_eigh import OFFICIAL_BENCHMARK_CASES
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def main():
    original = torch.linalg.eigh
    rows = []
    for case in OFFICIAL_BENCHMARK_CASES:
        calls = []

        def tracked(matrix, *args, **kwargs):
            calls.append(list(matrix.shape))
            return original(matrix, *args, **kwargs)

        data = generate_input(
            case.batch, case.n, case.cond,
            benchmark_input_seed(case.seed), case.case,
        )
        torch.linalg.eigh = tracked
        try:
            sub.custom_kernel(data)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original
        row = {"label": case.label, "calls": calls}
        rows.append(row)
        print(row, flush=True)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
