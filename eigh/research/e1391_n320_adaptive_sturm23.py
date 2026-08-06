"""E1391: 22 Sturm steps normally, 23 only near the spectral origin."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1389_n320_rayleigh_bisection as common
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = common.EXPECTED
OUTPUT = ROOT / "results/e1391_n320_adaptive_sturm23.json"
ORIGINAL = sub._e147_solve320_kernel
RATIOS = (2.5e-4, 5.0e-4, 1.0e-3, 2.0e-3)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@cache
def solve_kernel(ratio: float):
    suffix = str(ratio).replace(".", "p").replace("-", "m")
    name = f"e1391_n320_s22_adaptive23_{suffix}"
    source = sub._e147_solve320_source()
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("MGS stride anchor changed")
    source = source.replace("local_eigen += 16", "local_eigen += 32", 1)
    if source.count("step < 23") != 1:
        raise RuntimeError("Sturm step anchor changed")
    source = source.replace("step < 23", "step < 22", 1)
    anchor = "    const float eigenvalue = 0.5f * (lower + upper);"
    if source.count(anchor) != 1:
        raise RuntimeError("eigenvalue anchor changed")
    adaptive = f'''    float eigenvalue = 0.5f * (lower + upper);
    // Near-zero PSD eigenpairs are the only observed 22-step failures.  Give
    // those threads the production 23rd Sturm pass; well-separated dense
    // eigenpairs avoid one full division recurrence.
    const float spectral_span = partial0[1] - partial0[0];
    if (fabsf(eigenvalue) < {ratio:.9e}f * spectral_span) {{
      const float midpoint = eigenvalue;
      float extra_pivot = diagonal[0] - midpoint;
      int extra_count = extra_pivot < 0.0f;
      #pragma unroll 1
      for (int i = 1; i < N; ++i) {{
        if (fabsf(extra_pivot) < 1.0e-12f)
          extra_pivot = copysignf(
              1.0e-12f, extra_pivot == 0.0f ? -1.0f : extra_pivot);
        extra_pivot = diagonal[i] - midpoint
            - off_diagonal[i - 1] * off_diagonal[i - 1] / extra_pivot;
        extra_count += extra_pivot < 0.0f;
      }}
      if (extra_count <= eigen_index) lower = midpoint;
      else upper = midpoint;
      eigenvalue = 0.5f * (lower + upper);
    }}'''
    source = source.replace(anchor, adaptive, 1)
    source = source.replace(sub._E147_SOLVE320_NAME, name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def policy(ratio: float | None):
    sub._e147_solve320_kernel = ORIGINAL if ratio is None else lambda: solve_kernel(ratio)
    try:
        yield
    finally:
        sub._e147_solve320_kernel = ORIGINAL


@torch.no_grad()
def parent(data, ratio):
    with policy(ratio):
        return sub.custom_kernel(data)


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def paired(baseline, candidate, pairs=32):
    baseline(); candidate(); torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        row = {}
        order = ((0, baseline), (1, candidate))
        if index & 1:
            order = tuple(reversed(order))
        for key, function in order:
            row[key] = elapsed(function)
        base.append(row[0]); trial.append(row[1]); savings.append(row[0] - row[1])
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_ms": base,
        "candidate_ms": trial,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = {rotation: common.matrix(rotation) for rotation in (None, 3, 99173)}
    screens = []
    for ratio in RATIOS:
        checks = []
        for rotation, data in cases.items():
            check = list(check_implementation(data, parent(data, ratio)))
            checks.append({"rotation": rotation, "checker": check})
        row = {"ratio": ratio, "checks": checks,
               "all_pass": all(item["checker"][0] for item in checks)}
        screens.append(row)
        print(json.dumps(row), flush=True)
    passing = [row["ratio"] for row in screens if row["all_pass"]]
    chosen = max(passing) if passing else None
    rotations = []
    timing = None
    if chosen is not None:
        for rotation in (1, 2, 4, 5, 7, 11, 17, 42, 123, 5907,
                         20260703, 1049, 1060, 65537):
            data = common.matrix(rotation)
            check = list(check_implementation(data, parent(data, chosen)))
            row = {"rotation": rotation, "checker": check}
            rotations.append(row)
            print(json.dumps(row), flush=True)
        if all(row["checker"][0] for row in rotations):
            actual = cases[None]
            leaves = common.capture_leaf(actual)
            def leaf(ratio):
                with policy(ratio):
                    return sub.owned_eigh_n320(leaves)
            timing = {
                "parent": paired(
                    lambda: parent(actual, None),
                    lambda: parent(actual, chosen),
                ),
                "leaf": paired(lambda: leaf(None), lambda: leaf(chosen)),
            }
    result = {
        "experiment": "E1391 adaptive 22/23-step n320 Sturm",
        "submission_sha256": EXPECTED,
        "screens": screens,
        "chosen": chosen,
        "rotations": rotations,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"chosen": chosen, "timing": timing}, indent=2), flush=True)


if __name__ == "__main__":
    main()
