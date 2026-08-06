"""E989b: incremental exact certificate after LAPACK top-16 local repair.

The production guard recomputes A @ Q for all 512 columns after changing only
128 columns.  This candidate retains the pre-repair per-column L1 residuals,
recomputes A @ Q only for the repaired columns, scatters those 128 residuals
back, and takes the same column maximum.  The rank-128 RR, top-16 row budget,
140 threshold, safe fallback, and final full-batch Newton are unchanged.
"""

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


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e989b_lapack_incremental_certificate_bad6f6e3.json"
ORIGINAL = sub._lapack_even_guarded_fast


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _lapack_even_guarded_fast(",
        "def e989b_lapack_even_guarded_fast_incremental(",
        1,
    )
    energy_old = '''    products = local_data @ local_vectors
    residual_energy = (
        products - local_vectors * local_values[:, None, :]
    ).square().sum(dim=1)'''
    energy_new = '''    products = local_data @ local_vectors
    residual = products - local_vectors * local_values[:, None, :]
    residual_energy = residual.square().sum(dim=1)
    column_residual = residual.abs().sum(dim=1)'''
    repair_old = '''    rotation, repaired_values = _e196_lapack_n128_leaf_eigh(projected)
    local_vectors = local_vectors.clone()
    local_vectors.scatter_(2, gather, selected @ rotation)
    local_values = local_values.clone()
    local_values.scatter_(1, column_indices, repaired_values)
    local_values, order = local_values.sort(dim=1)'''
    repair_new = '''    rotation, repaired_values = _e196_lapack_n128_leaf_eigh(projected)
    repaired = selected @ rotation
    repaired_products = local_data @ repaired
    repaired_column_residual = (
        repaired_products - repaired * repaired_values[:, None, :]
    ).abs().sum(dim=1)
    column_residual.scatter_(1, column_indices, repaired_column_residual)
    repaired_residual = column_residual.amax(dim=1)
    local_vectors = local_vectors.clone()
    local_vectors.scatter_(2, gather, repaired)
    local_values = local_values.clone()
    local_values.scatter_(1, column_indices, repaired_values)
    local_values, order = local_values.sort(dim=1)'''
    certificate_old = '''    repaired_products = local_data @ local_vectors
    repaired_residual = (
        repaired_products - local_vectors * local_values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-20)'''
    certificate_new = '''    matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-20)'''
    for old in (energy_old, repair_old, certificate_old):
        if source.count(old) != 1:
            raise RuntimeError("incremental certificate anchor changed")
    source = source.replace(energy_old, energy_new, 1)
    source = source.replace(repair_old, repair_new, 1)
    source = source.replace(certificate_old, certificate_new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, "<e989b_incremental_certificate>", "exec"), namespace)
    return namespace["e989b_lapack_even_guarded_fast_incremental"]


CANDIDATE = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub._lapack_even_guarded_fast = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    data = matrix()
    baseline = parent(data, False)
    candidate = parent(data, True)
    equivalence = {
        "q_max_abs": float((baseline[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((baseline[1] - candidate[1]).abs().amax()),
    }
    del baseline, candidate
    torch.cuda.synchronize()

    samples = {"production": [], "candidate": []}
    savings = []
    for repeat in range(40):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for use_candidate in order:
            label = "candidate" if use_candidate else "production"
            row[label] = elapsed(lambda c=use_candidate: parent(data, c))
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
        print(
            f"pair={repeat + 1:02d}/40 production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} save={savings[-1]:+.6f}",
            flush=True,
        )

    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 271828, 314159):
        value = data if rotation is None else matrix(rotation)
        output = parent(value, True)
        checker = check_implementation(value, output)
        audits.append({"rotation": rotation, "checker": list(checker)})
        print(f"rotation={rotation} checker={checker}", flush=True)
        del output
        if rotation is not None:
            del value

    timing = {
        "pairs": 40,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E989b LAPACK incremental repaired-column certificate",
        "submission_sha256": digest,
        "equivalence": equivalence,
        "timing": timing,
        "audits": audits,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"equivalence": equivalence, "timing": timing}, indent=2), flush=True)


if __name__ == "__main__":
    main()
