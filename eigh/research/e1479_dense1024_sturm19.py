"""E1479: current-source s19/s18 n256 leaf screen for pure dense1024."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1479_dense1024_sturm19.json"
ORIGINAL = sub._e743_dense1024_solve256_kernel
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_CERT = sub._certify_eigh_output


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def kernel(steps):
    name = f"e1479_dense1024_twisted256_s{steps}"
    source = sub._e208_solve256_source()
    source = source.replace(sub._E208_SOLVE256_NAME, name, 1)
    source = source.replace("step < 26", f"step < {steps}", 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(steps):
    sub._e743_dense1024_solve256_kernel = lambda: kernel(steps)
    try:
        yield
    finally:
        sub._e743_dense1024_solve256_kernel = ORIGINAL


def masks(row):
    return (row["certificate_calls"], row["certificate_repair_indices"],
            row["outside_certificate_exact_indices"])


def matrix_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "dense")


def row_keys(matrix):
    values = torch.stack((matrix[:, 0, 0], matrix[:, 1, 1],
                          matrix[:, 0, 1]), dim=1)
    return [tuple(float(x) for x in row) for row in values.cpu().tolist()]


@torch.no_grad()
def audited_parent(data):
    keys = row_keys(data)
    index = {key: i for i, key in enumerate(keys)}
    certificate, outside = [], []
    state = {"inside": False, "calls": 0}

    def eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            (certificate if state["inside"] else outside).extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def cert(*args, **kwargs):
        state["calls"] += 1
        old = state["inside"]
        state["inside"] = True
        try:
            return ORIGINAL_CERT(*args, **kwargs)
        finally:
            state["inside"] = old

    torch.linalg.eigh = eigh
    sub._certify_eigh_output = cert
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._certify_eigh_output = ORIGINAL_CERT
        torch.linalg.eigh = ORIGINAL_EIGH
    checker = list(check_implementation(data, output))
    finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
    return {
        "checker": checker, "strict": checker[0], "finite": finite,
        "certificate_calls": state["calls"],
        "certificate_repair_indices": sorted({index[key] for key in certificate}),
        "outside_certificate_exact_indices": sorted({index[key] for key in outside}),
    }


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix_for()
    rotations = (None, 17, 5907, 99173, 20260703, 3, 42, 123)
    production = {}
    for rotation in rotations:
        data = actual if rotation is None else matrix_for(rotation)
        production[rotation] = audited_parent(data)
    rows = []
    for steps in (19, 18):
        checks = []
        safe = True
        with patched(steps):
            for rotation in rotations:
                data = actual if rotation is None else matrix_for(rotation)
                row = audited_parent(data)
                parity = masks(row) == masks(production[rotation])
                ok = row["strict"] and row["finite"] and parity
                safe &= bool(ok)
                checks.append({"rotation": rotation, "audit": row,
                               "mask_parity": parity, "safe": ok})
                if not ok:
                    break
            if safe:
                samples = [elapsed(lambda: sub.custom_kernel(actual))
                           for _ in range(16)]
            else:
                samples = []
        result = {"steps": steps, "checks": checks, "safe": safe,
                  "samples_ms": samples,
                  "median_ms": statistics.median(samples) if samples else None}
        rows.append(result)
        print(json.dumps(result, indent=2), flush=True)
    baseline = [elapsed(lambda: sub.custom_kernel(actual)) for _ in range(16)]
    OUTPUT.write_text(json.dumps({
        "experiment": "E1479 dense1024 s19/s18 leaf",
        "submission_sha256": EXPECTED,
        "baseline_samples_ms": baseline,
        "baseline_median_ms": statistics.median(baseline),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
