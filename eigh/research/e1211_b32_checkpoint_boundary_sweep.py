"""E1211: sweep the lower-main / production-tail B32 checkpoint boundary."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c35d159105590cc52f146925e1d69dfaf2388ad356838366dbd598230da41c76"
OUTPUT = ROOT / "results/e1211_b32_checkpoint_boundary_sweep.json"
BOUNDARIES = (478, 542, 574, 606)
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def main_name(boundary):
    return f"e1211_b32_lower_main_b{boundary}"


def tail_name(boundary):
    return f"e1211_b32_production_tail_b{boundary}"


def mirror_name(boundary):
    return f"e1211_b32_mirror_b{boundary}"


def main_source(boundary):
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, main_name(boundary), 1
    )
    old_loop = (
        "    for (int output_column = 0; output_column < 510; "
        "++output_column) {"
    )
    new_loop = (
        f"    for (int output_column = 0; output_column < {boundary}; "
        "++output_column) {"
    )
    if source.count(old_loop) != 1:
        raise RuntimeError("main loop anchor changed")
    source = source.replace(old_loop, new_loop, 1)
    limit = min(boundary, 510)
    predicate = "            && output_column + 1 < 510;"
    replacement = f"            && output_column + 1 < {limit};"
    if source.count(predicate) != 1:
        raise RuntimeError("main predicate anchor changed")
    source = source.replace(predicate, replacement, 1)
    second = "            output_column > 0"
    second_main = (
        "            output_column > 0\n"
        "            && output_column < 510"
    )
    if source.count(second) != 1:
        raise RuntimeError("main second-column predicate changed")
    return source.replace(second, second_main, 1)


def tail_source(boundary):
    source = sub._e1208_b32_tail_source().replace(
        sub._E1208_B32_TAIL_NAME, tail_name(boundary), 1
    )
    old_loop = (
        "    for (int output_column = 510; output_column < n - 2; "
        "++output_column) {"
    )
    new_loop = (
        f"    for (int output_column = {boundary}; output_column < n - 2; "
        "++output_column) {"
    )
    if source.count(old_loop) != 1:
        raise RuntimeError("tail loop anchor changed")
    source = source.replace(old_loop, new_loop, 1)
    predicate = "            output_column > 510"
    replacement = f"            output_column > {boundary}"
    if source.count(predicate) != 1:
        raise RuntimeError("tail predicate anchor changed")
    return source.replace(predicate, replacement, 1)


def mirror_source(boundary):
    source = sub._E1208_B32_MIRROR_SOURCE.replace(
        sub._E1208_B32_MIRROR_NAME, mirror_name(boundary), 1
    )
    constant = "  constexpr int BEGIN = 510;"
    if source.count(constant) != 1:
        raise RuntimeError("mirror boundary anchor changed")
    return source.replace(
        constant, f"  constexpr int BEGIN = {boundary};", 1
    )


@functools.cache
def kernels(boundary):
    return (
        sub.CUDAKernel(
            sub._fast_nvrtc_compile(main_source(boundary), main_name(boundary)),
            main_name(boundary),
        ),
        sub.CUDAKernel(
            sub._fast_nvrtc_compile(
                mirror_source(boundary), mirror_name(boundary)
            ),
            mirror_name(boundary),
        ),
        sub.CUDAKernel(
            sub._fast_nvrtc_compile(tail_source(boundary), tail_name(boundary)),
            tail_name(boundary),
        ),
    )


@torch.no_grad()
def chase(matrix, boundary):
    main_kernel, mirror_kernel, tail_kernel = kernels(boundary)
    batch = matrix.shape[0]
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    main_kernel.launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - boundary + 31) // 32
    mirror_kernel.launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    tail_kernel.launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(boundary):
    sub._e549_band32_to_tridiagonal_n1024 = (
        lambda matrix: chase(matrix, boundary)
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, boundary):
    with patched(boundary):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = harness.matrix_for()
    band = route.common_band(data)
    baseline_stage = ORIGINAL(band)
    rows = []
    for boundary in BOUNDARIES:
        trial = chase(band, boundary)
        output = parent(data, boundary)
        checker = list(check_implementation(data, output))
        diagnostics = {
            "diagonal_max_abs": float(
                (
                    baseline_stage[0].diagonal(dim1=-2, dim2=-1)
                    - trial[0].diagonal(dim1=-2, dim2=-1)
                ).abs().amax()
            ),
            "subdiagonal_max_abs": float(
                (
                    torch.diagonal(
                        baseline_stage[0], offset=-1, dim1=-2, dim2=-1
                    )
                    - torch.diagonal(
                        trial[0], offset=-1, dim1=-2, dim2=-1
                    )
                ).abs().amax()
            ),
        }
        timing = harness.paired(
            lambda: ORIGINAL(band),
            lambda b=boundary: chase(band, b),
            16,
        )
        rows.append(
            {
                "boundary": boundary,
                "checker": checker,
                "diagnostics": diagnostics,
                "stage_timing": timing,
            }
        )
        print(
            boundary,
            checker[0],
            timing["paired_saving_median_ms"],
            flush=True,
        )
    best = max(
        (row for row in rows if row["checker"][0]),
        key=lambda row: row["stage_timing"]["paired_saving_median_ms"],
    )
    parent_timing = None
    if best["stage_timing"]["paired_saving_median_ms"] >= 0.15:
        boundary = best["boundary"]
        parent_timing = harness.paired(
            lambda: sub.custom_kernel(data),
            lambda: parent(data, boundary),
            32,
        )
    result = {
        "experiment": "E1211 B32 checkpoint boundary sweep",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "best_boundary": best["boundary"],
        "best_parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
