"""E1133: parent A/B for the bitwise x1 POTRF w31 kernel."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1125_potrf256_tf32x1_screen as timing_tools
from research import e1132_potrf256_x1_warp_sweep as sweep


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "802cecc16ab1423bc4a6e106ce0e760c6664712ade4974b5f4cc0229056eb237"
OUTPUT = ROOT / "results/e1133_dense2048_potrf_x1_w31_parent.json"
ORIGINAL = sub._dense2048_potrf256_x1


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def w31(matrix, diagonal_scale, *, leading_dimension, row_offset,
        column_offset, ridge):
    if leading_dimension == 256 and row_offset == 0 and column_offset == 0:
        return sweep.potrf(matrix, diagonal_scale, 31)
    output = torch.empty(
        (matrix.shape[0], 256, 256), device=matrix.device, dtype=matrix.dtype
    )
    shared = (256 * 257 // 2 + 8 + 31 * 3 * 256) * 4
    sweep.kernel(31).launch(
        (matrix.shape[0], 1, 1), (31 * 32, 1, 1),
        (matrix, diagonal_scale, output, matrix.shape[0], leading_dimension,
         row_offset, column_offset, float(ridge)),
        shared_mem=shared,
    )
    return output


@contextmanager
def patched(enabled):
    sub._dense2048_potrf256_x1 = w31 if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._dense2048_potrf256_x1 = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    base = parent(data, False)
    trial = parent(data, True)
    equality = {
        "q": bool(torch.equal(base[0], trial[0])),
        "l": bool(torch.equal(base[1], trial[1])),
        "q_max_abs": float((base[0] - trial[0]).abs().amax()),
        "l_max_abs": float((base[1] - trial[1]).abs().amax()),
    }
    checker = list(check_implementation(data, trial))
    timing = timing_tools.paired(
        lambda: parent(data, False), lambda: parent(data, True), 24
    )
    result = {
        "experiment": "E1133 dense2048 x1 POTRF w31 parent",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
