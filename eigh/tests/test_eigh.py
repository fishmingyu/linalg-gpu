from __future__ import annotations

import pytest
import torch

from reference import check_implementation, generate_input, ref_kernel
from submission import custom_kernel


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

CASES = [
    (2, 8, 1, "dense", 1),
    (2, 8, 2, "spectrum", 2),
    (2, 8, 0, "rankdef", 3),
    (2, 8, 0, "repeated", 4),
    (2, 8, 0, "clustered", 5),
    (2, 8, 1, "diagonal", 6),
    (2, 8, 0, "band", 7),
    (2, 8, 4, "rowscale", 8),
    (4, 8, 2, "mixed", 9),
    (2, 8, 0, "lapack_dense_geometric_spectrum", 10),
]


@pytest.mark.parametrize(("batch", "n", "cond", "case", "seed"), CASES)
def test_reference_passes_checker(batch: int, n: int, cond: int, case: str, seed: int) -> None:
    data = generate_input(batch, n, cond, seed, case)
    good, message = check_implementation(data, ref_kernel(data))
    assert good, message


@pytest.mark.parametrize(("batch", "n", "cond", "case", "seed"), CASES)
def test_submission_passes_checker(batch: int, n: int, cond: int, case: str, seed: int) -> None:
    data = generate_input(batch, n, cond, seed, case)
    original = data.clone()
    output = custom_kernel(data)
    torch.testing.assert_close(data, original, rtol=0.0, atol=0.0)
    good, message = check_implementation(data, output)
    assert good, message


def test_checker_rejects_wrong_output_order() -> None:
    data = generate_input(2, 8, 1, 11, "dense")
    q, values = ref_kernel(data)
    good, message = check_implementation(data, (values, q))
    assert not good
    assert "Q shape" in message

