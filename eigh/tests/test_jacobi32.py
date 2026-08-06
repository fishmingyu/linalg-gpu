from __future__ import annotations

import pytest
import torch

from reference import check_implementation, generate_input
from triton_kernels.jacobi32 import jacobi_eigh_32


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

CASES = [
    ("dense", 1),
    ("spectrum", 4),
    ("psd", 2),
    ("rankdef", 0),
    ("nearrank", 0),
    ("repeated", 0),
    ("clustered", 0),
    ("diagonal", 1),
    ("band", 0),
    ("rowscale", 0),
    ("mixed", 2),
    ("lapack_dense_geometric_spectrum", 0),
    ("lapack_random_symmetric_high_magnitude", 0),
    ("lapack_random_symmetric_low_magnitude", 0),
]


@pytest.mark.parametrize(("case", "cond"), CASES)
def test_jacobi32_passes_checker(case: str, cond: int) -> None:
    data = generate_input(batch=4, n=32, cond=cond, seed=1234, case=case)
    original = data.clone()

    output = jacobi_eigh_32(data)

    torch.testing.assert_close(data, original, rtol=0.0, atol=0.0)
    good, message = check_implementation(data, output)
    assert good, message

