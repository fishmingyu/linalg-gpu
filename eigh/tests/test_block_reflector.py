from __future__ import annotations

import pytest
import torch

from reference import generate_input
from triton_kernels.block_reflector import block_reflector_panel_512


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_first_block_reflector_reduces_panel_and_preserves_similarity() -> None:
    matrix = generate_input(batch=2, n=512, cond=2, seed=123, case="dense")
    reduced, reflector = block_reflector_panel_512(matrix)

    eye32 = torch.eye(32, device=matrix.device, dtype=torch.float64).expand(2, 32, 32)
    reflector64 = reflector.double()
    orthogonality = torch.linalg.matrix_norm(
        reflector64.transpose(-1, -2) @ reflector64 - eye32,
        ord=1,
    )
    assert float(orthogonality.amax()) < 5.0e-4

    panel_scale = torch.linalg.matrix_norm(matrix[:, :, :32].double(), ord=1)
    remaining = torch.linalg.matrix_norm(reduced[:, 64:, :32].double(), ord=1)
    assert float((remaining / panel_scale).amax()) < 1.0e-3

    transformed = matrix.double()
    transformed = transformed - 2.0 * reflector64 @ (
        reflector64.transpose(-1, -2) @ transformed
    )
    transformed = transformed - 2.0 * (
        transformed @ reflector64
    ) @ reflector64.transpose(-1, -2)
    relative_error = torch.linalg.matrix_norm(reduced.double() - transformed, ord=1) / torch.linalg.matrix_norm(
        matrix.double(), ord=1
    )
    assert float(relative_error.amax()) < 5.0e-4

    assert float((reduced - reduced.mT).abs().amax()) < 1.0e-5

