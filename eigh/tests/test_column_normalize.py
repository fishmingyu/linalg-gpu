import torch

from triton_kernels.column_normalize import normalize_columns_


def test_normalize_columns_matches_torch() -> None:
    torch.manual_seed(123)
    source = torch.randn((7, 512, 256), device="cuda", dtype=torch.float32)
    expected = source / torch.linalg.vector_norm(
        source, dim=1, keepdim=True
    ).clamp_min(1.0e-20)
    actual = normalize_columns_(source.clone())
    torch.testing.assert_close(actual, expected, rtol=2.0e-6, atol=2.0e-6)
