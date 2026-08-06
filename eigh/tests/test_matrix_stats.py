import torch

from triton_kernels.matrix_stats import matrix_stats


def test_matrix_stats_matches_torch() -> None:
    torch.manual_seed(51)
    data = torch.randn((7, 512, 512), device="cuda", dtype=torch.float32)
    trace, frobenius, row_spread, effective_rank, positive_ratio = matrix_stats(data)
    row_energy = data.square().sum(dim=-1)
    expected_trace = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    expected_frobenius = row_energy.sum(dim=-1)
    torch.testing.assert_close(trace, expected_trace, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(frobenius, expected_frobenius, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        row_spread,
        row_energy.amax(dim=-1) / row_energy.amin(dim=-1),
        rtol=2e-5,
        atol=2e-5,
    )
    torch.testing.assert_close(
        effective_rank, expected_trace.square() / expected_frobenius, rtol=3e-5, atol=3e-5
    )
    torch.testing.assert_close(
        positive_ratio, expected_trace / expected_frobenius.sqrt(), rtol=3e-5, atol=3e-5
    )
