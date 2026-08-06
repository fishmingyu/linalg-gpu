import torch

from triton_kernels.band_to_tridiagonal import band_to_tridiagonal_512


def test_band_bulge_chase_preserves_similarity() -> None:
    torch.manual_seed(7)
    n = 512
    half_band = 63
    sample = torch.randn((1, n, n), device="cuda", dtype=torch.float32)
    sample = 0.5 * (sample + sample.mT)
    axis = torch.arange(n, device="cuda")
    band = (axis[:, None] - axis[None, :]).abs() <= half_band
    sample = (sample * band).contiguous()

    reduced, reflectors = band_to_tridiagonal_512(sample)
    tridiagonal = (axis[:, None] - axis[None, :]).abs() <= 1
    assert torch.isfinite(reduced).all()
    assert torch.isfinite(reflectors).all()
    assert (reduced * ~tridiagonal).abs().sum() / reduced.abs().sum() < 2e-6
    assert (reduced - reduced.mT).abs().sum() / reduced.abs().sum() < 1e-6

    vectors = torch.eye(n, device="cuda", dtype=torch.float32)
    for column in range(n - 2):
        for chase in range(reflectors.shape[2]):
            start = column + 1 + chase * half_band
            if start >= n - 1:
                continue
            length = min(half_band, n - start)
            reflector = torch.zeros(n, device="cuda", dtype=torch.float32)
            reflector[start : start + length] = reflectors[0, column, chase, :length]
            vectors -= 2.0 * (vectors @ reflector[:, None]) * reflector[None, :]

    similarity = vectors.mT @ sample[0] @ vectors
    assert (similarity - reduced[0]).abs().sum() / sample.abs().sum() < 5e-6
