import torch

from reference import check_implementation, generate_input
from submission import custom_kernel
from triton_kernels.clustered512 import clustered_projector_seeds_512


@torch.no_grad()
def test_clustered_projector_seed_layout() -> None:
    matrix = generate_input(batch=2, n=512, cond=0, seed=32529, case="clustered")
    low, high = clustered_projector_seeds_512(matrix)
    eye = torch.eye(512, device=matrix.device).expand(2, -1, -1)
    torch.testing.assert_close(low, (0.5 * (eye - matrix))[:, :, :170])
    torch.testing.assert_close(high, (0.5 * (eye + matrix))[:, :, 170:])


@torch.no_grad()
def test_clustered_specialized_eigh() -> None:
    matrix = generate_input(batch=4, n=512, cond=0, seed=32529, case="clustered")
    good, message = check_implementation(matrix, custom_kernel(matrix))
    assert good, message
