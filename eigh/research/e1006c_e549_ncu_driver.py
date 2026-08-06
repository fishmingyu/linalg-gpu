"""One frozen E1005 E549 chase launch for Nsight Compute."""

import hashlib
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1006c_mixed1024_phase_profile import route_masks


EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"


@torch.no_grad()
def main():
    digest = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"frozen source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[route_masks(data)[-1]].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False,
        symmetric_update=True, cluster_gram=True,
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    sub._e549_band32_n1024_cluster4_kernel()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    output = sub._e549_band32_to_tridiagonal_n1024(band)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(float(output[0].diagonal(dim1=-2, dim2=-1).abs().sum().item()))


if __name__ == "__main__":
    main()
