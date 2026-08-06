"""E1121: launch the current mixed1024 B32 chase once for NCU."""

import hashlib
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1006c_mixed1024_phase_profile import route_masks


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "228c02f0b00c4676a0ce806055a0b001f0b5761fe5413b1ff89b80dd9b3006a5"


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    exact = data[route_masks(data)[-1]].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(),
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
        cluster_gram=True,
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    sub._e549_band32_n1024_cluster4_kernel()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    output = sub._e549_band32_to_tridiagonal_n1024(band)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(float(output[0].diagonal(dim1=-2, dim2=-1).abs().sum()))


if __name__ == "__main__":
    main()
