"""Single current E1670 B32-main launch for Nsight Compute."""

import torch

import submission as sub
from research import e1659_b32_main_dependency_clock as assets
from research import e1670_b32_reader_scoped_acquire as base


@torch.no_grad()
def main():
    band = assets.common_band()
    reflectors = base.storage(band)
    sub._e1208_b32_main_kernel().launch(
        (band.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (band, reflectors),
    )
    torch.cuda.synchronize()
    print(float(band[0, 0, 0]))


if __name__ == "__main__":
    main()
