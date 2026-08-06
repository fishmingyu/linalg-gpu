"""Launch the actual mixed512 pooled n320 reducer once for NCU."""

from pathlib import Path
import hashlib
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed

EXPECTED = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    captured = []
    original = sub.owned_eigh_n320

    def wrapper(matrix):
        captured.append(matrix.detach())
        return original(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = original
    if len(captured) != 1 or captured[0].shape != (331, 320, 320):
        raise RuntimeError([tuple(value.shape) for value in captured])


if __name__ == "__main__":
    main()
