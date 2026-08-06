"""Launch the integrated E838 overlap candidate once for additive NCU."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub


EXPECTED_HASH = "9fd41c30c0a2c75bd62fc904ea717cda1e7c66b9312c5c47f352d99def51e79f"


@torch.no_grad()
def main() -> None:
    current = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {current}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("not running on the CUDA default stream")
    band = torch.randn((31, 1024, 1024), device="cuda", dtype=torch.float32)
    sub._e549_band32_to_tridiagonal_n1024(band)
    torch.cuda.synchronize()
    print(
        {
            "source_sha256": current,
            "device": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "default_stream": True,
            "batch": int(band.shape[0]),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
