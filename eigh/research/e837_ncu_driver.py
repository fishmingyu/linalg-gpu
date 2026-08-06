"""Launch the source-locked E836 n1024 band chase once for NCU."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub


EXPECTED_HASH = "0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main() -> None:
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {current}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("not running on the CUDA default stream")
    # Profiling requires only the fixed production shape.  Avoid reference
    # input generation under NCU because its QR path needs CUDA linalg DSOs
    # that the injected profiler process does not resolve on this host.
    band = torch.randn((31, 1024, 1024), device="cuda", dtype=torch.float32)
    sub._e549_band32_to_tridiagonal_n1024(band)
    torch.cuda.synchronize()
    print(
        {
            "source_sha256": current,
            "device": torch.cuda.get_device_name(),
            "uuid": torch.cuda.get_device_properties(0).uuid,
            "default_stream": True,
            "batch": int(band.shape[0]),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
