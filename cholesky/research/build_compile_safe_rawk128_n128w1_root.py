"""Add the bitwise n=128 launch-bounds win to the gated raw-K128 artifact."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research" / "candidate_current_n2048_b8_raw_owner_k128_root.py"
TARGET = ROOT / "research" / "candidate_compile_safe_rawk128_n128w1_root.py"
EXPECTED = "8a700c1b11d70acd3fd27a0fc7362397fb91defaaa7162d0600121fae93f6b1a"


def main() -> None:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise RuntimeError("source mismatch")
    source = raw.decode()
    old = (
        "num_warps=4, num_stages=1, maxnreg=125, launch_pdl=True)"
    )
    new = (
        "num_warps=1, num_stages=1, maxnreg=255, launch_pdl=True)"
    )
    anchor = "_potrf128_shared_dual_kernel[data.shape[0],]("
    start = source.index(anchor)
    end = source.index("\n", start)
    launch = source[start:end]
    if launch.count(old) != 1:
        raise RuntimeError(("n128 launch", launch.count(old)))
    launch = launch.replace(old, new, 1)
    source = source[:start] + launch + source[end:]
    encoded = source.encode()
    if len(encoded) >= 1_000_000:
        raise RuntimeError(("size", len(encoded)))
    if re.search(b"stream", encoded, re.IGNORECASE):
        raise RuntimeError("forbidden byte sequence")
    compile(source, str(TARGET), "exec")
    TARGET.write_bytes(encoded)
    print(TARGET, len(encoded), hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
