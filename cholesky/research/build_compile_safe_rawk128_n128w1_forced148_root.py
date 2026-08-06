"""Build the compile-safe candidate with its n=4096 b2 mapping fixed to 148."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research" / "candidate_compile_safe_rawk128_n128w1_root.py"
TARGET = (
    ROOT
    / "research"
    / "candidate_compile_safe_rawk128_n128w1_forced148_root.py"
)
EXPECTED = "8773226b6324fb17f9798c830fb58ff09f9abae28521aad55e201c43501b4d54"


def main() -> None:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise RuntimeError("source mismatch")
    source = raw.decode()
    old = (
        " raw_owner_programs = 152\n"
        " if not single_matrix:\n"
        "  properties = triton.runtime.driver.active.get_device_interface()"
        ".get_device_properties(data.device.index)\n"
        "  raw_owner_programs = 152 if properties.multi_processor_count >= 152 else 148\n"
    )
    new = (
        " raw_owner_programs = 152\n"
        " if not single_matrix:\n"
        "  raw_owner_programs = 148\n"
    )
    if source.count(old) != 1:
        raise RuntimeError(("owner route", source.count(old)))
    source = source.replace(old, new, 1)
    encoded = source.encode()
    if len(encoded) >= 1_000_000 or b"stream" in encoded.lower():
        raise RuntimeError(("policy", len(encoded)))
    compile(source, str(TARGET), "exec")
    TARGET.write_bytes(encoded)
    print(TARGET, len(encoded), hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
