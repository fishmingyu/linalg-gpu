"""Source-locked four-rotation validation for the shared a5d candidate."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e754_final_correctness as runner


HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
GPU0_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e786_seed_rotations_a5d894d4.json"


def main() -> None:
    runner.EXPECTED_HASH = HASH
    runner.EXPECTED_GPU_UUID = GPU0_UUID
    runner.rotations(OUTPUT)


if __name__ == "__main__":
    main()
