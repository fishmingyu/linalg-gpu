"""Frozen V2 validation using the E754 four-rotation runner."""

from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e754_final_correctness as runner


FROZEN_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
JSON_OUTPUT = ROOT / "results/e769_seed_rotations_2d93f7dc.json"
LOG_OUTPUT = ROOT / "results/e769_seed_rotations_2d93f7dc.log"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    # E754 keeps its source lock and physical-GPU isolation in module globals.
    # Override only those frozen inputs; its 39 cases, four global rotations,
    # checkpoint cadence, default-stream checks, and finish hash are reused.
    runner.EXPECTED_HASH = FROZEN_HASH
    runner.EXPECTED_GPU_UUID = GPU3_UUID
    with LOG_OUTPUT.open("w") as log:
        with redirect_stdout(Tee(sys.stdout, log)):
            runner.rotations(JSON_OUTPUT)


if __name__ == "__main__":
    main()
