"""E1111: run the E811 six-case profiler against the current submission."""

from pathlib import Path

import torch

import research.e811_hotcase_profile as profile


ROOT = Path(__file__).resolve().parents[1]
profile.SOURCE = ROOT / "submission.py"
profile.START_HASH = "352a5a5e9b0d45cae8fa6aee1c1aedf5fb101603b5628e24159f0cd3611df2f7"
profile.GPU_UUID = str(torch.cuda.get_device_properties(0).uuid)
profile.OUTPUT = ROOT / "results/e1111_active_hotcase_profile.json"
profile.LOG = ROOT / "results/e1111_active_hotcase_profile.log"
profile.sub = profile.load_submission()


if __name__ == "__main__":
    profile.main()
