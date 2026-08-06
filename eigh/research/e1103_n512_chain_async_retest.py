"""E1103: retest n512 reflector-chain async staging on the E1102 tile pipeline."""

from pathlib import Path

import research.e850_mixed512_chain_cpasync as experiment


ROOT = Path(__file__).resolve().parents[1]
experiment.EXPECTED_HASH = "352a5a5e9b0d45cae8fa6aee1c1aedf5fb101603b5628e24159f0cd3611df2f7"
experiment.OUTPUT = ROOT / "results/e1103_n512_chain_async_retest.json"
experiment.NAME = "e1103_n512_chain_async_retest"
experiment.PAIRS = 24
experiment._KERNEL = None


if __name__ == "__main__":
    experiment.main()
