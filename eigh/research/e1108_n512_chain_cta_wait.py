"""E1108: retain one pending chain group but join all producer warps."""

from pathlib import Path

import research.e1107_n512_chain_wait0 as experiment


ROOT = Path(__file__).resolve().parents[1]
NAME = "e1108_n512_chain_cta_wait"


def candidate_source() -> str:
    source = experiment.chain.candidate_source().replace(experiment.chain.NAME, NAME)
    anchor = "            __syncwarp();"
    if source.count(anchor) != 3:
        raise RuntimeError(f"warp-sync anchor count {source.count(anchor)}")
    # The first site follows the reflector-chain wait; later sites belong to
    # the already-correct diagonal/cross tile staging pipeline.
    return source.replace(anchor, "            __syncthreads();", 1)


experiment.NAME = NAME
experiment.OUTPUT = ROOT / "results/e1108_n512_chain_cta_wait.json"
experiment.candidate_source = candidate_source
experiment.kernel.cache_clear()


if __name__ == "__main__":
    experiment.main()
