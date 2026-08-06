"""E1109: join all n512 cluster ranks between chain reads and tile writes."""

from pathlib import Path

import research.e1107_n512_chain_wait0 as experiment


ROOT = Path(__file__).resolve().parents[1]
NAME = "e1109_n512_chain_cluster_join"


def candidate_source() -> str:
    source = experiment.chain.candidate_source().replace(experiment.chain.NAME, NAME)
    anchor = "\n        // Only rank 0 owns the prefix row/column."
    if source.count(anchor) != 1:
        raise RuntimeError(f"chain/update anchor count {source.count(anchor)}")
    return source.replace(
        anchor,
        "\n        cluster.sync();\n" + anchor,
        1,
    )


experiment.NAME = NAME
experiment.OUTPUT = ROOT / "results/e1109_n512_chain_cluster_join.json"
experiment.candidate_source = candidate_source
experiment.kernel.cache_clear()


if __name__ == "__main__":
    experiment.main()
