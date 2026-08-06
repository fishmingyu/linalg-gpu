"""E1219: refresh the scored dense512 phase profile on E1216."""

from research import e1007b_dense512_phase_profile as profile


profile.EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
profile.OUTPUT = profile.ROOT / "results/e1219_dense512_phase_profile.json"


if __name__ == "__main__":
    profile.main()
