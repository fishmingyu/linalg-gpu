"""Current E1216 wrapper for the isolated scored dense512 n160 leaf."""

from research import e1007b_ncu_runner as runner


runner.EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"


if __name__ == "__main__":
    runner.main()
