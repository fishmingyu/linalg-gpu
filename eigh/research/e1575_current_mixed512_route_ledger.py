"""E1575: refresh the mixed512 route ledger on the gated E1574 source."""

from pathlib import Path

from research import e1008b_mixed512_route_ledger as profile


profile.EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
profile.OUTPUT = Path("results/e1575_current_mixed512_route_ledger.json")


if __name__ == "__main__":
    profile.main()
