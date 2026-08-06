"""E1570: refresh mixed1024 subgroup/phase ledger on the current candidate."""

from research import e992b_mixed1024_phase_profile as profile


profile.EXPECTED_HASH = (
    "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
)
profile.OUTPUT = profile.ROOT / "results/e1570_current_mixed1024_phase.json"


if __name__ == "__main__":
    profile.main()
