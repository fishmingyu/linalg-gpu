"""E1532: refresh the mixed1024 subgroup/phase ledger on E1529."""

from research import e992b_mixed1024_phase_profile as profile


profile.EXPECTED_HASH = (
    "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"
)
profile.OUTPUT = (
    profile.ROOT / "results/e1532_current_mixed1024_phase.json"
)


if __name__ == "__main__":
    profile.main()
