"""E1300: refresh the mixed1024 phase ledger on E1297."""

from research import e992b_mixed1024_phase_profile as profile


profile.EXPECTED_HASH = (
    "3b572d5e371ddbef809f70e57420b12e710c4d99c66234ee291ea7a781943097"
)
profile.OUTPUT = profile.ROOT / "results/e1300_mixed1024_phase_refresh.json"


if __name__ == "__main__":
    profile.main()
