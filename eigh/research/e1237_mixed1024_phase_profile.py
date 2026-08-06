"""E1237: refresh E992b's mixed1024 phase ledger on E1233."""

from research import e992b_mixed1024_phase_profile as profile


profile.EXPECTED_HASH = (
    "30db6df4f40595e52714820c3755cd32246de0b65dc008c65782af75fd8ca01c"
)
profile.OUTPUT = (
    profile.ROOT / "results/e1237_mixed1024_phase_profile_30db6df4.json"
)


if __name__ == "__main__":
    profile.main()
