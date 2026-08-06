"""E1298: refresh dense/nearrank/geometric n1024 ledgers on E1297."""

from research import e1064_shared_n1024_profile as profile


profile.EXPECTED = (
    "3b572d5e371ddbef809f70e57420b12e710c4d99c66234ee291ea7a781943097"
)
profile.OUTPUT = profile.ROOT / "results/e1298_shared_n1024_profile.json"


if __name__ == "__main__":
    profile.main()
