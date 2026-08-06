"""E1185: refresh all three scored n1024 phase profiles on E1182."""

from research import e1064_shared_n1024_profile as profile


profile.EXPECTED = (
    "d6a457fb5bd5fca2907c39252215cd0dcebde8a551e78b51b90fd281958bbcd0"
)
profile.OUTPUT = profile.ROOT / "results/e1185_shared_n1024_profile.json"


if __name__ == "__main__":
    profile.main()
