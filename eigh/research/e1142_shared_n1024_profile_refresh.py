"""E1142: refresh the three shared n1024 route profiles on E1138."""

from research import e1064_shared_n1024_profile as profile


profile.EXPECTED = (
    "3e1224ddf811ca84d2dc81abebb5845dba863b808ba3a32658ffc992b4b1cfb8"
)
profile.OUTPUT = (
    profile.ROOT / "results/e1142_shared_n1024_profile_refresh.json"
)


if __name__ == "__main__":
    profile.main()
