"""E1388: refresh the three shared n1024 profiles on E1383."""

from pathlib import Path

from research import e1064_shared_n1024_profile as profile


profile.EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
profile.OUTPUT = Path("results/e1388_current_shared_n1024_profile.json")


if __name__ == "__main__":
    profile.main()
