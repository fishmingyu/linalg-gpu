"""E1533: refresh dense/nearrank/geometric n1024 nested profiles on E1529."""

from pathlib import Path

from research import e1064_shared_n1024_profile as profile


profile.EXPECTED = "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"
profile.OUTPUT = Path("results/e1533_current_shared_n1024_profile.json")


if __name__ == "__main__":
    profile.main()
