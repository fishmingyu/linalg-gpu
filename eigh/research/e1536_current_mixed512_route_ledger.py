"""E1536: refresh the mixed512 route ledger on E1529."""

from pathlib import Path

from research import e1008b_mixed512_route_ledger as profile


profile.EXPECTED = "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"
profile.OUTPUT = Path("results/e1536_current_mixed512_route_ledger.json")


if __name__ == "__main__":
    profile.main()
