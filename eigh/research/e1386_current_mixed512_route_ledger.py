"""E1386: refresh the mixed512 route ledger on submit-safe E1383."""

from pathlib import Path

from research import e1008b_mixed512_route_ledger as profile


profile.EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
profile.OUTPUT = Path("results/e1507_current_mixed512_route_ledger.json")


if __name__ == "__main__":
    profile.main()
