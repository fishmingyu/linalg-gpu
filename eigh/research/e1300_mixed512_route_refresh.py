"""E1300: refresh the mixed512 route-inclusive ledger on E1297."""

from research import e1235_mixed512_route_ledger as profile


profile.profile.EXPECTED = (
    "3b572d5e371ddbef809f70e57420b12e710c4d99c66234ee291ea7a781943097"
)
profile.profile.OUTPUT = (
    profile.profile.ROOT / "results/e1300_mixed512_route_refresh.json"
)
profile.profile.sub.mixed_profile_masks = profile.current_route_masks


if __name__ == "__main__":
    profile.profile.main()
