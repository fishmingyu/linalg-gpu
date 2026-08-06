"""E1220: refresh the scored LAPACK-even512 CQR profile on E1216."""

from research import e1006b_lapack_cqr_profile as profile


profile.EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
profile.OUTPUT = profile.ROOT / "results/e1220_lapack_cqr_profile.json"


if __name__ == "__main__":
    profile.main()
