"""E1222: refresh dense/rankdef/LAPACK n512 nested profiles on E1216."""

from research import e923_current_n512_shared_profile as profile


profile.EXPECTED_HASH = (
    "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
)


if __name__ == "__main__":
    profile.main()
