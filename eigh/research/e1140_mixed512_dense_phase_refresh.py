"""E1140: refresh the pooled mixed512 dense/PSD phase profile on E1138."""

from research import bw487_mixed512_dense_nested_profile as profile


profile.EXPECTED_HASH = (
    "3e1224ddf811ca84d2dc81abebb5845dba863b808ba3a32658ffc992b4b1cfb8"
)
profile.REPEATS = 15


if __name__ == "__main__":
    profile.main()
