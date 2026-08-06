"""E1387: refresh the pooled mixed512 dense/PSD phase profile on E1383."""

from research import bw487_mixed512_dense_nested_profile as profile


profile.EXPECTED_HASH = (
    "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
)
profile.REPEATS = 15


if __name__ == "__main__":
    profile.main()
