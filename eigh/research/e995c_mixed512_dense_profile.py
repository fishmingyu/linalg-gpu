"""E995c source-locked refresh of the pooled dense/PSD phase profile."""

from research import bw487_mixed512_dense_nested_profile as profile


profile.EXPECTED_HASH = (
    "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
)


if __name__ == "__main__":
    profile.main()
