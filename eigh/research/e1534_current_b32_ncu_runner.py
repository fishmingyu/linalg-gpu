"""E1534: source-locked NCU target for E1529's B32 exact chase."""

from research import e1305_current_b32_ncu_runner as runner


runner.EXPECTED = "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"


if __name__ == "__main__":
    runner.main()
