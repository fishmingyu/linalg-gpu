"""E893: run E892's correctness/parent gate at the winning four-warps tile."""

from research import e892_mixed1024_fp16_replay as experiment


experiment.REPLAY_WARPS = 4
experiment.EXPERIMENT = "E893 mixed1024 FP16 sparse-WY replay, 64 columns, 4 warps"
experiment.OUTPUT = (
    experiment.ROOT / "results/e893_mixed1024_fp16_replay_w4_c2a2cdf3.json"
)


if __name__ == "__main__":
    experiment.main()
