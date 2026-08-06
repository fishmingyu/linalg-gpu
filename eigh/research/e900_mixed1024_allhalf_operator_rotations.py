"""E900: strict rotation gate for E899's all-half operator builder."""

from research import e894_mixed1024_fp16_replay_rotations as gate
from research import e899_mixed1024_allhalf_operator as candidate


gate.EXPECTED_HASH = candidate.EXPECTED_HASH
gate.EXPERIMENT = "E900 mixed1024 all-half operator-builder rotation gate"
gate.OUTPUT = (
    gate.ROOT / "results/e900_mixed1024_allhalf_operator_rotations_ab90c7b1.json"
)
gate.candidate.patched = candidate.patched


if __name__ == "__main__":
    gate.main()
