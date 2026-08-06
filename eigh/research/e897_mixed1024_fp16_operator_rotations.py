"""E897: reuse E894's strict rotation gate for E896's FP16 builder."""

from research import e894_mixed1024_fp16_replay_rotations as gate
from research import e896_mixed1024_fp16_operator as candidate


gate.EXPECTED_HASH = candidate.EXPECTED_HASH
gate.EXPERIMENT = "E897 mixed1024 FP16 operator-builder rotation gate"
gate.OUTPUT = (
    gate.ROOT / "results/e897_mixed1024_fp16_operator_rotations_01e4dbd7.json"
)
gate.candidate.patched = candidate.patched


if __name__ == "__main__":
    gate.main()
