"""E1520: source-locked inclusive profile after the owned n16 promotion."""

from pathlib import Path

from research import e783_nearrank_profile as profile


ROOT = Path(__file__).resolve().parents[1]
profile.EXPECTED_HASH = (
    "7faafc643914d325331012ecb0f29627b24a93463df5e7101461f7062747899f"
)
profile.EXPECTED_GPU_UUID = "2c28648b-edc7-2581-d59b-743271a5f012"
profile.OUTPUT = ROOT / "results/e1520_nearrank_current_profile.json"
profile.LOG = ROOT / "results/e1520_nearrank_current_profile.log"


if __name__ == "__main__":
    profile.main()
