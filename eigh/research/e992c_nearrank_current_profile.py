"""E992c source-locked refresh of the inclusive nearrank1024 profile."""

from pathlib import Path

from research import e783_nearrank_profile as profile


ROOT = Path(__file__).resolve().parents[1]
profile.EXPECTED_HASH = (
    "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
)
profile.EXPECTED_GPU_UUID = "b2afbd88-03e3-5a63-b192-9664d984108c"
profile.OUTPUT = ROOT / "results/e992c_nearrank_current_profile_74d6b9f3.json"
profile.LOG = ROOT / "results/e992c_nearrank_current_profile_74d6b9f3.log"


if __name__ == "__main__":
    profile.main()
