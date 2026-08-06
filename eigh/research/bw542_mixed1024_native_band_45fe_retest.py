"""Rebase BW541's common-wave native-band candidate on exact hash 45fe."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.bw541_mixed1024_native_band_bypass as impl


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "45fe684909d33da0ad321a0cd8148ccfb00276b88b468c1b0092a42c7353d09d"
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
OFFICIAL_ROTATIONS = (17, 5907, 99173, 20260703)
PARITY_ROTATIONS = (
    104729,
    209759,
    314159,
    524287,
    786433,
    999983,
    1299709,
    15485863,
)


def source_hash():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@torch.no_grad()
def raw_rotation(global_seed: int):
    seed = _combine(DECLARED_SEED, global_seed)
    data = generate_input(60, 1024, 2, seed, "mixed")
    expected = impl.expected_band_mask(60, seed, data.device)
    inferred = impl.native_band32_mask(data)
    local = data[expected].contiguous()
    output = impl.native_band_e549(local)
    false_positive = inferred & ~expected
    false_negative = expected & ~inferred
    record = {
        "global_seed": global_seed,
        "combined_seed": seed,
        "expected_count": int(expected.sum()),
        "inferred_count": int(inferred.sum()),
        "false_positive": int(false_positive.sum()),
        "false_negative": int(false_negative.sum()),
        "raw_band_checker": check_implementation(local, output),
    }
    del output, local, data
    return record


@torch.no_grad()
def parent_parity(global_seed: int, official: bool):
    seed = _combine(DECLARED_SEED, global_seed)
    data = generate_input(60, 1024, 2, seed, "mixed")
    production = impl.parent(data, False)
    production_checker = check_implementation(data, production)
    del production
    candidate = impl.parent(data, True)
    candidate_checker = check_implementation(data, candidate)
    del candidate, data
    return {
        "global_seed": global_seed,
        "combined_seed": seed,
        "official": official,
        "production_checker": production_checker,
        "candidate_checker": candidate_checker,
        "candidate_only_failure": bool(
            production_checker[0] and not candidate_checker[0]
        ),
        "shared_failure": bool(
            not production_checker[0] and not candidate_checker[0]
        ),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw542_mixed1024_native_band_45fe_retest.json",
    )
    args = parser.parse_args()
    sha = source_hash()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"frozen submission changed: {sha}")
    # Refresh the frozen production dependency explicitly after importing the
    # reusable implementation on this exact hash.
    impl.ORIGINAL_OWNED = sub._e549_owned_exact1024
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    expected = impl.expected_band_mask(60, ACTUAL_SEED, data.device)
    inferred = impl.native_band32_mask(data)
    band_data = data[expected].contiguous()
    raw_output = impl.native_band_e549(band_data)
    actual = {
        "expected_count": int(expected.sum()),
        "inferred_count": int(inferred.sum()),
        "false_positive": int((inferred & ~expected).sum()),
        "false_negative": int((expected & ~inferred).sum()),
        "raw_band_checker": check_implementation(band_data, raw_output),
        "candidate_parent_checker": None,
    }
    del raw_output
    raw_rotations = [
        raw_rotation(seed)
        for seed in OFFICIAL_ROTATIONS + PARITY_ROTATIONS
    ]
    raw_ok = bool(
        actual["false_positive"] == 0
        and actual["false_negative"] == 0
        and actual["raw_band_checker"][0]
        and all(
            row["false_positive"] == 0
            and row["false_negative"] == 0
            and row["raw_band_checker"][0]
            for row in raw_rotations
        )
    )

    parent_ab = None
    if raw_ok:
        output = impl.parent(data, True)
        actual["candidate_parent_checker"] = check_implementation(data, output)
        del output
        if actual["candidate_parent_checker"][0]:
            parent_ab = impl.paired_parent(data, args.pairs)
    parent_gate = bool(
        parent_ab is not None
        and parent_ab["improvement_fraction"] >= 0.005
        and parent_ab["candidate_faster_pairs"] >= 0.75 * args.pairs
    )

    parity = []
    if parent_gate:
        for global_seed in OFFICIAL_ROTATIONS:
            row = parent_parity(global_seed, True)
            parity.append(row)
            print("official", json.dumps(row), flush=True)
        for global_seed in PARITY_ROTATIONS:
            row = parent_parity(global_seed, False)
            parity.append(row)
            print("parity", json.dumps(row), flush=True)
    official_ok = bool(
        parent_gate
        and all(row["candidate_checker"][0] for row in parity if row["official"])
        and sum(row["official"] for row in parity) == len(OFFICIAL_ROTATIONS)
    )
    candidate_only_failures = [
        row for row in parity if row["candidate_only_failure"]
    ]
    parity_ok = bool(
        len(parity) == len(OFFICIAL_ROTATIONS) + len(PARITY_ROTATIONS)
        and not candidate_only_failures
    )
    decision = (
        "promote_patch_only"
        if raw_ok and parent_gate and official_ok and parity_ok
        else "reject: mask/raw band"
        if not raw_ok
        else "reject: actual parent correctness/performance"
        if not parent_gate
        else "reject: official rotations"
        if not official_ok
        else "reject: candidate-only parity failure"
    )
    result = {
        "submission_sha256": sha,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "actual": actual,
        "raw_rotations": raw_rotations,
        "raw_ok": raw_ok,
        "parent_ab": parent_ab,
        "parent_gate_ge_0_5pct": parent_gate,
        "parent_parity": parity,
        "official_rotations_ok": official_ok,
        "candidate_only_failures": candidate_only_failures,
        "parity_ok": parity_ok,
        "submission_modified": False,
        "decision": decision,
    }
    final_sha = source_hash()
    if final_sha != sha:
        raise RuntimeError(f"submission changed during run: {sha} -> {final_sha}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "actual": actual,
        "raw_ok": raw_ok,
        "parent_ab": None if parent_ab is None else {
            key: value for key, value in parent_ab.items()
            if key not in (
                "production_samples_ms", "candidate_samples_ms", "paired_deltas_ms"
            )
        },
        "official_rotations_ok": official_ok,
        "shared_failures": [
            {"global_seed": row["global_seed"], "combined_seed": row["combined_seed"]}
            for row in parity if row["shared_failure"]
        ],
        "candidate_only_failures": candidate_only_failures,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
