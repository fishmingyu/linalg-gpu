"""E751: remove the cluster8 band-repair shared-slot race.

Rank zero historically reused ``partial[0]`` for both its local dot and the
cluster aggregate.  At the next column it could overwrite that aggregate
before a lagging rank had consumed it.  Keep the local partial in slot zero
and the aggregate in slot one.  The existing first cluster barrier of the
next iteration then also closes the aggregate lifetime, without adding a
per-column barrier.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e748_production_nondeterminism as e748
from utils import clear_l2_cache


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
NAME = "e751_band16_repair_twisted512_cluster8_split_aggregate"
SHARED_BYTES = (64 * 513 + 2 + 512) * 4
ROTATIONS = (17, 5907, 99173, 20260703, 20260704)
OUTPUT = ROOT / "results/e751_band_repair_aggregate_slot.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = sub._BAND16_REPAIR512_SOURCE.replace(
        sub._BAND16_REPAIR512_NAME, NAME
    )
    replacements = (
        (
            "float* repair_flags = partial + 1;",
            "float* repair_flags = partial + 2;",
        ),
        ("        partial[0] = dot;", "        partial[1] = dot;"),
        ("      const float dot = partial0[0];", "      const float dot = partial0[1];"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"source anchor count for {old!r} is {source.count(old)}")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def candidate_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(), NAME), NAME
    )


@torch.no_grad()
def candidate_repair(
    vectors: torch.Tensor, values: torch.Tensor, *, gap: float
) -> torch.Tensor:
    output = torch.empty_like(vectors)
    candidate_kernel().launch(
        (vectors.shape[0] * 8, 1, 1),
        (128, 1, 1),
        (vectors, values, output, vectors.shape[0], float(gap)),
        shared_mem=SHARED_BYTES,
    )
    return output


@contextlib.contextmanager
def patched():
    original = sub._band16_repair_twisted512
    sub._band16_repair_twisted512 = candidate_repair
    try:
        yield
    finally:
        sub._band16_repair_twisted512 = original


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(baseline, candidate, pairs: int) -> dict:
    for _ in range(3):
        baseline()
        candidate()
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("baseline", baseline), ("candidate", candidate))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["candidate"] - local["baseline"])
    base = statistics.median(samples["baseline"])
    cand = statistics.median(samples["candidate"])
    return {
        "baseline_median_ms": base,
        "candidate_median_ms": cand,
        "speedup": base / cand,
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def parent(data: torch.Tensor, use_candidate: bool):
    if not use_candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


def check(data: torch.Tensor, output) -> dict:
    good, message = check_implementation(data, output)
    return {"passed": bool(good), "message": message}


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA queue required")

    matrix, declared = e748.matrix_for_counterexample()
    route_info, _ = e748.route_information(matrix)
    indices = route_info["band"]["global_indices"]
    band = matrix[torch.tensor(indices, device=matrix.device)].contiguous()

    # Capture a real repair wave for bit-level and isolated timing evidence.
    captured = {}
    original = sub._band16_repair_twisted512

    def capture(vectors, values, *, gap):
        if not captured:
            captured.update(vectors=vectors, values=values, gap=gap)
        return original(vectors, values, gap=gap)

    sub._band16_repair_twisted512 = capture
    try:
        sub._mixed512_owned_exact_packed(band[:0], band, 0)
        torch.cuda.synchronize()
    finally:
        sub._band16_repair_twisted512 = original
    vectors = captured["vectors"]
    values = captured["values"]
    gap = captured["gap"]
    baseline_repair = original(vectors, values, gap=gap)
    fixed_repair = candidate_repair(vectors, values, gap=gap)
    torch.cuda.synchronize()

    result = {
        "experiment": "E751 split local and aggregate shared slots in cluster8 repair",
        "submission_sha256": EXPECTED_HASH,
        "stream": {"current": current, "default": default},
        "counterexample": {
            "rotation": e748.ROTATION,
            "declared_seed": declared,
            "band_count": len(indices),
            "target_global_row": 595,
        },
        "isolated": {
            "shape": list(vectors.shape),
            "max_abs_difference_from_one_baseline_run": float(
                (fixed_repair - baseline_repair).abs().amax().item()
            ),
            "timing": paired(
                lambda: original(vectors, values, gap=gap),
                lambda: candidate_repair(vectors, values, gap=gap),
                32,
            ),
        },
        "counterexample_repeats": [],
        "rotations": [],
        "submission_modified": False,
    }

    # This rotation failed roughly half of production invocations.  Exercise
    # allocator and L2 perturbations while keeping every output live through
    # the checker, matching the original failure mode.
    for iteration in range(24):
        mode = e748.disturb(iteration)
        output = parent(matrix, True)
        torch.cuda.synchronize()
        checked = check(matrix, output)
        result["counterexample_repeats"].append(
            {"iteration": iteration, "disturbance": mode, "checker": checked}
        )
        print("repeat", iteration, mode, checked["passed"], flush=True)
        del output
        if source_hash() != EXPECTED_HASH:
            raise RuntimeError("source drift during repeats")

    for rotation in ROTATIONS:
        rotated_declared = _combine(770001, rotation)
        data = generate_input(
            640,
            512,
            2,
            benchmark_input_seed(rotated_declared),
            "mixed",
        )
        output = parent(data, True)
        torch.cuda.synchronize()
        checked = check(data, output)
        result["rotations"].append(
            {
                "rotation": rotation,
                "declared_seed": rotated_declared,
                "checker": checked,
            }
        )
        print("rotation", rotation, checked["passed"], flush=True)
        del data, output

    result["parent_timing"] = paired(
        lambda: parent(matrix, False),
        lambda: parent(matrix, True),
        24,
    )
    stable = all(
        row["checker"]["passed"] for row in result["counterexample_repeats"]
    ) and all(row["checker"]["passed"] for row in result["rotations"])
    result["decision"] = "PROMOTE" if stable else "REJECT"
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "isolated_timing": result["isolated"]["timing"],
        "parent_timing": result["parent_timing"],
        "repeat_passes": sum(
            row["checker"]["passed"] for row in result["counterexample_repeats"]
        ),
        "rotation_passes": sum(
            row["checker"]["passed"] for row in result["rotations"]
        ),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
