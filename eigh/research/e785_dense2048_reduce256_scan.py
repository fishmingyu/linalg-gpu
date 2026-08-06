"""E785: fixed-shape n256 reduction scan for the dense2048 leaf batch.

Research-only.  The dense2048 recursive route emits exactly 64 n256 leaves.
Its direct Householder reduction launches one 1024-thread, ~141 KiB CTA per
matrix, hence only 64 of the GB200's 152 SMs participate.  This script
captures those production leaves and scans the already-supported panel/update
geometry before attempting a more invasive cluster-sharded implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e399_reduce256_panels as panels
from utils import clear_l2_cache


EXPECTED_HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e785_dense2048_reduce256_scan.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    foreign = []
    for line in processes.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU processes: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "sm_count": props.multi_processor_count,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "current_stream": current,
        "default_stream": default,
    }


def matrix(seed: int = benchmark_input_seed(224466)) -> torch.Tensor:
    return generate_input(8, 2048, 1, seed, "dense")


@torch.no_grad()
def capture_leaves(data: torch.Tensor) -> tuple[torch.Tensor, dict]:
    captured: dict[str, torch.Tensor | bool | str] = {}
    original = sub._e208_dense1024_leaf_eigh

    def wrapper(leaves: torch.Tensor, *args, **kwargs):
        captured["leaves"] = leaves.detach().clone()
        captured["shape"] = str(tuple(leaves.shape))
        captured["final_newton"] = bool(kwargs.get("final_newton", True))
        return original(leaves, *args, **kwargs)

    sub._e208_dense1024_leaf_eigh = wrapper
    try:
        output = sub.custom_kernel(data)
        check = check_implementation(data, output)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e208_dense1024_leaf_eigh = original
    leaves = captured.pop("leaves")
    assert isinstance(leaves, torch.Tensor)
    return leaves, {"checker": check, **captured}


def elapsed(function, repeats: int = 11) -> dict:
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def production_reduce(leaves: torch.Tensor):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, 256), device=leaves.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    sub._e208_reduce256_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (leaves, saved, diagonal, off, timers),
        shared_mem=sub._E208_REDUCE256_SHARED_BYTES,
    )
    return saved, diagonal, off


@torch.no_grad()
def main() -> None:
    before = environment("before")
    data = matrix()
    leaves, capture = capture_leaves(data)
    if tuple(leaves.shape) != (64, 256, 256):
        raise RuntimeError(f"unexpected dense2048 leaves: {tuple(leaves.shape)}")

    variants = []
    baseline = elapsed(lambda: production_reduce(leaves))
    variants.append(
        {
            "name": "production_b4_p16",
            "panel": 4,
            "pairs": 16,
            "shared_bytes": sub._E208_REDUCE256_SHARED_BYTES,
            "timing": baseline,
        }
    )
    # B=1 is intentionally omitted: it is a strictly more sequential version
    # of B=2 and cannot improve the wave count.  Pairs controls only the packed
    # trailing update ownership and keeps the reflector algebra unchanged.
    for panel in (2, 4, 8, 16):
        for pairs in (8, 16, 32):
            if (panel, pairs) == (4, 16):
                continue
            try:
                timing = elapsed(
                    lambda panel=panel, pairs=pairs: panels.reduce(
                        leaves, panel, pairs
                    )
                )
                error = None
            except Exception as exc:
                timing = None
                error = repr(exc)
                torch.cuda.synchronize()
            variants.append(
                {
                    "name": f"b{panel}_p{pairs}",
                    "panel": panel,
                    "pairs": pairs,
                    "shared_bytes": panels.shared_bytes(panel),
                    "timing": timing,
                    "error": error,
                }
            )
            print(json.dumps(variants[-1]), flush=True)

    valid = [entry for entry in variants if entry["timing"] is not None]
    best = min(valid, key=lambda entry: entry["timing"]["median_ms"])
    result = {
        "experiment": "E785 dense2048 n256 fixed-shape reduction scan",
        "submission_sha256_before": EXPECTED_HASH,
        "environment": before,
        "capture": capture,
        "leaf_shape": list(leaves.shape),
        "wave_ledger": {
            "sm_count": before["sm_count"],
            "ctas": leaves.shape[0],
            "threads_per_cta": 1024,
            "production_shared_bytes_per_cta": sub._E208_REDUCE256_SHARED_BYTES,
            "max_resident_ctas_per_sm_from_shared": 1,
            "active_sm_fraction": leaves.shape[0] / before["sm_count"],
        },
        "variants": variants,
        "best": best,
        "best_stage_saving_ms": (
            baseline["median_ms"] - best["timing"]["median_ms"]
        ),
        "candidate_gate_ms": 0.5,
        "submission_sha256_after": source_hash(),
    }
    watchdog("after")
    OUTPUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
