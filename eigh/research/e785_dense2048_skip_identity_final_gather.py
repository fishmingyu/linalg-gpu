"""E785: skip the provably-identity outer sort/gather for dense2048.

The recursive ``solve_level`` already sorts the root's values and columns.
With ``rayleigh_values=False`` the authoritative full-size Newton correction
does not change the eigenvalue ordering, so the common final sort produces an
identity permutation and merely copies 128 MiB of vectors.  This research
candidate keeps the original path for every rayleigh-values caller.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e785_dense2048_skip_identity_final_gather.json"
ORIGINAL = sub.spectral_split_eigh_2048


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment() -> dict:
    watchdog("before")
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
        raise RuntimeError(f"foreign GPU process: {foreign}")
    return {
        "name": props.name,
        "uuid": uuid,
        "sm_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
    }


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def spectral_split_eigh_2048(",
        "def e785_skip_identity_final_gather(",
        1,
    )
    old = '''        if rayleigh_values:
            values = (vectors * (data @ vectors)).sum(dim=1)
        else:
            values = split_values
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
'''
    new = '''        if rayleigh_values:
            values = (vectors * (data @ vectors)).sum(dim=1)
            values, order = values.sort(dim=1)
            vectors = vectors.gather(
                2, order[:, None, :].expand(-1, n, -1)
            )
            return vectors, values
        # solve_level sorted the root immediately before returning.  Newton
        # changes only vectors, so split_values remains authoritative and its
        # permutation is already identity here.
        return vectors, split_values
'''
    if source.count(old) != 1:
        raise RuntimeError("outer sort/gather source changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace["e785_skip_identity_final_gather"]


CANDIDATE = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub.spectral_split_eigh_2048 = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL


def matrix(rotation_seed: int | None = None) -> torch.Tensor:
    seed = benchmark_input_seed(224466)
    if rotation_seed is not None:
        seed = _combine(seed, rotation_seed)
    return generate_input(8, 2048, 1, seed, "dense")


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def paired(data: torch.Tensor, pairs: int = 14) -> dict:
    for candidate in (False, True, True, False):
        output = parent(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "production"
            local[name] = elapsed(lambda candidate=candidate: parent(data, candidate))
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def audit(data: torch.Tensor) -> dict:
    production = parent(data, False)
    candidate = parent(data, True)
    result = {
        "production_checker": check_implementation(data, production),
        "candidate_checker": check_implementation(data, candidate),
        "values_bitwise": bool(torch.equal(production[1], candidate[1])),
        "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
        "max_value_delta": float((production[1] - candidate[1]).abs().max()),
        "max_vector_delta": float((production[0] - candidate[0]).abs().max()),
    }
    del production, candidate
    return result


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E785 dense2048 skip identity final gather",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "proof": {
            "solve_level_sorts_values_and_vectors": True,
            "rayleigh_values": False,
            "newton_does_not_change_value_order": True,
            "copied_vector_bytes": 8 * 2048 * 2048 * 4,
        },
    }
    data = matrix()
    result["actual"] = audit(data)
    result["parent14"] = paired(data)
    if result["parent14"]["median_paired_saving_ms"] >= 0.5:
        result["rotation5907"] = audit(matrix(5907))
    else:
        result["rotation5907"] = "not run: parent gate < 0.5 ms"
    result["passes_parent_gate"] = bool(
        result["parent14"]["median_paired_saving_ms"] >= 0.5
        and result["parent14"]["candidate_wins"] >= 10
    )
    result["submission_sha256_at_finish"] = source_hash()
    watchdog("after")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
