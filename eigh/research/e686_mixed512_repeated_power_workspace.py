"""Research-only repeated512 Chebyshev power workspace prototype."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = (
    "302444aa2e6243741514532a2c94a133f7d14b993bd83f26621f9200cfda1b5b"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e686_mixed512_repeated_power_workspace.json"
LOG = ROOT / "results/e686_mixed512_repeated_power_workspace.log"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
PARENT_GATE_MS = 0.30
ORIGINAL = sub.mixed_repeated_krylov_eigh
_CONSTANT_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def environment_audit() -> dict:
    require_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU3_UUID:
        raise RuntimeError(f"wrong physical GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3:
            continue
        process_uuid = fields[1].removeprefix("GPU-")
        if process_uuid == uuid and int(fields[0]) != os.getpid():
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign process on GPU3: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


def _e686_repeated_constants(data: torch.Tensor):
    key = (data.device.type, data.device.index, data.dtype)
    cached = _CONSTANT_CACHE.get(key)
    if cached is None:
        groups = 16
        nodes = torch.linspace(
            -1.0, 1.0, groups, device=data.device, dtype=data.dtype
        )
        columns = [torch.ones_like(nodes), nodes]
        for _ in range(2, groups):
            columns.append(2.0 * nodes * columns[-1] - columns[-2])
        coefficients = torch.linalg.inv(
            torch.stack(columns, dim=1).double()
        ).float()
        cached = (nodes, coefficients)
        _CONSTANT_CACHE[key] = cached
    return cached


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def mixed_repeated_krylov_eigh(",
        "def _e686_mixed_repeated_krylov_eigh(",
        1,
    )
    old = '''    groups, width = 16, n // 16
    nodes = torch.linspace(-1.0, 1.0, groups, device=data.device)
    columns = [torch.ones_like(nodes), nodes]
    for _ in range(2, groups):
        columns.append(2.0 * nodes * columns[-1] - columns[-2])
    coefficients = torch.linalg.inv(torch.stack(columns, dim=1).double()).float()
    seed = _mixed_walsh_probes(n, seed_width, data.device).expand(batch, -1, -1)
    powers = [seed, data @ seed]
    for _ in range(2, groups):
        powers.append(2.0 * (data @ powers[-1]) - powers[-2])
    spaces = torch.stack(powers, dim=-1) @ coefficients
    spaces = spaces.permute(0, 3, 1, 2).reshape(
        batch * groups, n, seed_width
    )
'''
    new = '''    groups, width = 16, n // 16
    nodes, coefficients = _e686_repeated_constants(data)
    seed = _mixed_walsh_probes(n, seed_width, data.device).expand(batch, -1, -1)
    # Each power slice has contiguous matrix dimensions.  The larger batch
    # stride is accepted by strided-batched GEMM, so no per-power allocation
    # or final stack is needed.
    powers = torch.empty(
        (batch, groups, n, seed_width),
        device=data.device,
        dtype=data.dtype,
    )
    powers[:, 0].copy_(seed)
    torch.bmm(data, powers[:, 0], out=powers[:, 1])
    for index in range(2, groups):
        torch.baddbmm(
            powers[:, index - 2],
            data,
            powers[:, index - 1],
            beta=-1.0,
            alpha=2.0,
            out=powers[:, index],
        )
    # C.T @ [power, flattened matrix coordinates] is exactly the original
    # last-axis contraction, but consumes the workspace directly.
    spaces = torch.bmm(
        coefficients.mT.expand(batch, -1, -1),
        powers.view(batch, groups, n * seed_width),
    ).view(batch * groups, n, seed_width)
'''
    if source.count(old) != 1:
        raise RuntimeError("repeated power anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_e686_repeated_constants"] = _e686_repeated_constants
    exec(source, namespace)
    return namespace["_e686_mixed_repeated_krylov_eigh"]


CANDIDATE = build_candidate()


@contextlib.contextmanager
def patched(candidate: bool):
    sub.mixed_repeated_krylov_eigh = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL


def matrix_for(global_seed: int | None = None):
    declared = (
        DECLARED_SEED
        if global_seed is None
        else _combine(DECLARED_SEED, global_seed)
    )
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


def repeated_group(data: torch.Tensor):
    mask = sub.mixed_profile_masks(data)["repeated"]
    return data[mask].contiguous(), int(mask.sum().item())


@torch.no_grad()
def stage(data: torch.Tensor, candidate: bool):
    return (CANDIDATE if candidate else ORIGINAL)(data, seed_width=40)


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def output_check(function, matrix: torch.Tensor) -> dict:
    try:
        output = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        del output
        return {"checker": checker, "all_finite": finite}
    except Exception as error:
        torch.cuda.synchronize()
        return {"checker": [False, repr(error)], "all_finite": False}


def passed(result: dict) -> bool:
    return bool(result["checker"][0] and result["all_finite"])


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(production, candidate, pairs: int, label: str, lines: list[str]) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        require_hash(f"{label}_{index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_median = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def materialization_profile(data: torch.Tensor, lines: list[str]) -> dict:
    batch, n, _ = data.shape
    groups, seed_width = 16, 40
    nodes, coefficients = _e686_repeated_constants(data)
    seed = sub._mixed_walsh_probes(n, seed_width, data.device).expand(
        batch, -1, -1
    )
    powers = [seed, data @ seed]
    for _ in range(2, groups):
        powers.append(2.0 * (data @ powers[-1]) - powers[-2])
    stacked = torch.stack(powers, dim=-1)
    workspace = torch.stack(powers, dim=1)
    production_output = stacked @ coefficients
    candidate_output = torch.bmm(
        coefficients.mT.expand(batch, -1, -1),
        workspace.view(batch, groups, n * seed_width),
    ).view(batch, groups, n, seed_width)
    equivalent = production_output.permute(0, 3, 1, 2)
    max_abs = float((equivalent - candidate_output).abs().amax().item())
    del production_output, candidate_output, equivalent

    combined = paired(
        lambda: torch.stack(powers, dim=-1) @ coefficients,
        lambda: torch.bmm(
            coefficients.mT.expand(batch, -1, -1),
            workspace.view(batch, groups, n * seed_width),
        ),
        16,
        "materialization",
        lines,
    )
    stack_samples = [elapsed(lambda: torch.stack(powers, dim=-1)) for _ in range(16)]
    return {
        "batch": batch,
        "workspace_shape": [batch, groups, n, seed_width],
        "workspace_slice_stride": list(workspace[:, 0].stride()),
        "workspace_slice_contiguous": workspace[:, 0].is_contiguous(),
        "stack_copy_bytes": batch * groups * n * seed_width * data.element_size(),
        "stack_copy_mib": (
            batch * groups * n * seed_width * data.element_size() / (1024.0**2)
        ),
        "contraction_equivalence_max_abs": max_abs,
        "stack_only_median_ms": statistics.median(stack_samples),
        "stack_only_samples_ms": stack_samples,
        "stack_plus_contract_vs_workspace_contract": combined,
        "fixed_nodes": nodes.tolist(),
        "coefficient_cache_entries": len(_CONSTANT_CACHE),
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    lines = [f"start_hash={source_hash()}"]
    actual = matrix_for()
    repeated, repeated_count = repeated_group(actual)
    if repeated_count != 43:
        raise RuntimeError(f"unexpected repeated actual count: {repeated_count}")
    # Populate the fixed constant cache before any candidate timing.
    _e686_repeated_constants(repeated)

    checks = {
        "actual": {
            "repeated_count": repeated_count,
            "stage_production": output_check(
                lambda: stage(repeated, False), repeated
            ),
            "stage_candidate": output_check(
                lambda: stage(repeated, True), repeated
            ),
            "parent_production": output_check(
                lambda: parent(actual, False), actual
            ),
            "parent_candidate": output_check(
                lambda: parent(actual, True), actual
            ),
        },
        "rotations": [],
    }
    strict = all(
        passed(checks["actual"][name])
        for name in (
            "stage_production", "stage_candidate",
            "parent_production", "parent_candidate",
        )
    )
    for global_seed in ROTATIONS:
        matrix = matrix_for(global_seed)
        local, count = repeated_group(matrix)
        row = {
            "global_seed": global_seed,
            "repeated_count": count,
            "stage_candidate": output_check(
                lambda local=local: stage(local, True), local
            ),
            "parent_candidate": output_check(
                lambda matrix=matrix: parent(matrix, True), matrix
            ),
        }
        row["passed"] = bool(
            passed(row["stage_candidate"])
            and passed(row["parent_candidate"])
        )
        checks["rotations"].append(row)
        strict &= row["passed"]
        line = (
            f"rotation={global_seed} repeated={count} "
            f"stage={passed(row['stage_candidate'])} "
            f"parent={passed(row['parent_candidate'])}"
        )
        print(line, flush=True)
        lines.append(line)
        require_hash(f"rotation_{global_seed}")
        del matrix, local

    materialization = None
    stage_timing = None
    parent_timing = None
    if strict:
        materialization = materialization_profile(repeated, lines)
        stage_timing = paired(
            lambda: stage(repeated, False),
            lambda: stage(repeated, True),
            STAGE_PAIRS,
            "stage",
            lines,
        )
        parent_timing = paired(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
            lines,
        )

    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= PARENT_GATE_MS
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = "GO" if strict and parent_gate else (
        "REJECT_STRICT" if not strict else "NO_GO_PARENT_GATE"
    )
    require_hash("finish")
    environment_after = environment_audit()
    result = {
        "experiment": "E686_mixed512_repeated_power_workspace",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "candidate": {
            "power_workspace_layout": "[batch,16,n,seed_width]",
            "recurrence": "bmm/baddbmm out directly to workspace slices",
            "contraction": "coefficients.T @ workspace.view(batch,16,n*seed_width)",
            "fixed_constants_cached": True,
            "new_fallback": False,
        },
        "checks": checks,
        "strict_actual_and_four_rotations": strict,
        "materialization_profile": materialization,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "parent_gate": {
            "required_saving_ms": PARENT_GATE_MS,
            "required_wins": 24,
            "passed": parent_gate,
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(
        f"decision={decision} strict={strict} parent_gate={parent_gate}"
    )
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", flush=True)
    print(json.dumps({
        "decision": decision,
        "strict": strict,
        "stage": stage_timing,
        "parent": parent_timing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
