"""Isolate and salvage the E738 lowrank failure at rotation 20260704."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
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
from research import e702_mixed512_lowrank_internal_newton as e702
from research import e729_lowrank_known_spectrum as e729
from utils import clear_l2_cache


EXPECTED_HASH = "1e6952cb6d844ec6d0f3b150e3cab388d596e3436bbb01ff217b6767cc34e161"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770001
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
COUNTEREXAMPLE = 20260704
OUTPUT = ROOT / "results/e744_lowrank_failure_isolation.json"
ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
ORIGINAL_CERTIFICATE = sub._e668_certify_mixed512_output


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def build_b_hybrid(*, skip_child: bool, skip_root: bool):
    suffix = "skip_child" if skip_child else "skip_root"
    source = inspect.getsource(e729.candidate_positive).replace(
        "def candidate_positive(", f"def e744_b_{suffix}(", 1
    )
    child = """    child_gram = child_vectors.mT @ child_vectors
    child_gram.mul_(-0.5)
    child_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    child_vectors = child_vectors @ child_gram
"""
    root = """    root_gram = vectors.mT @ vectors
    root_gram.mul_(-0.5)
    root_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ root_gram
"""
    if source.count(child) != 1 or source.count(root) != 1:
        raise RuntimeError("E729 internal Newton anchors changed")
    if skip_child:
        source = source.replace(child, "", 1)
    if skip_root:
        source = source.replace(root, "", 1)
    namespace = dict(e729.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    function = namespace[f"e744_b_{suffix}"]

    def candidate(data: torch.Tensor):
        return function(
            data,
            analytic=True,
            child_range=(80, 112),
            root_range=(160, 208),
        )

    return candidate, source


B_SKIP_CHILD, B_SKIP_CHILD_SOURCE = build_b_hybrid(
    skip_child=True, skip_root=False
)
B_SKIP_ROOT, B_SKIP_ROOT_SOURCE = build_b_hybrid(
    skip_child=False, skip_root=True
)
FUNCTIONS = {
    "production": ORIGINAL_POSITIVE,
    "A_skip_child_and_root_newton": e702.VARIANTS["skip_both"],
    "B_expanded_known_spectrum": e729.VARIANTS["expanded"],
    "B_skip_child_newton": B_SKIP_CHILD,
    "B_skip_root_newton": B_SKIP_ROOT,
}
CANDIDATES = tuple(name for name in FUNCTIONS if name != "production")


def matrix_for(rotation: int | None) -> tuple[torch.Tensor, int]:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


@contextmanager
def patched(label: str):
    sub._e212_mixed_positive384_eigh = FUNCTIONS[label]
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE


@torch.no_grad()
def parent(matrix: torch.Tensor, label: str):
    with patched(label):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def parent_with_mask(matrix: torch.Tensor, label: str):
    masks = []

    def certificate(data, vectors, values, windows, eigen_margin):
        repair = e702.certificate_repair_mask(
            data, vectors, values, windows, eigen_margin
        )
        masks.append(repair.detach().clone())
        return ORIGINAL_CERTIFICATE(
            data, vectors, values, windows, eigen_margin
        )

    sub._e668_certify_mixed512_output = certificate
    try:
        output = parent(matrix, label)
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"expected one E668 certificate, got {len(masks)}")
    return output, masks[0]


def orthogonality(message: str) -> dict:
    named = re.search(
        r"scaled_orthogonality_residual=([0-9.eE+-]+)", message
    )
    failure = re.search(
        r"Q is not orthogonal enough: residual=([0-9.eE+-]+), "
        r"allowed=([0-9.eE+-]+), scaled=([0-9.eE+-]+)",
        message,
    )
    return {
        "scaled": float(named.group(1)) if named else (
            float(failure.group(3)) if failure else None
        ),
        "residual": float(failure.group(1)) if failure else None,
        "allowed": float(failure.group(2)) if failure else None,
    }


def checked(matrix: torch.Tensor, output) -> dict:
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": checker,
        "finite": finite,
        "passed": bool(checker[0] and finite),
        "orthogonality": orthogonality(checker[1]),
    }


def indices(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.nonzero(mask)[:, 0].cpu().tolist()]


def screen_row(
    matrix: torch.Tensor,
    label: str,
    production_check: dict,
    production_mask: torch.Tensor,
) -> dict:
    output, mask = parent_with_mask(matrix, label)
    candidate_check = checked(matrix, output)
    mask_equal = bool(torch.equal(production_mask, mask))
    row = {
        "label": label,
        "production": production_check,
        "candidate": candidate_check,
        "production_repair_indices": indices(production_mask),
        "candidate_repair_indices": indices(mask),
        "certificate_mask_equal": mask_equal,
    }
    row["safe"] = bool(
        production_check["passed"]
        and candidate_check["passed"]
        and mask_equal
    )
    del output
    return row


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


def paired_many(functions: dict[str, object], pairs: int, stage: str) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = {name: [] for name in functions if name != "production"}
    for pair_index in range(pairs):
        names = tuple(functions)
        if pair_index & 1:
            names = tuple(reversed(names))
        local = {}
        for name in names:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        for name in savings:
            savings[name].append(local["production"] - local[name])
        watchdog(f"{stage}_{pair_index + 1}")
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values)
            for name, values in samples.items()
        },
        "median_paired_saving_ms": {
            name: statistics.median(values)
            for name, values in savings.items()
        },
        "candidate_wins": {
            name: sum(value > 0.0 for value in values)
            for name, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E744 lowrank failure isolation and salvage",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "submission_modified": False,
        "counterexample_rotation": COUNTEREXAMPLE,
        "standard_rotations": list(STANDARD_ROTATIONS),
        "static_scope": {
            "positive_identity_locked": bool(
                ORIGINAL_POSITIVE is e702.ORIGINAL_POSITIVE
                and ORIGINAL_POSITIVE is e729.ORIGINAL
            ),
            "certificate_identity_locked": bool(
                ORIGINAL_CERTIFICATE is e702.ORIGINAL_CERTIFICATE
                and ORIGINAL_CERTIFICATE is e729.ORIGINAL_CERTIFICATE
            ),
            "outer_full512_newton_retained": (
                "vectors = vectors @ gram"
                in inspect.getsource(sub._e212_mixed_lowrank512)
            ),
            "B_skip_child_has_root_newton": bool(
                "child_gram =" not in B_SKIP_CHILD_SOURCE
                and "root_gram =" in B_SKIP_CHILD_SOURCE
            ),
            "B_skip_root_has_child_newton": bool(
                "child_gram =" in B_SKIP_ROOT_SOURCE
                and "root_gram =" not in B_SKIP_ROOT_SOURCE
            ),
        },
        "counterexample_screen": [],
        "selection_timing12": None,
        "chosen": None,
        "seed_screen": [],
        "parent32": None,
        "decision": "RUNNING",
    }
    if not all(result["static_scope"].values()):
        result["decision"] = "NO_GO_STATIC_SCOPE"
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        return

    counterexample, counter_declared = matrix_for(COUNTEREXAMPLE)
    production_output, production_mask = parent_with_mask(
        counterexample, "production"
    )
    production_check = checked(counterexample, production_output)
    del production_output
    result["counterexample_declared_seed"] = counter_declared
    result["counterexample_production"] = production_check
    for label in CANDIDATES:
        row = screen_row(
            counterexample, label, production_check, production_mask
        )
        result["counterexample_screen"].append(row)
        print(
            f"counterexample {label} strict={row['candidate']['passed']} "
            f"finite={row['candidate']['finite']} "
            f"orth={row['candidate']['orthogonality']} "
            f"mask_equal={row['certificate_mask_equal']} "
            f"repair={row['production_repair_indices']}/"
            f"{row['candidate_repair_indices']}",
            flush=True,
        )
        watchdog(f"counterexample_{label}")
    passing = [
        row["label"] for row in result["counterexample_screen"] if row["safe"]
    ]
    result["counterexample_passing"] = passing
    if not passing:
        result["decision"] = "NO_GO_COUNTEREXAMPLE"
        result["submission_sha256_at_finish"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        return

    timing_functions = {
        "production": lambda: parent(counterexample, "production")
    }
    timing_functions.update({
        label: (lambda label=label: parent(counterexample, label))
        for label in passing
    })
    result["selection_timing12"] = paired_many(
        timing_functions, 12, "selection"
    )
    chosen = max(
        passing,
        key=lambda name: result["selection_timing12"][
            "median_paired_saving_ms"
        ][name],
    )
    result["chosen"] = chosen
    print(
        f"chosen={chosen} savings="
        f"{result['selection_timing12']['median_paired_saving_ms']}",
        flush=True,
    )

    actual = None
    screen_safe = True
    for rotation in (None, *STANDARD_ROTATIONS, COUNTEREXAMPLE):
        matrix, declared = matrix_for(rotation)
        if rotation is None:
            actual = matrix
        production_output, production_mask = parent_with_mask(
            matrix, "production"
        )
        production_check = checked(matrix, production_output)
        del production_output
        row = screen_row(
            matrix, chosen, production_check, production_mask
        )
        row.update({
            "rotation": rotation,
            "seed_label": (
                "actual" if rotation is None else f"rotation_{rotation}"
            ),
            "declared_seed": declared,
        })
        result["seed_screen"].append(row)
        screen_safe = screen_safe and row["safe"]
        print(
            f"screen {row['seed_label']} strict={row['candidate']['passed']} "
            f"orth={row['candidate']['orthogonality']} "
            f"mask_equal={row['certificate_mask_equal']} "
            f"repair={row['production_repair_indices']}/"
            f"{row['candidate_repair_indices']}",
            flush=True,
        )
        watchdog(f"screen_{row['seed_label']}")
        if rotation is not None:
            del matrix
        if not row["safe"]:
            break

    if not screen_safe or len(result["seed_screen"]) != 6:
        result["decision"] = "NO_GO_SEED_SCREEN"
    else:
        result["parent32"] = paired_many(
            {
                "production": lambda: parent(actual, "production"),
                chosen: lambda: parent(actual, chosen),
            },
            32,
            "parent32",
        )
        saving = result["parent32"]["median_paired_saving_ms"][chosen]
        wins = result["parent32"]["candidate_wins"][chosen]
        result["gates"] = {
            "all_six_strict_finite_masks_equal": screen_safe,
            "median_paired_saving_at_least_0_3_ms": saving >= 0.3,
            "candidate_wins_at_least_20_of_32": wins >= 20,
        }
        result["decision"] = (
            "GO" if all(result["gates"].values()) else "NO_GO_PERFORMANCE"
        )

    watchdog("finish")
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "passing": passing,
        "chosen": chosen,
        "selection_savings_ms": result["selection_timing12"][
            "median_paired_saving_ms"
        ],
        "parent_savings_ms": (
            result["parent32"] and result["parent32"][
                "median_paired_saving_ms"
            ]
        ),
        "parent_wins": (
            result["parent32"] and result["parent32"]["candidate_wins"]
        ),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
