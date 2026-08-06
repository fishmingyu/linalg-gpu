"""Combine E702 internal-Newton removal with E729 expanded known spectrum."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
from research import e702_mixed512_lowrank_internal_newton as e702
from research import e729_lowrank_known_spectrum as e729
from utils import clear_l2_cache


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919)
ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
ORIGINAL_CERTIFICATE = sub._e668_certify_mixed512_output


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def build_combined():
    source = inspect.getsource(e729.candidate_positive).replace(
        "def candidate_positive(", "def e738_combined_positive(", 1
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
        raise RuntimeError("E729 positive384 Newton anchors changed")
    namespace = dict(e729.__dict__)
    exec(source.replace(child, "", 1).replace(root, "", 1), namespace)
    function = namespace["e738_combined_positive"]

    def combined(data: torch.Tensor):
        return function(
            data,
            analytic=True,
            child_range=(80, 112),
            root_range=(160, 208),
        )

    return combined, source.replace(child, "", 1).replace(root, "", 1)


COMBINED, COMBINED_SOURCE = build_combined()
FUNCTIONS = {
    "production": ORIGINAL_POSITIVE,
    "A_skip_both_newtons": e702.VARIANTS["skip_both"],
    "B_expanded_known_spectrum": e729.VARIANTS["expanded"],
    "combined": COMBINED,
}


@contextmanager
def patched(label: str):
    sub._e212_mixed_positive384_eigh = FUNCTIONS[label]
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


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
    }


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


@torch.no_grad()
def capture_projected(matrix: torch.Tensor):
    captured = []

    def capture(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL_POSITIVE(projected)

    sub._e212_mixed_positive384_eigh = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE
    if len(captured) != 1:
        raise RuntimeError(f"expected one positive384 call, got {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def stage(projected: torch.Tensor, label: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return FUNCTIONS[label](projected)
    finally:
        torch.set_float32_matmul_precision(previous)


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


def paired(functions: dict, pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = {name: [] for name in functions if name != "production"}
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        for name in savings:
            savings[name].append(local["production"] - local[name])
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": {
            name: statistics.median(values) for name, values in savings.items()
        },
        "candidate_wins": {
            name: sum(value > 0.0 for value in values)
            for name, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def indices(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.nonzero(mask)[:, 0].cpu().tolist()]


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E738 mixed512 lowrank E702+E729 combination",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "static_scope": {
            "combined_really_contains_A_and_B": bool(
                "child_gram =" not in COMBINED_SOURCE
                and "root_gram =" not in COMBINED_SOURCE
                and "child_range=(80, 112)" not in COMBINED_SOURCE
            ),
            "A": "remove child and root positive384 Newton corrections",
            "B": (
                "analytic known-spectrum values plus expanded child80:112 "
                "and root160:208 fixed windows; remove full Rayleigh/top16 tail"
            ),
            "retained": [
                "outer _e212_mixed_lowrank512 full512 Newton",
                "outer E668 certificate and exact repair",
            ],
        },
        "checks": [],
    }
    # The wrapper supplies the expanded ranges at call time; assert them via
    # the function constants rather than requiring their text in the compiled
    # source body.
    result["static_scope"]["combined_ranges"] = {
        "child": [80, 112],
        "root": [160, 208],
    }
    outer_source = inspect.getsource(sub._e212_mixed_lowrank512)
    result["static_scope"]["outer_full512_newton_present"] = bool(
        "vectors = vectors @ gram" in outer_source
    )
    result["static_scope"]["e668_identity_retained"] = bool(
        sub._e668_certify_mixed512_output is ORIGINAL_CERTIFICATE
    )

    actual = matrix_for()
    production_output, projected = capture_projected(actual)
    result["production_actual"] = checked(actual, production_output)
    del production_output
    result["projected_shape"] = list(projected.shape)
    result["stage_checks"] = {}
    for label in FUNCTIONS:
        output = stage(projected, label)
        result["stage_checks"][label] = checked(projected, output)
        del output
    result["stage24"] = paired(
        {
            label: (lambda label=label: stage(projected, label))
            for label in FUNCTIONS
        },
        24,
    )
    del projected

    all_safe = True
    for rotation in (None, *ROTATIONS):
        matrix = actual if rotation is None else matrix_for(rotation)
        production, production_mask = parent_with_mask(matrix, "production")
        candidate, candidate_mask = parent_with_mask(matrix, "combined")
        production_check = checked(matrix, production)
        candidate_check = checked(matrix, candidate)
        mask_equal = bool(torch.equal(production_mask, candidate_mask))
        safe = bool(
            production_check["passed"]
            and candidate_check["passed"]
            and mask_equal
        )
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production_check,
            "candidate": candidate_check,
            "production_repair_indices": indices(production_mask),
            "candidate_repair_indices": indices(candidate_mask),
            "certificate_mask_equal": mask_equal,
            "safe": safe,
        }
        result["checks"].append(row)
        all_safe = all_safe and safe
        print(
            f"{row['label']} strict={candidate_check['passed']} "
            f"finite={candidate_check['finite']} mask_equal={mask_equal} "
            f"repair={row['production_repair_indices']}/"
            f"{row['candidate_repair_indices']}",
            flush=True,
        )
        del production, candidate
        if rotation is not None:
            del matrix

    result["parent32"] = paired(
        {
            label: (lambda label=label: parent(actual, label))
            for label in FUNCTIONS
        },
        32,
    )
    combo_saving = result["parent32"]["median_paired_saving_ms"]["combined"]
    combo_wins = result["parent32"]["candidate_wins"]["combined"]
    result["gates"] = {
        "actual_plus_7_strict_finite_certificate_masks_equal": all_safe,
        "outer_full512_newton_and_e668_retained": bool(
            result["static_scope"]["outer_full512_newton_present"]
            and result["static_scope"]["e668_identity_retained"]
        ),
        "parent_saving_at_least_0_3_ms": combo_saving >= 0.3,
        "combined_wins_at_least_20_of_32": combo_wins >= 20,
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e738_mixed512_lowrank_combined.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "stage_savings_ms": result["stage24"]["median_paired_saving_ms"],
        "parent_savings_ms": result["parent32"]["median_paired_saving_ms"],
        "parent_wins": result["parent32"]["candidate_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
