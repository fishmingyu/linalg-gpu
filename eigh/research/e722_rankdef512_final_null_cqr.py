"""Audit replacing rankdef512 null128's final CQR with normalization."""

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
from utils import clear_l2_cache


EXPECTED_HASH = "d7a08ed8bd6ccf73496c8fbf61352eb0deec9790beab088ab71a9e80350dff63"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770003
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_RANKDEF = sub._rankdef_eigh_512_guarded
ORIGINAL_CERTIFICATE = sub._e204_certify_rankdef512_output
ORIGINAL_EIGH = torch.linalg.eigh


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


def build_candidate():
    source = inspect.getsource(ORIGINAL_RANKDEF).replace(
        "def _rankdef_eigh_512_guarded(",
        "def e722_rankdef_eigh_512_final_normalize(",
        1,
    )
    old = """            if checkpoint == 0:
                null = normalize_columns_(null)
            else:
                null = _rankdef_cqr128(
                    null,
                    ridge=1.0e-7,
                    gram_precision="high",
                )
"""
    new = """            if checkpoint == 0 or checkpoint == 2:
                null = normalize_columns_(null)
            else:
                null = _rankdef_cqr128(
                    null,
                    ridge=1.0e-7,
                    gram_precision="high",
                )
"""
    if source.count(old) != 1:
        raise RuntimeError("rankdef null128 checkpoint schedule changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace["e722_rankdef_eigh_512_final_normalize"]


CANDIDATE = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub._rankdef_eigh_512_guarded = CANDIDATE if candidate else ORIGINAL_RANKDEF
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL_RANKDEF


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "rankdef",
    )


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def raw_audit(data: torch.Tensor, candidate: bool) -> dict:
    function = CANDIDATE if candidate else ORIGINAL_RANKDEF
    output = function(data)
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output
    return result


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def certified_audit(data: torch.Tensor, candidate: bool) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {"in_certificate": False, "certificate_calls": 0}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
            target = certificate_keys if state["in_certificate"] else outside_keys
            target.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    with patched(candidate):
        torch.linalg.eigh = eigh_wrapper
        sub._e204_certify_rankdef512_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH
    unknown = [
        key
        for key in (*certificate_keys, *outside_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact-repair rows: {unknown[:2]}")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "certificate_calls": state["certificate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
    }
    del output
    return result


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
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(data: torch.Tensor) -> dict:
    production = lambda: parent(data, False)
    candidate = lambda: parent(data, True)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(32):
        functions = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": 32,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E722 rankdef512 final null128 CQR to normalization",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "prior_art": {
            "equivalent_current_path_found": False,
            "related": (
                "E663 removed the final CQR but also replaced the existing "
                "Householder complement with active complete QR; it was safe "
                "but regressed parent32 by about 0.529 ms."
            ),
        },
        "scope": {
            "changed": "only checkpoint=2 _rankdef_cqr128 -> normalize_columns_",
            "retained": [
                "initial _rankdef_cqr128",
                "checkpoint=1 _rankdef_cqr128",
                "existing _rankdef_householder_complement(null)",
                "positive384 solve and authoritative full512 Newton",
                "outer rankdef certificate and exact repair",
            ],
        },
        "cases": [],
    }
    actual = matrix_for()
    all_safe = True
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = {
            "raw": raw_audit(data, False),
            "certified": certified_audit(data, False),
        }
        candidate = {
            "raw": raw_audit(data, True),
            "certified": certified_audit(data, True),
        }
        masks_equal = bool(
            candidate["certified"]["certificate_repair_indices"]
            == production["certified"]["certificate_repair_indices"]
            and candidate["certified"]["outside_certificate_exact_indices"]
            == production["certified"]["outside_certificate_exact_indices"]
            and candidate["certified"]["certificate_calls"]
            == production["certified"]["certificate_calls"]
        )
        safe = bool(
            production["raw"]["checker"][0]
            and production["raw"]["finite"]
            and production["certified"]["checker"][0]
            and production["certified"]["finite"]
            and candidate["raw"]["checker"][0]
            and candidate["raw"]["finite"]
            and candidate["certified"]["checker"][0]
            and candidate["certified"]["finite"]
            and masks_equal
        )
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production,
            "candidate": candidate,
            "certificate_repair_masks_equal": masks_equal,
            "safe": safe,
        }
        result["cases"].append(row)
        all_safe = all_safe and safe
        print(
            f"{row['label']} raw={candidate['raw']['checker'][0]} "
            f"certified={candidate['certified']['checker'][0]} "
            f"finite={candidate['raw']['finite'] and candidate['certified']['finite']} "
            f"masks_equal={masks_equal} repair="
            f"{production['certified']['certificate_repair_indices']}/"
            f"{candidate['certified']['certificate_repair_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["parent32"] = paired(actual)
    timing = result["parent32"]
    result["gates"] = {
        "actual_plus_4_raw_certified_finite_masks_equal": all_safe,
        "parent_saving_at_least_0_3_ms": (
            timing["median_paired_saving_ms"] >= 0.3
        ),
        "candidate_wins_at_least_20_of_32": (
            timing["candidate_wins"] >= 20
        ),
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e722_rankdef512_final_null_cqr.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "saving_ms": timing["median_paired_saving_ms"],
        "wins": timing["candidate_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
