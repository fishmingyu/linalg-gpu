"""Ablate nearrank positive768's final pre-complete-QR normalization.

Production already replaces the final low CQR with column normalization when
``asymmetric_skip_final_low_cqr`` is true.  This research-only candidate skips
that normalization as well, retaining every earlier range checkpoint and the
authoritative fixed-shape Householder complete QR.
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


EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
GPU1_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703)
OUTPUT = ROOT / "results/e717_nearrank_skip_final_normalize.json"
LOG = ROOT / "results/e717_nearrank_skip_final_normalize.log"
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh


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
    if uuid != GPU1_UUID:
        raise RuntimeError(f"wrong physical GPU1: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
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
        raise RuntimeError(f"foreign GPU1 processes at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "logical_device": device,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def build_candidate():
    source = inspect.getsource(ORIGINAL_FINISH)
    if source.count("def _asymmetric_split_finish(") != 1:
        raise RuntimeError("asymmetric finish definition changed")
    source = source.replace(
        "def _asymmetric_split_finish(",
        "def _e717_asymmetric_split_finish(",
        1,
    )
    old = """                if (
                    skip_final_low_cqr
                    and complete_qr
                    and iteration + 1 == range_iterations
                ):
                    # The fixed-shape Householder completion below is the
                    # authoritative final orthogonalization for nearrank's
                    # positive768 root.  Retain the preceding CQR checkpoint
                    # and normalize only the columns entering that completion.
                    normalize_columns_(low)
"""
    new = """                if (
                    skip_final_low_cqr
                    and complete_qr
                    and iteration + 1 == range_iterations
                ):
                    # E717 research ablation: the fixed-shape Householder
                    # completion below owns the final normalization too.
                    pass
"""
    if source.count(old) != 1:
        raise RuntimeError("final low normalize anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["_e717_asymmetric_split_finish"]


CANDIDATE_FINISH = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub._asymmetric_split_finish = (
        CANDIDATE_FINISH if candidate else ORIGINAL_FINISH
    )
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


def matrix_for(rotation: int | None = None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            60,
            1024,
            0,
            benchmark_input_seed(declared),
            "nearrank",
        ),
        declared,
    )


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def raw_audit(data: torch.Tensor, candidate: bool) -> dict:
    with patched(candidate):
        output = sub._nearrank1024_eigh(
            data,
            low_precision_projector=True,
            low_precision_sign=True,
        )
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output
    return result


@torch.no_grad()
def guarded_audit(data: torch.Tensor, candidate: bool) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {"in_certificate": False, "certificate_calls": 0}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = (
                certificate_keys if state["in_certificate"] else outside_keys
            )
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
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = ORIGINAL_CERTIFICATE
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
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def paired(data: torch.Tensor, pairs: int, lines: list[str]) -> dict:
    production = lambda: parent(data, False)
    candidate = lambda: parent(data, True)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"parent pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"parent_{index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    lines = []
    before = environment("start")
    actual, _ = matrix_for(None)
    checks = []
    all_safe = True
    all_masks_equal = True
    for rotation in (None, *ROTATIONS):
        data, declared = (
            (actual, DECLARED_SEED) if rotation is None else matrix_for(rotation)
        )
        production_raw = raw_audit(data, False)
        candidate_raw = raw_audit(data, True)
        production_guarded = guarded_audit(data, False)
        candidate_guarded = guarded_audit(data, True)
        masks_equal = bool(
            candidate_guarded["certificate_calls"]
            == production_guarded["certificate_calls"]
            and candidate_guarded["certificate_repair_indices"]
            == production_guarded["certificate_repair_indices"]
            and candidate_guarded["outside_certificate_exact_indices"]
            == production_guarded["outside_certificate_exact_indices"]
        )
        safe = bool(
            production_raw["checker"][0]
            and production_raw["finite"]
            and candidate_raw["checker"][0]
            and candidate_raw["finite"]
            and production_guarded["checker"][0]
            and production_guarded["finite"]
            and candidate_guarded["checker"][0]
            and candidate_guarded["finite"]
            and masks_equal
        )
        checks.append(
            {
                "rotation": rotation,
                "declared_seed": declared,
                "production_raw": production_raw,
                "candidate_raw": candidate_raw,
                "production_guarded": production_guarded,
                "candidate_guarded": candidate_guarded,
                "repair_masks_equal": masks_equal,
                "safe": safe,
            }
        )
        all_safe &= safe
        all_masks_equal &= masks_equal
        line = (
            f"rotation={rotation} safe={safe} "
            f"raw={candidate_raw['checker'][0]}/{candidate_raw['finite']} "
            f"guarded={candidate_guarded['checker'][0]}/"
            f"{candidate_guarded['finite']} masks_equal={masks_equal} "
            f"repair={production_guarded['certificate_repair_indices']}/"
            f"{candidate_guarded['certificate_repair_indices']} outside="
            f"{production_guarded['outside_certificate_exact_indices']}/"
            f"{candidate_guarded['outside_certificate_exact_indices']}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"check_{rotation}")
        if rotation is not None:
            del data

    environment("before_parent32")
    # Correctness and repair-mask parity are hard gates.  Do not spend or
    # report timing budget after either gate fails.
    parent32 = paired(actual, 32, lines) if all_safe else None
    gate = bool(
        all_safe
        and parent32 is not None
        and parent32["median_paired_saving_ms"] >= 0.15
        and parent32["candidate_wins"] >= 24
    )
    decision = "GO" if gate else (
        "NO_GO_CORRECTNESS" if not all_safe else "NO_GO_PARENT_GATE"
    )
    after = environment("finish")
    result = {
        "experiment": "E717 nearrank skip final pre-complete-QR normalization",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "scope": {
            "changed": (
                "only omit normalize_columns_(low) in the "
                "asymmetric_skip_final_low_cqr final-iteration branch"
            ),
            "retained": [
                "all earlier range iteration normalizations and CQR checkpoints",
                "fixed-shape n768/r384 Householder complete QR",
                "all recursive child solvers and outer Newton correction",
                "the production full-output certificate and exact repair",
            ],
        },
        "checks": checks,
        "strict_finite_actual_plus_four": all_safe,
        "all_repair_masks_equal": all_masks_equal,
        "parent32": parent32,
        "parent32_not_run_reason": (
            None
            if all_safe
            else "actual+4 raw correctness and repair-mask parity failed"
        ),
        "gate": {
            "required_median_paired_saving_ms": 0.15,
            "required_candidate_wins": 24,
            "required_pairs": 32,
            "passed": gate,
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(
        f"decision={decision} all_safe={all_safe} "
        f"saving={None if parent32 is None else parent32['median_paired_saving_ms']} "
        f"wins={None if parent32 is None else parent32['candidate_wins']}"
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(
        "FINAL_RESULT",
        json.dumps(
            {
                "decision": decision,
                "all_safe": all_safe,
                "masks_equal": all_masks_equal,
                "parent32": parent32,
                "gate": gate,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
