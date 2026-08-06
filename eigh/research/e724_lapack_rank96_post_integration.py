"""E724 post-integration audit for LAPACK-even rank96 Newton ownership."""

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


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
RESULT_PATH = ROOT / "results/e724_lapack_rank96_post_integration.json"
BASELINE_PATH = ROOT / "results/e723_lapack_rank96_newton_ownership.json"
DECLARED_SEED = 780001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_GUARDED = sub._lapack_even_guarded_fast
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid: str) -> list[list[str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == uuid
            and int(fields[0]) != os.getpid()
        ):
            rows.append(fields)
    return rows


def make_old_manual():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e724_old_lapack_even_manual(", 1
    )
    anchor = '''    repaired = selected @ rotation
    # The guarded caller applies the authoritative full-n512 Newton step
    # after its local repair and fallback decisions.  Avoid a nested rank-96
    # polar correction here; the global correction contracts the same error.
    base_q = q
'''
    replacement = '''    repaired = selected @ rotation
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(repair_rank, device=data.device).expand(batch, -1, -1)
    repaired = 0.5 * repaired @ (3.0 * eye - repaired.mT @ repaired)
    torch.set_float32_matmul_precision("high")
    base_q = q
'''
    if source.count(anchor) != 1:
        raise RuntimeError("integrated rank96 ownership anchor changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(anchor, replacement, 1), namespace)
    return namespace["e724_old_lapack_even_manual"]


OLD_MANUAL = make_old_manual()


@contextmanager
def old_manual(enabled: bool):
    sub.lapack_even_manual = OLD_MANUAL if enabled else ORIGINAL_MANUAL
    try:
        yield
    finally:
        sub.lapack_even_manual = ORIGINAL_MANUAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def checked(data: torch.Tensor, output) -> dict:
    check = check_implementation(data, output)
    return {
        "checker": list(check),
        "strict": bool(check[0]),
        "finite": all(torch.isfinite(item).all().item() for item in output),
    }


@torch.no_grad()
def audit_integrated(data: torch.Tensor) -> dict:
    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}

    raw_q, raw_l, risk = sub._lapack_even_fast_solver(data, return_risk=True)
    raw = checked(data, (raw_q, raw_l))
    raw.update(
        risk_finite=bool(torch.isfinite(risk).all().item()),
        risk_top16_indices=sorted(risk[:, 1].topk(16).indices.cpu().tolist()),
    )
    del raw_q, raw_l, risk

    guarded_hard = []

    def guarded_safe(matrix: torch.Tensor):
        guarded_hard.extend(row_keys(matrix))
        return ORIGINAL_SAFE(matrix)

    sub._lapack_even_safe_solver = guarded_safe
    try:
        guarded_output = sub._lapack_even_guarded_fast(data)
    finally:
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
    guarded = checked(data, guarded_output)
    guarded["hard_fallback_indices"] = sorted(
        index_by_key[key] for key in guarded_hard
    )
    del guarded_output

    certified_hard = []
    outer = []

    def certified_safe(matrix: torch.Tensor):
        certified_hard.extend(row_keys(matrix))
        return ORIGINAL_SAFE(matrix)

    def audited_eigh(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
            outer.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    sub._lapack_even_safe_solver = certified_safe
    torch.linalg.eigh = audited_eigh
    try:
        certified_output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
    certified = checked(data, certified_output)
    certified["hard_fallback_indices"] = sorted(
        index_by_key[key] for key in certified_hard
    )
    certified["outer_certificate_indices"] = sorted(
        index_by_key[key] for key in outer
    )
    del certified_output
    return {"raw": raw, "guarded": guarded, "certified": certified}


def saved_masks() -> dict[str, dict]:
    baseline = json.loads(BASELINE_PATH.read_text())
    if baseline["submission_sha256_before"] != (
        "d7a08ed8bd6ccf73496c8fbf61352eb0deec9790beab088ab71a9e80350dff63"
    ):
        raise RuntimeError("unexpected E723 baseline source")
    rows = {}
    for row in baseline["cases"]:
        production = row["production"]
        rows[row["label"]] = {
            "risk_top16_indices": production["raw"]["risk_top16_indices"],
            "guarded_hard_fallback_indices": production["guarded"][
                "hard_fallback_indices"
            ],
            "certified_hard_fallback_indices": production["certified"][
                "hard_fallback_indices"
            ],
            "outer_certificate_indices": production["certified"][
                "outer_certificate_indices"
            ],
        }
    return rows


def mask_parity(audit: dict, expected: dict) -> dict:
    return {
        "risk_top16_equal": audit["raw"]["risk_top16_indices"]
        == expected["risk_top16_indices"],
        "guarded_hard_equal": audit["guarded"]["hard_fallback_indices"]
        == expected["guarded_hard_fallback_indices"],
        "certified_hard_equal": audit["certified"]["hard_fallback_indices"]
        == expected["certified_hard_fallback_indices"],
        "outer_certificate_equal": audit["certified"][
            "outer_certificate_indices"
        ]
        == expected["outer_certificate_indices"],
    }


def make_coverage_guarded(events: list[dict]):
    source = inspect.getsource(ORIGINAL_GUARDED).replace(
        "def _lapack_even_guarded_fast(",
        "def e724_coverage_guarded(",
        1,
    )
    anchor = '''    torch.set_float32_matmul_precision("high")
    gram = vectors.mT @ vectors
'''
    replacement = '''    torch.set_float32_matmul_precision("high")
    coverage_hook(vectors)
    gram = vectors.mT @ vectors
'''
    if source.count(anchor) != 1:
        raise RuntimeError("full512 Newton coverage anchor changed")

    def coverage_hook(vectors: torch.Tensor):
        events.append(
            {
                "shape": list(vectors.shape),
                "matmul_precision": torch.get_float32_matmul_precision(),
                "finite_before": bool(torch.isfinite(vectors).all().item()),
            }
        )

    namespace = dict(sub.__dict__)
    namespace["coverage_hook"] = coverage_hook
    exec(source.replace(anchor, replacement, 1), namespace)
    return namespace["e724_coverage_guarded"]


@torch.no_grad()
def coverage_run(data: torch.Tensor) -> dict:
    events = []
    instrumented = make_coverage_guarded(events)
    sub._lapack_even_guarded_fast = instrumented
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL_GUARDED
    result = checked(data, output)
    result["events"] = events
    result["full512_newton_executed"] = (
        len(events) == 1 and events[0]["shape"] == [640, 512, 512]
    )
    return result


def timed_once(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


def parent(data: torch.Tensor, restore_old: bool):
    with old_manual(restore_old):
        return sub.custom_kernel(data)


@torch.no_grad()
def paired_parent(data: torch.Tensor, pairs: int = 16) -> dict:
    functions = {
        "old_rank96_newton": lambda: parent(data, True),
        "integrated_skip": lambda: parent(data, False),
    }
    for name in (
        "old_rank96_newton",
        "integrated_skip",
        "integrated_skip",
        "old_rank96_newton",
    ):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    orders = []
    for pair in range(pairs):
        order = (
            ("old_rank96_newton", "integrated_skip")
            if pair % 2 == 0
            else ("integrated_skip", "old_rank96_newton")
        )
        local = {}
        orders.append(",".join(order))
        for name in order:
            local[name] = timed_once(functions[name])
            samples[name].append(local[name])
        saving = local["old_rank96_newton"] - local["integrated_skip"]
        savings.append(saving)
        print(
            f"parent pair={pair + 1:02d}/{pairs} "
            f"old={local['old_rank96_newton']:.6f} "
            f"integrated={local['integrated_skip']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    medians = {
        name: statistics.median(values) for name, values in samples.items()
    }
    return {
        "pairs": pairs,
        "orders": orders,
        "samples_ms": samples,
        "median_ms": medians,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "integrated_faster_pairs": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    expected = saved_masks()
    cases = []
    strict = True
    finite = True
    masks_equal = True
    actual = matrix_for()
    for rotation in (None, *ROTATIONS):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else matrix_for(rotation)
        audit = audit_integrated(data)
        parity = mask_parity(audit, expected[label])
        cases.append(
            {
                "label": label,
                "saved_e723_production_masks": expected[label],
                "integrated": audit,
                "mask_parity": parity,
            }
        )
        strict &= audit["guarded"]["strict"] and audit["certified"]["strict"]
        finite &= all(
            audit[level]["finite"] for level in ("raw", "guarded", "certified")
        ) and audit["raw"]["risk_finite"]
        masks_equal &= all(parity.values())
        print(
            f"{label} raw={audit['raw']['strict']}/{audit['raw']['finite']} "
            f"guarded={audit['guarded']['strict']}/{audit['guarded']['finite']} "
            f"certified={audit['certified']['strict']}/"
            f"{audit['certified']['finite']} masks={parity}",
            flush=True,
        )
        if rotation is not None:
            del data

    old_output = parent(actual, True)
    old_check = checked(actual, old_output)
    del old_output
    integrated_output = parent(actual, False)
    integrated_check = checked(actual, integrated_output)
    del integrated_output
    coverage = coverage_run(actual)
    timing = paired_parent(actual)

    gates = {
        "actual_plus_4_guarded_certified_strict": strict,
        "actual_plus_4_raw_guarded_certified_finite": finite,
        "saved_production_masks_equal": masks_equal,
        "old_actual_strict_finite": old_check["strict"] and old_check["finite"],
        "integrated_actual_strict_finite": (
            integrated_check["strict"] and integrated_check["finite"]
        ),
        "guarded_full512_newton_executed": coverage[
            "full512_newton_executed"
        ],
        "coverage_output_strict_finite": coverage["strict"] and coverage["finite"],
        "integrated_parent_positive_saving": (
            timing["median_paired_saving_ms"] > 0.0
        ),
        "integrated_parent_faster_at_least_12_of_16": (
            timing["integrated_faster_pairs"] >= 12
        ),
    }
    result = {
        "experiment": "E724 LAPACK-even rank96 Newton post-integration",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "baseline_artifact": str(BASELINE_PATH.relative_to(ROOT)),
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
            "foreign_processes": foreign,
        },
        "cases": cases,
        "old_actual": old_check,
        "integrated_actual": integrated_check,
        "full512_newton_coverage": coverage,
        "parent16": timing,
        "gates": gates,
        "decision": "PASS" if all(gates.values()) else "FAIL",
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "gates": gates,
                "coverage": coverage,
                "parent_saving_ms": timing["median_paired_saving_ms"],
                "parent_wins": timing["integrated_faster_pairs"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
