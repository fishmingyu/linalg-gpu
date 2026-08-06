"""E739 pure-dense1024 route-local leaf-step/CQR combination audit."""

from __future__ import annotations

from contextlib import contextmanager
import functools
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
RESULT_PATH = ROOT / "results/e739_dense1024_steps_cqr_combo.json"
DECLARED_SEED = 75342
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_E507 = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_DENSE = sub._dense_1024_specialized
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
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


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(declared),
        "dense",
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def build_child_finish():
    source = inspect.getsource(ORIGINAL_FINISH).replace(
        "def _asymmetric_split_finish(",
        "def e739_pure_child_final_normalize(",
        1,
    )
    old = '''                if (
                    skip_final_low_cqr
                    and complete_qr
                    and iteration + 1 == range_iterations
                ):
'''
    new = '''                if (
                    complete_qr
                    and iteration + 1 == range_iterations
                    and (
                        skip_final_low_cqr
                        or low.shape[-2:] == (512, 256)
                    )
                ):
'''
    if source.count(old) != 1:
        raise RuntimeError("child final-low-CQR anchor changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace["e739_pure_child_final_normalize"]


CHILD_FINISH = build_child_finish()


@functools.cache
def solve_kernel(steps: int):
    if steps not in (22, 24):
        raise ValueError(steps)
    name = f"e739_dense1024_twisted256_s{steps}"
    source = sub._e208_solve256_source()
    if source.count(sub._E208_SOLVE256_NAME) != 1:
        raise RuntimeError("E208 solve symbol anchor changed")
    if source.count("step < 26") != 1:
        raise RuntimeError("E208 step anchor changed")
    source = source.replace(sub._E208_SOLVE256_NAME, name, 1).replace(
        "step < 26", f"step < {steps}", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def make_leaf(steps: int):
    @torch.no_grad()
    def leaf(leaves: torch.Tensor):
        batch = leaves.shape[0]
        saved = torch.empty_like(leaves)
        diagonal = torch.empty((batch, 256), device=leaves.device)
        off_diagonal = torch.empty_like(diagonal)
        timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
        sub._e208_reduce256_kernel().launch(
            (batch, 1, 1),
            (1024, 1, 1),
            (leaves, saved, diagonal, off_diagonal, timers),
            shared_mem=sub._E208_REDUCE256_SHARED_BYTES,
        )
        vectors = torch.empty_like(leaves)
        values = torch.empty_like(diagonal)
        workspace = torch.empty_like(leaves)
        solve_kernel(steps).launch(
            (batch, 1, 1),
            (256, 1, 1),
            (diagonal, off_diagonal, vectors, values, workspace),
        )
        vectors = sub.repair_twisted256_adjacent(
            vectors, values, gap_threshold=1.0e-4
        )
        vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
        return values, vectors

    leaf.__name__ = f"e739_leaf_steps{steps}"
    return leaf


LEAVES = {steps: make_leaf(steps) for steps in (22, 24)}


@contextmanager
def patched(mode: str, calls: dict | None = None):
    if mode == "production":
        yield
        return
    steps = int(mode.removeprefix("steps"))
    candidate_leaf = LEAVES[steps]
    if calls is None:
        calls = {"activated": [], "passthrough": [], "leaf": []}

    def counted_leaf(leaves: torch.Tensor):
        calls["leaf"].append(list(leaves.shape))
        return candidate_leaf(leaves)

    def route_local_dense(data: torch.Tensor, **kwargs):
        leaf_fn = kwargs.get("leaf_eigh_fn")
        # Only homogeneous dense1024 explicitly supplies the E507 leaf.  Mixed
        # callers use the default shared leaf and must remain passthrough.
        activate = leaf_fn is counted_leaf
        key = "activated" if activate else "passthrough"
        calls[key].append(
            {
                "shape": list(data.shape),
                "child_complete_qr": bool(kwargs.get("child_complete_qr", False)),
            }
        )
        if not activate:
            return ORIGINAL_DENSE(data, **kwargs)
        sub._asymmetric_split_finish = CHILD_FINISH
        try:
            return ORIGINAL_DENSE(data, **kwargs)
        finally:
            sub._asymmetric_split_finish = ORIGINAL_FINISH

    sub._e507_dense1024_leaf_eigh_skip_newton = counted_leaf
    sub._dense_1024_specialized = route_local_dense
    try:
        yield
    finally:
        sub._dense_1024_specialized = ORIGINAL_DENSE
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_E507
        sub._asymmetric_split_finish = ORIGINAL_FINISH


@torch.no_grad()
def parent(data: torch.Tensor, mode: str, calls: dict | None = None):
    with patched(mode, calls):
        return sub.custom_kernel(data)


def finite_output(output) -> bool:
    return all(torch.isfinite(item).all().item() for item in output)


@torch.no_grad()
def audited_parent(data: torch.Tensor, mode: str) -> dict:
    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    certificate_keys = []
    outside_keys = []
    state = {"in_certificate": False, "certificate_calls": 0}
    calls = {"activated": [], "passthrough": [], "leaf": []}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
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

    with patched(mode, calls):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH
    check = check_implementation(data, output)
    result = {
        "checker": list(check),
        "strict": bool(check[0]),
        "finite": finite_output(output),
        "certificate_calls": state["certificate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
        "route_calls": calls,
    }
    del output
    return result


def masks_equal(production: dict, candidate: dict) -> bool:
    return (
        candidate["certificate_calls"] == production["certificate_calls"]
        and candidate["certificate_repair_indices"]
        == production["certificate_repair_indices"]
        and candidate["outside_certificate_exact_indices"]
        == production["outside_certificate_exact_indices"]
    )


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


@torch.no_grad()
def paired_functions(production, candidate, pairs: int, label: str) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    medians = {
        name: statistics.median(values) for name, values in samples.items()
    }
    return {
        "pairs": pairs,
        "median_ms": medians,
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
    }


@torch.no_grad()
def capture_leaves(data: torch.Tensor):
    captured = []

    def capture(leaves: torch.Tensor):
        captured.append(leaves.detach().clone())
        return ORIGINAL_E507(leaves)

    sub._e507_dense1024_leaf_eigh_skip_newton = capture
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_E507
    del output
    if len(captured) != 1:
        raise RuntimeError(f"expected one pure leaf wave, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def isolation_checks(mode: str) -> dict:
    result = {}
    cases = {
        "mixed1024": generate_input(
            60, 1024, 2, benchmark_input_seed(770002), "mixed"
        ),
        "dense2048": generate_input(
            8, 2048, 1, benchmark_input_seed(224466), "dense"
        ),
    }
    for name, data in cases.items():
        calls = {"activated": [], "passthrough": [], "leaf": []}
        output = parent(data, mode, calls)
        check = check_implementation(data, output)
        result[name] = {
            "checker": list(check),
            "finite": finite_output(output),
            "route_calls": calls,
            "candidate_activations": len(calls["activated"]),
            "candidate_leaf_calls": len(calls["leaf"]),
        }
        del output, data
    return result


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

    result = {
        "experiment": "E739 pure dense1024 steps24/22 plus child normalize",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_modified": False,
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
            "foreign_processes": foreign,
        },
        "scope": {
            "candidate": (
                "only explicit E507 pure leaf: twisted steps 26->24/22; "
                "only its child complete-QR n512/r256 final CQR->normalize"
            ),
            "retained": [
                "outer full1024 Newton",
                "outer full1024 Rayleigh values",
                "outer certificate",
                "all mixed1024 default leaves",
                "all dense2048 leaves",
            ],
        },
        "screens": {},
    }
    actual = matrix_for()
    leaves = capture_leaves(actual)
    result["captured_leaf_shape"] = list(leaves.shape)

    # Compile both kernels before checks/timings.
    solve_kernel(24)
    solve_kernel(22)

    production_rows = {}
    candidate_rows = {"steps24": {}, "steps22": {}}
    safe = {"steps24": True, "steps22": True}
    for rotation in (None, *ROTATIONS):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else matrix_for(rotation)
        production = audited_parent(data, "production")
        production_rows[label] = production
        for mode in candidate_rows:
            candidate = audited_parent(data, mode)
            equal = masks_equal(production, candidate)
            row_safe = candidate["strict"] and candidate["finite"] and equal
            candidate_rows[mode][label] = {
                "audit": candidate,
                "certificate_masks_equal": equal,
                "safe": row_safe,
            }
            safe[mode] &= bool(row_safe)
            print(
                f"{mode} {label} strict={candidate['strict']} "
                f"finite={candidate['finite']} masks_equal={equal} "
                f"repair={candidate['certificate_repair_indices']}",
                flush=True,
            )
        if rotation is not None:
            del data
    result["screens"]["production"] = production_rows
    result["screens"].update(candidate_rows)
    result["safe_actual_plus_4"] = safe

    leaf_timings = {}
    for steps in (24, 22):
        mode = f"steps{steps}"
        leaf_timings[mode] = paired_functions(
            lambda: ORIGINAL_E507(leaves),
            lambda steps=steps: LEAVES[steps](leaves),
            16,
            f"leaf_{steps}",
        )
    result["leaf_stage16"] = leaf_timings
    eligible = [mode for mode in ("steps24", "steps22") if safe[mode]]
    if not eligible:
        result["decision"] = "NO_GO_NO_SAFE_STEP_COUNT"
        result["submission_sha256_after"] = source_hash()
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    selected = min(
        eligible,
        key=lambda mode: leaf_timings[mode]["median_ms"]["candidate"],
    )
    result["selected_mode"] = selected
    result["isolation"] = isolation_checks(selected)

    result["parent32"] = paired_functions(
        lambda: parent(actual, "production"),
        lambda: parent(actual, selected),
        32,
        "parent",
    )
    parent_timing = result["parent32"]
    isolation_ok = all(
        row["checker"][0]
        and row["finite"]
        and row["candidate_activations"] == 0
        and row["candidate_leaf_calls"] == 0
        for row in result["isolation"].values()
    )
    result["gates"] = {
        "selected_actual_plus_4_strict_finite_masks_equal": safe[selected],
        "mixed1024_dense2048_zero_candidate_activation": isolation_ok,
        "parent_saving_at_least_0_3_ms": (
            parent_timing["median_paired_saving_ms"] >= 0.3
        ),
        "parent_candidate_wins_at_least_20_of_32": (
            parent_timing["candidate_wins"] >= 20
        ),
    }
    result["decision"] = "GO" if all(result["gates"].values()) else "NO_GO"
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_mode": selected,
                "safe": safe,
                "leaf_stage": {
                    mode: {
                        "saving_ms": row["median_paired_saving_ms"],
                        "wins": row["candidate_wins"],
                    }
                    for mode, row in leaf_timings.items()
                },
                "isolation": result["isolation"],
                "parent_saving_ms": parent_timing["median_paired_saving_ms"],
                "parent_wins": parent_timing["candidate_wins"],
                "gates": result["gates"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
