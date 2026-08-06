"""Current-hash, rankdef-only audit for compact active complete QR.

Research only: this module never edits submission.py.  The current integrated
route is compared with clones that restore the former final-CQR + explicit
Householder-complement ownership.  Fallback tracing is deliberately isolated
from both stage and parent timing.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from contextlib import contextmanager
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


EXPECTED_HASH = "7e1961d8cc12841582b15563d8c708fc79bdad336eab792079237b997cea7542"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770003
ROTATIONS = (17, 5907, 99173, 20260703)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("audit must run on the default CUDA stream")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
    }


CURRENT_ROOT = sub._rankdef_positive384_root_split_one_sided
CURRENT_CHILD = sub._rankdef_positive192_child_split_one_sided
CURRENT_ACTIVE_COMPLETE = sub._rankdef_small_active_complete


ROOT_CURRENT = '''    for iteration in range(3):
        low = operator @ low
        if iteration != 2:
            low = normalize_columns_(low)

    split_basis = _rankdef_small_active_complete(low.contiguous())
'''

ROOT_BASELINE = '''    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = _rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="high"
            )
        else:
            low = normalize_columns_(low)

    high = _rankdef_householder_complement(low)
    split_basis = torch.cat((low, high), dim=-1)
'''

CHILD_CURRENT = '''    low = _rankdef_cqr96(
        low_operator @ low,
        ridge=1.0e-6,
        gram_precision="high",
    )
    low = low_operator @ low
    basis = _rankdef_small_active_complete(low.contiguous())
'''

CHILD_BASELINE = '''    for _ in range(2):
        low = _rankdef_cqr96(
            low_operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )
    high = _rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
'''


def clone_baseline(function, name: str, current: str, baseline: str):
    source = inspect.getsource(function)
    declaration = f"def {function.__name__}("
    if source.count(declaration) != 1 or source.count(current) != 1:
        raise RuntimeError(f"integration anchor changed for {function.__name__}")
    source = source.replace(declaration, f"def {name}(", 1)
    source = source.replace(current, baseline, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


BASELINE_ROOT = clone_baseline(
    CURRENT_ROOT, "_bw501_rankdef_root_baseline", ROOT_CURRENT, ROOT_BASELINE
)
BASELINE_CHILD = clone_baseline(
    CURRENT_CHILD,
    "_bw501_rankdef_child_baseline",
    CHILD_CURRENT,
    CHILD_BASELINE,
)


@contextmanager
def baseline_patched():
    sub._rankdef_positive384_root_split_one_sided = BASELINE_ROOT
    sub._rankdef_positive192_child_split_one_sided = BASELINE_CHILD
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = CURRENT_ROOT
        sub._rankdef_positive192_child_split_one_sided = CURRENT_CHILD


@contextmanager
def capture_active_inputs(capture: dict):
    def wrapper(matrix):
        capture.setdefault(tuple(matrix.shape[1:]), matrix.detach().clone())
        return CURRENT_ACTIVE_COMPLETE(matrix)

    sub._rankdef_small_active_complete = wrapper
    try:
        yield
    finally:
        sub._rankdef_small_active_complete = CURRENT_ACTIVE_COMPLETE


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@torch.no_grad()
def parent(data: torch.Tensor, baseline: bool):
    if baseline:
        with baseline_patched():
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


@torch.no_grad()
def call_counted(data: torch.Tensor, baseline: bool) -> tuple:
    """Count fallback only around the route call; check after restoring eigh."""
    original = torch.linalg.eigh
    fallback = {"full_n512_calls": 0, "full_n512_rows": 0}

    def counted(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 512:
            fallback["full_n512_calls"] += 1
            fallback["full_n512_rows"] += int(matrix.shape[0])
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        output = parent(data, baseline)
    finally:
        torch.linalg.eigh = original
    checker = check_implementation(data, output)
    del output
    return checker, fallback


@torch.no_grad()
def baseline_dependency(matrix: torch.Tensor) -> torch.Tensor:
    rows, active = matrix.shape[1:]
    if (rows, active) == (384, 192):
        low = sub._rankdef_cqr192(
            matrix, ridge=1.0e-6, gram_precision="high"
        )
    elif (rows, active) == (192, 96):
        low = sub._rankdef_cqr96(
            matrix, ridge=1.0e-6, gram_precision="high"
        )
    else:
        raise ValueError(matrix.shape)
    return torch.cat((low, sub._rankdef_householder_complement(low)), dim=-1)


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


def paired(functions: dict, repeats: int) -> dict:
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    deltas = []
    for repeat in range(repeats):
        order = tuple(functions) if repeat % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            value = elapsed(functions[name])
            samples[name].append(value)
            row[name] = value
        deltas.append(row["baseline"] - row["current"])
    return {
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_savings_ms": deltas,
        "median_paired_saving_ms": statistics.median(deltas),
        "wins": sum(delta > 0 for delta in deltas),
        "pairs": repeats,
    }


@torch.no_grad()
def main():
    result = {
        "experiment": "current-hash rankdef active-complete integration audit",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "default_stream_only": True,
        "timing_has_fallback_tracing": False,
        "fallback_parity": [],
    }

    # Dedicated fallback audit.  Neither wrapper is active below this loop.
    for rotation in (None, *ROTATIONS):
        data = matrix_for(rotation)
        baseline_check, baseline_fallback = call_counted(data, True)
        current_check, current_fallback = call_counted(data, False)
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "baseline": {
                "checker": baseline_check,
                "fallback": baseline_fallback,
            },
            "current": {
                "checker": current_check,
                "fallback": current_fallback,
            },
        }
        result["fallback_parity"].append(row)
        print(
            f"{row['label']}: baseline={baseline_fallback} "
            f"current={current_fallback} check={current_check[0]}",
            flush=True,
        )
        del data

    # A separate call captures the exact helper inputs, then restores the
    # production helper before all stage/parent timing.
    actual = matrix_for()
    capture = {}
    with capture_active_inputs(capture):
        captured_output = sub.custom_kernel(actual)
    capture_checker = check_implementation(actual, captured_output)
    del captured_output
    expected_shapes = {(384, 192), (192, 96)}
    if set(capture) != expected_shapes:
        raise RuntimeError(f"capture coverage mismatch: {set(capture)}")

    stages = {}
    for shape, raw in sorted(capture.items()):
        timing = paired(
            {
                "baseline": lambda raw=raw: baseline_dependency(raw),
                "current": lambda raw=raw: CURRENT_ACTIVE_COMPLETE(raw),
            },
            24,
        )
        basis = CURRENT_ACTIVE_COMPLETE(raw)
        identity = torch.eye(shape[0], device=raw.device).expand(
            basis.shape[0], -1, -1
        )
        timing["current_orthogonality_max"] = float(
            (basis.mT @ basis - identity).abs().amax().item()
        )
        stages[f"{shape[0]}x{shape[1]}"] = timing
        print(
            f"stage {shape}: save={timing['median_paired_saving_ms']:.6f}ms "
            f"wins={timing['wins']}/{timing['pairs']}",
            flush=True,
        )
        del basis, identity

    parent32 = paired(
        {
            "baseline": lambda: parent(actual, True),
            "current": lambda: parent(actual, False),
        },
        32,
    )
    print(
        f"parent32: save={parent32['median_paired_saving_ms']:.6f}ms "
        f"wins={parent32['wins']}/{parent32['pairs']}",
        flush=True,
    )

    strict = all(
        row[variant]["checker"][0]
        for row in result["fallback_parity"]
        for variant in ("baseline", "current")
    )
    fallback_equal = all(
        row["baseline"]["fallback"] == row["current"]["fallback"]
        for row in result["fallback_parity"]
    )
    result.update(
        {
            "actual_capture_checker": capture_checker,
            "capture_shapes": [list(shape) for shape in sorted(capture)],
            "stage24": stages,
            "parent32": parent32,
            "actual_and_four_rotations_strict": strict,
            "fallback_parity_equal": fallback_equal,
            "decision": (
                "CURRENT_INTEGRATION_VERIFIED"
                if strict
                and fallback_equal
                and all(stage["wins"] >= 18 for stage in stages.values())
                and parent32["wins"] >= 24
                else "CURRENT_INTEGRATION_NOT_VERIFIED"
            ),
            "submission_sha256_at_finish": source_hash(),
        }
    )
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during audit")
    output = ROOT / "results/bw501_rankdef_active_complete_current_audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "fallback_parity_equal": fallback_equal,
        "parent_saving_ms": parent32["median_paired_saving_ms"],
        "parent_wins": parent32["wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
