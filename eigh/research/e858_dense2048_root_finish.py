"""E858 dense2048 root finish ownership and deletion experiment."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import e855_dense1024_quintic as lock
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


sub = lock.sub
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_EIGH = torch.linalg.eigh
OUTPUT = ROOT / "results/e858_dense2048_root_finish.json"
LOG = ROOT / "results/e858_dense2048_root_finish.log"
PAIRS = 16
GATE_MS = 1.0
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
MODES = (
    "one_direct_projection",
    "skip_cross_projection",
    "skip_high_cqr",
)
_PHASE_RECORDS = []


def matrix_for(rotation=None):
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


def event():
    return torch.cuda.Event(enable_timing=True)


@torch.no_grad()
def root_finish(
    matrix,
    eye,
    low_projector,
    low,
    *,
    range_iterations,
    reorthogonalize_every,
    orthogonalize_fn,
    power_range_iteration,
    high_iterations,
    direct_complement,
    normalize_high,
    complete_qr=False,
    skip_final_low_cqr=False,
):
    mode = sub._E858_MODE
    if matrix.shape[-1] != 2048 or mode is None:
        return ORIGINAL_FINISH(
            matrix,
            eye,
            low_projector,
            low,
            range_iterations=range_iterations,
            reorthogonalize_every=reorthogonalize_every,
            orthogonalize_fn=orthogonalize_fn,
            power_range_iteration=power_range_iteration,
            high_iterations=high_iterations,
            direct_complement=direct_complement,
            normalize_high=normalize_high,
            complete_qr=complete_qr,
            skip_final_low_cqr=skip_final_low_cqr,
        )
    if not (
        power_range_iteration
        and range_iterations == 8
        and reorthogonalize_every == 4
        and high_iterations == 1
        and not direct_complement
        and not normalize_high
        and not complete_qr
    ):
        raise RuntimeError("unexpected dense2048 root finish contract")

    names = []
    events = [event()]
    events[0].record()

    operator = low_projector
    operator = operator @ operator
    operator = operator @ operator
    names.append("low_operator_p4")
    events.append(event()); events[-1].record()

    low = operator @ low
    names.append("low_apply_1")
    events.append(event()); events[-1].record()
    low = orthogonalize_fn(
        low,
        passes=1,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    names.append("low_cqr_1")
    events.append(event()); events[-1].record()

    low = operator @ low
    names.append("low_apply_2")
    events.append(event()); events[-1].record()
    low = orthogonalize_fn(
        low,
        passes=1,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    names.append("low_cqr_2_final")
    events.append(event()); events[-1].record()

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    high_projector = eye - low_projector
    high = eye[:, :, 1024:].clone()
    names.append("high_construct")
    events.append(event()); events[-1].record()

    if mode != "one_direct_projection":
        torch.set_float32_matmul_precision(previous)
        high = high_projector @ high
    names.append("high_iteration_1")
    events.append(event()); events[-1].record()

    # normalize_high is false in production; retain an explicit zero-work
    # phase in the ledger so ownership is unambiguous.
    names.append("high_normalize")
    events.append(event()); events[-1].record()

    torch.set_float32_matmul_precision("highest")
    if mode != "skip_cross_projection":
        high -= low @ (low.mT @ high)
    names.append("high_cross_projection")
    events.append(event()); events[-1].record()
    torch.set_float32_matmul_precision(previous)

    if mode != "skip_high_cqr":
        high = orthogonalize_fn(
            high,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            inverse_precision="highest",
        )
    names.append("high_cqr")
    events.append(event()); events[-1].record()

    basis = torch.cat((low, high), dim=-1)
    names.append("basis_assemble")
    events.append(event()); events[-1].record()
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (transformed[:, :1024, :1024], transformed[:, 1024:, 1024:]),
        dim=0,
    ).contiguous()
    names.append("basis_transform_and_pack")
    events.append(event()); events[-1].record()
    _PHASE_RECORDS.append((mode, names, events))
    return basis, children


sub._E858_MODE = None


@contextlib.contextmanager
def patched(mode):
    sub._E858_MODE = mode
    sub._asymmetric_split_finish = (
        ORIGINAL_FINISH if mode is None else root_finish
    )
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH
        sub._E858_MODE = None


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit(data, mode):
    shapes = []

    def eigh(matrix, *args, **kwargs):
        shapes.append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = eigh
    try:
        output = parent(data, mode)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    exact_rows = sum(
        shape[0] for shape in shapes if shape[-2:] == [2048, 2048]
    )
    return output, {
        "torch_linalg_eigh_shapes": shapes,
        "exact_n2048_rows": exact_rows,
    }


def elapsed(function):
    clear_l2_cache()
    begin = event(); end = event()
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, mode, pairs=PAIRS):
    for current in (None, mode, mode, None):
        parent(data, current)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (None, mode) if index % 2 == 0 else (mode, None)
        row = {}
        for current in order:
            key = "production" if current is None else "candidate"
            row[key] = elapsed(lambda current=current: parent(data, current))
            samples[key].append(row[key])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"{mode} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def read_phases(mode):
    matches = [row for row in _PHASE_RECORDS if row[0] == mode]
    if not matches:
        return None
    _, names, events = matches[-1]
    return {
        name: float(events[index].elapsed_time(events[index + 1]))
        for index, name in enumerate(names)
    }


@torch.no_grad()
def main():
    start = lock.environment("e858_start")
    data = matrix_for()
    production_output, production_fallback = audit(data, None)
    production_checker = list(check_implementation(data, production_output))
    if not production_checker[0]:
        raise RuntimeError("production checker failed")

    # Run a bitwise production clone to attribute each root-finish phase.
    sub._E858_MODE = "profile_production"
    sub._asymmetric_split_finish = root_finish
    try:
        profile_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH
        sub._E858_MODE = None
    profile_checker = list(check_implementation(data, profile_output))
    phases = read_phases("profile_production")

    screens = {}
    for mode in MODES:
        output, fallback = audit(data, mode)
        checker = list(check_implementation(data, output))
        screens[mode] = {
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "fallback": fallback,
            "fallback_parity": fallback == production_fallback,
            "phase_deletion_bound_ms": {
                "one_direct_projection": phases["high_iteration_1"],
                "skip_cross_projection": phases["high_cross_projection"],
                "skip_high_cqr": phases["high_cqr"],
            }[mode],
        }

    eligible = [
        mode
        for mode, row in screens.items()
        if row["checker"][0]
        and row["finite"]
        and row["fallback_parity"]
        and row["phase_deletion_bound_ms"] >= GATE_MS
    ]
    parent_timings = {mode: paired(data, mode) for mode in eligible}
    selected = max(
        eligible,
        key=lambda mode: parent_timings[mode]["paired_saving_median_ms"],
        default=None,
    )
    rotations = []
    if (
        selected is not None
        and parent_timings[selected]["paired_saving_median_ms"] >= GATE_MS
        and parent_timings[selected]["wins"] >= 12
    ):
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            base_output, base_fallback = audit(local, None)
            candidate_output, candidate_fallback = audit(local, selected)
            rotations.append(
                {
                    "rotation": rotation,
                    "production_checker": list(
                        check_implementation(local, base_output)
                    ),
                    "candidate_checker": list(
                        check_implementation(local, candidate_output)
                    ),
                    "production_fallback": base_fallback,
                    "candidate_fallback": candidate_fallback,
                    "fallback_parity": base_fallback == candidate_fallback,
                }
            )
            if (
                not rotations[-1]["candidate_checker"][0]
                or not rotations[-1]["fallback_parity"]
            ):
                break

    if not eligible:
        decision = "NO_GO_CORRECTNESS_FALLBACK_OR_BOUND"
    elif parent_timings[selected]["paired_saving_median_ms"] < GATE_MS:
        decision = "NO_GO_PARENT_GATE"
    elif len(rotations) != len(ROTATIONS):
        decision = "NO_GO_ROTATIONS"
    else:
        decision = "GO"

    result = {
        "experiment": "E858 dense2048 root finish ownership",
        "environment_start": start,
        "production_checker": production_checker,
        "production_fallback": production_fallback,
        "profile_clone_checker": profile_checker,
        "root_finish_phases_ms": phases,
        "root_contract": {
            "range_iterations": 8,
            "reorthogonalize_every": 4,
            "power_range_iteration": True,
            "high_iterations": 1,
            "direct_complement": False,
            "normalize_high": False,
            "complete_qr": False,
            "fixed_complete_qr_2048x1024_available": False,
        },
        "screens": screens,
        "eligible": eligible,
        "parent_paired": parent_timings,
        "selected": selected,
        "gate_ms": GATE_MS,
        "required_wins": 12,
        "rotations": rotations,
        "decision": decision,
        "environment_finish": lock.environment("e858_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        "\n".join(
            (
                f"production_checker={production_checker}",
                f"production_fallback={production_fallback}",
                f"phases={phases}",
                f"screens={screens}",
                f"eligible={eligible}",
                f"parent={parent_timings}",
                f"rotations={rotations}",
                f"decision={decision}",
            )
        )
        + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
