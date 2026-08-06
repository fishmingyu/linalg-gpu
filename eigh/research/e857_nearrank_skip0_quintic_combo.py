"""E857 parity-safe skip0 plus route-local quintic schedules."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import _combine
from reference import check_implementation
from research import e857_nearrank_child_cqr_skip as exp


sub = exp.sub
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
OUTPUT = ROOT / "results/e857_nearrank_skip0_quintic_combo_d7692a21.json"
LOG = ROOT / "results/e857_nearrank_skip0_quintic_combo_d7692a21.log"
SCHEDULES = {
    # Equivalent iteration count is preserved: q counts as two cubics.
    "q1": {768: "cccqc", 384: "ccccccqc"},
    "q2": {768: "cqqc", 384: "ccccqqc"},
    "qmax": {768: "qqq", 384: "qqqqc"},
}


def apply_schedule(sign, sign_iterations, n):
    schedule = sub._E857_SIGN_SCHEDULE.get(n)
    if schedule is None:
        for _ in range(sign_iterations):
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        return sign
    if sum(2 if token == "q" else 1 for token in schedule) != sign_iterations:
        raise RuntimeError("equivalent sign iteration mismatch")
    for token in schedule:
        if token == "q":
            sign = sub._quintic_sign_corrected_step(sign)
        else:
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
    return sign


sub._E857_SIGN_SCHEDULE = {}
sub._e857_apply_schedule = apply_schedule
source = inspect.getsource(ORIGINAL_SPLIT).replace(
    "def spectral_split_fast_cholesky(",
    "def _e857_spectral_split_fast_cholesky(",
    1,
)
anchor = '''        sign = _shift_scale_symmetric_half(matrix, center, radius)
        for _ in range(sign_iterations):
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        sign = sign.to(torch.float32)'''
replacement = '''        sign = _shift_scale_symmetric_half(matrix, center, radius)
        sign = _e857_apply_schedule(sign, sign_iterations, n)
        sign = sign.to(torch.float32)'''
if source.count(anchor) != 1:
    raise RuntimeError("split anchor drift")
source = source.replace(anchor, replacement, 1)
exec(compile(source, str(exp.SOURCE), "exec"), sub.__dict__)
CANDIDATE_SPLIT = sub._e857_spectral_split_fast_cholesky


@contextmanager
def patched(label):
    sub._E857_SIGN_SCHEDULE = SCHEDULES[label]
    sub.spectral_split_fast_cholesky = CANDIDATE_SPLIT
    try:
        with exp.patched("skip0"):
            yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._E857_SIGN_SCHEDULE = {}


@torch.no_grad()
def parent_call(data, label):
    with patched(label):
        return sub.custom_kernel(data)


@torch.no_grad()
def raw_call(data, label):
    with patched(label):
        return sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )


@torch.no_grad()
def audit(data, label):
    original = torch.linalg.eigh
    fallbacks = []

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 1024:
            fallbacks.append(list(value.shape))
        return original(value, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = parent_call(data, label)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, fallbacks


def timing(function, repeats=5):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [exp.elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(data, label, pairs=16):
    exp.parent_call(data, "production")
    parent_call(data, label)
    torch.cuda.synchronize()
    samples = {"production_ms": [], "candidate_ms": []}
    savings = []
    for iteration in range(pairs):
        order = (False, True) if iteration % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            value = exp.elapsed(
                (lambda: parent_call(data, label))
                if candidate
                else (lambda: exp.parent_call(data, "production"))
            )
            key = "candidate" if candidate else "production"
            samples[f"{key}_ms"].append(value)
            local[key] = value
        savings.append(local["production"] - local["candidate"])
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = exp.environment("combo_start")
    data = exp.matrix()
    prod_out, prod_fb, _ = exp.audit_parent(data, "production")
    prod_cert = exp.certificate_scores(data, exp.raw_call(data, "production"))
    screens = {}
    for label in SCHEDULES:
        output, fallbacks = audit(data, label)
        cert = exp.certificate_scores(data, raw_call(data, label))
        screens[label] = {
            "checker": list(check_implementation(data, output)),
            "fallbacks": fallbacks,
            "fallback_parity": fallbacks == prod_fb,
            "certificate": cert,
            "certificate_parity": cert["unsafe_rows"] == prod_cert["unsafe_rows"],
            "timing": timing(lambda label=label: parent_call(data, label), 5),
        }
    safe = [
        label for label, row in screens.items()
        if row["checker"][0] and row["fallback_parity"] and row["certificate_parity"]
    ]
    selected = min(
        safe, key=lambda label: screens[label]["timing"]["median_ms"], default=None
    )
    parent = paired(data, selected, 16) if selected else None
    rotations = []
    if parent and parent["median_paired_saving_ms"] >= 0.75:
        for rotation in (17, 5907, 99173, 20260703, 314159, 675891):
            rotated = exp.matrix(_combine(770005, rotation))
            prod_output, prod_fallbacks, _ = exp.audit_parent(rotated, "production")
            cand_output, cand_fallbacks = audit(rotated, selected)
            prod_rot_cert = exp.certificate_scores(
                rotated, exp.raw_call(rotated, "production")
            )
            cand_rot_cert = exp.certificate_scores(rotated, raw_call(rotated, selected))
            rotations.append({
                "rotation": rotation,
                "production_checker": list(check_implementation(rotated, prod_output)),
                "candidate_checker": list(check_implementation(rotated, cand_output)),
                "production_fallbacks": prod_fallbacks,
                "candidate_fallbacks": cand_fallbacks,
                "fallback_parity": prod_fallbacks == cand_fallbacks,
                "production_certificate": prod_rot_cert,
                "candidate_certificate": cand_rot_cert,
                "certificate_parity": prod_rot_cert["unsafe_rows"] == cand_rot_cert["unsafe_rows"],
            })
            del rotated, prod_output, cand_output
    rotations_safe = bool(rotations and all(
        row["candidate_checker"][0] and row["fallback_parity"] and row["certificate_parity"]
        for row in rotations
    ))
    result = {
        "experiment": "E857 skip0 plus quintic combo",
        "measurement_hash": exp.EXPECTED_HASH,
        "environment_start": start,
        "schedules": SCHEDULES,
        "production_checker": list(check_implementation(data, prod_out)),
        "production_fallbacks": prod_fb,
        "production_certificate": prod_cert,
        "screens": screens,
        "selected": selected,
        "parent": parent,
        "rotations": rotations,
        "gate_ms": 0.75,
        "decision": "GO" if parent and parent["median_paired_saving_ms"] >= 0.75 and rotations_safe else "NO_GO",
        "production_modified": False,
        "environment_finish": exp.environment("combo_finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"screens={screens}", f"selected={selected} parent={parent}", f"rotations={rotations}", f"decision={result['decision']}"]
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
