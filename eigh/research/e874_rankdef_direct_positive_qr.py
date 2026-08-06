"""E874: recover rankdef512 positive/null spaces with one active384 QR."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e874_rankdef_direct_positive_qr_ca34738d.json"
DECLARED_SEED = 770003
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
ORIGINAL = sub._rankdef_eigh_512_guarded
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_fp32_active_qr():
    source = inspect.getsource(sub.mixed_qr_active).replace(
        "def mixed_qr_active(", "def e874_mixed_qr_active_fp32(", 1
    )
    old_gram = "raw_gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)"
    new_gram = "raw_gram = torch.bmm(v32.mT, v32)"
    old_update = '''            torch.baddbmm(
                trailing_input,
                v16,
                transformed.half(),
                beta=1.0,
                alpha=-1.0,
                out=trailing_output,
                out_dtype=torch.float32,
            )'''
    new_update = '''            torch.baddbmm(
                trailing_input,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=trailing_output,
            )'''
    if source.count(old_gram) != 1 or source.count(old_update) != 1:
        raise RuntimeError("active QR precision anchors changed")
    source = source.replace(old_gram, new_gram, 1)
    source = source.replace(old_update, new_update, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e874_mixed_qr_active_fp32"]


FP32_ACTIVE_QR = build_fp32_active_qr()


@torch.no_grad()
def candidate(
    data: torch.Tensor,
    pre_newton_steps: int = 0,
    fp32_qr: bool = False,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch = data.shape[0]
        # A has exact numerical rank 384 in this certified route.  Its first
        # 384 columns span range(A) with probability one; complete QR returns
        # the null complement in the remaining columns without projector
        # powers, CQR checkpoints, or a separate complement construction.
        qr = FP32_ACTIVE_QR if fp32_qr else sub.mixed_qr_active
        full = qr(
            data[:, :, :384].contiguous(), complete=True, module=None
        )
        torch.set_float32_matmul_precision("highest")
        for _ in range(pre_newton_steps):
            full_gram = full.mT @ full
            full_gram.mul_(-0.5)
            full_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            full = full @ full_gram
        torch.set_float32_matmul_precision("high")
        positive = full[:, :, :384]
        null = full[:, :, 384:]
        projected = positive.mT @ data @ positive
        projected = 0.5 * (projected + projected.mT)
        rotation, positive_values = sub._rankdef_positive384_fast(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        # Same authoritative full-basis Newton correction as production.
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (
                torch.zeros((batch, 128), device=data.device),
                positive_values,
            ),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(variant: tuple[int, bool] | None):
    sub._rankdef_eigh_512_guarded = (
        ORIGINAL if variant is None
        else lambda data: candidate(data, variant[0], variant[1])
    )
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


def matrix_for(rotation):
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@torch.no_grad()
def parent(matrix, variant, audit=False):
    exact_batches = []

    def eigh_wrapper(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact_batches.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh_wrapper
    try:
        with patched(variant):
            output = sub.custom_kernel(matrix)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact_batches


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, variant, pairs=20):
    base = lambda: parent(matrix, None)[0]
    trial = lambda: parent(matrix, variant)[0]
    for fn in (base, trial, trial, base):
        out = fn(); del out
    torch.cuda.synchronize()
    bs, cs, savings = [], [], []
    for index in range(pairs):
        order = (("base", base), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        bs.append(row["base"]); cs.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "pairs": pairs,
        "base_median_ms": statistics.median(bs),
        "candidate_median_ms": statistics.median(cs),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "base_samples_ms": bs,
        "candidate_samples_ms": cs,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    result = {
        "experiment": "E874 rankdef direct range(A) active384 QR",
        "source_hash": observed,
        "variants": {},
    }
    matrices = [(None, matrix_for(None))]
    matrices.extend((rotation, matrix_for(rotation)) for rotation in ROTATIONS)
    # Mixed-precision rows were already closed above; source-locked results
    # remain in the prior run of this same output.  Screen the only remaining
    # rank-revealing possibility: all-FP32 compact-WY updates.
    for steps, fp32_qr in ((0, True), (1, True), (2, True)):
        rows = []
        safe = True
        for rotation, matrix in matrices:
            base, base_exact = parent(matrix, None, True)
            error = None
            trial = None
            try:
                trial, trial_exact = parent(
                    matrix, (steps, fp32_qr), True
                )
                trial_check = check_implementation(matrix, trial)
                finite = bool(
                    torch.isfinite(trial[0]).all()
                    and torch.isfinite(trial[1]).all()
                )
            except Exception as exc:
                error = repr(exc)
                trial_exact = []
                trial_check = (False, error)
                finite = False
            base_check = check_implementation(matrix, base)
            row = {
                "rotation": rotation,
                "baseline_check": base_check,
                "candidate_check": trial_check,
                "finite": finite,
                "baseline_exact_batches": base_exact,
                "candidate_exact_batches": trial_exact,
                "fallback_parity": base_exact == trial_exact,
                "error": error,
            }
            row["passed"] = bool(
                base_check[0] and trial_check[0] and finite
                and row["fallback_parity"]
            )
            safe &= row["passed"]
            rows.append(row)
            print(
                f"fp32_qr={fp32_qr} steps={steps} "
                f"rotation={rotation} pass={row['passed']} "
                f"candidate_check={trial_check[0]} "
                f"fallback={base_exact}/{trial_exact}", flush=True
            )
            del base
            if trial is not None:
                del trial
        entry = {"rows": rows, "safe": safe, "parent_timing": None}
        if safe:
            entry["parent_timing"] = paired(
                matrices[0][1], (steps, fp32_qr)
            )
            print(entry["parent_timing"], flush=True)
        result["variants"][f"fp32_qr_pre_newton_{steps}"] = entry
    winners = []
    for label, entry in result["variants"].items():
        timing = entry["parent_timing"]
        if entry["safe"] and timing and (
            timing["paired_saving_median_ms"] >= 0.75
            and timing["wins"] >= 15
        ):
            winners.append(label)
    result["winners"] = winners
    result["decision"] = "PROMOTE" if winners else "NO_GO"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], flush=True)


if __name__ == "__main__":
    main()
