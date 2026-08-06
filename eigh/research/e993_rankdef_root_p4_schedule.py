"""E993: reduce rankdef n384 range work with a P4/P8/P12 schedule."""

from __future__ import annotations

import contextlib
from eval import _combine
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e993_rankdef_root_p4_schedule_74d6b9f3.json"
ORIGINAL = sub._rankdef_positive384_root_split_one_sided


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


OLD = '''    low = low_projector[:, :, :rank].contiguous()
    operator = low_projector @ low_projector
    for _ in range(2):
        low = normalize_columns_(operator @ low)
    low = _rankdef_cqr192(
        low_projector @ low,
        ridge=1.0e-6,
        gram_precision="high",
    )
    for iteration in range(3):
        low = operator @ low
        if iteration != 2:
            low = normalize_columns_(low)
'''


def build(name: str, mode: str):
    if mode == "cqr6":
        new = '''    operator = low_projector @ low_projector
    operator4 = operator @ operator
    low = low_projector[:, :, :rank].contiguous()
    low = normalize_columns_(operator4 @ low)
    low = _rankdef_cqr192(
        low_projector @ low,
        ridge=1.0e-6,
        gram_precision="high",
    )
    low = normalize_columns_(operator4 @ low)
    low = operator @ low
'''
    elif mode == "cqr8":
        new = '''    operator = low_projector @ low_projector
    operator = operator @ operator
    low = operator[:, :, :rank].contiguous()
    low = _rankdef_cqr192(
        operator @ low,
        ridge=1.0e-6,
        gram_precision="high",
    )
    low = operator @ low
'''
    elif mode == "cqr4":
        new = '''    operator = low_projector @ low_projector
    operator = operator @ operator
    low = _rankdef_cqr192(
        operator[:, :, :rank].contiguous(),
        ridge=1.0e-6,
        gram_precision="high",
    )
    low = normalize_columns_(operator @ low)
    low = operator @ low
'''
    elif mode == "normalize8":
        new = '''    operator = low_projector @ low_projector
    operator = operator @ operator
    low = operator[:, :, :rank].contiguous()
    low = normalize_columns_(operator @ low)
    low = operator @ low
'''
    else:
        raise ValueError(mode)
    source = inspect.getsource(ORIGINAL)
    if source.count(OLD) != 1:
        raise RuntimeError("root range anchor changed")
    source = source.replace(
        "def _rankdef_positive384_root_split_one_sided(",
        f"def {name}(",
        1,
    ).replace(OLD, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


CANDIDATES = {
    mode: build(f"_e993_root_{mode}", mode)
    for mode in ("cqr6", "cqr8", "cqr4")
}


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@contextlib.contextmanager
def variant(mode: str | None):
    sub._rankdef_positive384_root_split_one_sided = (
        ORIGINAL if mode is None else CANDIDATES[mode]
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL


@torch.no_grad()
def parent(matrix: torch.Tensor, mode: str | None, trace=False):
    fallbacks = []
    original_eigh = torch.linalg.eigh

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    with variant(mode):
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            if trace:
                torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, fallbacks


def elapsed(matrix: torch.Tensor, mode: str | None) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _ = parent(matrix, mode)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix: torch.Tensor, mode: str, pairs=24):
    for local in (None, mode, mode, None):
        parent(matrix, local)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for index in range(pairs):
        order = (None, mode) if not index & 1 else (mode, None)
        row = {local: elapsed(matrix, local) for local in order}
        base.append(row[None])
        candidate.append(row[mode])
        savings.append(row[None] - row[mode])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    matrix = matrix_for()
    rows = {}
    for mode in CANDIDATES:
        output, fallbacks = parent(matrix, mode, trace=True)
        checker = list(check_implementation(matrix, output))
        timing = paired(matrix, mode) if checker[0] and not fallbacks else None
        rows[mode] = {
            "checker": checker,
            "fallbacks": fallbacks,
            "timing": timing,
        }
        print(mode, rows[mode], flush=True)
    eligible = [
        mode for mode, row in rows.items()
        if row["checker"][0]
        and not row["fallbacks"]
        and row["timing"]["paired_saving_median_ms"] >= 0.30
        and row["timing"]["wins"] >= 18
    ]
    selected = max(
        eligible,
        key=lambda mode: rows[mode]["timing"]["paired_saving_median_ms"],
        default=None,
    )
    rotations = []
    if selected is not None:
        for rotation in (
            17, 5907, 99173, 20260703, 3, 42, 123, 1729,
            271828, 8675309,
        ):
            local = matrix_for(rotation)
            output, fallbacks = parent(local, selected, trace=True)
            checker = list(check_implementation(local, output))
            row = {
                "rotation": rotation,
                "checker": checker,
                "fallbacks": fallbacks,
            }
            rotations.append(row)
            print("rotation", row, flush=True)
            if not checker[0]:
                break
    decision = (
        "GUARDED_PROMOTION_CANDIDATE"
        if selected is not None
        and len(rotations) == 10
        and all(row["checker"][0] for row in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E993 rankdef root P4/P8/P12 schedule",
        "submission_sha256": digest,
        "variants": rows,
        "selected": selected,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
