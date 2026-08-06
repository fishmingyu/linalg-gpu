"""E865: single-checkpoint CQR192 deletion in mixed512 lowrank root.

Historical E634 tested only the middle root checkpoint (and child CQRs), while
E851 combined a final-checkpoint replacement with a sign-polynomial change.
The first and final root checkpoints have not been isolated after the direct
n192 child promotion.  Test each deletion independently in the full parent.
"""

from __future__ import annotations

from contextlib import contextmanager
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


EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e865_mixed512_root_cqr_single_delete_ca34738d.json"
ORIGINAL = sub._e212_mixed_lowrank_root_split
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build(skip: int):
    source = inspect.getsource(ORIGINAL).replace(
        "def _e212_mixed_lowrank_root_split(",
        f"def e865_mixed_root_skip{skip}(",
        1,
    )
    first = '''    low = _rankdef_cqr192(
        low, ridge=1.0e-6, gram_precision="highest"
    )
'''
    middle = '''    low = _rankdef_cqr192(
        projector @ low, ridge=1.0e-6, gram_precision="high"
    )
'''
    final = '''        if iteration == 2:
            low = _rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="highest"
            )
        else:
            low = normalize_columns_(low)
'''
    if source.count(first) != 1 or source.count(middle) != 1 or source.count(final) != 1:
        raise RuntimeError("mixed lowrank root anchors changed")
    if skip == 0:
        source = source.replace(first, "", 1)
    elif skip == 1:
        source = source.replace(middle, "    low = projector @ low\n", 1)
    elif skip == 2:
        source = source.replace(
            final,
            '''        if iteration != 2:
            low = normalize_columns_(low)
''',
            1,
        )
    else:
        raise ValueError(skip)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e865_mixed_root_skip{skip}"]


CANDIDATES = {index: build(index) for index in range(3)}


@contextmanager
def patched(skip: int | None):
    sub._e212_mixed_lowrank_root_split = (
        ORIGINAL if skip is None else CANDIDATES[skip]
    )
    try:
        yield
    finally:
        sub._e212_mixed_lowrank_root_split = ORIGINAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@contextmanager
def exact_fallback_calls():
    original = torch.linalg.eigh
    calls = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 512:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield calls
    finally:
        torch.linalg.eigh = original


@torch.no_grad()
def run(data: torch.Tensor, skip: int | None) -> dict:
    with exact_fallback_calls() as calls:
        with patched(skip):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "fallbacks": calls,
    }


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


def paired(data: torch.Tensor, skip: int, pairs: int = 20) -> dict:
    def call(value):
        with patched(value):
            return sub.custom_kernel(data)

    old = lambda: call(None)
    new = lambda: call(skip)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def safe_pair(baseline: dict, candidate: dict) -> bool:
    return bool(
        candidate["checker"][0]
        and candidate["finite"]
        and candidate["fallbacks"] == baseline["fallbacks"]
    )


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    baseline = run(actual, None)
    screens = {}
    for skip in CANDIDATES:
        candidate = run(actual, skip)
        screens[str(skip)] = {
            "safe": safe_pair(baseline, candidate),
            "candidate": candidate,
        }
        print(skip, screens[str(skip)], flush=True)
    survivors = [index for index in CANDIDATES if screens[str(index)]["safe"]]
    timing = {str(index): paired(actual, index, 8) for index in survivors}
    selected = None
    if survivors:
        selected = max(
            survivors,
            key=lambda index: timing[str(index)]["paired_saving_median_ms"],
        )
    rotations = []
    all_safe = selected is not None
    if selected is not None:
        for rotation in ROTATIONS[1:]:
            data = matrix_for(rotation)
            old = run(data, None)
            new = run(data, selected)
            safe = safe_pair(old, new)
            rotations.append(
                {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
            )
            all_safe &= safe
            print(rotation, safe, flush=True)
    parent = paired(actual, selected, 20) if all_safe else None
    decision = "NO_GO_CORRECTNESS"
    if parent is not None:
        decision = (
            "GO"
            if parent["paired_saving_median_ms"] >= 0.4 and parent["wins"] >= 15
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E865 mixed512 root single CQR deletion",
        "source_hash": source_hash(),
        "baseline": baseline,
        "screens": screens,
        "micro_parent": timing,
        "selected": selected,
        "rotations": rotations,
        "all_safe": all_safe,
        "parent": parent,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
