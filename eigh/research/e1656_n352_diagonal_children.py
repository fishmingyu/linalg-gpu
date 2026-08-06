"""E1656: form only n352's two retained Rayleigh children."""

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


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1656_n352_diagonal_children.json"
ORIGINAL = sub._e202_n352_low_only_split
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _e202_n352_low_only_split (",
        "def e1656_n352_low_only_split (",
        1,
    )
    old = '''    transformed =basis .mT @data @basis 
    torch .set_float32_matmul_precision (previous )
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
'''
    new = '''    left =basis .mT @data 
    low_child =left [:,:rank ,:]@basis [:,:,:rank ]
    high_child =left [:,rank :,:]@basis [:,:,rank :]
    torch .set_float32_matmul_precision (previous )
    children =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()
'''
    if source.count(old) != 1:
        raise RuntimeError("n352 transformed-child anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1656_n352_low_only_split"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub._e202_n352_low_only_split = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e202_n352_low_only_split = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=40):
    for enabled in (False, True, True, False):
        output = parent(data, enabled)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            label = "candidate" if enabled else "production"
            local[label] = elapsed(lambda value=enabled: parent(data, value))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def matrix_for(rotation=None):
    declared = 123456 if rotation is None else _combine(123456, rotation)
    return generate_input(
        40, 352, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    actual = matrix_for()
    production = parent(actual, False)
    candidate = parent(actual, True)
    initial = {
        "production_checker": list(check_implementation(actual, production)),
        "candidate_checker": list(check_implementation(actual, candidate)),
        "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise": bool(torch.equal(production[1], candidate[1])),
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
    }
    timing = paired(actual) if initial["candidate_checker"][0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.04:
        for rotation in ROTATIONS:
            data = matrix_for(rotation)
            output = parent(data, True)
            rotations.append(
                {
                    "rotation": rotation,
                    "checker": list(check_implementation(data, output)),
                }
            )
    result = {
        "experiment": "E1656 n352 diagonal-only Rayleigh children",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "removed": "two discarded 176x176 cross blocks from second GEMM",
        "initial": initial,
        "parent_ab": timing,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.04
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
