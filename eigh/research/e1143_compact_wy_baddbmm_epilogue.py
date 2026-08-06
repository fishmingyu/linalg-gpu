"""E1143: fuse compact-WY replay subtraction into the GEMM epilogue."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e1224ddf811ca84d2dc81abebb5845dba863b808ba3a32658ffc992b4b1cfb8"
OUTPUT = ROOT / "results/e1143_compact_wy_baddbmm_epilogue.json"
ORIGINAL = sub.compact_wy_orthogonalize_1024x384


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def compact_wy_orthogonalize_1024x384 ",
        "def e1143_compact_wy ",
        1,
    )
    old = """        active -=reflector @(triangular .mT @projection )"""
    new = """        transformed =triangular .mT @projection
        torch .baddbmm (active ,reflector ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)"""
    if source.count(old) != 1:
        raise RuntimeError("compact-WY replay anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e1143_compact_wy"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub.compact_wy_orthogonalize_1024x384 = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, repeats=24):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(
                lambda enabled=enabled: parent(data, enabled)
            )
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
        "base_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    cases = {
        "dense1024": generate_input(
            60, 1024, 2, benchmark_input_seed(75342), "dense"
        ),
        "nearrank1024": generate_input(
            60, 1024, 0, benchmark_input_seed(770005), "nearrank"
        ),
    }
    result = {
        "experiment": "E1143 compact-WY baddbmm epilogue",
        "submission_sha256": digest,
        "cases": {},
    }
    for name, data in cases.items():
        base = parent(data, False)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        row = {
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
            "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
        }
        del base, candidate
        if row["candidate_checker"][0]:
            row["timing"] = paired(data)
        result["cases"][name] = row
        print(name, row, flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
