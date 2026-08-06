"""E1144: extend the replay GEMM-epilogue fusion to active352 completion."""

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
OUTPUT = ROOT / "results/e1144_active352_baddbmm_epilogue.json"
ORIGINAL = sub._active352_completion


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _active352_completion ", "def e1144_active352_completion ", 1
    )
    old = """            active -=reflector @(triangular .mT @projection )"""
    new = """            transformed =triangular .mT @projection
            torch .baddbmm (active ,reflector ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)"""
    if source.count(old) != 1:
        raise RuntimeError("active352 replay anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e1144_active352_completion"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub._active352_completion = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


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


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    base = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    report = {
        "experiment": "E1144 active352 baddbmm epilogue",
        "submission_sha256": digest,
        "base_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
    }
    del base, candidate
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(24):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(
                lambda enabled=enabled: parent(data, enabled)
            )
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    report["timing"] = {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": len(savings),
        "base_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
