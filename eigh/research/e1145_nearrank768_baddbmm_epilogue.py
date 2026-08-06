"""E1145: fuse the nearrank 768x384 replay subtraction epilogue."""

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
OUTPUT = ROOT / "results/e1145_nearrank768_baddbmm_epilogue.json"
ORIGINAL = sub._nearrank_complete_qr768


source = inspect.getsource(ORIGINAL).replace(
    "def _nearrank_complete_qr768 ", "def e1145_nearrank_complete_qr768 ", 1
)
old = """            active -=live_reflector @(triangular .mT @projection )"""
new = """            transformed =triangular .mT @projection
            torch .baddbmm (active ,live_reflector ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)"""
if source.count(old) != 1:
    raise RuntimeError("nearrank768 replay anchor changed")
source = source.replace(old, new, 1)
namespace = dict(sub.__dict__)
exec(source, namespace)
CANDIDATE = namespace["e1145_nearrank_complete_qr768"]


@contextmanager
def patched(enabled):
    sub._nearrank_complete_qr768 = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._nearrank_complete_qr768 = ORIGINAL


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
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    base = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    report = {
        "experiment": "E1145 nearrank768 baddbmm epilogue",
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
