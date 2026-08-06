"""E1081: isolate safe tensor-core precision segments in clustered active QR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1081_clustered_qr_precision_segments.json"
ORIGINAL = sub._clustered_qr_active176_compact


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build(mode):
    source = inspect.getsource(ORIGINAL).replace(
        "def _clustered_qr_active176_compact (", f"def e1081_{mode} (", 1
    )
    trailing = '''            transformed =triangular @(v32 .mT @trailing_input )
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
'''
    replay80 = '''            transformed =triangular .mT @panel .mT 
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
'''
    replay96 = '''            transformed =triangular .mT @(panel .mT @active )
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
'''
    mapping = {"trailing": trailing, "replay80": replay80, "replay96": replay96}
    target = mapping[mode]
    if source.count(target) != 1:
        raise RuntimeError(f"{mode} anchor changed: {source.count(target)}")
    replacement = (
        '            torch .set_float32_matmul_precision ("high")\n'
        + target
        + '            torch .set_float32_matmul_precision ("highest")\n'
    )
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(target, replacement, 1), __file__, "exec"), namespace)
    return namespace[f"e1081_{mode}"]


CANDIDATES = {mode: build(mode) for mode in ("trailing", "replay80", "replay96")}


@contextmanager
def patched(mode):
    sub._clustered_qr_active176_compact = ORIGINAL if mode is None else CANDIDATES[mode]
    try:
        yield
    finally:
        sub._clustered_qr_active176_compact = ORIGINAL


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, mode, pairs=20):
    for local in (None, mode, mode, None):
        output = parent(data, local); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (None, mode) if not index & 1 else (mode, None)
        row = {local: elapsed(lambda local=local: parent(data, local)) for local in order}
        base.append(row[None]); trial.append(row[mode]); savings.append(row[None] - row[mode])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")
    data = matrix()
    rows = {}
    for mode in CANDIDATES:
        output = parent(data, mode)
        checker = list(check_implementation(data, output)); del output
        timing = paired(data, mode) if checker[0] else None
        rows[mode] = {"checker": checker, "timing": timing}
        print(mode, rows[mode], flush=True)
    result = {
        "experiment": "E1081 clustered active QR precision segments",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
