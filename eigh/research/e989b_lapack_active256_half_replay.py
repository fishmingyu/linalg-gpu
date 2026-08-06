"""E989b: mixed-precision replay for LAPACK root active256 completion.

Panel construction, compact-WY triangular factors, and V.T @ Q remain in
FP32/TF32.  Only selected final V @ W applications use the already-produced
FP16 reflector copy with FP32 accumulation.  The complete parent retains its
rank-96 repair, top-16 tail repair, exact certificate, and final Newton step.
"""

from __future__ import annotations

from contextlib import contextmanager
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e989b_lapack_active256_half_replay_bad6f6e3.json"
ORIGINAL = sub._lapack_active256_complete


def build_candidate(mode: str):
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _lapack_active256_complete(",
        f"def e989b_lapack_active256_complete_{mode}(",
        1,
    )
    append_anchor = "nodes.append((offset, v32, triangular))"
    loop_anchor = "for offset, v32, triangular in reversed(nodes):"
    if source.count(append_anchor) != 1 or source.count(loop_anchor) != 1:
        raise RuntimeError("active256 replay node anchors changed")
    source = source.replace(
        append_anchor, "nodes.append((offset, v32, v16, triangular))", 1
    ).replace(
        loop_anchor,
        "for offset, v32, v16, triangular in reversed(nodes):",
        1,
    )
    update_anchor = '''            torch.baddbmm(
                active_q,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active_q,
            )'''
    if source.count(update_anchor) != 1:
        raise RuntimeError("active256 replay update anchor changed")
    predicates = {
        "p0": "offset == 0",
        "p01": "offset <= 96",
        "all": "True",
    }
    predicate = predicates[mode]
    update = f'''            if {predicate}:
                torch.baddbmm(
                    active_q,
                    v16,
                    transformed.half(),
                    beta=1.0,
                    alpha=-1.0,
                    out=active_q,
                    out_dtype=torch.float32,
                )
            else:
                torch.baddbmm(
                    active_q,
                    v32,
                    transformed,
                    beta=1.0,
                    alpha=-1.0,
                    out=active_q,
                )'''
    source = source.replace(update_anchor, update, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, f"<e989b_active256_{mode}>", "exec"), namespace)
    return namespace[f"e989b_lapack_active256_complete_{mode}"]


CANDIDATES = {mode: build_candidate(mode) for mode in ("p0", "p01", "all")}


@contextmanager
def patched(mode: str | None):
    sub._lapack_active256_complete = (
        ORIGINAL if mode is None else CANDIDATES[mode]
    )
    try:
        yield
    finally:
        sub._lapack_active256_complete = ORIGINAL


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, mode: str | None):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    data = matrix()
    variants = (None, "p0", "p01", "all")
    for mode in variants:
        parent(data, mode)
    torch.cuda.synchronize()

    samples = {str(mode): [] for mode in variants}
    savings = {mode: [] for mode in variants[1:]}
    for repeat in range(24):
        order = variants if repeat % 2 == 0 else tuple(reversed(variants))
        row = {}
        for mode in order:
            row[str(mode)] = elapsed(lambda m=mode: parent(data, m))
            samples[str(mode)].append(row[str(mode)])
        text = f"pair={repeat + 1:02d}/24 production={row['None']:.6f}"
        for mode in variants[1:]:
            saving = row["None"] - row[mode]
            savings[mode].append(saving)
            text += f" {mode}={row[mode]:.6f} save={saving:+.6f}"
        print(text, flush=True)

    audits = {mode: [] for mode in variants[1:]}
    for rotation in (None, 17, 5907, 99173, 20260703, 271828, 314159):
        value = data if rotation is None else matrix(rotation)
        for mode in variants[1:]:
            output = parent(value, mode)
            checker = check_implementation(value, output)
            audits[mode].append({"rotation": rotation, "checker": list(checker)})
            print(f"mode={mode} rotation={rotation} checker={checker}", flush=True)
            del output
        if rotation is not None:
            del value

    timing = {
        "pairs": 24,
        "production_median_ms": statistics.median(samples["None"]),
        "production_samples_ms": samples["None"],
        "candidates": {},
    }
    for mode in variants[1:]:
        timing["candidates"][mode] = {
            "median_ms": statistics.median(samples[mode]),
            "paired_saving_median_ms": statistics.median(savings[mode]),
            "wins": sum(value > 0 for value in savings[mode]),
            "samples_ms": samples[mode],
            "paired_savings_ms": savings[mode],
        }
    result = {
        "experiment": "E989b LAPACK active256 mixed-precision replay",
        "submission_sha256": digest,
        "timing": timing,
        "audits": audits,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
