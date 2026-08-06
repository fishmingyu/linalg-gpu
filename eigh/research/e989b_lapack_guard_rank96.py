"""E989b: rank-96 local repair in the LAPACK-even outer guard.

The top-16 row budget remains unchanged.  This substitutes the current owned
split n96 leaf for the rank-128 local eigensolve and narrows only the selected
residual window.  The exact repaired-row certificate and safe fallback remain
authoritative.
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
OUTPUT = ROOT / "results/e989b_lapack_guard_rank96_bad6f6e3.json"
ORIGINAL = sub._lapack_even_guarded_fast


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _lapack_even_guarded_fast(",
        "def e989b_lapack_even_guarded_fast_rank96(",
        1,
    )
    topk_anchor = "residual_energy.topk(128, dim=1).indices"
    solve_anchor = "_e196_lapack_n128_leaf_eigh(projected)"
    if source.count(topk_anchor) != 1 or source.count(solve_anchor) != 1:
        raise RuntimeError("outer repair rank anchors changed")
    source = source.replace(
        topk_anchor, "residual_energy.topk(96, dim=1).indices", 1
    ).replace(
        solve_anchor, "_e204_rankdef_n96_eigh(projected)", 1
    )
    namespace = dict(sub.__dict__)
    exec(compile(source, "<e989b_guard_rank96>", "exec"), namespace)
    return namespace["e989b_lapack_even_guarded_fast_rank96"]


CANDIDATE = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub._lapack_even_guarded_fast = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL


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
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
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
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for repeat in range(32):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for candidate in order:
            label = "candidate" if candidate else "production"
            row[label] = elapsed(lambda c=candidate: parent(data, c))
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
        print(
            f"pair={repeat + 1:02d}/32 production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} save={savings[-1]:+.6f}",
            flush=True,
        )

    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 271828, 314159):
        value = data if rotation is None else matrix(rotation)
        output = parent(value, True)
        checker = check_implementation(value, output)
        audits.append({"rotation": rotation, "checker": list(checker)})
        print(f"rotation={rotation} checker={checker}", flush=True)
        del output
        if rotation is not None:
            del value

    timing = {
        "pairs": 32,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E989b LAPACK outer guard rank96 repair",
        "submission_sha256": digest,
        "timing": timing,
        "audits": audits,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
