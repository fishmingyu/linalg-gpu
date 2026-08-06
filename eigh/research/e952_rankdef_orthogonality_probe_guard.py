"""E952: reuse rankdef512 certificate probes to catch global Q drift."""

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


EXPECTED_HASH = "35ada735dfb0e8fa49e2c6005d3afe295ef8656a09b2285bdcf00f23a425bdcb"
RESULT = ROOT / "results/e953_rankdef_replace_local_orth_guard_35ada735.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)
THRESHOLD = 3.0e-4


def build_candidate():
    source = inspect.getsource(sub._e204_certify_rankdef512_output)
    source = source.replace(
        "def _e204_certify_rankdef512_output(",
        "def _e952_certify_rankdef512_output(",
        1,
    )
    anchor = '''        probe_score = (
            compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
            / source_probe.square().sum(dim=1).sqrt().amax(dim=1)
            .clamp_min(1.0e-30)
        )
'''
    addition = anchor + '''        orthogonality_probe_score = (
            (vectors.mT @ compressed - probe_rhs)
            .square().sum(dim=1).sqrt().amax(dim=1)
        )
'''
    if source.count(anchor) != 1:
        raise RuntimeError("probe score anchor changed")
    source = source.replace(anchor, addition, 1)
    safe_anchor = '''            & (probe_score <= 5.0e-3)
            & torch.isfinite(eigen_score)
'''
    safe_replacement = '''            & (probe_score <= 5.0e-3)
            & (orthogonality_probe_score <= _E952_THRESHOLD)
            & torch.isfinite(eigen_score)
'''
    if source.count(safe_anchor) != 1:
        raise RuntimeError("safe mask anchor changed")
    source = source.replace(safe_anchor, safe_replacement, 1)
    finite_anchor = '''            & torch.isfinite(probe_score)
'''
    source = source.replace(
        finite_anchor,
        finite_anchor + "            & torch.isfinite(orthogonality_probe_score)\n",
        1,
    )
    namespace = dict(sub.__dict__)
    namespace["_E952_THRESHOLD"] = THRESHOLD
    local_orth = '''        selected_count = selected.shape[-1]
        selected_eye = torch.eye(selected_count, device=data.device)
        orthogonality_score = (
            selected.mT @ selected - selected_eye
        ).abs().sum(dim=1).amax(dim=1)
'''
    if source.count(local_orth) != 1:
        raise RuntimeError("local orthogonality anchor changed")
    source = source.replace(local_orth, "", 1)
    source = source.replace(
        "            & (orthogonality_score <= 0.002)\n", "", 1
    )
    source = source.replace(
        "            & torch.isfinite(orthogonality_score)\n", "", 1
    )
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e952_certify_rankdef512_output"]


ORIGINAL = sub._e204_certify_rankdef512_output
CANDIDATE = build_candidate()


@contextmanager
def patched(candidate):
    sub._e204_certify_rankdef512_output = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e204_certify_rankdef512_output = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs=24):
    samples = {"baseline": [], "candidate": []}
    overheads = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        overheads.append(local["candidate"] - local["baseline"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_overheads_ms": overheads,
        "median_paired_overhead_ms": statistics.median(overheads),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for rotation in (None, *ROTATIONS):
        declared = 770003 if rotation is None else _combine(770003, rotation)
        data = generate_input(
            640, 512, 0, benchmark_input_seed(declared), "rankdef"
        )
        baseline = parent(data, False)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        baseline_check = list(check_implementation(data, baseline))
        candidate_check = list(check_implementation(data, candidate))
        rows.append(
            {
                "rotation": rotation,
                "baseline_checker": baseline_check,
                "candidate_checker": candidate_check,
            }
        )
        print(
            f"rotation={rotation} baseline={baseline_check[0]} "
            f"candidate={candidate_check[0]}",
            flush=True,
        )
        if not candidate_check[0]:
            break

    actual = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    timing = paired(actual)
    result = {
        "experiment": "E953 rankdef512 replace local orthogonality guard",
        "submission_sha256": digest,
        "threshold": THRESHOLD,
        "rows": rows,
        "all_candidate_safe": len(rows) == len(ROTATIONS) + 1 and all(
            row["candidate_checker"][0] for row in rows
        ),
        "timing": timing,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
