"""E754: make complete QR own the final dense512 n320/r160 checkpoint.

The older E674 prototype appended complete QR after all three Cholesky-QR
checkpoints, so it never tested the ownership elimination that made E750
useful.  This screen deletes only the final fast-path CQR, uses the compact
320x160 complete QR for both ranges, and tests whether one projector
purification is needed to absorb half-precision panel leakage.
"""

from __future__ import annotations

import contextlib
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
from research.e674_dense512_inner_active160_complete import active160_complete
from utils import clear_l2_cache


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
ROTATIONS = (17, 5907, 99173, 20260703)
OUTPUT = ROOT / "results/e754_dense512_inner_cqr_ownership.json"
ORIGINAL = sub._e083_split320


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate(purification: str):
    source = inspect.getsource(sub._e083_split320_impl).replace(
        "def _e083_split320_impl(",
        f"def e754_split320_{purification}(",
        1,
    )
    old = '''    for checkpoint in range(3):
        low = low_operator @ low
        if checkpoint != 0 or not skip_first_checkpoint:
            low = orthogonalize(low)
    high = _rankdef_householder_complement(low)'''
    extra = {
        "raw": "",
        "project": "\n    low = low_operator @ low",
        "project_normalize": (
            "\n    low = low_operator @ low"
            "\n    low = normalize_columns_(low)"
        ),
    }[purification]
    new = '''    for checkpoint in range(3):
        low = low_operator @ low
        # The compact complete QR below owns the final fast-path
        # factorization.  The conservative recursive fallback still calls
        # the untouched original implementation with all checkpoints.
        if ((checkpoint != 0 or not skip_first_checkpoint)
                and (checkpoint != 2 or not skip_first_checkpoint)):
            low = orthogonalize(low)
    complete = active160_complete(low.contiguous())
    low = complete[:, :, :rank]
    high = complete[:, :, rank:]''' + extra
    if source.count(old) != 1:
        raise RuntimeError("dense512 split ownership anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["active160_complete"] = active160_complete
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e754_split320_{purification}"], source


CANDIDATES = {
    name: build_candidate(name)[0]
    for name in ("raw", "project", "project_normalize")
}


def matrix_for(rotation: int | None = None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    ), declared


@contextlib.contextmanager
def patched(name: str | None):
    if name is None:
        yield
        return

    def candidate(projected: torch.Tensor):
        return CANDIDATES[name](projected, skip_first_checkpoint=True)

    sub._e083_split320 = candidate
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL


@torch.no_grad()
def parent(matrix: torch.Tensor, name: str | None):
    with patched(name):
        return sub.custom_kernel(matrix)


def checked(data: torch.Tensor, output) -> dict:
    good, message = check_implementation(data, output)
    return {
        "passed": bool(good),
        "message": message,
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(data: torch.Tensor, name: str, pairs: int = 24) -> dict:
    base = lambda: parent(data, None)
    trial = lambda: parent(data, name)
    for function in (base, trial, trial, base):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (("production", base), ("candidate", trial))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default CUDA queue required")
    result = {
        "experiment": "E754 dense512 final inner CQR ownership",
        "submission_sha256": EXPECTED_HASH,
        "variants": {},
        "submission_modified": False,
    }
    winner = None
    for name in CANDIDATES:
        rows = []
        safe = True
        for rotation in (None, *ROTATIONS):
            matrix, declared = matrix_for(rotation)
            output = parent(matrix, name)
            torch.cuda.synchronize()
            check = checked(matrix, output)
            rows.append({
                "rotation": rotation,
                "declared_seed": declared,
                "checker": check,
            })
            print(name, rotation, check["passed"], flush=True)
            del matrix, output
            safe &= check["passed"] and check["finite"]
            if not safe:
                break
        result["variants"][name] = {"checks": rows, "safe": safe}
        if safe:
            data, _ = matrix_for()
            timing = paired(data, name)
            result["variants"][name]["parent_timing"] = timing
            print(name, timing, flush=True)
            if (
                timing["median_paired_saving_ms"] >= 0.25
                and timing["candidate_wins"] >= 18
                and winner is None
            ):
                winner = name
    result["winner"] = winner
    result["decision"] = "ADVANCE" if winner is not None else "CLOSE"
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "winner": winner,
        "safe": {name: row["safe"] for name, row in result["variants"].items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
