"""Replace repeated512's rank-32 Gram eigensolve with sketched CQR32."""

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
from utils import clear_l2_cache


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
OUTPUT = ROOT / "results/e740_repeated_sketch_cqr32.json"
ORIGINAL = sub.mixed_repeated_krylov_eigh
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919, 3, 271828)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_variant(label: str):
    source = inspect.getsource(ORIGINAL).replace(
        "def mixed_repeated_krylov_eigh(",
        f"def e740_repeated_{label}(",
        1,
    )
    old = '''    gram_values, gram_vectors = torch.linalg.eigh(spaces.mT @ spaces)
    keep_values = gram_values[:, -width:].clamp_min(1e-12)
    keep_vectors = gram_vectors[:, :, -width:] / keep_values.sqrt()[:, None, :]
    spaces = spaces @ keep_vectors
'''
    if label == "qr32":
        new = '''    sketch = _mixed_walsh_probes(seed_width, width, data.device)
    spaces = spaces @ sketch
    spaces = torch.linalg.qr(spaces, mode="reduced").Q
'''
    else:
        ridge = {"cqr0": "0.0", "cqr8": "1.0e-8", "cqr6": "1.0e-6"}[label]
        new = f'''    sketch = _mixed_walsh_probes(seed_width, width, data.device)
    spaces = spaces @ sketch
    gram32 = spaces.mT @ spaces
    ridge32 = {ridge} * gram32.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram32.diagonal(dim1=-2, dim2=-1).add_(ridge32[:, None])
    lower32, _ = torch.linalg.cholesky_ex(gram32, check_errors=False)
    spaces = torch.linalg.solve_triangular(
        lower32, spaces.mT, upper=False, left=True
    ).mT
'''
    if source.count(old) != 1:
        raise RuntimeError("repeated whitening anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e740_repeated_{label}"]


VARIANTS = {label: build_variant(label) for label in ("cqr0", "cqr8", "cqr6", "qr32")}


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


def subgroup(matrix):
    mask = sub.mixed_profile_masks(matrix)["repeated"]
    return matrix[mask].contiguous()


@contextlib.contextmanager
def variant(label):
    sub.mixed_repeated_krylov_eigh = (
        ORIGINAL if label == "production" else VARIANTS[label]
    )
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL


@torch.no_grad()
def parent(matrix, label):
    with variant(label):
        return sub.custom_kernel(matrix)


def checked(data, output):
    result = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"passed": bool(result[0] and finite), "checker": result,
            "finite": finite}


def elapsed(function):
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    output = function()
    stop.record()
    stop.synchronize()
    value = float(start.elapsed_time(stop))
    del output
    return value


def paired(old, new, pairs):
    for fn in (old, new, new, old):
        output = fn()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual, _ = matrix_for()
    repeated = subgroup(actual)
    screens = {}
    survivors = []
    for label, function in VARIANTS.items():
        try:
            output = function(repeated)
            check = checked(repeated, output)
            del output
        except Exception as error:
            screens[label] = {"error": repr(error), "check": None}
            continue
        timing = paired(
            lambda: ORIGINAL(repeated), lambda fn=function: fn(repeated), 16
        )
        screens[label] = {"check": check, "timing": timing}
        if check["passed"] and timing["median_paired_saving_ms"] >= 0.2:
            survivors.append(label)
        print(label, screens[label], flush=True)

    for label in survivors:
        rows = []
        safe = True
        for rotation in (None, *ROTATIONS):
            matrix, declared = (
                (actual, 770001) if rotation is None else matrix_for(rotation)
            )
            local = subgroup(matrix)
            stage_output = VARIANTS[label](local)
            parent_output = parent(matrix, label)
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "count": int(local.shape[0]),
                "stage": checked(local, stage_output),
                "parent": checked(matrix, parent_output),
            }
            rows.append(row)
            safe &= row["stage"]["passed"] and row["parent"]["passed"]
            del stage_output, parent_output, local
        screens[label]["rows"] = rows
        screens[label]["safe"] = safe
        if safe:
            screens[label]["parent_timing"] = paired(
                lambda: parent(actual, "production"),
                lambda label=label: parent(actual, label),
                24,
            )
        print("validated", label, safe, flush=True)
    promoted = [
        label for label in survivors
        if screens[label].get("safe")
        and screens[label]["parent_timing"]["median_paired_saving_ms"] >= 0.4
        and screens[label]["parent_timing"]["candidate_wins"] >= 18
    ]
    result = {
        "experiment": "E740 repeated512 Walsh sketch CQR32",
        "submission_sha256": source_hash(),
        "screens": screens,
        "promoted": promoted,
        "decision": "GO" if promoted else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "promoted": promoted,
        "summary": {
            label: {
                "check": row.get("check"),
                "timing": row.get("timing"),
                "safe": row.get("safe"),
                "parent": row.get("parent_timing"),
                "error": row.get("error"),
            }
            for label, row in screens.items()
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
