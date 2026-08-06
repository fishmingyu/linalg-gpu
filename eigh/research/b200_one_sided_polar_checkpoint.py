"""Screen Newton/polar ownership of final one-sided range checkpoints.

The production rankdef and LAPACK one-sided splits finish a projector range
application with a CQR, then separately build its complement.  This screen
keeps all earlier CQR checkpoints but lets one to three small-Gram Newton
steps own the final stabilization, matching the successful nearrank pattern.
"""

from __future__ import annotations

import argparse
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "ee7e51edc22207fe761b40c005880862aff9ccf56d6da5ad6fd23a61530df0fe"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
ORIGINAL_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_CHILD = sub._rankdef_positive192_child_split_one_sided
ORIGINAL_LAPACK = sub._lapack_even_child_one_sided256


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("non-default stream")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def polar_source(variable, steps, indent):
    lines = [f"{indent}for _polar_step in range({steps}):"]
    lines.extend(
        (
            f"{indent}    _polar_gram = {variable}.mT @ {variable}",
            f"{indent}    _polar_gram.mul_(-0.5)",
            f"{indent}    _polar_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)",
            f"{indent}    {variable} = {variable} @ _polar_gram",
        )
    )
    return "\n".join(lines)


def clone_rank_root(steps):
    source = inspect.getsource(ORIGINAL_ROOT).replace(
        "def _rankdef_positive384_root_split_one_sided(",
        f"def _b200_rank_root_polar{steps}(",
        1,
    )
    old = '''    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = _rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="high"
            )
        else:
            low = normalize_columns_(low)
'''
    new = '''    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
''' + polar_source("low", steps, "            ") + '''
        else:
            low = normalize_columns_(low)
'''
    if source.count(old) != 1:
        raise RuntimeError("rank root loop changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"_b200_rank_root_polar{steps}"]


def clone_rank_child(steps):
    source = inspect.getsource(ORIGINAL_CHILD).replace(
        "def _rankdef_positive192_child_split_one_sided(",
        f"def _b200_rank_child_polar{steps}(",
        1,
    )
    old = '''    for _ in range(2):
        low = _rankdef_cqr96(
            low_operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )
'''
    new = '''    for _checkpoint in range(2):
        low = low_operator @ low
        if _checkpoint == 0:
            low = _rankdef_cqr96(
                low,
                ridge=1.0e-6,
                gram_precision="high",
            )
        else:
''' + polar_source("low", steps, "            ") + "\n"
    if source.count(old) != 1:
        raise RuntimeError("rank child loop changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"_b200_rank_child_polar{steps}"]


def clone_lapack_child(steps):
    source = inspect.getsource(ORIGINAL_LAPACK).replace(
        "def _lapack_even_child_one_sided256(",
        f"def _b200_lapack_child_polar{steps}(",
        1,
    )
    old = '''    for _ in range(1, 4):
        low = low_operator @ low
        low = _lapack_child_cqr128(low)
'''
    new = '''    for _checkpoint in range(3):
        low = low_operator @ low
        if _checkpoint < 2:
            low = _lapack_child_cqr128(low)
        else:
''' + polar_source("low", steps, "            ") + "\n"
    if source.count(old) != 1:
        raise RuntimeError("lapack child loop changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"_b200_lapack_child_polar{steps}"]


ROOTS = {steps: clone_rank_root(steps) for steps in (1, 2, 3)}
CHILDREN = {steps: clone_rank_child(steps) for steps in (1, 2, 3)}
LAPACKS = {steps: clone_lapack_child(steps) for steps in (1, 2, 3)}


@contextmanager
def patched(route, variant):
    if route == "rankdef512" and variant is not None:
        root_steps, child_steps = variant
        sub._rankdef_positive384_root_split_one_sided = ROOTS[root_steps]
        sub._rankdef_positive192_child_split_one_sided = (
            ORIGINAL_CHILD if child_steps == 0 else CHILDREN[child_steps]
        )
    elif route == "lapack512" and variant is not None:
        sub._lapack_even_child_one_sided256 = LAPACKS[variant]
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT
        sub._rankdef_positive192_child_split_one_sided = ORIGINAL_CHILD
        sub._lapack_even_child_one_sided256 = ORIGINAL_LAPACK


def matrix_for(route):
    if route == "rankdef512":
        return generate_input(640, 512, 0, benchmark_input_seed(770003), "rankdef")
    return generate_input(
        640, 512, 0, benchmark_input_seed(780001), "lapack_dense_even_spectrum"
    )


@torch.no_grad()
def call(data, route, variant=None):
    with patched(route, variant):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def screen(data, route, variant, pairs):
    try:
        candidate = call(data, route, variant)
        check = check_implementation(data, candidate)
        del candidate
    except Exception as error:
        torch.cuda.synchronize()
        return {"status": "error", "error": f"{type(error).__name__}: {error}"}
    if not check[0]:
        return {"status": "incorrect", "check": check}
    for current in (None, variant, variant, None):
        output = call(data, route, current); del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}; savings = []
    for pair in range(pairs):
        order = ((None, "production"), (variant, "candidate"))
        if pair % 2: order = tuple(reversed(order))
        local = {}
        for current, name in order:
            local[name] = elapsed(lambda current=current: call(data, route, current))
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(route, variant, pair, local, flush=True)
    return {
        "status": "ok",
        "check": check,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/b200_one_sided_polar_checkpoint_screen.json"
    )
    args = parser.parse_args()
    result = {
        "experiment": "B200_one_sided_polar_checkpoint_screen",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "routes": {},
    }
    variants = {
        "rankdef512": ((1, 0), (2, 0), (3, 0), (1, 1), (2, 2), (3, 2)),
        "lapack512": (1, 2, 3),
    }
    for route, configurations in variants.items():
        data = matrix_for(route); result["routes"][route] = {}
        for variant in configurations:
            result["routes"][route][str(variant)] = screen(
                data, route, variant, args.pairs
            )
        del data
    candidates = [
        (row.get("median_paired_saving_ms", float("-inf")), route, variant)
        for route, rows in result["routes"].items()
        for variant, row in rows.items() if row.get("status") == "ok"
    ]
    best = max(candidates, default=(float("-inf"), None, None))
    result["best"] = {"saving_ms": best[0], "route": best[1], "variant": best[2]}
    result["decision"] = "CONTINUE" if best[0] >= 0.5 else "NO_GO_SCREEN"
    result["submission_sha256_at_finish"] = source_hash()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best": result["best"], "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
