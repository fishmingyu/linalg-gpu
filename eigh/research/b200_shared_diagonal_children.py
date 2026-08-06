"""Screen diagonal-only child projections in fixed one-sided split routes.

Rankdef512, LAPACK-even512, and nearrank1024 all form an orthogonal split
frame, compute the complete similarity transform B.T @ A @ B, then retain
only its two diagonal children.  This research candidate gives each child
its own projection owner and never computes the discarded cross blocks.
Both left- and right-associated forms are screened on captured real inputs.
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


REQUESTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
EXPECTED_HASH = "ee7e51edc22207fe761b40c005880862aff9ccf56d6da5ad6fd23a61530df0fe"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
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


ORIGINALS = {
    "rank_root": sub._rankdef_positive384_root_split_one_sided,
    "rank_child": sub._rankdef_positive192_child_split_one_sided,
    "lapack_root": sub.reuse_zero_root_split,
    "lapack_child": sub._lapack_even_child_one_sided256,
    "generic": sub.spectral_split_fast_cholesky,
}


def _clone(function, new_name, old_block, new_block):
    source = inspect.getsource(function)
    declaration = f"def {function.__name__}("
    replacement = f"def {new_name}("
    if source.count(declaration) != 1:
        raise RuntimeError(f"declaration changed for {function.__name__}")
    if source.count(old_block) != 1:
        raise RuntimeError(f"projection block changed for {function.__name__}")
    source = source.replace(declaration, replacement, 1)
    source = source.replace(old_block, new_block, 1)
    exec(compile(source, __file__, "exec"), sub.__dict__)
    return sub.__dict__.pop(new_name)


GENERIC_OLD = '''    split_basis = torch.cat((low, high), dim=-1)
    transformed = split_basis.mT @ matrix @ split_basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return split_basis, children
'''

RANK_ROOT_OLD = '''    split_basis = torch.cat((low, high), dim=-1)
    transformed = split_basis.mT @ data @ split_basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return split_basis, children
'''

STANDARD_OLD = '''    basis = torch.cat((low, high), dim=2)
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, children
'''

RANK_CHILD_OLD = '''    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    leaves = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, leaves
'''

LAPACK_ROOT_OLD = '''    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, children
'''


def _projection_block(basis_name, matrix_name, return_name, association, indent="    "):
    if association == "left":
        low_expr = f"({return_name}[:, :, :rank].mT @ {matrix_name}) @ {return_name}[:, :, :rank]"
        high_expr = f"({return_name}[:, :, rank:].mT @ {matrix_name}) @ {return_name}[:, :, rank:]"
    elif association == "right":
        low_expr = f"{return_name}[:, :, :rank].mT @ ({matrix_name} @ {return_name}[:, :, :rank])"
        high_expr = f"{return_name}[:, :, rank:].mT @ ({matrix_name} @ {return_name}[:, :, rank:])"
    else:
        raise ValueError(association)
    prefix = "" if basis_name == return_name else f"{indent}{return_name} = {basis_name}\n"
    return (
        prefix
        + f"{indent}low_child = {low_expr}\n"
        + f"{indent}high_child = {high_expr}\n"
        + f"{indent}children = torch.cat((low_child, high_child), dim=0).contiguous()\n"
        + f"{indent}return {return_name}, children\n"
    )


def build_variants(association):
    generic_new = (
        "    split_basis = torch.cat((low, high), dim=-1)\n"
        + _projection_block("split_basis", "matrix", "split_basis", association)
    )
    rank_root_new = (
        "    split_basis = torch.cat((low, high), dim=-1)\n"
        + _projection_block("split_basis", "data", "split_basis", association)
    )
    standard_new = (
        "    basis = torch.cat((low, high), dim=2)\n"
        + _projection_block("basis", "matrix", "basis", association)
    )
    rank_child_new = (
        "    basis = torch.cat((low, high), dim=-1)\n"
        + _projection_block("basis", "data", "basis", association)
    )
    lapack_root_new = _projection_block("basis", "matrix", "basis", association)
    return {
        "generic": _clone(
            ORIGINALS["generic"],
            f"_b200_generic_diagonal_{association}",
            GENERIC_OLD,
            generic_new,
        ),
        "rank_root": _clone(
            ORIGINALS["rank_root"],
            f"_b200_rank_root_diagonal_{association}",
            RANK_ROOT_OLD,
            rank_root_new,
        ),
        "rank_child": _clone(
            ORIGINALS["rank_child"],
            f"_b200_rank_child_diagonal_{association}",
            RANK_CHILD_OLD,
            rank_child_new,
        ),
        "lapack_root": _clone(
            ORIGINALS["lapack_root"],
            f"_b200_lapack_root_diagonal_{association}",
            LAPACK_ROOT_OLD,
            lapack_root_new,
        ),
        "lapack_child": _clone(
            ORIGINALS["lapack_child"],
            f"_b200_lapack_child_diagonal_{association}",
            STANDARD_OLD,
            standard_new,
        ),
    }


VARIANTS = {association: build_variants(association) for association in ("left", "right")}


@contextmanager
def patched(association=None):
    if association is not None:
        variants = VARIANTS[association]
        sub.spectral_split_fast_cholesky = variants["generic"]
        sub._rankdef_positive384_root_split_one_sided = variants["rank_root"]
        sub._rankdef_positive192_child_split_one_sided = variants["rank_child"]
        sub.reuse_zero_root_split = variants["lapack_root"]
        sub._lapack_even_child_one_sided256 = variants["lapack_child"]
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINALS["generic"]
        sub._rankdef_positive384_root_split_one_sided = ORIGINALS["rank_root"]
        sub._rankdef_positive192_child_split_one_sided = ORIGINALS["rank_child"]
        sub.reuse_zero_root_split = ORIGINALS["lapack_root"]
        sub._lapack_even_child_one_sided256 = ORIGINALS["lapack_child"]


def matrix_for(route):
    if route == "rankdef512":
        return generate_input(640, 512, 0, benchmark_input_seed(770003), "rankdef")
    if route == "lapack512":
        return generate_input(
            640, 512, 0, benchmark_input_seed(780001), "lapack_dense_even_spectrum"
        )
    if route == "nearrank1024":
        return generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    raise ValueError(route)


@torch.no_grad()
def call(data, association=None):
    with patched(association):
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


def paired(data, association, pairs, label):
    for variant in (None, association, association, None):
        output = call(data, variant)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ((None, "production"), (association, "candidate"))
        if pair % 2:
            order = tuple(reversed(order))
        local = {}
        for variant, name in order:
            local[name] = elapsed(lambda variant=variant: call(data, variant))
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label}_{association} pair={pair + 1}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def checks(data, association):
    production = call(data, None)
    candidate = call(data, association)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
        "max_abs_vector_difference": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "max_abs_value_difference": float(
            (production[1] - candidate[1]).abs().amax().item()
        ),
    }
    del production, candidate
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/b200_shared_diagonal_children_screen.json",
    )
    args = parser.parse_args()
    environment = assert_environment()
    result = {
        "experiment": "B200_shared_diagonal_children_screen",
        "requested_submission_sha256": REQUESTED_HASH,
        "submission_sha256": EXPECTED_HASH,
        "retarget_reason": "external dense1024-only drift; all five target splitter anchors remained unchanged",
        "environment": environment,
        "routes": {},
        "decision": None,
    }
    for route in ("rankdef512", "lapack512", "nearrank1024"):
        data = matrix_for(route)
        result["routes"][route] = {}
        for association in ("left", "right"):
            result["routes"][route][association] = {
                "checks": checks(data, association),
                "timing": paired(data, association, args.pairs, route),
            }
        del data
    best = max(
        (
            (row["timing"]["median_paired_saving_ms"], route, association)
            for route, variants in result["routes"].items()
            for association, row in variants.items()
            if row["checks"]["candidate"][0]
        ),
        default=(float("-inf"), None, None),
    )
    result["best"] = {
        "saving_ms": best[0], "route": best[1], "association": best[2]
    }
    result["decision"] = (
        "continue formal stage validation" if best[0] >= 0.5 else "NO_GO_SCREEN"
    )
    result["submission_sha256_at_finish"] = source_hash()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best": result["best"], "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
