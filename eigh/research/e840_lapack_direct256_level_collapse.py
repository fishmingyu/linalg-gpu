"""E840: delete LAPACK-even's n256 -> n128 spectral-split level.

The oracle captures the 1280 root children and compares the complete current
child split + four n128 leaves + merge against one direct fixed n256 solve.
Only a strict, >=3 ms child-stage winner is allowed into the full parent.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import functools
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# This helper loads only archive/e836_candidate_0fa22f38/freeze.tar.gz into a
# real temporary file (required by Triton inspect).  It never imports the
# workspace submission.py.
from research import e839_mixed512_resident_cqr_solver as lock

sub = lock.sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e840_lapack_direct256_level_collapse_run3.json"
LOG = ROOT / "results/e840_lapack_direct256_level_collapse_run3.log"
EXPECTED_HASH = lock.EXPECTED_HASH
STAGE_GATE_MS = 3.0
STAGE_PAIRS = 16
PARENT_PAIRS = 20
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
ORIGINAL_CHILD = sub._lapack_even_child_one_sided256
ORIGINAL_LEAF = sub._e196_lapack_n128_leaf_eigh
ORIGINAL_ROOT = sub.reuse_zero_root_split
ORIGINAL_MANUAL = sub.lapack_even_manual


def matrix_for(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(old, candidates, pairs, label, lines):
    for function in (old, *candidates.values()):
        function()
    torch.cuda.synchronize()
    samples = {"production": []} | {name: [] for name in candidates}
    savings = {name: [] for name in candidates}
    names = ("production", *candidates)
    functions = {"production": old} | candidates
    for index in range(pairs):
        order = names if index & 1 == 0 else tuple(reversed(names))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        text = f"{label} pair={index + 1:02d}/{pairs}"
        for name in candidates:
            saving = row["production"] - row[name]
            savings[name].append(saving)
            text += (
                f" {name}={row[name]:.6f} save_{name}={saving:+.6f}"
            )
        text += f" production={row['production']:.6f}"
        print(text, flush=True)
        lines.append(text)
    result = {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "production_samples_ms": samples["production"],
        "candidates": {},
    }
    for name in candidates:
        result["candidates"][name] = {
            "median_ms": statistics.median(samples[name]),
            "paired_saving_median_ms": statistics.median(savings[name]),
            "wins": sum(value > 0 for value in savings[name]),
            "samples_ms": samples[name],
            "paired_savings_ms": savings[name],
        }
    return result


@torch.no_grad()
def capture_root_children(data):
    captured = []

    def wrapper(matrix, *args, **kwargs):
        basis, children = ORIGINAL_ROOT(matrix, *args, **kwargs)
        if matrix.shape[-1] == 512 and not captured:
            captured.append((basis.detach().clone(), children.detach().clone()))
        return basis, children

    sub.reuse_zero_root_split = wrapper
    try:
        output = sub._lapack_even_fast_solver(data)
        torch.cuda.synchronize()
    finally:
        sub.reuse_zero_root_split = ORIGINAL_ROOT
    if len(captured) != 1:
        raise RuntimeError(f"root capture count {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def production_child_vectors(children):
    batch = children.shape[0]
    basis, leaves = ORIGINAL_CHILD(children)
    leaf_vectors, _ = ORIGINAL_LEAF(leaves)
    vectors = torch.empty_like(children)
    torch.bmm(
        basis[:, :, :128],
        leaf_vectors[:batch],
        out=vectors[:, :, :128],
    )
    torch.bmm(
        basis[:, :, 128:],
        leaf_vectors[batch:],
        out=vectors[:, :, 128:],
    )
    return vectors


@torch.no_grad()
def direct_child(children, final_newton: bool):
    values, vectors = sub._e208_dense1024_leaf_eigh(
        children, final_newton=final_newton
    )
    return vectors, values


_DIRECT_FINAL_NEWTON = True


@torch.no_grad()
def _e840_direct_child_vectors(children):
    _, vectors = sub._e208_dense1024_leaf_eigh(
        children, final_newton=_DIRECT_FINAL_NEWTON
    )
    return vectors


def build_direct_manual():
    """Produce the actual dataflow rewrite, not an identity-merge adapter."""
    source = inspect.getsource(ORIGINAL_MANUAL)
    source = source.replace(
        "def lapack_even_manual(", "def _e840_lapack_even_manual(", 1
    )
    start_marker = "    child_basis, leaves = split_fn(\n"
    end_marker = "    q = torch.empty_like(data)\n"
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    source = (
        source[:start]
        + "    child_vectors = _e840_direct_child_vectors(children)\n"
        + source[end:]
    )
    namespace = dict(sub.__dict__)
    namespace["_e840_direct_child_vectors"] = _e840_direct_child_vectors
    exec(compile(source, "<e840_direct_manual>", "exec"), namespace)
    return namespace["_e840_lapack_even_manual"]


DIRECT_MANUAL = build_direct_manual()


@torch.no_grad()
def rayleigh_checked(matrix, vectors):
    values = (vectors * (matrix @ vectors)).sum(dim=1)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, matrix.shape[-1], -1)
    )
    return list(check_implementation(matrix, (vectors, values)))


def orthogonality(vectors):
    n = vectors.shape[-1]
    gram = vectors.mT @ vectors
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    return float(gram.abs().sum(dim=1).amax().item())


@contextlib.contextmanager
def patched_direct(final_newton: bool | None):
    global _DIRECT_FINAL_NEWTON
    if final_newton is None:
        sub.lapack_even_manual = ORIGINAL_MANUAL
    else:
        _DIRECT_FINAL_NEWTON = final_newton
        sub.lapack_even_manual = DIRECT_MANUAL
    try:
        yield
    finally:
        sub.lapack_even_manual = ORIGINAL_MANUAL


@torch.no_grad()
def parent(data, final_newton: bool | None):
    with patched_direct(final_newton):
        return sub.custom_kernel(data)


PROFILE_NAMES = (
    "_lapack_even_guarded_fast",
    "_lapack_even_fast_solver",
    "lapack_even_manual",
    "reuse_zero_root_split",
    "_lapack_even_child_one_sided256",
    "_lapack_child_cqr128",
    "_lapack_child_active128_complete",
    "_e196_lapack_n128_leaf_eigh",
    "_certify_eigh_output",
)


@torch.no_grad()
def nested_profile(data):
    originals, records = {}, []
    depth = {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapper(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapper)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return {
        "checker": list(check_implementation(data, output)),
        "calls": [
            {
                "depth": local_depth,
                "name": name,
                "shape": shape,
                "milliseconds": float(begin.elapsed_time(end)),
            }
            for local_depth, name, shape, begin, end in records
        ],
    }


@torch.no_grad()
def cuda_profile(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)
    ) as profiler:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in profiler.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {
            "name": name,
            "count": count,
            "device_time_ms": microseconds / 1000.0,
        }
        for name, (count, microseconds) in aggregate.items()
    ]
    rows.sort(key=lambda item: item["device_time_ms"], reverse=True)
    return {
        "checker": list(check_implementation(data, output)),
        "top_cuda": rows[:60],
    }


@torch.no_grad()
def main():
    lines = []
    environment_start = lock.environment("e840_start")
    data = matrix_for()
    # Compile/warm the complete frozen parent before profile and capture.
    warm = sub.custom_kernel(data)
    if not check_implementation(data, warm)[0]:
        raise RuntimeError("frozen parent failed warm checker")
    torch.cuda.synchronize()
    parent_samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(5)]
    profile = {
        "nested": nested_profile(data),
        "cuda": cuda_profile(data),
    }

    production_output, (root_basis, children) = capture_root_children(data)
    production_parent_check = list(check_implementation(data, production_output))
    if children.shape != (1280, 256, 256):
        raise RuntimeError(f"unexpected root children {children.shape}")

    production_vectors = production_child_vectors(children)
    candidate_rows = {}
    for final_newton in (False, True):
        label = "direct256_no_newton" if not final_newton else "direct256_newton"
        vectors, values = direct_child(children, final_newton)
        candidate_rows[label] = {
            "checker_with_native_values": list(
                check_implementation(children, (vectors, values))
            ),
            "checker_with_rayleigh_values": rayleigh_checked(children, vectors),
            "orthogonality_l1": orthogonality(vectors),
            "finite": bool(
                torch.isfinite(vectors).all().item()
                and torch.isfinite(values).all().item()
            ),
        }

    production_child_check = rayleigh_checked(children, production_vectors)
    production_child_orthogonality = orthogonality(production_vectors)

    stage_timing = paired(
        lambda: production_child_vectors(children),
        {
            "direct256_no_newton": lambda: direct_child(children, False),
            "direct256_newton": lambda: direct_child(children, True),
        },
        STAGE_PAIRS,
        "child_oracle",
        lines,
    )
    eligible = []
    for final_newton, label in (
        (False, "direct256_no_newton"),
        (True, "direct256_newton"),
    ):
        row = candidate_rows[label]
        timing = stage_timing["candidates"][label]
        if (
            row["finite"]
            and row["checker_with_rayleigh_values"][0]
            and timing["paired_saving_median_ms"] >= STAGE_GATE_MS
        ):
            eligible.append((final_newton, label))

    parent_checks = {}
    parent_timing = None
    selected = None
    rotations = []
    if eligible:
        for final_newton, label in eligible:
            output = parent(data, final_newton)
            parent_checks[label] = list(check_implementation(data, output))
        eligible = [
            item for item in eligible if parent_checks[item[1]][0]
        ]
    if eligible:
        selected = max(
            eligible,
            key=lambda item: stage_timing["candidates"][item[1]][
                "paired_saving_median_ms"
            ],
        )
        final_newton, label = selected
        parent_timing = paired(
            lambda: parent(data, None),
            {label: lambda: parent(data, final_newton)},
            PARENT_PAIRS,
            "parent",
            lines,
        )
        if (
            parent_timing["candidates"][label][
                "paired_saving_median_ms"
            ]
            >= STAGE_GATE_MS
        ):
            for rotation in ROTATIONS:
                local = matrix_for(rotation)
                output = parent(local, final_newton)
                checker = list(check_implementation(local, output))
                rotations.append({"rotation": rotation, "checker": checker})
                print(f"rotation={rotation} checker={checker}", flush=True)
                if not checker[0]:
                    break

    if not eligible:
        decision = "NO_GO_ORACLE_OR_STAGE_BELOW_3MS"
    elif parent_timing is None:
        decision = "NO_GO_PARENT_CORRECTNESS"
    elif parent_timing["candidates"][selected[1]][
        "paired_saving_median_ms"
    ] < STAGE_GATE_MS:
        decision = "NO_GO_PARENT_BELOW_3MS"
    elif len(rotations) != len(ROTATIONS) or not all(
        row["checker"][0] for row in rotations
    ):
        decision = "NO_GO_ROTATIONS"
    else:
        decision = "GO"

    result = {
        "experiment": "E840 LAPACK-even direct n256 dependency collapse",
        "measurement_source": str(lock.ARCHIVE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": environment_start,
        "production": {
            "parent_timing5": {
                "median_ms": statistics.median(parent_samples),
                "samples_ms": parent_samples,
            },
            "parent_checker": production_parent_check,
            "profile": profile,
            "root_basis_shape": list(root_basis.shape),
            "children_shape": list(children.shape),
            "child_checker_with_rayleigh_values": production_child_check,
            "child_orthogonality_l1": production_child_orthogonality,
        },
        "oracle": {
            "removed_dependency_level": (
                "n256 child sign/projector, two CQR128 checkpoints, active128 "
                "completion, four n128 leaf solves, and child merge"
            ),
            "replacement": "one E208 fixed direct n256 solve per root child",
            "perfect_free_replacement_upper_ms": stage_timing[
                "production_median_ms"
            ],
            "candidate_checks": candidate_rows,
            "stage_paired": stage_timing,
            "required_saving_ms": STAGE_GATE_MS,
        },
        "parent_checks": parent_checks,
        "selected": selected[1] if selected else None,
        "parent_paired": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "environment_finish": lock.environment("e840_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.extend(
        [
            f"production_parent={statistics.median(parent_samples):.6f}",
            f"production_child_check={production_child_check}",
            f"candidate_rows={candidate_rows}",
            f"stage_timing={stage_timing}",
            f"parent_checks={parent_checks}",
            f"parent_timing={parent_timing}",
            f"decision={decision}",
        ]
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "candidate_rows": candidate_rows,
        "stage_timing": stage_timing,
        "parent_checks": parent_checks,
        "parent_timing": parent_timing,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
