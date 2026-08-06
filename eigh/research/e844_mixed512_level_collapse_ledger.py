"""E844: parent-context ledger and whole-level collapse for mixed512.

The only candidate replaces a complete positive384 child dependency level:
n192 sign/projector + three CQR96 checkpoints + four n96 leaf solves + child
merge/repair.  E842's fixed n192 solver owns the resulting two children.

The source is imported only from the E843 freeze.  The workspace submission
is neither imported nor modified.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "archive/e843_candidate_73809c35_freeze.tar.gz"
EXPECTED_HASH = "73809c35442895f124817b6a8d733a129029603bbdf90474b79d7d8282cc6785"
GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e844_mixed512_level_collapse_ledger.json"
LOG = ROOT / "results/e844_mixed512_level_collapse_ledger.log"
ROUTE_NAMES = (
    "lowrank",
    "unknown",
    "spectrum",
    "band",
    "dense",
    "repeated",
    "clustered",
    "psd",
    "rowscale",
)
STAGE_PAIRS = 12
PARENT_PAIRS = 16
PARENT_GATE_MS = 3.0


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


_TEMP = tempfile.TemporaryDirectory(prefix="e844_73809c35_")


def load_frozen_submission():
    with tarfile.open(ARCHIVE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("submission.py missing from archive")
        source = member.read()
    observed = sha256(source)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"archive member drift: {observed}")
    path = Path(_TEMP.name) / "submission.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("e844_frozen_submission", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not build frozen source spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = load_frozen_submission()

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
ORIGINAL_CHILD_SPLIT = sub._e212_mixed_lowrank_child_split
ORIGINAL_N96 = sub._e204_rankdef_n96_eigh
ORIGINAL_TORCH_EIGH = torch.linalg.eigh


def environment(stage: str) -> dict:
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != GPU_UUID:
        raise RuntimeError(f"expected physical GPU1, got {uuid}")
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU1 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "archive_member_sha256": EXPECTED_HASH,
        "workspace_submission_sha256_ignored": sha256(
            (ROOT / "submission.py").read_bytes()
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for(seed: int = 770001):
    return generate_input(
        640, 512, 2, benchmark_input_seed(seed), "mixed"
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


def paired(functions: dict[str, object], pairs: int, label: str, lines: list[str]):
    for _ in range(2):
        for function in functions.values():
            function()
    torch.cuda.synchronize()
    names = tuple(functions)
    samples = {name: [] for name in names}
    deltas = {name: [] for name in names if name != "production"}
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        text = f"{label} pair={index + 1:02d}/{pairs} production={row['production']:.6f}"
        for name in names:
            if name == "production":
                continue
            saving = row["production"] - row[name]
            deltas[name].append(saving)
            text += f" {name}={row[name]:.6f} save_{name}={saving:+.6f}"
        print(text, flush=True)
        lines.append(text)
    result = {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "production_samples_ms": samples["production"],
        "candidates": {},
    }
    for name in names:
        if name == "production":
            continue
        result["candidates"][name] = {
            "median_ms": statistics.median(samples[name]),
            "paired_saving_median_ms": statistics.median(deltas[name]),
            "wins": sum(value > 0 for value in deltas[name]),
            "samples_ms": samples[name],
            "paired_savings_ms": deltas[name],
        }
    return result


@torch.no_grad()
def production_child_level(children: torch.Tensor):
    batch = children.shape[0] // 2
    basis, leaves = ORIGINAL_CHILD_SPLIT(children)
    leaf_vectors, leaf_values = ORIGINAL_N96(leaves)
    vectors = torch.empty_like(children)
    torch.bmm(
        basis[:, :, :96], leaf_vectors[: 2 * batch], out=vectors[:, :, :96]
    )
    torch.bmm(
        basis[:, :, 96:], leaf_vectors[2 * batch :], out=vectors[:, :, 96:]
    )
    window = vectors[:, :, 88:104]
    _, rotation = ORIGINAL_TORCH_EIGH(window.mT @ children @ window)
    vectors[:, :, 88:104] = window @ rotation
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    return vectors, leaf_values


@torch.no_grad()
def direct_child_level(children: torch.Tensor):
    return sub._e842_direct_n192_eigh(children)


@torch.no_grad()
def candidate_positive(data: torch.Tensor, mode: str):
    """Whole-level deletion with progressively smaller parent RR work."""
    batch = data.shape[0]
    root_basis, children = sub._e212_mixed_lowrank_root_split(data)
    child_vectors, child_values = sub._e842_direct_n192_eigh(children)
    vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192]
    )
    torch.bmm(
        root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:]
    )

    if mode in ("full_rr", "boundary_only"):
        root_window = vectors[:, :, 176:208]
        local_values, rotation = ORIGINAL_TORCH_EIGH(
            root_window.mT @ data @ root_window
        )
        vectors = vectors.clone()
        vectors[:, :, 176:208] = root_window @ rotation
    else:
        local_values = None

    # In all modes the enclosing n512 lowrank route owns the authoritative
    # full Newton correction.  Avoid repeating a rank384 polar update here.
    if mode == "full_rr":
        rayleigh = vectors.mT @ (data @ vectors)
        values = rayleigh.diagonal(dim1=-2, dim2=-1)
        off_diagonal = rayleigh - torch.diag_embed(values)
        indices = off_diagonal.square().sum(dim=-1).topk(16, dim=-1).indices
        gather = indices[:, None, :].expand(-1, 384, -1)
        selected = vectors.gather(2, gather)
        rows = rayleigh.gather(1, indices[:, :, None].expand(-1, -1, 384))
        local = rows.gather(2, indices[:, None, :].expand(-1, 16, -1))
        repaired_values, rotation = ORIGINAL_TORCH_EIGH(local)
        vectors = vectors.clone()
        vectors.scatter_(2, gather, selected @ rotation)
        values = values.clone()
        values.scatter_(1, indices, repaired_values)
    else:
        values = torch.cat(
            (child_values[:batch], child_values[batch:]), dim=1
        )
        if local_values is not None:
            values = values.clone()
            values[:, 176:208] = local_values
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


@contextlib.contextmanager
def positive_variant(mode: str | None):
    if mode is None:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE
    else:
        @torch.no_grad()
        def replacement(data):
            return candidate_positive(data, mode)

        sub._e212_mixed_positive384_eigh = replacement
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE


@torch.no_grad()
def parent(data: torch.Tensor, mode: str | None):
    with positive_variant(mode):
        return sub.custom_kernel(data)


@contextlib.contextmanager
def record_eigh_shapes(records: list[list[int]]):
    def wrapper(matrix, *args, **kwargs):
        records.append(list(matrix.shape))
        return ORIGINAL_TORCH_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield
    finally:
        torch.linalg.eigh = ORIGINAL_TORCH_EIGH


PROFILE_NAMES = (
    "_mixed512_eigh_scheduled",
    "_mixed512_owned_exact_packed",
    "_e212_mixed_lowrank512",
    "_e212_mixed_positive384_eigh",
    "_e212_mixed_lowrank_root_split",
    "_e212_mixed_lowrank_child_split",
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_cqr96",
    "_e204_rankdef_n96_eigh",
    "_e484_mixed_spectrum_pre",
    "_e208_dense1024_leaf_eigh",
    "mixed_dense_fast",
    "owned_eigh_n320",
    "_e083_split320_impl",
    "_e107_eigh160",
    "mixed_repeated_krylov_eigh",
    "_clustered512_eigh_qr",
    "_clustered_qr_active176",
    "_small_n176_eigh",
    "_small_n96_eigh",
    "_certify_eigh_output",
)


@torch.no_grad()
def nested_profile(data: torch.Tensor):
    originals = {}
    records = []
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
def capture_positive_inputs(lowrank: torch.Tensor):
    captured = {}

    original_root = sub._e212_mixed_lowrank_root_split

    def root_wrapper(data):
        basis, children = original_root(data)
        captured["children"] = children.detach().clone()
        return basis, children

    def positive_wrapper(data):
        captured["projected"] = data.detach().clone()
        return ORIGINAL_POSITIVE(data)

    sub._e212_mixed_lowrank_root_split = root_wrapper
    sub._e212_mixed_positive384_eigh = positive_wrapper
    try:
        output = sub._e212_mixed_lowrank512(lowrank)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_lowrank_root_split = original_root
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE
    return output, captured["projected"], captured["children"]


def exact512_rows(shapes: list[list[int]]) -> int:
    return sum(shape[0] for shape in shapes if shape[-2:] == [512, 512])


@torch.no_grad()
def main():
    lines = []
    start = environment("e844_start")
    data = matrix_for()
    masks = sub.mixed_profile_masks(data)
    route_counts = {
        name: int(masks[name].sum().item()) for name in ROUTE_NAMES
    }
    lowrank = data[masks["lowrank"]].contiguous()

    # Compile the full frozen parent before collecting contextual events.
    warm = sub.custom_kernel(data)
    if not check_implementation(data, warm)[0]:
        raise RuntimeError("frozen parent failed warm checker")
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    production_profile = nested_profile(data)
    production_output, projected, children = capture_positive_inputs(lowrank)
    capture_check = list(check_implementation(lowrank, production_output))
    if tuple(projected.shape) != (route_counts["lowrank"], 384, 384):
        raise RuntimeError(f"unexpected projected shape {projected.shape}")
    if tuple(children.shape) != (2 * route_counts["lowrank"], 192, 192):
        raise RuntimeError(f"unexpected child shape {children.shape}")

    child_oracle = paired(
        {
            "production": lambda: production_child_level(children),
            "direct192": lambda: direct_child_level(children),
        },
        STAGE_PAIRS,
        "child_level",
        lines,
    )

    modes = ("full_rr", "boundary_only", "raw_direct")
    checks = {}
    fallback_ledger = {}
    valid_modes = []
    for mode in modes:
        shapes = []
        with record_eigh_shapes(shapes):
            output = parent(data, mode)
        check = list(check_implementation(data, output))
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        checks[mode] = {"checker": check, "finite": finite}
        fallback_ledger[mode] = {
            "torch_linalg_eigh_shapes": shapes,
            "exact_n512_rows": exact512_rows(shapes),
        }
        if check[0] and finite and exact512_rows(shapes) == 0:
            valid_modes.append(mode)

    production_shapes = []
    with record_eigh_shapes(production_shapes):
        production_for_fallback = parent(data, None)
    production_fallback = {
        "checker": list(check_implementation(data, production_for_fallback)),
        "torch_linalg_eigh_shapes": production_shapes,
        "exact_n512_rows": exact512_rows(production_shapes),
    }
    valid_modes = [
        mode
        for mode in valid_modes
        if fallback_ledger[mode]["exact_n512_rows"]
        <= production_fallback["exact_n512_rows"]
    ]

    positive_functions = {"production": lambda: ORIGINAL_POSITIVE(projected)}
    positive_functions.update(
        {
            mode: lambda m=mode: candidate_positive(projected, m)
            for mode in valid_modes
        }
    )
    positive_oracle = paired(
        positive_functions,
        STAGE_PAIRS,
        "positive384",
        lines,
    )

    selected = None
    parent_timing = None
    stage_eligible = [
        mode
        for mode in valid_modes
        if positive_oracle["candidates"][mode]["paired_saving_median_ms"]
        >= PARENT_GATE_MS
    ]
    if stage_eligible:
        selected = max(
            stage_eligible,
            key=lambda mode: positive_oracle["candidates"][mode][
                "paired_saving_median_ms"
            ],
        )
        parent_timing = paired(
            {
                "production": lambda: parent(data, None),
                selected: lambda: parent(data, selected),
            },
            PARENT_PAIRS,
            "parent",
            lines,
        )

    if not valid_modes:
        decision = "NO_GO_CORRECTNESS_OR_FALLBACK"
    elif not stage_eligible:
        decision = "NO_GO_CONTEXT_STAGE_BELOW_3MS"
    elif parent_timing["candidates"][selected]["paired_saving_median_ms"] < PARENT_GATE_MS:
        decision = "NO_GO_PARENT_BELOW_3MS"
    else:
        decision = "GO_PENDING_ROTATIONS"

    ledger = {
        "lowrank": {
            "parent_rows": route_counts["lowrank"],
            "root_positive384": route_counts["lowrank"],
            "n192_children": 2 * route_counts["lowrank"],
            "production_n96_leaves": 4 * route_counts["lowrank"],
            "complete_level_candidate": "E842 direct n192 on all children",
        },
        "dense_plus_psd": {
            "parent_rows": route_counts["dense"] + route_counts["psd"],
            "n320_projected": route_counts["dense"] + route_counts["psd"],
            "owned_direct_n320": route_counts["dense"] + route_counts["psd"],
            "n160_children": 0,
            "status": "already uses owned direct n320; the n160 asset is dormant and there is no spectral level to collapse",
        },
        "clustered": {
            "parent_rows": route_counts["clustered"],
            "active176_qr": route_counts["clustered"],
            "status": "n176 is a rectangular complete-QR width, not an n176 EVD leaf",
        },
        "spectrum_plus_rowscale": {
            "n256_leaves": 2 * route_counts["spectrum"] + route_counts["rowscale"],
            "status": "already pooled fixed n256 direct solve",
        },
    }

    result = {
        "experiment": "E844 mixed512 whole-level collapse ledger",
        "environment_start": start,
        "route_counts": route_counts,
        "parent_context_profile": production_profile,
        "capture_checker": capture_check,
        "batch_ledger": ledger,
        "child_level_oracle": child_oracle,
        "candidate_checks": checks,
        "production_fallback": production_fallback,
        "candidate_fallback": fallback_ledger,
        "positive384_context_oracle": positive_oracle,
        "valid_modes": valid_modes,
        "stage_eligible_modes": stage_eligible,
        "selected": selected,
        "parent_paired": parent_timing,
        "required_parent_saving_ms": PARENT_GATE_MS,
        "decision": decision,
        "environment_finish": environment("e844_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.extend(
        (
            f"route_counts={route_counts}",
            f"child_oracle={child_oracle}",
            f"checks={checks}",
            f"production_fallback={production_fallback}",
            f"candidate_fallback={fallback_ledger}",
            f"positive_oracle={positive_oracle}",
            f"selected={selected}",
            f"parent_timing={parent_timing}",
            f"decision={decision}",
        )
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "route_counts": route_counts,
                "child_oracle": child_oracle,
                "checks": checks,
                "fallback": fallback_ledger,
                "positive_oracle": positive_oracle,
                "selected": selected,
                "parent_timing": parent_timing,
                "decision": decision,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
