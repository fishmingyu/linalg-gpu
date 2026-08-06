"""E845 source-locked rankdef512 nested profile and structural proof gate.

The experiment measures the complete parent context and the deepest owned
recursive subtree (n192 split -> n96 leaves -> merge/RR) against E843's
existing direct-n192 ownership.  It never imports or edits the active
``submission.py``.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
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

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / "archive/e843_candidate_73809c35_freeze.tar.gz"
EXPECTED_HASH = "73809c35442895f124817b6a8d733a129029603bbdf90474b79d7d8282cc6785"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e845_rankdef512_nested_profile_73809c35.json"
LOG = ROOT / "results/e845_rankdef512_nested_profile_73809c35.log"


def freeze_source() -> bytes:
    with tarfile.open(FREEZE) as archive:
        handle = archive.extractfile("submission.py")
        if handle is None:
            raise RuntimeError("E843 freeze has no submission.py")
        return handle.read()


SOURCE_BYTES = freeze_source()
TEMP_SOURCE = Path("/tmp/e845_73809c35/submission.py")
TEMP_SOURCE.parent.mkdir(parents=True, exist_ok=True)
if not TEMP_SOURCE.exists() or TEMP_SOURCE.read_bytes() != SOURCE_BYTES:
    TEMP_SOURCE.write_bytes(SOURCE_BYTES)
spec = importlib.util.spec_from_file_location("e845_submission", TEMP_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import extracted E843 source")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str) -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(
            f"environment mismatch uuid={uuid} stream={current}/{default}"
        )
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
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign physical GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "freeze_hash": sha256_bytes(SOURCE_BYTES),
        "active_hash": sha256_path(ROOT / "submission.py"),
    }


def matrix(seed: int = 770003) -> torch.Tensor:
    return generate_input(
        640, 512, 0, benchmark_input_seed(seed), "rankdef"
    )


PROFILE_NAMES = (
    "_rankdef_eigh_512_guarded",
    "_rankdef_positive384_fast",
    "_rankdef_positive384_root_split_one_sided",
    "_rankdef_positive192_child_split_one_sided",
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_cqr96",
    "_rankdef_small_active_complete",
    "_rankdef_householder_complement",
    "_e204_rankdef_n96_eigh",
    "_e842_direct_n192_eigh",
    "_e204_certify_rankdef512_output",
)


@torch.no_grad()
def nested_profile(data: torch.Tensor) -> dict:
    originals = {}
    records = []
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dep = depth["value"]
            seq = sequence["value"]
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            sequence["value"] += 1
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((seq, dep, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return {
        "total_ms": float(begin.elapsed_time(end)),
        "checker": list(check_implementation(data, output)),
        "calls": [
            {
                "sequence": seq,
                "depth": dep,
                "name": name,
                "shape": shape,
                "milliseconds": float(start.elapsed_time(finish)),
            }
            for seq, dep, name, shape, start, finish in sorted(records)
        ],
    }


@torch.no_grad()
def production_child_subtree(children: torch.Tensor) -> torch.Tensor:
    """Exact production child split, n96 leaf, merge and boundary RR."""
    batch = children.shape[0] // 2
    child_basis, leaves = sub._rankdef_positive192_child_split_one_sided(
        children
    )
    leaf_vectors, _ = sub._e204_rankdef_n96_eigh(leaves)
    child_vectors = torch.empty_like(child_basis)
    torch.bmm(
        child_basis[:, :, :96],
        leaf_vectors[: 2 * batch],
        out=child_vectors[:, :, :96],
    )
    torch.bmm(
        child_basis[:, :, 96:],
        leaf_vectors[2 * batch :],
        out=child_vectors[:, :, 96:],
    )
    child_window = child_vectors[:, :, 88:104]
    _, child_rotation = torch.linalg.eigh(
        child_window.mT @ children @ child_window
    )
    child_vectors = child_vectors.clone()
    child_vectors[:, :, 88:104] = child_window @ child_rotation
    return child_vectors


@torch.no_grad()
def candidate_positive(data: torch.Tensor):
    """E843 structural candidate, used only to verify the parent gate."""
    batch = data.shape[0]
    root_basis, children = sub._rankdef_positive384_root_split_one_sided(data)
    child_vectors, _ = sub._e842_direct_n192_eigh(children)
    vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192],
        child_vectors[:batch],
        out=vectors[:, :, :192],
    )
    torch.bmm(
        root_basis[:, :, 192:],
        child_vectors[batch:],
        out=vectors[:, :, 192:],
    )
    root_window = vectors[:, :, 176:208]
    _, root_rotation = torch.linalg.eigh(root_window.mT @ data @ root_window)
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ root_rotation
    aq = data @ vectors
    rayleigh = vectors.mT @ aq
    values = rayleigh.diagonal(dim1=-2, dim2=-1)
    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    rows = rayleigh.gather(1, indices[:, :, None].expand(-1, -1, 384))
    local = rows.gather(2, indices[:, None, :].expand(-1, 16, -1))
    local_values, rotation = torch.linalg.eigh(local)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


ORIGINAL_POSITIVE = sub._rankdef_positive384_fast


@contextmanager
def patched(candidate: bool):
    sub._rankdef_positive384_fast = (
        candidate_positive if candidate else ORIGINAL_POSITIVE
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE


@torch.no_grad()
def parent_call(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit_parent(data: torch.Tensor, candidate: bool):
    original_eigh = torch.linalg.eigh
    fallbacks = []

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 512:
            fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = parent_call(data, candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, fallbacks


def measure(function, repeats: int) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired_parent(data: torch.Tensor, pairs: int = 8) -> dict:
    parent_call(data, False)
    parent_call(data, True)
    torch.cuda.synchronize()
    samples = {"production_ms": [], "candidate_ms": []}
    savings = []
    for iteration in range(pairs):
        order = (False, True) if iteration % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            label = "candidate" if candidate else "production"
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = parent_call(data, candidate)
            end.record()
            end.synchronize()
            value = float(begin.elapsed_time(end))
            samples[f"{label}_ms"].append(value)
            local[label] = value
            del output
        savings.append(local["production"] - local["candidate"])
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    torch.cuda.set_device(0)
    if sha256_bytes(SOURCE_BYTES) != EXPECTED_HASH:
        raise RuntimeError("E843 freeze hash mismatch")
    active_start_hash = sha256_path(ROOT / "submission.py")
    start = environment("start")
    data = matrix()
    warm = sub.custom_kernel(data)
    warm_checker = list(check_implementation(data, warm))
    if not warm_checker[0]:
        raise RuntimeError(warm_checker[1])
    torch.cuda.synchronize()
    profile = nested_profile(data)

    captured = {}
    original_root = sub._rankdef_positive384_root_split_one_sided

    def capture_root(value):
        output = original_root(value)
        captured["positive"] = value.detach().clone()
        captured["children"] = output[1].detach().clone()
        return output

    sub._rankdef_positive384_root_split_one_sided = capture_root
    try:
        capture_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_positive384_root_split_one_sided = original_root
    capture_checker = list(check_implementation(data, capture_output))
    children = captured["children"]

    production_child = measure(
        lambda: production_child_subtree(children), 9
    )
    direct192 = measure(lambda: sub._e842_direct_n192_eigh(children), 9)
    structural_saving = (
        production_child["median_ms"] - direct192["median_ms"]
    )
    proof_gate = structural_saving >= 3.0

    production_output, production_fallbacks = audit_parent(data, False)
    candidate_output, candidate_fallbacks = audit_parent(data, True)
    production_checker = list(check_implementation(data, production_output))
    candidate_checker = list(check_implementation(data, candidate_output))
    candidate_finite = bool(
        torch.isfinite(candidate_output[0]).all().item()
        and torch.isfinite(candidate_output[1]).all().item()
    )
    parent = paired_parent(data, 8)
    result = {
        "experiment": "E845 rankdef512 nested structural proof gate",
        "measurement_source": str(FREEZE.relative_to(ROOT)) + "!submission.py",
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "warm_checker": warm_checker,
        "capture_checker": capture_checker,
        "profile": profile,
        "captured_shapes": {
            key: list(value.shape) for key, value in captured.items()
        },
        "deepest_subtree": {
            "description": "n192 child split -> CQR96 -> n96 leaf -> merge and 16-column boundary RR",
            "production_timing": production_child,
            "owned_direct_n192_timing": direct192,
            "structural_saving_ms": structural_saving,
            "required_saving_ms": 3.0,
            "proof_gate": proof_gate,
        },
        "excluded_repeats": [
            "E840 LAPACK direct256 (real-parent fallback)",
            "checkpoint deletion",
        ],
        "candidate_parent_checker": candidate_checker,
        "candidate_parent_finite": candidate_finite,
        "production_parent_checker": production_checker,
        "production_n512_fallbacks": production_fallbacks,
        "candidate_n512_fallbacks": candidate_fallbacks,
        "parent": parent,
        "parent_required_saving_ms": 3.0,
        "rotations": [],
        "rotations_skip_reason": (
            None
            if proof_gate and parent["median_paired_saving_ms"] >= 3.0
            else "hard structural/parent saving gate failed"
        ),
        "decision": (
            "GO"
            if proof_gate
            and candidate_checker[0]
            and candidate_finite
            and production_fallbacks == candidate_fallbacks
            and parent["median_paired_saving_ms"] >= 3.0
            else "NO_GO_PROOF_OR_PARENT_BELOW_3MS"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
        "active_start_hash": active_start_hash,
        "active_finish_hash": sha256_path(ROOT / "submission.py"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"profile_total={profile['total_ms']:.6f} checker={profile['checker'][0]}",
        f"production_child={production_child['median_ms']:.6f}",
        f"direct192={direct192['median_ms']:.6f}",
        f"structural_saving={structural_saving:+.6f} proof_gate={proof_gate}",
        f"fallbacks={production_fallbacks}->{candidate_fallbacks}",
        f"parent={parent}",
        f"decision={result['decision']}",
    ]
    for row in profile["calls"]:
        lines.append(
            f"{'  ' * row['depth']}{row['name']} {row['shape']} "
            f"{row['milliseconds']:.6f}ms"
        )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
