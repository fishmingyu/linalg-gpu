"""E859 source-locked rankdef512 structural perfect-deletion profile."""

from __future__ import annotations

from collections import defaultdict
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = Path("/tmp/e859_d7692a21/submission.py")
EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e859_rankdef512_structure_profile_d7692a21.json"
LOG = ROOT / "results/e859_rankdef512_structure_profile_d7692a21.log"
DECLARED_SEED = 770003
GATE_MS = 0.75
PAIRS = 6


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_submission():
    if digest(SOURCE) != EXPECTED_HASH or SOURCE.stat().st_mode & 0o222:
        raise RuntimeError("invalid E859 read-only source lock")
    spec = importlib.util.spec_from_file_location("e859_rankdef_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = load_submission()

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


PROFILE_NAMES = (
    "_e154_fused_n512_route",
    "_rankdef_eigh_512_guarded",
    "_rankdef_cqr128",
    "_rankdef_householder_complement",
    "_rankdef_positive384_fast",
    "_rankdef_positive384_root_split_one_sided",
    "_rankdef_positive192_child_split_one_sided",
    "_rankdef_cqr192",
    "_rankdef_cqr96",
    "_rankdef_small_active_complete",
    "_e204_rankdef_n96_eigh",
    "_shift_scale_symmetric_half",
    "_quintic_sign_corrected_step",
    "_e483_half_sign_projector",
    "normalize_columns_",
    "_e204_certify_rankdef512_output",
)


def environment(stage: str):
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("source-lock drift")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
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
        raise RuntimeError(f"foreign GPU3 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "sm_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "source_lock_hash": digest(SOURCE),
        "active_submission_hash_ignored": digest(ROOT / "submission.py"),
    }


def make_data(seed=DECLARED_SEED):
    return generate_input(
        640, 512, 0, benchmark_input_seed(seed), "rankdef"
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


def timing(function, repeats=9):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def nested_profile(data):
    originals = {}
    records = []
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapper(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            local_sequence = sequence["value"]
            sequence["value"] += 1
            depth["value"] += 1
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append(
                (local_sequence, local_depth, __name, shape, begin, end)
            )
            return output

        setattr(sub, name, wrapper)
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
def kernel_profile(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {
            "name": name,
            "count": values[0],
            "device_time_ms": values[1] / 1000.0,
            "mean_device_us": values[1] / values[0],
        }
        for name, values in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {
        "checker": list(check_implementation(data, output)),
        "top_cuda": rows[:180],
    }


def paired(baseline, candidate, pairs=PAIRS):
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    old, new, savings, raw = [], [], [], []
    for _ in range(pairs):
        values = [
            elapsed(baseline),
            elapsed(candidate),
            elapsed(candidate),
            elapsed(baseline),
        ]
        old_value = 0.5 * (values[0] + values[3])
        new_value = 0.5 * (values[1] + values[2])
        old.append(old_value)
        new.append(new_value)
        savings.append(old_value - new_value)
        raw.append(values)
    return {
        "baseline_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "positive_pairs": sum(value > 0 for value in savings),
        "baseline_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
        "raw_base_candidate_candidate_base_ms": raw,
    }


def rename(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"function anchor changed: {old}")
    return source.replace(old, new, 1)


def build_root_variant(name, cache, mode):
    source = inspect.getsource(sub._rankdef_positive384_root_split_one_sided)
    source = rename(
        source,
        "def _rankdef_positive384_root_split_one_sided(",
        f"def {name}(",
    )
    namespace = dict(sub.__dict__)
    if mode == "sign":
        begin = source.index("    sign = _shift_scale_symmetric_half")
        end = source.index("    # P @ I", begin)
        source = (
            source[:begin]
            + "    low_projector = _E859_ROOT_PROJECTOR\n\n"
            + source[end:]
        )
        namespace["_E859_ROOT_PROJECTOR"] = cache["projector"][0]
    elif mode == "range":
        begin = source.index("    low = low_projector[:, :, :rank].contiguous()")
        end = source.index("    split_basis =", begin)
        replacement = """    low = _rankdef_cqr192(
        _E859_ROOT_CQR_INPUT0, ridge=1.0e-6, gram_precision="high"
    )
    operator = _E859_ROOT_OPERATOR
    low = _rankdef_cqr192(
        _E859_ROOT_CQR_INPUT1, ridge=1.0e-6, gram_precision="high"
    )
    low = _E859_ROOT_COMPLETE_INPUT
"""
        source = source[:begin] + replacement + source[end:]
        namespace["_E859_ROOT_CQR_INPUT0"] = cache["cqr192_input"][0]
        namespace["_E859_ROOT_CQR_INPUT1"] = cache["cqr192_input"][1]
        namespace["_E859_ROOT_OPERATOR"] = cache["root_operator"]
        namespace["_E859_ROOT_COMPLETE_INPUT"] = cache["complete_input"][0]
    else:
        raise ValueError(mode)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


def build_child_variant(name, cache, mode):
    source = inspect.getsource(sub._rankdef_positive192_child_split_one_sided)
    source = rename(
        source,
        "def _rankdef_positive192_child_split_one_sided(",
        f"def {name}(",
    )
    namespace = dict(sub.__dict__)
    if mode == "sign":
        begin = source.index("    sign = _shift_scale_symmetric_half")
        end = source.index("    low_operator = _e483_half_sign_projector", begin)
        projector_end = source.index("\n", end)
        source = (
            source[:begin]
            + "    low_operator = _E859_CHILD_PROJECTOR\n"
            + source[projector_end + 1 :]
        )
        namespace["_E859_CHILD_PROJECTOR"] = cache["projector"][1]
    elif mode == "range":
        begin = source.index("    low_operator = low_operator @ low_operator")
        end = source.index("    basis =", begin)
        replacement = """    low_operator = _E859_CHILD_OPERATOR
    low = _rankdef_cqr96(
        _E859_CHILD_CQR_INPUT, ridge=1.0e-6, gram_precision="high"
    )
    low = _E859_CHILD_COMPLETE_INPUT
"""
        source = source[:begin] + replacement + source[end:]
        namespace["_E859_CHILD_OPERATOR"] = cache["child_operator"]
        namespace["_E859_CHILD_CQR_INPUT"] = cache["cqr96_input"][0]
        namespace["_E859_CHILD_COMPLETE_INPUT"] = cache["complete_input"][1]
    else:
        raise ValueError(mode)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


def build_positive_variant(name, cache, mode):
    source = inspect.getsource(sub._rankdef_positive384_fast)
    source = rename(source, "def _rankdef_positive384_fast(", f"def {name}(")
    namespace = dict(sub.__dict__)
    if mode == "child_merge":
        begin = source.index("    child_vectors = torch.empty_like(child_basis)")
        end = source.index("    previous =", begin)
        source = (
            source[:begin]
            + "    child_vectors = _E859_CHILD_VECTORS\n"
            + source[end:]
        )
        namespace["_E859_CHILD_VECTORS"] = cache["child_vectors"]
    elif mode == "root_merge":
        begin = source.index("    vectors = torch.empty_like(root_basis)")
        end = source.index("    # The enclosing", begin)
        source = (
            source[:begin]
            + "    vectors = _E859_ROOT_VECTORS\n"
            + source[end:]
        )
        namespace["_E859_ROOT_VECTORS"] = cache["root_vectors"]
    elif mode == "rayleigh":
        begin = source.index("    aq = data @ vectors")
        source = (
            source[:begin]
            + "    return _E859_POSITIVE_OUTPUT\n"
        )
        namespace["_E859_POSITIVE_OUTPUT"] = cache["positive"][0]
    else:
        raise ValueError(mode)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


@torch.no_grad()
def deletion_bounds(data):
    names = {
        "route": "_e154_fused_n512_route",
        "core": "_rankdef_eigh_512_guarded",
        "cqr128": "_rankdef_cqr128",
        "outer_complement": "_rankdef_householder_complement",
        "positive": "_rankdef_positive384_fast",
        "root": "_rankdef_positive384_root_split_one_sided",
        "child": "_rankdef_positive192_child_split_one_sided",
        "cqr192": "_rankdef_cqr192",
        "cqr96": "_rankdef_cqr96",
        "complete": "_rankdef_small_active_complete",
        "leaf": "_e204_rankdef_n96_eigh",
        "projector": "_e483_half_sign_projector",
        "certificate": "_e204_certify_rankdef512_output",
    }
    originals = {key: getattr(sub, value) for key, value in names.items()}
    cache = {key: [] for key in names}
    cache.update(
        {
            "cqr192_input": [],
            "cqr96_input": [],
            "complete_input": [],
            "root_input": [],
        }
    )

    def capture(key):
        original = originals[key]

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            if key == "cqr192":
                cache["cqr192_input"].append(args[0])
            elif key == "cqr96":
                cache["cqr96_input"].append(args[0])
            elif key == "complete":
                cache["complete_input"].append(args[0])
            elif key == "root":
                cache["root_input"].append(args[0])
            output = original(*args, **kwargs)
            cache[key].append(output)
            return output

        return wrapper

    for key, name in names.items():
        setattr(sub, name, capture(key))
    try:
        captured = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for key, name in names.items():
            setattr(sub, name, originals[key])
    capture_checker = list(check_implementation(data, captured))
    counts = {key: len(value) for key, value in cache.items()}
    expected = {
        "route": 1,
        "core": 1,
        "cqr128": 3,
        "outer_complement": 1,
        "positive": 1,
        "root": 1,
        "child": 1,
        "cqr192": 2,
        "cqr96": 1,
        "complete": 2,
        "leaf": 1,
        "projector": 2,
        "certificate": 1,
        "cqr192_input": 2,
        "cqr96_input": 1,
        "complete_input": 2,
        "root_input": 1,
    }
    if counts != expected:
        raise RuntimeError(f"unexpected capture counts {counts}")

    cache["root_operator"] = cache["projector"][0] @ cache["projector"][0]
    child_square = cache["projector"][1] @ cache["projector"][1]
    cache["child_operator"] = child_square @ child_square

    batch = data.shape[0]
    root_basis, children = cache["root"][0]
    child_basis, _ = cache["child"][0]
    leaf_vectors, _ = cache["leaf"][0]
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
    cache["child_vectors"] = child_vectors

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    root_vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192],
        child_vectors[:batch],
        out=root_vectors[:, :, :192],
    )
    torch.bmm(
        root_basis[:, :, 192:],
        child_vectors[batch:],
        out=root_vectors[:, :, 192:],
    )
    root_window = root_vectors[:, :, 176:208]
    root_matrix = cache["root_input"][0]
    if root_matrix.shape[-2:] != (384, 384):
        raise RuntimeError(f"unexpected root input shape {root_matrix.shape}")
    _, root_rotation = torch.linalg.eigh(
        root_window.mT @ root_matrix @ root_window
    )
    root_vectors = root_vectors.clone()
    root_vectors[:, :, 176:208] = root_window @ root_rotation
    torch.set_float32_matmul_precision(previous)
    cache["root_vectors"] = root_vectors

    variants = {
        "perfect_skip_root_sign": build_root_variant(
            "_e859_root_skip_sign", cache, "sign"
        ),
        "perfect_skip_root_range": build_root_variant(
            "_e859_root_skip_range", cache, "range"
        ),
        "perfect_skip_child_sign": build_child_variant(
            "_e859_child_skip_sign", cache, "sign"
        ),
        "perfect_skip_child_range": build_child_variant(
            "_e859_child_skip_range", cache, "range"
        ),
        "perfect_skip_child_merge_rr": build_positive_variant(
            "_e859_positive_skip_child_merge", cache, "child_merge"
        ),
        "perfect_skip_root_merge_rr": build_positive_variant(
            "_e859_positive_skip_root_merge", cache, "root_merge"
        ),
        "perfect_skip_final_rayleigh_rr": build_positive_variant(
            "_e859_positive_skip_rayleigh", cache, "rayleigh"
        ),
    }

    @contextlib.contextmanager
    def patched(mode):
        counters = {key: 0 for key in names}

        def make_wrapper(key):
            original = originals[key]

            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                index = counters[key]
                counters[key] += 1
                selected = (
                    (mode == "perfect_skip_route" and key == "route")
                    or (mode == "perfect_skip_core" and key == "core")
                    or (mode == "perfect_skip_all_cqr128" and key == "cqr128")
                    or (mode == "perfect_skip_outer_complement" and key == "outer_complement")
                    or (mode == "perfect_skip_positive384" and key == "positive")
                    or (mode == "perfect_skip_root_split" and key == "root")
                    or (mode == "perfect_skip_child_split" and key == "child")
                    or (mode == "perfect_skip_all_cqr192" and key == "cqr192")
                    or (mode == "perfect_skip_cqr96" and key == "cqr96")
                    or (mode == "perfect_skip_leaf96" and key == "leaf")
                    or (mode == "perfect_skip_certificate" and key == "certificate")
                    or (mode.startswith("perfect_skip_cqr128_") and key == "cqr128" and index == int(mode.rsplit("_", 1)[1]))
                    or (mode.startswith("perfect_skip_cqr192_") and key == "cqr192" and index == int(mode.rsplit("_", 1)[1]))
                    or (mode.startswith("perfect_skip_complete_") and key == "complete" and index == int(mode.rsplit("_", 1)[1]))
                )
                if selected:
                    return cache[key][index]
                return original(*args, **kwargs)

            return wrapper

        for key, name in names.items():
            setattr(sub, name, make_wrapper(key))
        if mode in variants:
            if "root_sign" in mode or "root_range" in mode:
                sub._rankdef_positive384_root_split_one_sided = variants[mode]
            elif "child_sign" in mode or "child_range" in mode:
                sub._rankdef_positive192_child_split_one_sided = variants[mode]
            else:
                sub._rankdef_positive384_fast = variants[mode]
        try:
            yield
        finally:
            for key, name in names.items():
                setattr(sub, name, originals[key])

    def candidate(mode):
        with patched(mode):
            return sub.custom_kernel(data)

    modes = (
        "perfect_skip_route",
        "perfect_skip_core",
        "perfect_skip_cqr128_0",
        "perfect_skip_cqr128_1",
        "perfect_skip_cqr128_2",
        "perfect_skip_all_cqr128",
        "perfect_skip_outer_complement",
        "perfect_skip_positive384",
        "perfect_skip_root_split",
        "perfect_skip_child_split",
        "perfect_skip_root_sign",
        "perfect_skip_child_sign",
        "perfect_skip_root_range",
        "perfect_skip_child_range",
        "perfect_skip_cqr192_0",
        "perfect_skip_cqr192_1",
        "perfect_skip_all_cqr192",
        "perfect_skip_cqr96",
        "perfect_skip_complete_0",
        "perfect_skip_complete_1",
        "perfect_skip_leaf96",
        "perfect_skip_child_merge_rr",
        "perfect_skip_root_merge_rr",
        "perfect_skip_final_rayleigh_rr",
        "perfect_skip_certificate",
    )
    baseline_output = sub.custom_kernel(data)
    bounds = {}
    for mode in modes:
        output = candidate(mode)
        check = list(check_implementation(data, output))
        bitwise = {
            "vectors": bool(torch.equal(output[0], baseline_output[0])),
            "values": bool(torch.equal(output[1], baseline_output[1])),
        }
        row = {
            "checker": check,
            "bitwise_vs_baseline": bitwise,
            "timing": paired(
                lambda: sub.custom_kernel(data), lambda m=mode: candidate(m)
            ),
        }
        bounds[mode] = row
        print(mode, row["timing"], check[0], bitwise, flush=True)
    return {
        "capture_checker": capture_checker,
        "capture_counts": counts,
        "bounds": bounds,
    }


@torch.no_grad()
def main():
    start = environment("start")
    data = make_data()
    warm = sub.custom_kernel(data)
    warm_checker = list(check_implementation(data, warm))
    if not warm_checker[0]:
        raise RuntimeError(warm_checker[1])
    result = {
        "experiment": "E859 rankdef512 structural perfect-deletion profile",
        "source_lock": {
            "path": str(SOURCE),
            "sha256": EXPECTED_HASH,
            "read_only": True,
        },
        "input": {
            "batch": 640,
            "n": 512,
            "cond": 0,
            "declared_seed": DECLARED_SEED,
            "case": "rankdef",
        },
        "environment_start": start,
        "gate_ms": GATE_MS,
        "warm_checker": warm_checker,
        "parent_timing": timing(lambda: sub.custom_kernel(data)),
        "nested": nested_profile(data),
        "kernel_profile": kernel_profile(data),
        "perfect_deletion": deletion_bounds(data),
        "historical_closures": {
            "direct192": "E845 regressed the parent by 3.285 ms",
            "root_child_sign": "current corrected-quintic schedules already passed their route audits",
        },
        "submission_modified": False,
    }
    result["gate_passes"] = {
        mode: row["timing"]["paired_saving_median_ms"] >= GATE_MS
        for mode, row in result["perfect_deletion"]["bounds"].items()
    }
    result["environment_finish"] = environment("finish")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"source={EXPECTED_HASH}",
        f"device={start['name']} uuid={start['uuid']} sm={start['sm_count']}",
        f"parent_median={result['parent_timing']['median_ms']:.6f}ms",
    ]
    for mode, row in result["perfect_deletion"]["bounds"].items():
        timing_row = row["timing"]
        lines.append(
            f"{mode} saving={timing_row['paired_saving_median_ms']:.6f}ms "
            f"wins={timing_row['positive_pairs']}/{PAIRS} "
            f"checker={row['checker'][0]} gate={result['gate_passes'][mode]}"
        )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
