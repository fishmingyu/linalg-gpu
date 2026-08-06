"""E856 source-locked dense512 stage and perfect-deletion hard bounds.

The harness imports only the read-only d7692a21 copy in /tmp.  It profiles the
scored b640/n512/cond2 row on physical GPU3's default queue and never edits the
production source.
"""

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
SOURCE = Path("/tmp/e856_d7692a21/submission.py")
EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e856_dense512_hard_profile_d7692a21.json"
LOG = ROOT / "results/e856_dense512_hard_profile_d7692a21.log"
DECLARED_SEED = 1029
GATE_MS = 0.25
PAIRS = 8


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_submission():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError(f"source-lock mismatch: {digest(SOURCE)}")
    mode = SOURCE.stat().st_mode
    if mode & 0o222:
        raise RuntimeError("E856 source-lock copy must be read-only")
    spec = importlib.util.spec_from_file_location("e856_submission", SOURCE)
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
    "_e083_dense512",
    "_e083_dense512_impl",
    "normalize_columns_",
    "mixed_qr_active",
    "_e083_split320",
    "_e083_split320_impl",
    "_e188_fused_n320_lanczos3",
    "_shift_scale_symmetric_half",
    "_quintic_sign_corrected_step",
    "_e483_half_sign_projector",
    "_e083_potrf160",
    "_e106_trsm160_half2",
    "_e083_trsm160",
    "_rankdef_householder_complement",
    "_e107_eigh160",
    "_tensor_wy_backtransform_saved_",
    "_e159_dense512_merge",
    "_e083_finite_rows",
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


def make_data():
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(DECLARED_SEED),
        "dense",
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
def nested_profile(data: torch.Tensor):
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

        setattr(sub, name, wrapped)

    factory_name = "_e083_checkpoint_orthogonalizer160"
    original_factory = getattr(sub, factory_name)
    originals[factory_name] = original_factory

    def factory(*args, **kwargs):
        function = original_factory(*args, **kwargs)
        counter = {"value": 0}

        def wrapped(matrix):
            index = counter["value"]
            counter["value"] += 1
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = function(matrix)
            end.record()
            records.append(
                (
                    sequence["value"],
                    depth["value"],
                    f"cqr160_checkpoint_{index}",
                    list(matrix.shape),
                    begin,
                    end,
                )
            )
            sequence["value"] += 1
            return output

        return wrapped

    setattr(sub, factory_name, factory)
    total_begin = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    try:
        total_begin.record()
        output = sub.custom_kernel(data)
        total_end.record()
        total_end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    calls = [
        {
            "sequence": seq,
            "depth": local_depth,
            "name": name,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for seq, local_depth, name, shape, begin, end in sorted(records)
    ]
    return {
        "total_ms": float(total_begin.elapsed_time(total_end)),
        "checker": list(check_implementation(data, output)),
        "calls": calls,
    }


@torch.no_grad()
def kernel_profile(data: torch.Tensor):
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
            "count": count,
            "device_time_ms": microseconds / 1000.0,
            "mean_device_us": microseconds / count,
        }
        for name, (count, microseconds) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {
        "checker": list(check_implementation(data, output)),
        "top_cuda": rows[:160],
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


def build_split_variant(name, cached, mode):
    source = inspect.getsource(sub._e083_split320_impl)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("split320 recursive anchor changed")
    source = source.replace("_e083_split320_impl", name)
    namespace = dict(sub.__dict__)
    if mode == "sign":
        begin = source.index("    sign = _shift_scale_symmetric_half")
        end = source.index("    rows = torch.arange", begin)
        source = (
            source[:begin]
            + "    low_projector = _E856_CACHED_PROJECTOR\n\n"
            + source[end:]
        )
        namespace["_E856_CACHED_PROJECTOR"] = cached["projector"][0]
    elif mode == "inner_newton":
        block = """    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(
        vectors, vectors, gram, beta=1.5, alpha=-0.5
    )
"""
        if source.count(block) != 1:
            raise RuntimeError("inner Newton anchor changed")
        source = source.replace(
            block, "    vectors = _E856_CACHED_INNER_NEWTON\n", 1
        )
        namespace["_E856_CACHED_INNER_NEWTON"] = cached["inner_newton"][0]
    elif mode == "inner_finite":
        begin = source.index("    if skip_first_checkpoint:")
        end = source.index("    return vectors, values", begin)
        source = source[:begin] + source[end:]
    else:
        raise ValueError(mode)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


def build_dense_variant(name, cached, mode):
    source = inspect.getsource(sub._e083_dense512_impl)
    source = source.replace("def _e083_dense512_impl(", f"def {name}(", 1)
    block = """        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
"""
    if source.count(block) != 1:
        raise RuntimeError("outer Newton anchor changed")
    namespace = dict(sub.__dict__)
    if mode == "outer_newton":
        source = source.replace(
            block, "        vectors = _E856_CACHED_FINAL_VECTORS\n", 1
        )
        namespace["_E856_CACHED_FINAL_VECTORS"] = cached["dense"][0][0]
    else:
        raise ValueError(mode)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


@torch.no_grad()
def deletion_bounds(data: torch.Tensor):
    names = {
        "route": "_e154_fused_n512_route",
        "qr": "mixed_qr_active",
        "split": "_e083_split320",
        "lanczos": "_e188_fused_n320_lanczos3",
        "quintic": "_quintic_sign_corrected_step",
        "projector": "_e483_half_sign_projector",
        "complement": "_rankdef_householder_complement",
        "child": "_e107_eigh160",
        "replay": "_tensor_wy_backtransform_saved_",
        "inner_newton": "_e160_gather_columns320",
        "merge": "_e159_dense512_merge",
        "finite": "_e083_finite_rows",
        "dense": "_e083_dense512_impl",
    }
    originals = {key: getattr(sub, name) for key, name in names.items()}
    original_factory = sub._e083_checkpoint_orthogonalizer160
    original_dense_entry = sub._e083_dense512
    original_split_impl = sub._e083_split320_impl
    cache = {key: [] for key in names}
    cache["cqr"] = []

    def capture(key):
        original = originals[key]

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            if key == "inner_newton":
                cache[key].append(args[0])
            output = original(*args, **kwargs)
            if key != "inner_newton":
                cache[key].append(output)
            return output

        return wrapper

    for key, name in names.items():
        setattr(sub, name, capture(key))

    def capture_factory(*args, **kwargs):
        function = original_factory(*args, **kwargs)

        def wrapper(matrix):
            output = function(matrix)
            cache["cqr"].append(output)
            return output

        return wrapper

    sub._e083_checkpoint_orthogonalizer160 = capture_factory
    try:
        captured = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for key, name in names.items():
            setattr(sub, name, originals[key])
        sub._e083_checkpoint_orthogonalizer160 = original_factory
    capture_checker = list(check_implementation(data, captured))
    counts = {key: len(value) for key, value in cache.items()}
    expected = {
        "route": 1,
        "qr": 1,
        "split": 1,
        "lanczos": 1,
        "quintic": 1,
        "projector": 1,
        "complement": 1,
        "child": 1,
        "replay": 1,
        "inner_newton": 1,
        "merge": 1,
        "finite": 1,
        "dense": 1,
        "cqr": 2,
    }
    if counts != expected:
        raise RuntimeError(f"unexpected cache counts {counts}")

    sign_variant = build_split_variant(
        "_e856_split_skip_sign", cache, "sign"
    )
    inner_newton_variant = build_split_variant(
        "_e856_split_skip_inner_newton", cache, "inner_newton"
    )
    inner_finite_variant = build_split_variant(
        "_e856_split_skip_inner_finite", cache, "inner_finite"
    )
    outer_newton_variant = build_dense_variant(
        "_e856_dense_skip_outer_newton", cache, "outer_newton"
    )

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
                    or (mode == "perfect_skip_complete_qr" and key == "qr")
                    or (mode == "perfect_skip_split320" and key == "split")
                    or (mode == "perfect_skip_lanczos" and key == "lanczos")
                    or (mode == "perfect_skip_quintic" and key == "quintic")
                    or (mode == "perfect_skip_complement" and key == "complement")
                    or (mode == "perfect_skip_child160" and key == "child")
                    or (mode == "perfect_skip_child_replay" and key == "replay")
                    or (mode == "perfect_skip_merge" and key == "merge")
                    or (mode == "perfect_skip_final_finite_scan" and key == "finite")
                )
                if selected:
                    return cache[key][index]
                return original(*args, **kwargs)

            return wrapper

        for key, name in names.items():
            setattr(sub, name, make_wrapper(key))

        def cqr_factory(*args, **kwargs):
            start = int(kwargs.get("start_checkpoint", args[0] if args else 0))
            counter = {"value": 0}

            def wrapper(matrix):
                index = counter["value"]
                counter["value"] += 1
                selected = mode == "perfect_skip_all_cqr" or mode == (
                    f"perfect_skip_cqr_{index}"
                )
                if selected:
                    return cache["cqr"][index]
                exact_function = original_factory(start_checkpoint=start + index)
                return exact_function(matrix)

            return wrapper

        sub._e083_checkpoint_orthogonalizer160 = cqr_factory
        if mode == "perfect_skip_sign_schedule":
            sub._e083_split320_impl = sign_variant
        elif mode == "perfect_skip_inner_newton":
            sub._e083_split320_impl = inner_newton_variant
        elif mode == "skip_inner_finite_guard":
            sub._e083_split320_impl = inner_finite_variant
        elif mode == "perfect_skip_outer_newton":
            sub._e083_dense512_impl = outer_newton_variant
        elif mode == "skip_final_finite_guard_and_host_sync":
            sub._e083_dense512 = lambda matrix: originals["dense"](
                matrix, safe_split=False
            )
        try:
            yield
        finally:
            for key, name in names.items():
                setattr(sub, name, originals[key])
            sub._e083_checkpoint_orthogonalizer160 = original_factory
            sub._e083_split320_impl = original_split_impl
            sub._e083_dense512 = original_dense_entry

    def candidate(mode):
        with patched(mode):
            return sub.custom_kernel(data)

    modes = (
        "perfect_skip_route",
        "perfect_skip_complete_qr",
        "perfect_skip_split320",
        "perfect_skip_lanczos",
        "perfect_skip_sign_schedule",
        "perfect_skip_quintic",
        "perfect_skip_cqr_0",
        "perfect_skip_cqr_1",
        "perfect_skip_all_cqr",
        "perfect_skip_complement",
        "perfect_skip_child160",
        "perfect_skip_child_replay",
        "perfect_skip_inner_newton",
        "perfect_skip_merge",
        "perfect_skip_outer_newton",
        "perfect_skip_final_finite_scan",
        "skip_inner_finite_guard",
        "skip_final_finite_guard_and_host_sync",
    )
    bounds = {}
    baseline_output = sub.custom_kernel(data)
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


def wave_ledger(sm_count):
    def row(stage, ctas, occupancy, detail):
        capacity = sm_count * occupancy
        return {
            "stage": stage,
            "grid_ctas": ctas,
            "declared_or_conservative_ctas_per_sm": occupancy,
            "resident_cta_capacity": capacity,
            "minimum_waves": (ctas + capacity - 1) // capacity,
            "detail": detail,
        }

    return [
        row("n160 CQR POTRF, one checkpoint", 640, 4, "launch_bounds(256,4)"),
        row("n160 half2 CQR solve, one checkpoint", 640 * 16, 8, "640 matrices x 16 row tiles"),
        row("n160 FP32 CQR solve, one checkpoint", 640 * 16, 1, "conservative occupancy bound"),
        row("householder complement POTRF", 640, 4, "same owned n160 factor"),
        row("householder complement FP32 solve", 640 * 5, 1, "160 rows / 32"),
        row("child n160 reduction", 1280, 1, "1280 children x one CTA"),
        row("child n160 cluster solve", 2560, 1, "1280 cluster2 children x two CTAs"),
        row("final finite scan", 640 * 33, 1, "640 rows x ceil((512^2+512)/8192) chunks"),
    ]


@torch.no_grad()
def main():
    start = environment("start")
    data = make_data()
    warm = sub.custom_kernel(data)
    warm_checker = list(check_implementation(data, warm))
    if not warm_checker[0]:
        raise RuntimeError(warm_checker[1])
    result = {
        "experiment": "E856 source-locked dense512 hard profile",
        "source_lock": {
            "path": str(SOURCE),
            "sha256": EXPECTED_HASH,
            "read_only": True,
        },
        "input": {
            "batch": 640,
            "n": 512,
            "cond": 2,
            "declared_seed": DECLARED_SEED,
            "case": "dense",
        },
        "environment_start": start,
        "gate_ms": GATE_MS,
        "warm_checker": warm_checker,
        "parent_timing": timing(lambda: sub.custom_kernel(data)),
        "nested": nested_profile(data),
        "kernel_profile": kernel_profile(data),
        "perfect_deletion": deletion_bounds(data),
        "wave_ledger": wave_ledger(start["sm_count"]),
        "historical_closures": {
            "direct320": "E847 regressed parent by 0.982 ms",
            "resident_n160_replay": "E777 changed replay 0.908 to 3.809 ms and parent +2.899 ms",
            "inner_newton_deletion": "E693 saved 0.383 ms but failed actual and every rotation orthogonality",
            "persistent_outer_newton": "E782 DSM/tcgen feasibility lost to the library tensor path",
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
