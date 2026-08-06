"""B200 CTA/resource sweep for the shared n256 POTRF backend.

Only the number of independent WMMA owner warps and the launch bound change.
Panel order, TF32x3 update association, packed factor layout, and every caller
remain identical to production.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


CONFIGS = ((8, 256), (10, 320), (12, 384), (14, 448),
           (16, 512), (18, 576), (19, 608))


def shared_bytes(warps: int) -> int:
    return (256 * 257 // 2 + 8 + warps * 5 * 256) * 4


@functools.cache
def candidate_kernel(warps: int, launch_bound: int):
    name = f"bw443_potrf256_w{warps}_lb{launch_bound}"
    source = (
        sub._E084_POTRF256_SOURCE
        .replace("constexpr int WARPS = 16;",
                 f"constexpr int WARPS = {warps};")
        .replace("__launch_bounds__(1024, 1)",
                 f"__launch_bounds__({launch_bound}, 1)")
        .replace("potrf256_strided_tf32x3_w16", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


class Adapter:
    def __init__(self, warps: int, launch_bound: int):
        self.warps = warps
        self.launch_bound = launch_bound

    def launch(self, grid, block, args, shared_mem=0):
        candidate_kernel(self.warps, self.launch_bound).launch(
            grid,
            (self.warps * 32, 1, 1),
            args,
            shared_mem=shared_bytes(self.warps),
        )


@contextlib.contextmanager
def patched(warps: int, launch_bound: int):
    original = sub._e084_cholesky_kernel
    adapter = Adapter(warps, launch_bound)

    def getter(name: str):
        if name == "potrf256_strided_tf32x3_w16":
            return adapter
        return original(name)

    sub._e084_cholesky_kernel = getter
    try:
        yield
    finally:
        sub._e084_cholesky_kernel = original


def resource_audit(kernel, warps: int, launch_bound: int) -> dict[str, object]:
    result: dict[str, object] = {
        "warps": warps,
        "threads": warps * 32,
        "launch_bound": launch_bound,
        "dynamic_shared_bytes": shared_bytes(warps),
        "shared_ctas_per_sm_upper_bound": 233472 // shared_bytes(warps),
        "thread_ctas_per_sm_upper_bound": 2048 // (warps * 32),
    }
    try:
        library = sub._fast_ctypes_driver()
        library.cuFuncGetAttribute.restype = ctypes.c_int
        library.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p
        ]
        for key, attribute in (
            ("max_threads_per_block", 0),
            ("static_shared_bytes", 1),
            ("local_bytes_per_thread", 3),
            ("registers_per_thread", 4),
        ):
            value = ctypes.c_int()
            error = library.cuFuncGetAttribute(
                ctypes.byref(value), attribute, kernel._func
            )
            result[key] = int(value.value) if error == 0 else None
    except Exception as error:
        result["attribute_error"] = repr(error)
    return result


def paired(a, b, pairs: int) -> dict[str, object]:
    for _ in range(3):
        a(); b()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate", "production"
        )
        for label in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
            begin.record(); (a if label == "production" else b)()
            end.record(); end.synchronize()
            samples[label].append(begin.elapsed_time(end))
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    deltas = [y - x for x, y in zip(
        samples["production"], samples["candidate"]
    )]
    return {
        "samples_ms": samples,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "delta_ms": candidate - production,
        "median_paired_delta_ms": statistics.median(deltas),
        "speedup": production / candidate,
        "faster_pairs": sum(y < x for x, y in zip(
            samples["production"], samples["candidate"])),
        "pairs": pairs,
    }


@torch.no_grad()
def capture_cqr_inputs(data: torch.Tensor):
    original512 = sub._e084_cholesky_orthonormalize512
    original256 = sub._e084_cholesky_orthonormalize256
    captures: dict[str, torch.Tensor] = {}

    def wrapper512(matrix: torch.Tensor, **kwargs):
        if "root512" not in captures:
            captures["root512"] = matrix.clone()
        return original512(matrix, **kwargs)

    def wrapper256(matrix: torch.Tensor, **kwargs):
        if "child256" not in captures:
            captures["child256"] = matrix.clone()
        return original256(matrix, **kwargs)

    sub._e084_cholesky_orthonormalize512 = wrapper512
    sub._e084_cholesky_orthonormalize256 = wrapper256
    try:
        output = sub._dense_1024_specialized(data)
        torch.cuda.synchronize()
    finally:
        sub._e084_cholesky_orthonormalize512 = original512
        sub._e084_cholesky_orthonormalize256 = original256
    return captures, output


@torch.no_grad()
def main() -> None:
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(75342)
    )
    captures, baseline_output = capture_cqr_inputs(data)
    root = captures["root512"]
    child = captures["child256"]
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    root_gram = root.mT @ root
    torch.set_float32_matmul_precision(old_precision)
    root_scale = root_gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)

    def potrf(candidate=None):
        if candidate is None:
            return sub._e084_potrf256_strided(
                root_gram, root_scale, leading_dimension=512,
                row_offset=0, column_offset=0, ridge=1.0e-6,
            )
        with patched(*candidate):
            return potrf()

    def factor(candidate=None):
        if candidate is None:
            return sub._e084_factor512(root_gram, 1.0e-6)
        with patched(*candidate):
            return factor()

    def cqr512(candidate=None):
        if candidate is None:
            return sub._e084_cholesky_orthonormalize512(
                root, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
                gram_precision="highest",
            )
        with patched(*candidate):
            return cqr512()

    def cqr256(candidate=None):
        if candidate is None:
            return sub._e084_cholesky_orthonormalize256(
                child, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
                gram_precision="highest",
            )
        with patched(*candidate):
            return cqr256()

    reference = potrf()
    records: dict[str, object] = {}
    for config in CONFIGS:
        warps, launch_bound = config
        try:
            output = potrf(config)
            torch.cuda.synchronize()
            numerical = {
                "amax_vs_production": float((output - reference).abs().amax()),
                "finite": bool(torch.isfinite(output).all()),
            }
            record = {
                "resources": resource_audit(
                    candidate_kernel(*config), warps, launch_bound
                ),
                "numerical": numerical,
                "potrf": paired(lambda: potrf(), lambda: potrf(config), 12),
                "factor512": paired(
                    lambda: factor(), lambda: factor(config), 10
                ),
                "cqr512": paired(
                    lambda: cqr512(), lambda: cqr512(config), 8
                ),
                "cqr256": paired(
                    lambda: cqr256(), lambda: cqr256(config), 8
                ),
            }
        except Exception as error:
            record = {"error": f"{type(error).__name__}: {error}"}
            torch.cuda.synchronize()
        records[f"w{warps}_lb{launch_bound}"] = record
        print(f"config={config} {record}", flush=True)

    valid = [
        (name, record) for name, record in records.items()
        if "error" not in record and record["numerical"]["finite"]
        and record["numerical"]["amax_vs_production"] == 0.0
    ]
    for _, record in valid:
        root_delta = float(record["cqr512"]["median_paired_delta_ms"])
        child_delta = float(record["cqr256"]["median_paired_delta_ms"])
        record["predicted_dense1024_delta_ms"] = 3 * root_delta + 2 * child_delta
    winner = min(
        valid,
        key=lambda item: float(item[1]["predicted_dense1024_delta_ms"]),
        default=None,
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "baseline_checker": check_implementation(data, baseline_output),
        "capture_shapes": {key: list(value.shape) for key, value in captures.items()},
        "production": {
            "threads": 512,
            "warps": 16,
            "launch_bound": 1024,
            "dynamic_shared_bytes": sub._E084_POTRF256_SHARED,
        },
        "configs": records,
        "parent_gate": "predicted saving >= 0.12 ms (0.5% of 24 ms)",
    }
    if winner is None:
        result["decision"] = "kill: no bit-exact candidate"
    else:
        winner_name, winner_record = winner
        predicted = -float(winner_record["predicted_dense1024_delta_ms"])
        result["winner"] = winner_name
        result["predicted_saving_ms"] = predicted
        if predicted < 0.12:
            result["decision"] = "kill: predicted parent saving below 0.5%"
        else:
            warps = int(winner_name.split("_")[0][1:])
            launch_bound = int(winner_name.split("lb")[1])
            def parent(candidate: bool):
                if not candidate:
                    return sub.custom_kernel(data)
                with patched(warps, launch_bound):
                    return sub.custom_kernel(data)
            candidate_output = parent(True)
            result["parent_correctness"] = check_implementation(
                data, candidate_output
            )
            if result["parent_correctness"][0]:
                result["parent"] = paired(
                    lambda: parent(False), lambda: parent(True), 12
                )
                result["decision"] = "parent A/B complete"
            else:
                result["decision"] = "kill: parent correctness"
            print("parent", result.get("parent"),
                  result["parent_correctness"], flush=True)
    path = Path("results/bw443_dense1024_potrf_resource_sweep.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
