"""cuSOLVER exact-n1024 replacement on the default CUDA stream.

CUDA 13.2 exposes the Blackwell-optimized generic 64-bit
``cusolverDnXsyevBatched`` API.  This script compares ALG_0 and ALG_1 on the
actual mixed1024 exact35 partition, using FP32 A/W/compute, lower storage and
eigenvectors.  A single handle, params object, W/info allocation, and device
workspace are reused across timed calls.  The input copy is included because
cuSOLVER overwrites A.

The handle is explicitly bound to PyTorch's current stream, and the script
asserts that this is the default stream.  It never creates a CUDA stream.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)

CUSOLVER_STATUS = {
    0: "SUCCESS",
    1: "NOT_INITIALIZED",
    2: "ALLOC_FAILED",
    3: "INVALID_VALUE",
    4: "ARCH_MISMATCH",
    5: "MAPPING_ERROR",
    6: "EXECUTION_FAILED",
    7: "INTERNAL_ERROR",
    8: "MATRIX_TYPE_NOT_SUPPORTED",
    9: "NOT_SUPPORTED",
}


class CuSolverXsyevBatched:
    """Minimal ctypes binding for FP32 XsyevBatched."""

    def __init__(self, stream: int):
        path = "/usr/local/cuda-13.2/targets/sbsa-linux/lib/libcusolver.so.12"
        self.lib = ctypes.CDLL(path)
        self.path = path
        self._bind()
        self.handle = ctypes.c_void_p()
        self.params = ctypes.c_void_p()
        self._check(
            self.lib.cusolverDnCreate(ctypes.byref(self.handle)),
            "cusolverDnCreate",
        )
        self._check(
            self.lib.cusolverDnCreateParams(ctypes.byref(self.params)),
            "cusolverDnCreateParams",
        )
        self._check(
            self.lib.cusolverDnSetStream(
                self.handle, ctypes.c_void_p(stream)
            ),
            "cusolverDnSetStream",
        )
        actual_stream = ctypes.c_void_p()
        self._check(
            self.lib.cusolverDnGetStream(
                self.handle, ctypes.byref(actual_stream)
            ),
            "cusolverDnGetStream",
        )
        self.bound_stream = int(actual_stream.value or 0)
        mode = ctypes.c_int()
        self._check(
            self.lib.cusolverDnGetMathMode(
                self.handle, ctypes.byref(mode)
            ),
            "cusolverDnGetMathMode",
        )
        self.math_mode = mode.value
        self.algo = 0
        self.batch = 0
        self.n = 0
        self.workspace = None
        self.host_workspace = None
        self.values = None
        self.info = None
        self.workspace_bytes = 0
        self.host_workspace_bytes = 0

    def _bind(self):
        p = ctypes.c_void_p
        i = ctypes.c_int
        i64 = ctypes.c_longlong
        size = ctypes.c_size_t
        specs = {
            "cusolverDnCreate": ([ctypes.POINTER(p)], i),
            "cusolverDnDestroy": ([p], i),
            "cusolverDnCreateParams": ([ctypes.POINTER(p)], i),
            "cusolverDnDestroyParams": ([p], i),
            "cusolverDnSetStream": ([p, p], i),
            "cusolverDnGetStream": ([p, ctypes.POINTER(p)], i),
            "cusolverDnSetMathMode": ([p, i], i),
            "cusolverDnGetMathMode": ([p, ctypes.POINTER(i)], i),
            "cusolverDnSetAdvOptions": ([p, i, i], i),
            "cusolverDnXsyevBatched_bufferSize": (
                [
                    p,
                    p,
                    i,
                    i,
                    i64,
                    i,
                    p,
                    i64,
                    i,
                    p,
                    i,
                    ctypes.POINTER(size),
                    ctypes.POINTER(size),
                    i64,
                ],
                i,
            ),
            "cusolverDnXsyevBatched": (
                [
                    p,
                    p,
                    i,
                    i,
                    i64,
                    i,
                    p,
                    i64,
                    i,
                    p,
                    i,
                    p,
                    size,
                    p,
                    size,
                    p,
                    i64,
                ],
                i,
            ),
        }
        for name, (arguments, result) in specs.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = result

    def _check(self, status: int, operation: str):
        if status != 0:
            label = CUSOLVER_STATUS.get(status, f"UNKNOWN_{status}")
            raise RuntimeError(f"{operation} failed: {status} {label}")

    def select_algo(self, algo: int):
        # CUSOLVERDN_SYEVBATCHED=2.
        self._check(
            self.lib.cusolverDnSetAdvOptions(self.params, 2, algo),
            f"cusolverDnSetAdvOptions(ALG_{algo})",
        )
        self.algo = algo

    def set_math_mode(self, mode: int):
        self._check(
            self.lib.cusolverDnSetMathMode(self.handle, mode),
            f"cusolverDnSetMathMode({mode})",
        )
        current = ctypes.c_int()
        self._check(
            self.lib.cusolverDnGetMathMode(
                self.handle, ctypes.byref(current)
            ),
            "cusolverDnGetMathMode",
        )
        self.math_mode = current.value

    def prepare(self, matrix: torch.Tensor, algo: int):
        if (
            matrix.dtype is not torch.float32
            or not matrix.is_cuda
            or not matrix.is_contiguous()
            or matrix.shape[-1] != matrix.shape[-2]
        ):
            raise ValueError("expected contiguous CUDA FP32 square batch")
        self.select_algo(algo)
        self.batch, self.n, _ = matrix.shape
        self.values = torch.empty(
            (self.batch, self.n), device=matrix.device, dtype=torch.float32
        )
        self.info = torch.empty(
            (self.batch,), device=matrix.device, dtype=torch.int32
        )
        device_bytes = ctypes.c_size_t()
        host_bytes = ctypes.c_size_t()
        self._check(
            self.lib.cusolverDnXsyevBatched_bufferSize(
                self.handle,
                self.params,
                1,  # CUSOLVER_EIG_MODE_VECTOR
                0,  # CUBLAS_FILL_MODE_LOWER
                self.n,
                0,  # CUDA_R_32F
                ctypes.c_void_p(matrix.data_ptr()),
                self.n,
                0,  # CUDA_R_32F W
                ctypes.c_void_p(self.values.data_ptr()),
                0,  # CUDA_R_32F compute
                ctypes.byref(device_bytes),
                ctypes.byref(host_bytes),
                self.batch,
            ),
            f"cusolverDnXsyevBatched_bufferSize ALG_{algo}",
        )
        self.workspace_bytes = device_bytes.value
        self.host_workspace_bytes = host_bytes.value
        self.workspace = torch.empty(
            (max(1, self.workspace_bytes),),
            device=matrix.device,
            dtype=torch.uint8,
        )
        self.host_workspace = (
            ctypes.create_string_buffer(self.host_workspace_bytes)
            if self.host_workspace_bytes
            else None
        )
        return {
            "device_workspace_bytes": self.workspace_bytes,
            "host_workspace_bytes": self.host_workspace_bytes,
        }

    def run_inplace(self, matrix: torch.Tensor):
        if matrix.shape != (self.batch, self.n, self.n):
            raise ValueError("prepared batch/shape mismatch")
        host_pointer = (
            ctypes.cast(self.host_workspace, ctypes.c_void_p)
            if self.host_workspace is not None
            else ctypes.c_void_p()
        )
        status = self.lib.cusolverDnXsyevBatched(
            self.handle,
            self.params,
            1,
            0,
            self.n,
            0,
            ctypes.c_void_p(matrix.data_ptr()),
            self.n,
            0,
            ctypes.c_void_p(self.values.data_ptr()),
            0,
            ctypes.c_void_p(self.workspace.data_ptr()),
            self.workspace_bytes,
            host_pointer,
            self.host_workspace_bytes,
            ctypes.c_void_p(self.info.data_ptr()),
            self.batch,
        )
        self._check(status, f"cusolverDnXsyevBatched ALG_{self.algo}")
        # cuSOLVER writes column-major eigenvectors.  The same storage viewed
        # as a PyTorch row-major tensor is Q.T.
        return matrix.mT, self.values

    def close(self):
        if self.params:
            self.lib.cusolverDnDestroyParams(self.params)
            self.params = ctypes.c_void_p()
        if self.handle:
            self.lib.cusolverDnDestroy(self.handle)
            self.handle = ctypes.c_void_p()


def timed(
    function: Callable[[], Any], *, repeats: int, cold_l2: bool = True
) -> tuple[float, list[float], Any]:
    output = None
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        if cold_l2:
            clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def current_masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    exact = ~(dense | repeated)
    return dense, repeated, exact, stats


def system_eigh(matrix: torch.Tensor):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


def paired_parent_ab(
    data: torch.Tensor,
    solver: CuSolverXsyevBatched,
    repeats: int,
) -> dict[str, Any]:
    original = sub._mixed_1024_repeated_partitioned

    @torch.no_grad()
    def candidate_partition(
        local_data: torch.Tensor,
        repeated: torch.Tensor,
        stats: torch.Tensor,
    ):
        trace = stats[:, 0]
        frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
        dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
        ratio = trace / frobenius_squared.sqrt()
        dense = (
            (dynamic > 1.0e3)
            & (dynamic < 1.0e6)
            & (ratio.abs() < 0.5)
        )
        repeated = repeated & ~dense
        exact = ~(dense | repeated)
        vectors = torch.empty_like(local_data)
        values = torch.empty(local_data.shape[:-1], device=local_data.device)
        if bool(dense.any().item()):
            q, l = sub._dense_1024_specialized(
                local_data[dense].contiguous(), low_precision_sign=True
            )
            vectors[dense], values[dense] = q, l
        if bool(repeated.any().item()):
            repeated_data = local_data[repeated].contiguous()
            q, l = sub.mixed_repeated_krylov_eigh(
                repeated_data, seed_width=112
            )
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            eye = torch.eye(1024, device=local_data.device).expand(
                repeated_data.shape[0], -1, -1
            )
            q = 0.5 * q @ (3.0 * eye - q.mT @ q)
            torch.set_float32_matmul_precision(previous)
            vectors[repeated], values[repeated] = q, l
        if bool(exact.any().item()):
            exact_data = local_data[exact].contiguous()
            q, l = solver.run_inplace(exact_data)
            vectors[exact], values[exact] = q, l
        return vectors, values

    def run(candidate: bool):
        sub._mixed_1024_repeated_partitioned = (
            candidate_partition if candidate else original
        )
        try:
            return sub.custom_kernel(data)
        finally:
            sub._mixed_1024_repeated_partitioned = original

    for _ in range(2):
        run(False)
        run(True)
    torch.cuda.synchronize()
    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    baseline_output = None
    candidate_output = None
    for repeat in range(repeats):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        for candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run(candidate)
            end.record()
            end.synchronize()
            sample = begin.elapsed_time(end)
            if candidate:
                candidate_samples.append(sample)
                candidate_output = output
            else:
                baseline_samples.append(sample)
                baseline_output = output
    return {
        "baseline_ms": statistics.median(baseline_samples),
        "baseline_samples_ms": baseline_samples,
        "candidate_ms": statistics.median(candidate_samples),
        "candidate_samples_ms": candidate_samples,
        "q_amax_diff": (
            candidate_output[0] - baseline_output[0]
        ).abs().amax().item(),
        "checker": check_implementation(data, candidate_output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--json-out", type=Path,
        default=Path("results/bw419_cusolver_syevj1024.json"),
    )
    args = parser.parse_args()
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError(
            f"BW419 requires default stream, got {current_stream} != {default_stream}"
        )

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    dense, repeated, exact, _ = current_masks(data)
    matrix = data[exact].contiguous()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "counts": {
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "exact": int(exact.sum()),
        },
        "stream": {
            "current": current_stream,
            "default": default_stream,
            "secondary_stream_created": False,
        },
        "api": "cusolverDnXsyevBatched CUDA_R_32F",
    }
    baseline_ms, baseline_samples, baseline_output = timed(
        lambda: system_eigh(matrix), repeats=args.repeats
    )
    result["torch_baseline"] = {
        "median_ms": baseline_ms,
        "samples_ms": baseline_samples,
        "checker": check_implementation(matrix, baseline_output),
    }
    print(f"baseline={result['torch_baseline']}", flush=True)

    solver = CuSolverXsyevBatched(current_stream)
    result["library"] = {
        "path": solver.path,
        "bound_stream": solver.bound_stream,
        "default_math_mode": solver.math_mode,
        "math_mode_names": {
            "1": "CUSOLVER_DEFAULT_MATH",
            "2": "CUSOLVER_FP32_EMULATED_BF16X9_MATH",
        },
    }
    candidates: list[tuple[str, float, int, int]] = []
    try:
        for algo in (0, 1):
            workspace = solver.prepare(matrix, algo)
            scratch = torch.empty_like(matrix)

            def call():
                scratch.copy_(matrix)
                return solver.run_inplace(scratch)

            try:
                median, samples, output = timed(
                    call, repeats=args.repeats
                )
                torch.cuda.synchronize()
                info = solver.info.cpu().tolist()
                checker = check_implementation(matrix, output)
                row = {
                    "status": "ok",
                    "math_mode": solver.math_mode,
                    **workspace,
                    "median_ms": median,
                    "samples_ms": samples,
                    "info": info,
                    "info_all_zero": all(value == 0 for value in info),
                    "checker": checker,
                }
                if checker[0] and row["info_all_zero"]:
                    candidates.append(
                        (f"default_alg{algo}", median, algo, solver.math_mode)
                    )
            except Exception as error:
                row = {
                    "status": "error",
                    **workspace,
                    "error": repr(error),
                }
            result[f"default_alg{algo}"] = row
            print(f"default ALG_{algo}: {row}", flush=True)

        # Audit the Blackwell FP32 emulation mode only if default math has not
        # already crossed the 55 ms promotion gate.  Use the faster valid
        # default algorithm, preserving a bounded experiment count.
        best_default = min(candidates, key=lambda item: item[1]) if candidates else None
        if best_default is None or best_default[1] >= 55.0:
            emulated_algo = best_default[2] if best_default else 0
            solver.set_math_mode(2)
            workspace = solver.prepare(matrix, emulated_algo)
            scratch = torch.empty_like(matrix)

            def call_emulated():
                scratch.copy_(matrix)
                return solver.run_inplace(scratch)

            try:
                median, samples, output = timed(
                    call_emulated, repeats=args.repeats
                )
                torch.cuda.synchronize()
                info = solver.info.cpu().tolist()
                checker = check_implementation(matrix, output)
                row = {
                    "status": "ok",
                    "algo": emulated_algo,
                    "math_mode": solver.math_mode,
                    **workspace,
                    "median_ms": median,
                    "samples_ms": samples,
                    "info": info,
                    "info_all_zero": all(value == 0 for value in info),
                    "checker": checker,
                }
                if checker[0] and row["info_all_zero"]:
                    candidates.append(
                        ("emulated", median, emulated_algo, solver.math_mode)
                    )
            except Exception as error:
                row = {
                    "status": "error",
                    "algo": emulated_algo,
                    "math_mode": solver.math_mode,
                    **workspace,
                    "error": repr(error),
                }
            result["emulated_bf16x9"] = row
            print(f"emulated: {row}", flush=True)

        best = min(candidates, key=lambda item: item[1]) if candidates else None
        result["decision"] = {
            "valid_candidates": candidates,
            "best": best,
            "promotion_gate_ms": 55.0,
            "promote": bool(best and best[1] < 55.0),
        }
        if best and best[1] < 55.0:
            _, _, algo, math_mode = best
            solver.set_math_mode(math_mode)
            solver.prepare(matrix, algo)
            result["parent_ab"] = paired_parent_ab(
                data, solver, args.repeats
            )
            print(f"parent={result['parent_ab']}", flush=True)
        else:
            result["parent_skipped"] = (
                "no correct XsyevBatched candidate below 55 ms"
            )
    finally:
        solver.close()

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
