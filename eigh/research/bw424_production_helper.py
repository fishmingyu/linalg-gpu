"""Production-shaped cuSOLVER helper for the BW424 exact-n1024 branch.

This module deliberately contains no CUDA stream API.  ``cusolverDnCreate``
therefore leaves the handle on CUDA's default stream.  That is compatible
with the single-default-queue evaluator used by this repository, but it is
not a general current-stream-transparent wrapper.

The code below is intended to be transplanted into ``submission.py`` (which
already imports ``ctypes``, ``os``, ``torch``, and ``memo``).  It avoids the
research prototype's CUDA-13.2/aarch64 absolute path and keeps one
process-lifetime handle plus a grow-only workspace per CUDA device and matrix
order.  No destructor runs during Python/CUDA teardown.
"""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache as memo

import torch


_BW424_CUSOLVER_STATUS = {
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


def _bw424_check(status: int, operation: str) -> None:
    if status:
        label = _BW424_CUSOLVER_STATUS.get(status, f"UNKNOWN_{status}")
        raise RuntimeError(f"{operation} failed: {status} {label}")


@memo(maxsize=1)
def _bw424_cusolver_library():
    """Load by ABI soname, with the PyTorch wheel layout as a fallback."""
    roots = [
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
        "/usr/local/cuda",
        "/cm/shared/apps/cuda13.0/toolkit/13.0.2",
    ]
    target = {
        "aarch64": "sbsa-linux",
        "arm64": "sbsa-linux",
        "x86_64": "x86_64-linux",
        "amd64": "x86_64-linux",
    }.get(os.uname().machine.lower())
    names: list[str] = []
    for root in roots:
        if not root:
            continue
        directories = [os.path.join(root, "lib64"), os.path.join(root, "lib")]
        if target:
            directories.insert(0, os.path.join(root, "targets", target, "lib"))
        for directory in directories:
            names.extend(
                os.path.join(directory, soname)
                for soname in ("libcusolver.so.12", "libcusolver.so")
            )
    # A bare soname is still useful on systems with an ldconfig entry.  It is
    # deliberately after toolkit paths: PyTorch may have already loaded an
    # older wheel copy with the same soname.
    names.extend(("libcusolver.so.12", "libcusolver.so"))
    package_root = os.path.abspath(
        os.path.join(os.path.dirname(torch.__file__), "..", "nvidia")
    )
    if os.path.isdir(package_root):
        for child in sorted(os.listdir(package_root)):
            library_dir = os.path.join(package_root, child, "lib")
            names.extend(
                os.path.join(library_dir, soname)
                for soname in ("libcusolver.so.12", "libcusolver.so")
            )

    errors: list[str] = []
    seen: set[str] = set()
    required = (
        "cusolverDnCreate",
        "cusolverDnCreateParams",
        "cusolverDnSetMathMode",
        "cusolverDnXsyevBatched_bufferSize",
        "cusolverDnXsyevBatched",
    )
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        try:
            library = ctypes.CDLL(name)
            for symbol in required:
                getattr(library, symbol)
            return library
        except (OSError, AttributeError) as error:
            errors.append(f"{name}: {error}")
    raise RuntimeError("could not load compatible cuSOLVER: " + "; ".join(errors))


def _bw424_bind(library) -> None:
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    integer64 = ctypes.c_longlong
    size = ctypes.c_size_t
    signatures = {
        "cusolverDnCreate": ([ctypes.POINTER(pointer)], integer),
        "cusolverDnCreateParams": ([ctypes.POINTER(pointer)], integer),
        "cusolverDnSetMathMode": ([pointer, integer], integer),
        "cusolverDnXsyevBatched_bufferSize": (
            [
                pointer,
                pointer,
                integer,
                integer,
                integer64,
                integer,
                pointer,
                integer64,
                integer,
                pointer,
                integer,
                ctypes.POINTER(size),
                ctypes.POINTER(size),
                integer64,
            ],
            integer,
        ),
        "cusolverDnXsyevBatched": (
            [
                pointer,
                pointer,
                integer,
                integer,
                integer64,
                integer,
                pointer,
                integer64,
                integer,
                pointer,
                integer,
                pointer,
                size,
                pointer,
                size,
                pointer,
                integer64,
            ],
            integer,
        ),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = result


class _BW424Xsyev:
    """One default-stream handle with grow-only reusable output/workspace."""

    def __init__(self, device: torch.device, n: int):
        self.device = device
        self.n = n
        self.library = _bw424_cusolver_library()
        _bw424_bind(self.library)
        self.handle = ctypes.c_void_p()
        self.params = ctypes.c_void_p()
        _bw424_check(
            self.library.cusolverDnCreate(ctypes.byref(self.handle)),
            "cusolverDnCreate",
        )
        _bw424_check(
            self.library.cusolverDnCreateParams(ctypes.byref(self.params)),
            "cusolverDnCreateParams",
        )
        # CUSOLVER_FP32_EMULATED_BF16X9_MATH = 2.
        _bw424_check(
            self.library.cusolverDnSetMathMode(self.handle, 2),
            "cusolverDnSetMathMode(BF16x9)",
        )
        # A newly created params object selects CUSOLVER_ALG_0 by default.
        # Do not call SetAdvOptions: the CUDA-13.0 wheel exports that symbol
        # but rejects SYEVBATCHED, while CUDA-13.2 accepts the redundant call.
        self.capacity = 0
        self.values: torch.Tensor | None = None
        self.info: torch.Tensor | None = None
        self.workspace: torch.Tensor | None = None
        self.workspace_bytes = 0
        self.host_workspace = None
        self.host_workspace_bytes = 0
        self._requirements: dict[int, tuple[int, int]] = {}

    def _query_requirements(self, matrix: torch.Tensor, batch: int) -> tuple[int, int]:
        cached = self._requirements.get(batch)
        if cached is not None:
            return cached
        assert self.values is not None
        device_bytes = ctypes.c_size_t()
        host_bytes = ctypes.c_size_t()
        _bw424_check(
            self.library.cusolverDnXsyevBatched_bufferSize(
                self.handle,
                self.params,
                1,  # CUSOLVER_EIG_MODE_VECTOR
                0,  # CUBLAS_FILL_MODE_LOWER
                self.n,
                0,  # CUDA_R_32F A
                ctypes.c_void_p(matrix.data_ptr()),
                self.n,
                0,  # CUDA_R_32F W
                ctypes.c_void_p(self.values.data_ptr()),
                0,  # CUDA_R_32F compute
                ctypes.byref(device_bytes),
                ctypes.byref(host_bytes),
                batch,
            ),
            "cusolverDnXsyevBatched_bufferSize",
        )
        requirement = (device_bytes.value, host_bytes.value)
        self._requirements[batch] = requirement
        return requirement

    def _reserve(self, matrix: torch.Tensor, batch: int) -> None:
        if batch > self.capacity:
            self.values = torch.empty(
                (batch, self.n), device=self.device, dtype=torch.float32
            )
            self.info = torch.empty(
                (batch,), device=self.device, dtype=torch.int32
            )
            self.capacity = batch
        device_bytes, host_bytes = self._query_requirements(matrix, batch)
        if device_bytes > self.workspace_bytes:
            self.workspace = torch.empty(
                (max(1, device_bytes),),
                device=self.device,
                dtype=torch.uint8,
            )
            self.workspace_bytes = device_bytes
        if host_bytes > self.host_workspace_bytes:
            self.host_workspace = ctypes.create_string_buffer(host_bytes)
            self.host_workspace_bytes = host_bytes

    def __call__(self, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            matrix.device != self.device
            or matrix.dtype is not torch.float32
            or not matrix.is_contiguous()
            or matrix.ndim != 3
            or matrix.shape[1:] != (self.n, self.n)
        ):
            raise ValueError("expected matching contiguous CUDA FP32 square batch")
        batch = matrix.shape[0]
        if batch <= 0:
            raise ValueError("empty batch is not supported")
        self._reserve(matrix, batch)
        assert self.values is not None
        assert self.info is not None
        assert self.workspace is not None
        host_pointer = (
            ctypes.cast(self.host_workspace, ctypes.c_void_p)
            if self.host_workspace is not None
            else ctypes.c_void_p()
        )
        _bw424_check(
            self.library.cusolverDnXsyevBatched(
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
                batch,
            ),
            "cusolverDnXsyevBatched",
        )
        # Column-major cuSOLVER output viewed in row-major storage is Q.T.
        return matrix.mT, self.values[:batch]


_BW424_XSYEV_CACHE: dict[tuple[int, int], _BW424Xsyev] = {}


def _bw424_xsyev_batched_inplace(
    matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run on legacy default stream 0; the caller owns the overwritten input."""
    if not matrix.is_cuda:
        raise ValueError("expected CUDA matrix")
    device_index = matrix.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    key = (device_index, matrix.shape[-1])
    solver = _BW424_XSYEV_CACHE.get(key)
    if solver is None:
        # A handle is tied to the CUDA device current at creation time.
        with torch.cuda.device(device_index):
            solver = _BW424Xsyev(matrix.device, matrix.shape[-1])
        _BW424_XSYEV_CACHE[key] = solver
    return solver(matrix)


__all__ = ["_bw424_xsyev_batched_inplace"]
