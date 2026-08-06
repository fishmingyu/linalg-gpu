# Submission source part 00: Runtime, NVRTC bindings, CUDA launcher, and base linear-algebra helpers.
# Concatenated in lexical order by scripts/build_submission.py.

from __future__ import annotations
import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda
import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache as memo
from task import input_t, output_t


_CERT_REASON_NONFINITE = 1
_CERT_REASON_ORDERING = 2
_CERT_REASON_NORM = 4
_CERT_REASON_ORTHOGONALITY = 8
_CERT_REASON_EIGEN_RESIDUAL = 16
_CERT_REASON_SPLIT_BOUNDARY = 32
_CERT_REASON_FACTORIZATION = 64
_CERT_REASON_SCALE = 128
_CERT_REASON_ROUTE = 256
_CERT_REASON_NAMES = {
    _CERT_REASON_NONFINITE: 'nonfinite',
    _CERT_REASON_ORDERING: 'ordering',
    _CERT_REASON_NORM: 'norm',
    _CERT_REASON_ORTHOGONALITY: 'orthogonality',
    _CERT_REASON_EIGEN_RESIDUAL: 'eigen_residual',
    _CERT_REASON_SPLIT_BOUNDARY: 'split_boundary',
    _CERT_REASON_FACTORIZATION: 'factorization',
    _CERT_REASON_SCALE: 'scale',
    _CERT_REASON_ROUTE: 'route',
}
_certificate_reason_ledger = None


def _certificate_reason_begin():
    global _certificate_reason_ledger
    if _certificate_reason_ledger is not None:
        raise RuntimeError('certificate reason ledger is already active')
    _certificate_reason_ledger = []


def _certificate_reason_bits(reference: torch.Tensor, *reason_masks):
    bits = torch.zeros_like(reference, dtype=torch.int32)
    for reason, mask in reason_masks:
        bits |= mask.to(torch.int32) * int(reason)
    return bits


def _certificate_reason_record(
    stage: str,
    bits: torch.Tensor,
    fallback: torch.Tensor | None = None,
    row_ids: torch.Tensor | None = None,
):
    if _certificate_reason_ledger is None:
        return
    if fallback is None:
        fallback = bits != 0
    _certificate_reason_ledger.append(
        (stage, bits.detach(), fallback.detach(), None if row_ids is None else row_ids.detach())
    )


def _certificate_reason_end():
    global _certificate_reason_ledger
    events = _certificate_reason_ledger
    _certificate_reason_ledger = None
    if events is None:
        return []
    output = []
    for stage, bits, fallback, row_ids in events:
        bits_cpu = bits.to(device='cpu', dtype=torch.int64)
        fallback_cpu = fallback.to(device='cpu', dtype=torch.bool)
        if row_ids is None:
            row_ids_cpu = torch.arange(bits_cpu.numel(), dtype=torch.int64)
        else:
            row_ids_cpu = row_ids.to(device='cpu', dtype=torch.int64)
        selected = torch.nonzero((bits_cpu != 0) | fallback_cpu, as_tuple=False).flatten()
        rows = []
        reason_counts = {name: 0 for name in _CERT_REASON_NAMES.values()}
        for local_index in selected.tolist():
            value = int(bits_cpu[local_index])
            reasons = [
                name for reason, name in _CERT_REASON_NAMES.items() if value & reason
            ]
            for reason in reasons:
                reason_counts[reason] += 1
            rows.append(
                {
                    'row': int(row_ids_cpu[local_index]),
                    'local_row': int(local_index),
                    'bits': value,
                    'reasons': reasons,
                    'fallback': bool(fallback_cpu[local_index]),
                }
            )
        output.append(
            {
                'stage': stage,
                'rows': rows,
                'reason_counts': {
                    reason: count for reason, count in reason_counts.items() if count
                },
                'fallback_count': int(fallback_cpu.sum()),
            }
        )
    return output


def _fast_cuda_include_dirs():
    candidates = []
    for env_name in ('CUDA_HOME', 'CUDA_PATH'):
        root = os.environ.get(env_name)
        if root:
            candidates.append(os.path.join(root, 'include'))
    candidates.extend(
        ['/usr/local/cuda/include', '/cm/shared/apps/cuda13.0/toolkit/13.0.2/include']
    )
    package_root = os.path.abspath(os.path.join(os.path.dirname(torch.__file__), '..', 'nvidia'))
    if os.path.isdir(package_root):
        for child in os.listdir(package_root):
            candidates.append(os.path.join(package_root, child, 'include'))
    out = []
    seen = set()
    for d in candidates:
        if not d or d in seen or not os.path.isdir(d):
            continue
        seen.add(d)
        out.append(d)
        cccl = os.path.join(d, 'cccl')
        if os.path.exists(os.path.join(cccl, 'cuda', 'std')) and cccl not in seen:
            seen.add(cccl)
            out.append(cccl)
    return out


def _fast_get_compile_log(nvrtc, prog):
    err, sz = nvrtc.nvrtcGetProgramLogSize(prog)
    if err != 0 or sz <= 1:
        return ''
    log = b'\x00' * sz
    nvrtc.nvrtcGetProgramLog(prog, log)
    return log.decode(errors='replace').rstrip('\x00')


def _fast_check(err: int, msg: str = 'CUDA error'):
    if err != 0:
        raise RuntimeError(f"{msg}: result={err}")


def _fast_shared_library(kind: str):
    import ctypes.util

    if kind == 'driver':
        names = [ctypes.util.find_library('cuda'), 'libcuda.so.1', 'libcuda.so']
    else:
        names = [
            ctypes.util.find_library('nvrtc'),
            'libnvrtc.so',
            'libnvrtc.so.13',
            'libnvrtc.so.12',
        ]
        package_root = os.path.abspath(
            os.path.join(os.path.dirname(torch.__file__), '..', 'nvidia')
        )
        if os.path.isdir(package_root):
            for child in os.listdir(package_root):
                lib_dir = os.path.join(package_root, child, 'lib')
                for soname in ('libnvrtc.so', 'libnvrtc.so.13', 'libnvrtc.so.12'):
                    names.append(os.path.join(lib_dir, soname))
    errors = []
    for name in names:
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError(f"could not load CUDA {kind} library: {"; ".join(errors)}")


@memo(maxsize=1)
def _fast_ctypes_nvrtc():
    lib = _fast_shared_library('nvrtc')
    lib.nvrtcCreateProgram.restype = ctypes.c_int
    lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.nvrtcCompileProgram.restype = ctypes.c_int
    lib.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    for fn_name in ('nvrtcGetProgramLogSize', 'nvrtcGetCUBINSize'):
        fn = getattr(lib, fn_name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    for fn_name in ('nvrtcGetProgramLog', 'nvrtcGetCUBIN'):
        fn = getattr(lib, fn_name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nvrtcDestroyProgram.restype = ctypes.c_int
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    return lib


def _fast_nvrtc_compile_ctypes(source: str, name: str, opts: list[str]):
    lib = _fast_ctypes_nvrtc()
    prog = ctypes.c_void_p()
    err = lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None)
    _fast_check(err, 'nvrtcCreateProgram failed')
    try:
        encoded = [option.encode() for option in opts]
        options = (ctypes.c_char_p * len(encoded))(*encoded)
        err = lib.nvrtcCompileProgram(prog, len(encoded), options)
        if err != 0:
            size = ctypes.c_size_t()
            log = ''
            if lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size)) == 0 and size.value:
                buffer = ctypes.create_string_buffer(size.value)
                lib.nvrtcGetProgramLog(prog, buffer)
                log = buffer.value.decode(errors='replace')
            raise RuntimeError(f"NVRTC compilation failed for {name}\n{log}")
        size = ctypes.c_size_t()
        _fast_check(lib.nvrtcGetCUBINSize(prog, ctypes.byref(size)), 'nvrtcGetCUBINSize failed')
        image = ctypes.create_string_buffer(size.value)
        _fast_check(lib.nvrtcGetCUBIN(prog, image), 'nvrtcGetCUBIN failed')
        return bytes(image.raw)
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


@memo(maxsize=1)
def _fast_ctypes_driver():
    lib = _fast_shared_library('driver')
    lib.cuModuleLoadData.restype = ctypes.c_int
    lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.cuModuleGetFunction.restype = ctypes.c_int
    lib.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.cuModuleUnload.restype = ctypes.c_int
    lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
    lib.cuFuncSetAttribute.restype = ctypes.c_int
    lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cuLaunchKernel.restype = ctypes.c_int
    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    return lib


def _fast_detect_arch():
    forced = os.environ.get('QRRT_FORCE_ARCH') or os.environ.get('QR2_FAST_FORCE_ARCH')
    if forced:
        return forced
    try:
        major, minor = torch.cuda.get_device_capability()
        sm = int(major) * 10 + int(minor)
        return f"sm_{sm}a" if sm >= 90 else f"sm_{sm}"
    except Exception:
        return 'sm_100a'


def _fast_nvrtc_compile_binding(source: str, name: str, opts: list[str], arch: str):
    from cuda.bindings import nvrtc

    err, prog = nvrtc.nvrtcCreateProgram(source.encode(), name.encode(), 0, [], [])
    _fast_check(err, 'nvrtcCreateProgram failed')
    try:
        opts_b = [option.encode() for option in opts]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts_b), opts_b)
        if err != 0:
            log = _fast_get_compile_log(nvrtc, prog)
            raise RuntimeError(f"NVRTC compilation failed for {name} arch={arch}\n{log}")
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        _fast_check(err, 'nvrtcGetCUBINSize failed')
        image = b'\x00' * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, image)
        _fast_check(err, 'nvrtcGetCUBIN failed')
        return image
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


def _fast_nvrtc_compile(source: str, name: str):
    torch.cuda.init()
    torch.cuda.current_device()
    arch = _fast_detect_arch()
    opts = [f"--gpu-architecture={arch}", '-std=c++17', '-default-device', '--use_fast_math']
    for d in _fast_cuda_include_dirs():
        opts.append(f"-I{d}")
    aggressive = name in (
        'blocked_qr_n1024_r992_b32',
        'qr2_n1024_rhh_direct_left',
        'qr2_n1024_rhh_direct_right',
        'qr2_gau_n1024_p4',
        'e1186_qr768_left_p0',
        'e1186_qr768_right_p0',
    )
    base_split_opts = opts + (
        ['--split-compile=0'] if aggressive else ['-Xptxas=--split-compile=0']
    )
    split_opts = base_split_opts + ['--minimal']
    if os.environ.get('QR2_FAST_FORCE_CTYPES') == '1':
        try:
            return _fast_nvrtc_compile_ctypes(source, name, split_opts)
        except Exception:
            try:
                return _fast_nvrtc_compile_ctypes(source, name, base_split_opts)
            except Exception:
                return _fast_nvrtc_compile_ctypes(source, name, opts)
    try:
        return _fast_nvrtc_compile_binding(source, name, split_opts, arch)
    except Exception:
        try:
            return _fast_nvrtc_compile_ctypes(source, name, split_opts)
        except Exception:
            try:
                return _fast_nvrtc_compile_ctypes(source, name, base_split_opts)
            except Exception:
                return _fast_nvrtc_compile_ctypes(source, name, opts)


def _fast_only_cuda_kernel(source: str, name: str):
    marker = f"void {name}("
    marker_at = source.find(marker)
    if marker_at < 0:
        raise RuntimeError(f"CUDA kernel {name} not found")
    start = source.rfind('extern "C"', 0, marker_at)
    first = source.find('extern "C"')
    brace = source.find('{', marker_at + len(marker))
    if start < 0 or first < 0 or brace < 0:
        raise RuntimeError(f"CUDA kernel {name} has an invalid definition")
    depth = 0
    end = brace
    for end in range(brace, len(source)):
        token = source[end]
        if token == '{':
            depth += 1
        elif token == '}':
            depth -= 1
            if depth == 0:
                return source[:first] + source[start : end + 1] + '\n'
    raise RuntimeError(f"CUDA kernel {name} has an unterminated definition")


def _fast_only_cuda_kernels(source: str, names: tuple[str, ...]):
    first = source.find('extern "C"')
    if first < 0:
        raise RuntimeError('CUDA source has no exported kernels')
    bodies = []
    for name in names:
        marker = f"void {name}("
        marker_at = source.find(marker)
        if marker_at < 0:
            raise RuntimeError(f"CUDA kernel {name} not found")
        start = source.rfind('extern "C"', 0, marker_at)
        brace = source.find('{', marker_at + len(marker))
        if start < 0 or brace < 0:
            raise RuntimeError(f"CUDA kernel {name} has an invalid definition")
        depth = 0
        end = brace
        for end in range(brace, len(source)):
            token = source[end]
            if token == '{':
                depth += 1
            elif token == '}':
                depth -= 1
                if depth == 0:
                    bodies.append((start, source[start : end + 1]))
                    break
        else:
            raise RuntimeError(f"CUDA kernel {name} has an unterminated definition")
    bodies.sort(key=lambda item: item[0])
    return source[:first] + '\n'.join(body for (_, body) in bodies) + '\n'


def _fast_ensure_cuda_context():
    torch.empty(0, device='cuda')


def _fast_marshal_arg(arg):
    if isinstance(arg, torch.Tensor):
        return ctypes.c_void_p(arg.data_ptr())
    if isinstance(arg, int):
        return ctypes.c_int(arg)
    if isinstance(arg, float):
        return ctypes.c_float(arg)
    raise TypeError(f"Unsupported kernel argument type: {type(arg)}")


def _fast_pack_args(args):
    c_args = [_fast_marshal_arg(a) for a in args]
    ptrs = (ctypes.c_void_p * len(c_args))(
        *(ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in c_args)
    )
    ptrs._prevent_gc = c_args
    return ptrs


class _FastLaunchValue(ctypes.Union):
    _fields_ = [('pad', ctypes.c_char * 64), ('pss', ctypes.c_int)]


class _FastLaunchAttribute(ctypes.Structure):
    _fields_ = [('id', ctypes.c_int), ('pad', ctypes.c_char * 4), ('value', _FastLaunchValue)]


class _FastLaunchConfig(ctypes.Structure):
    _fields_ = [
        ('grid_x', ctypes.c_uint),
        ('grid_y', ctypes.c_uint),
        ('grid_z', ctypes.c_uint),
        ('block_x', ctypes.c_uint),
        ('block_y', ctypes.c_uint),
        ('block_z', ctypes.c_uint),
        ('shared_mem', ctypes.c_uint),
        ('queue_handle', ctypes.c_void_p),
        ('attributes', ctypes.POINTER(_FastLaunchAttribute)),
        ('attribute_count', ctypes.c_uint),
    ]


class _FastCUDAKernel:
    def __init__(self, cubin: bytes, func_name: str):
        self._closed = True
        self._func_name = func_name
        _fast_ensure_cuda_context()
        lib = _fast_ctypes_driver()
        self._ctypes_image = ctypes.create_string_buffer(cubin)
        self._module = ctypes.c_void_p()
        _fast_check(
            lib.cuModuleLoadData(ctypes.byref(self._module), self._ctypes_image),
            f"cuModuleLoadData failed for {func_name}",
        )
        self._func = ctypes.c_void_p()
        _fast_check(
            lib.cuModuleGetFunction(ctypes.byref(self._func), self._module, func_name.encode()),
            f"cuModuleGetFunction failed for {func_name}",
        )
        self._dynamic_smem_opt_in_bytes = 0
        self._closed = False

    def set_attribute(self, attr, value: int):
        err = _fast_ctypes_driver().cuFuncSetAttribute(self._func, int(attr), int(value))
        _fast_check(err, f"cuFuncSetAttribute failed for {attr}={value}")
        self._dynamic_smem_opt_in_bytes = max(self._dynamic_smem_opt_in_bytes, int(value))

    def _ensure_dynamic_smem_opt_in(self, shared_mem: int):
        if shared_mem <= 48 * 1024 or shared_mem <= self._dynamic_smem_opt_in_bytes:
            return
        self.set_attribute(8, int(shared_mem))

    def launch(self, grid, block, args, shared_mem: int = 0):
        if self._closed:
            raise RuntimeError('Kernel has been unloaded')
        self._ensure_dynamic_smem_opt_in(int(shared_mem))
        packed = _fast_pack_args(args)
        err = _fast_ctypes_driver().cuLaunchKernel(
            self._func,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(shared_mem),
            None,
            packed,
            None,
        )
        _fast_check(err, f"cuLaunchKernel failed for {self._func_name}")

    def launch_pdl(self, grid, block, args, shared_mem: int = 0):
        if self._closed:
            raise RuntimeError('Kernel has been unloaded')
        self._ensure_dynamic_smem_opt_in(int(shared_mem))
        packed = _fast_pack_args(args)
        attribute = _FastLaunchAttribute()
        attribute.id = 6
        attribute.value.pss = 1
        config = _FastLaunchConfig(
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(shared_mem),
            None,
            ctypes.pointer(attribute),
            1,
        )
        driver = _fast_ctypes_driver()
        driver.cuLaunchKernelEx.restype = ctypes.c_int
        driver.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_FastLaunchConfig),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        err = driver.cuLaunchKernelEx(ctypes.byref(config), self._func, packed, None)
        _fast_check(err, f"cuLaunchKernelEx failed for {self._func_name}")

    def close(self):
        if not self._closed:
            _fast_ctypes_driver().cuModuleUnload(self._module)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


CUDAKernel = _FastCUDAKernel
N1024 = 1024
_N176_GAU_SOURCE = '\n\n#include <cuda_fp16.h>\n\n__device__ __host__\nconstexpr int cdiv(int a, int b) { return (a + b - 1) / b; }\n\nconstexpr unsigned FULL_MASK = 0xffffffffu;\n\n__device__ __forceinline__\nfloat warp_sum(float value, int size = 32) {\n  #pragma unroll\n  for (int offset = size / 2; offset > 0; offset >>= 1)\n    value += __shfl_xor_sync(FULL_MASK, value, offset);\n  return value;\n}\n\ntemplate <int vec>\n__device__ inline\nvoid ldg_f32(float* dst, const float* src) {\n  if constexpr (vec == 4)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])\n                : "l"(src));\n  if constexpr (vec == 8)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),\n                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])\n                : "l"(src));\n}\n\ntemplate <int vec>\n__device__ inline\nvoid stg_f32(float* dst, const float* src) {\n  if constexpr (vec == 2)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]));\n  if constexpr (vec == 4)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));\n  if constexpr (vec == 8)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),\n                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));\n}\n\n__device__ inline\nfloat sqrt_approx(float value) {\n  float result;\n  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nfloat rcp_approx(float value) {\n  float result;\n  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nvoid fma_f32x2(float* accumulator, const float* left, const float* right) {\n  asm volatile(\n    "{"\n    ".reg .b64 a, b, c, d;\\n"\n    "mov.b64 c, {%0, %1};\\n"\n    "mov.b64 a, {%2, %3};\\n"\n    "mov.b64 b, {%4, %5};\\n"\n    "fma.rn.f32x2 d, a, b, c;\\n"\n    "mov.b64 {%0, %1}, d;\\n"\n    "}"\n    : "+f"(accumulator[0]), "+f"(accumulator[1])\n    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));\n}\n\n__device__ inline\nint elect_sync() {\n  int predicate = 0;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred p;\\n\\t"\n    "elect.sync _|p, %1;\\n\\t"\n    "@p mov.s32 %0, 1;\\n\\t"\n    "}"\n    : "+r"(predicate)\n    : "r"(FULL_MASK));\n  return predicate;\n}\n\n__device__ inline\nvoid mbar_init(int address, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address), "r"(count));\n}\n\n__device__ inline\nvoid mbar_arrive(int address) {\n  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" :: "r"(address) : "memory");\n}\n\n__device__ inline\nvoid mbar_wait(int address, int phase) {\n  constexpr int ticks = 0x989680;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred ready;\\n\\t"\n    "mbar_wait_loop:\\n\\t"\n    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "\n    "ready, [%0], %1, %2;\\n\\t"\n    "@!ready bra.uni mbar_wait_loop;\\n\\t"\n    "}"\n    :: "r"(address), "r"(phase), "r"(ticks));\n}\n\n__device__ inline\nvoid mbar_expect_tx(int address, int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"\n              :: "r"(address), "r"(bytes) : "memory");\n}\n\n__device__ inline\nvoid tma_s2s(int dst, int src, int bytes, int mbar) {\n  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n              :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar));\n}\n\n__device__ inline\nvoid tma_s2g(void *dst, int src, int bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes));\n}\n\n__device__ inline\nvoid st_async_f32(int destination, float value, int mbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"\n              :: "r"(destination), "f"(value), "r"(mbar));\n}\n\n__device__ __forceinline__\nvoid store_release_gpu(int* address, int value) {\n  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");\n}\n\n__device__ __forceinline__\nint load_relaxed_gpu_no_allocate(const int* address) {\n  int value;\n  asm volatile("ld.global.relaxed.gpu.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(address));\n  return value;\n}\n\n__device__ __forceinline__ void fence_acquire_gpu() {\n  asm volatile("fence.acquire.gpu;" ::: "memory");\n}\n\ntemplate <typename T>\n__device__ inline T warp_uniform(T value) {\n  return __shfl_sync(FULL_MASK, value, 0);\n}\n\ntemplate <int ROWS, int COLS, int N>\n__global__\n__launch_bounds__((COLS / 8) * 32, 1)\nvoid register_panel_kernel(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__cluster_dims__(2, 1, 1)\n__launch_bounds__(352, 1)\nvoid qr2_gau_n176_panel(const float* input, float* output, float* tau, float *v_fp32, __half *v_fp16) {\n  constexpr int ROWS=176, COLS=176, N=176, VEC_SIZE=8;\n  static_assert(COLS % (VEC_SIZE * 2) == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  constexpr int NUM_WARPS = COLS / VEC_SIZE / 2;\n\n  const int tid = threadIdx.x;\n  const int block = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n  const int rank = block & 1;\n  const int batch = block / 2;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;\n  constexpr int LOCAL_COLS = COLS / 2;\n  float* taus = reflectors + ROWS * LOCAL_COLS;\n  const int reflector_addr = __cvta_generic_to_shared(reflectors);\n  const int tau_addr = reflector_addr + ROWS * LOCAL_COLS * 4;\n  const int mbars = tau_addr + COLS * 4;\n\n  const int reflector_addr1 = reflector_addr | 0x01000000;\n  const int tau_addr1 = tau_addr | 0x01000000;\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) mbar_init(mbars + i * 8, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;");\n  }\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;");\n  asm volatile("barrier.cluster.wait.acquire.aligned;");\n\n  float columns[ROW_ITEMS][VEC_SIZE];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;\n    if (row < ROWS) {\n      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);\n    } else {\n      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  // from remote reflectors\n  for (int panel = 0; panel < rank * NUM_WARPS; ++panel) {\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      if (warp == 0)\n        mbar_wait(mbars + col * 8, 0);\n      __syncthreads();\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n  __syncthreads();\n\n  // from local reflectors\n  for (int panel = rank * NUM_WARPS; panel < rank * NUM_WARPS + warp; ++panel) {\n    const int local_panel = panel - rank * NUM_WARPS;\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      const int local_col = local_panel * VEC_SIZE + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[local_col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < VEC_SIZE; ++i) {\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE + i;\n    const int local_col = warp * VEC_SIZE + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? rcp_approx(x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail ? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[local_col * ROWS + row] = v[item];\n    }\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    if (elect_sync()) {\n      mbar_arrive(mbars + col * 8);\n      if (rank == 0) {\n        const int remote_mbar = (mbars + col * 8) | 0x01000000;\n        mbar_expect_tx(remote_mbar, (ROWS + 1) * 4);\n        tma_s2s(reflector_addr1 + col * ROWS * 4,\n                reflector_addr + local_col * ROWS * 4,\n                ROWS * 4, remote_mbar);\n        st_async_f32(tau_addr1 + col * 4, tau_value, remote_mbar);\n      }\n    }\n\n    for (int trailing = i + 1; trailing < VEC_SIZE; ++trailing) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing] -= v[item] * dot;\n    }\n  }\n  const int panel_id = rank * NUM_WARPS + warp;\n  const int local_panel_id = warp;\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = VEC_SIZE * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + local_panel_id * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + panel_id * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < PANEL_SIZE) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (local_panel_id * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (panel_id * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  const int col = panel_id * VEC_SIZE;\n  if (lane < VEC_SIZE / 4) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];\n    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);\n  }\n}\n\n'
_N512_GAU_PANEL_NAMES = 'qr2_gau_n512_p0', 'qr2_gau_n512_p1', 'qr2_gau_n512_p2', 'qr2_gau_n512_p3'
_N512_GAU_PANEL_SOURCE = (
    _N176_GAU_SOURCE
    + '\nextern "C" __global__\n__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid qr2_gau_n512_p2(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=320, COLS=128, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(768, 1)\nvoid qr2_gau_n512_p3(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=192, COLS=192, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\n'
)
_N512_GAU_ACTIVE_NAMES = 'qr2_gau_n512_active320x64', 'qr2_gau_n512_active192x64'
_N512_GAU_ACTIVE_SOURCE = _N512_GAU_PANEL_SOURCE.replace(
    '__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;',
    '__launch_bounds__(256, 1)\nvoid qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=320, COLS=64, N=512;',
    1,
).replace(
    '__launch_bounds__(768, 1)\nvoid qr2_gau_n512_p3(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=192, COLS=192, N=512;',
    '__launch_bounds__(256, 1)\nvoid qr2_gau_n512_active192x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=192, COLS=64, N=512;',
    1,
)


@memo(maxsize=1)
def _n512_gau_panel_image():
    return _fast_nvrtc_compile(_N512_GAU_PANEL_SOURCE, _N512_GAU_PANEL_NAMES[0])


@memo(maxsize=1)
def _n512_gau_panel_kernels():
    image = _n512_gau_panel_image()
    return tuple(CUDAKernel(image, name) for name in _N512_GAU_PANEL_NAMES)


@memo(maxsize=1)
def _n512_gau_active_image():
    source = _fast_only_cuda_kernels(_N512_GAU_ACTIVE_SOURCE, _N512_GAU_ACTIVE_NAMES)
    return _fast_nvrtc_compile(source, _N512_GAU_ACTIVE_NAMES[0])


@memo(maxsize=1)
def _n512_gau_active_kernels():
    image = _n512_gau_active_image()
    return tuple(CUDAKernel(image, name) for name in _N512_GAU_ACTIVE_NAMES)


_N1024_GAU_PANEL_NAMES = (
    'qr2_gau_n1024_p0',
    'qr2_gau_n1024_p1',
    'qr2_gau_n1024_p2',
    'qr2_gau_n1024_p3',
    'qr2_gau_n1024_p4',
    'qr2_gau_n1024_p5',
    'qr2_gau_n1024_p6',
    'qr2_gau_n1024_p7',
    'qr2_gau_n1024_p8',
)
_N1024_GAU_PANEL_SOURCE = '\n\n#include <cuda_fp16.h>\n\n__device__ __host__\nconstexpr int cdiv(int a, int b) { return (a + b - 1) / b; }\n\nconstexpr unsigned FULL_MASK = 0xffffffffu;\n\n__device__ __forceinline__\nfloat warp_sum(float value, int size = 32) {\n  #pragma unroll\n  for (int offset = size / 2; offset > 0; offset >>= 1)\n    value += __shfl_xor_sync(FULL_MASK, value, offset);\n  return value;\n}\n\ntemplate <int vec>\n__device__ inline\nvoid ldg_f32(float* dst, const float* src) {\n  if constexpr (vec == 4)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])\n                : "l"(src));\n  if constexpr (vec == 8)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),\n                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])\n                : "l"(src));\n}\n\ntemplate <int vec>\n__device__ inline\nvoid stg_f32(float* dst, const float* src) {\n  if constexpr (vec == 2)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]));\n  if constexpr (vec == 4)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));\n  if constexpr (vec == 8)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),\n                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));\n}\n\n__device__ inline\nfloat sqrt_approx(float value) {\n  float result;\n  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nfloat rcp_approx(float value) {\n  float result;\n  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nvoid fma_f32x2(float* accumulator, const float* left, const float* right) {\n  asm volatile(\n    "{"\n    ".reg .b64 a, b, c, d;\\n"\n    "mov.b64 c, {%0, %1};\\n"\n    "mov.b64 a, {%2, %3};\\n"\n    "mov.b64 b, {%4, %5};\\n"\n    "fma.rn.f32x2 d, a, b, c;\\n"\n    "mov.b64 {%0, %1}, d;\\n"\n    "}"\n    : "+f"(accumulator[0]), "+f"(accumulator[1])\n    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));\n}\n\n__device__ inline\nint elect_sync() {\n  int predicate = 0;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred p;\\n\\t"\n    "elect.sync _|p, %1;\\n\\t"\n    "@p mov.s32 %0, 1;\\n\\t"\n    "}"\n    : "+r"(predicate)\n    : "r"(FULL_MASK));\n  return predicate;\n}\n\n__device__ inline\nvoid mbar_init(int address, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address), "r"(count));\n}\n\n__device__ inline\nvoid mbar_arrive(int address) {\n  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" :: "r"(address) : "memory");\n}\n\n__device__ inline\nvoid mbar_wait(int address, int phase) {\n  constexpr int ticks = 0x989680;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred ready;\\n\\t"\n    "mbar_wait_loop:\\n\\t"\n    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "\n    "ready, [%0], %1, %2;\\n\\t"\n    "@!ready bra.uni mbar_wait_loop;\\n\\t"\n    "}"\n    :: "r"(address), "r"(phase), "r"(ticks));\n}\n\n__device__ inline\nvoid mbar_expect_tx(int address, int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"\n              :: "r"(address), "r"(bytes) : "memory");\n}\n\n__device__ inline\nvoid tma_s2s(int dst, int src, int bytes, int mbar) {\n  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n              :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar));\n}\n\n__device__ inline\nvoid tma_s2g(void *dst, int src, int bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes));\n}\n\n__device__ inline\nvoid st_async_f32(int destination, float value, int mbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"\n              :: "r"(destination), "f"(value), "r"(mbar));\n}\n\n__device__ __forceinline__\nvoid store_release_gpu(int* address, int value) {\n  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");\n}\n\n__device__ __forceinline__\nint load_relaxed_gpu_no_allocate(const int* address) {\n  int value;\n  asm volatile("ld.global.relaxed.gpu.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(address));\n  return value;\n}\n\n__device__ __forceinline__ void fence_acquire_gpu() {\n  asm volatile("fence.acquire.gpu;" ::: "memory");\n}\n\ntemplate <typename T>\n__device__ inline T warp_uniform(T value) {\n  return __shfl_sync(FULL_MASK, value, 0);\n}\n\ntemplate <int ROWS, int COLS, int N>\n__global__\n__launch_bounds__((COLS / 8) * 32, 1)\nvoid register_panel_kernel(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\ntemplate <int ROWS, int COLS, int N, int VEC_SIZE>\n__device__ __forceinline__ void qr2_gau_panel_body(const float* input, float* output, float* tau, float *v_fp32, __half *v_fp16) {\n  static_assert(COLS % (VEC_SIZE * 2) == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  constexpr int NUM_WARPS = COLS / VEC_SIZE / 2;\n\n  const int tid = threadIdx.x;\n  const int block = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n  const int rank = block & 1;\n  const int batch = block / 2;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;\n  constexpr int LOCAL_COLS = COLS / 2;\n  float* taus = reflectors + ROWS * LOCAL_COLS;\n  const int reflector_addr = __cvta_generic_to_shared(reflectors);\n  const int tau_addr = reflector_addr + ROWS * LOCAL_COLS * 4;\n  const int mbars = tau_addr + COLS * 4;\n\n  const int reflector_addr1 = reflector_addr | 0x01000000;\n  const int tau_addr1 = tau_addr | 0x01000000;\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) mbar_init(mbars + i * 8, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;");\n  }\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;");\n  asm volatile("barrier.cluster.wait.acquire.aligned;");\n\n  float columns[ROW_ITEMS][VEC_SIZE];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;\n    if (row < ROWS) {\n      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);\n    } else {\n      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  // from remote reflectors\n  for (int panel = 0; panel < rank * NUM_WARPS; ++panel) {\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      if (warp == 0)\n        mbar_wait(mbars + col * 8, 0);\n      __syncthreads();\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n  __syncthreads();\n\n  // from local reflectors\n  for (int panel = rank * NUM_WARPS; panel < rank * NUM_WARPS + warp; ++panel) {\n    const int local_panel = panel - rank * NUM_WARPS;\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      const int local_col = local_panel * VEC_SIZE + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[local_col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < VEC_SIZE; ++i) {\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE + i;\n    const int local_col = warp * VEC_SIZE + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? rcp_approx(x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail ? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[local_col * ROWS + row] = v[item];\n    }\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    if (elect_sync()) {\n      mbar_arrive(mbars + col * 8);\n      if (rank == 0) {\n        const int remote_mbar = (mbars + col * 8) | 0x01000000;\n        mbar_expect_tx(remote_mbar, (ROWS + 1) * 4);\n        tma_s2s(reflector_addr1 + col * ROWS * 4,\n                reflector_addr + local_col * ROWS * 4,\n                ROWS * 4, remote_mbar);\n        st_async_f32(tau_addr1 + col * 4, tau_value, remote_mbar);\n      }\n    }\n\n    for (int trailing = i + 1; trailing < VEC_SIZE; ++trailing) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing] -= v[item] * dot;\n    }\n  }\n  const int panel_id = rank * NUM_WARPS + warp;\n  const int local_panel_id = warp;\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = VEC_SIZE * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + local_panel_id * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + panel_id * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < PANEL_SIZE) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (local_panel_id * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (panel_id * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  const int col = panel_id * VEC_SIZE;\n  if (lane < VEC_SIZE / 4) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];\n    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);\n  }\n}\n\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p0(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<1024, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p1(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<928, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p2(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<832, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p3(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<736, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p4(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<640, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p5(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<512, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p6(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<384, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p7(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<256, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p8(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<128, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\n'
