# Submission source part 07.5: self-contained Blackwell tcgen05 TRSM asset.
# Concatenated in lexical order by scripts/build_submission.py.

_E2225_TCGEN_TRSM256_NAME = 'e2225_trsm256_tcgen_raw'
_E2225_TCGEN_TRSM256_SOURCE = r'''
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned smem_address(const void* pointer) {
  return (unsigned)__cvta_generic_to_shared(pointer);
}
__device__ __forceinline__ void tc_alloc(unsigned* destination) {
  const unsigned columns = 128;
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               : : "r"(smem_address(destination)), "r"(columns) : "memory");
}
__device__ __forceinline__ void tc_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
               : : : "memory");
}
__device__ __forceinline__ void tc_dealloc(unsigned address) {
  const unsigned columns = 128;
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               : : "r"(address), "r"(columns) : "memory");
}
__device__ __forceinline__ void barrier_init(unsigned long long* barrier) {
  const unsigned count = 1;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               : : "r"(smem_address(barrier)), "r"(count) : "memory");
}
__device__ __forceinline__ bool barrier_wait(
    unsigned long long* barrier, unsigned phase) {
  unsigned complete;
  asm volatile("{ .reg .pred p;"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
               "selp.b32 %0, 1, 0, p; }"
               : "=r"(complete)
               : "r"(smem_address(barrier)), "r"(phase) : "memory");
  return complete != 0;
}
__device__ __forceinline__ void barrier_invalidate(
    unsigned long long* barrier) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];"
               : : "r"(smem_address(barrier)) : "memory");
}
__device__ __forceinline__ void tc_mma(
    unsigned destination, unsigned long long a, unsigned long long b,
    unsigned descriptor, bool accumulate) {
  const unsigned zero = 0, enabled = accumulate ? 1u : 0u;
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %8, 0;"
      "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3,"
      "{%4, %5, %6, %7}, p; }"
      : : "r"(destination), "l"(a), "l"(b), "r"(descriptor),
          "r"(zero), "r"(zero), "r"(zero), "r"(zero), "r"(enabled)
      : "memory");
}
__device__ __forceinline__ void tc_commit(unsigned long long* barrier) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
      : : "r"(smem_address(barrier)) : "memory");
}
__device__ __forceinline__ void tc_load8(
    unsigned (&output)[8], unsigned address) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x32bx2.x8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], 8;"
      : "=r"(output[0]), "=r"(output[1]), "=r"(output[2]), "=r"(output[3]),
        "=r"(output[4]), "=r"(output[5]), "=r"(output[6]), "=r"(output[7])
      : "r"(address) : "memory");
}
__device__ __forceinline__ void tc_wait_load() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");
}

__device__ __forceinline__ int swizzle64_index(int index) {
  return index ^ ((index >> 3) & 12);
}

__device__ __forceinline__ unsigned long long smem_desc(const void* pointer) {
  const unsigned address = (unsigned)__cvta_generic_to_shared(pointer);
  return 0x8000402000000000ull | ((unsigned long long)(address & 0x3ffff) >> 4);
}

extern "C" __global__ __launch_bounds__(128, 1)
void e2225_trsm256_tcgen_raw(const float* __restrict__ matrix,
                             const float* __restrict__ lower,
                             float* __restrict__ output,
                             int batch,
                             int source_rows,
                             int source_columns,
                             int row_offset,
                             int column_offset,
                             int rows,
                             int destination_columns,
                             int destination_column_offset) {
  const int matrix_id = (int)blockIdx.x;
  const int row_base = (int)blockIdx.y * 64;
  if (matrix_id >= batch || row_base >= rows) return;
  __shared__ __align__(1024) unsigned char storage[7168];
  float* sa = reinterpret_cast<float*>(storage);
  float* sb = reinterpret_cast<float*>(storage + 4096);
  unsigned* tmem_pointer = reinterpret_cast<unsigned*>(storage + 5120);
  unsigned long long* done = reinterpret_cast<unsigned long long*>(storage + 5128);
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int local_row = (tid >> 5) * 16 + (lane & 15);
  const int row = row_base + local_row;
  const int column_half = (lane >> 4) * 8;
  const float* source = matrix +
      (long long)matrix_id * source_rows * source_columns;
  const float* factor = lower + (long long)matrix_id * 256 * 256;
  float* destination = output +
      (long long)matrix_id * rows * destination_columns;

  if (tid < 32) tc_alloc(tmem_pointer);
  __syncthreads();
  const unsigned tmem = *tmem_pointer;
  if (tid < 32) tc_relinquish();
  if (tid == 0) barrier_init(done);
  __syncthreads();
  unsigned phase = 0;

  #pragma unroll 1
  for (int panel = 0; panel < 256; panel += 16) {
    float rhs[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 0.0f};
    if (row < rows) {
      const float* rhs_pointer = source +
          (long long)(row_offset + row) * source_columns +
          column_offset + panel + column_half;
      const float4 first = *reinterpret_cast<const float4*>(rhs_pointer);
      const float4 second = *reinterpret_cast<const float4*>(rhs_pointer + 4);
      rhs[0] = first.x; rhs[1] = first.y;
      rhs[2] = first.z; rhs[3] = first.w;
      rhs[4] = second.x; rhs[5] = second.y;
      rhs[6] = second.z; rhs[7] = second.w;
    }

    bool first_product = true;
    #pragma unroll 1
    for (int history = 0; history < panel; history += 16) {
      if (tid < 64) {
        const int local_m = tid;
        const int global_row = row_base + local_m;
        const int canonical_base =
            (local_m & 7) * 16 + (local_m >> 3) * 128;
        #pragma unroll
        for (int k = 0; k < 16; k += 4) {
          float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (global_row < rows) {
            const float* pointer = destination +
                (long long)global_row * destination_columns +
                destination_column_offset + history + k;
            value = *reinterpret_cast<const float4*>(pointer);
          }
          *reinterpret_cast<float4*>(
              sa + swizzle64_index(canonical_base + k)) = value;
        }
      }
      {
        const int n = tid >> 3;
        const int k = (tid & 7) * 2;
        const int canonical = (n & 7) * 16 + (n >> 3) * 128 + k;
        const float2 value = *reinterpret_cast<const float2*>(
            factor + (panel + n) * 256 + history + k);
        *reinterpret_cast<float2*>(
            sb + swizzle64_index(canonical)) = value;
      }
      __syncthreads();
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      if (tid == 0) {
        const unsigned idesc = 0x04040910u;
        const unsigned long long adesc = smem_desc(sa);
        const unsigned long long bdesc = smem_desc(sb);
        tc_mma(tmem, adesc, bdesc, idesc, !first_product);
        tc_mma(tmem, adesc + 2, bdesc + 2, idesc, true);
        tc_commit(done);
        while (!barrier_wait(done, phase)) {}
      }
      __syncthreads();
      phase ^= 1;
      first_product = false;
    }

    if (panel != 0) {
      unsigned product[8];
      const unsigned warp_tmem = tmem + ((unsigned)(tid >> 5) << 21);
      tc_load8(product, warp_tmem);
      tc_wait_load();
      #pragma unroll
      for (int i = 0; i < 8; ++i) rhs[i] -= __uint_as_float(product[i]);
    }

    {
      const int diagonal_row = tid >> 3;
      const int diagonal_column = (tid & 7) * 2;
      const float2 value = *reinterpret_cast<const float2*>(
          factor + (panel + diagonal_row) * 256 + panel + diagonal_column);
      *reinterpret_cast<float2*>(
          sb + diagonal_row * 16 + diagonal_column) = value;
    }
    __syncthreads();

    if (lane < 16) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        float value = rhs[j];
        #pragma unroll
        for (int k = 0; k < j; ++k) value -= sb[j * 16 + k] * rhs[k];
        rhs[j] = value / sb[j * 16 + j];
      }
    }
    float first_half[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k)
      first_half[k] = __shfl_sync(0xffffffffu, rhs[k], lane & 15);
    if (lane >= 16) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int diagonal_row = 8 + j;
        float value = rhs[j];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
          value -= sb[diagonal_row * 16 + k] * first_half[k];
        #pragma unroll
        for (int k = 0; k < j; ++k)
          value -= sb[diagonal_row * 16 + 8 + k] * rhs[k];
        rhs[j] = value / sb[diagonal_row * 16 + diagonal_row];
      }
    }
    if (row < rows) {
      float* pointer = destination + (long long)row * destination_columns +
          destination_column_offset + panel + column_half;
      *reinterpret_cast<float4*>(pointer) =
          make_float4(rhs[0], rhs[1], rhs[2], rhs[3]);
      *reinterpret_cast<float4*>(pointer + 4) =
          make_float4(rhs[4], rhs[5], rhs[6], rhs[7]);
    }
    __syncthreads();
  }

  barrier_invalidate(done);
  __syncthreads();
  if (tid < 32) tc_dealloc(tmem);
}
'''


@memo(maxsize=1)
def _e2225_tcgen_trsm256_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E2225_TCGEN_TRSM256_SOURCE, _E2225_TCGEN_TRSM256_NAME),
        _E2225_TCGEN_TRSM256_NAME,
    )


@torch.no_grad()
def _e2225_tcgen_trsm256(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    source_rows: int,
    source_columns: int,
    row_offset: int,
    column_offset: int,
    rows: int,
    destination: torch.Tensor | None = None,
    destination_column_offset: int = 0,
):
    if destination is None:
        destination = torch.empty(
            (matrix.shape[0], rows, 256), device=matrix.device, dtype=matrix.dtype
        )
    destination_columns = destination.shape[-1]
    _e2225_tcgen_trsm256_kernel().launch(
        (matrix.shape[0], (rows + 63) // 64, 1),
        (128, 1, 1),
        (
            matrix,
            lower,
            destination,
            matrix.shape[0],
            source_rows,
            source_columns,
            row_offset,
            column_offset,
            rows,
            destination_columns,
            destination_column_offset,
        ),
    )
    return destination[:, :, destination_column_offset : destination_column_offset + 256]


def _e2369_tcgen_trsm_source(n: int, name: str, *, implicit_identity: bool = False):
    source = _E2225_TCGEN_TRSM256_SOURCE.replace(
        _E2225_TCGEN_TRSM256_NAME, name, 1
    ).replace('256', str(n))
    if implicit_identity:
        old = '''    float rhs[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 0.0f};
    if (row < rows) {
      const float* rhs_pointer = source +
          (long long)(row_offset + row) * source_columns +
          column_offset + panel + column_half;
      const float4 first = *reinterpret_cast<const float4*>(rhs_pointer);
      const float4 second = *reinterpret_cast<const float4*>(rhs_pointer + 4);
      rhs[0] = first.x; rhs[1] = first.y;
      rhs[2] = first.z; rhs[3] = first.w;
      rhs[4] = second.x; rhs[5] = second.y;
      rhs[6] = second.z; rhs[7] = second.w;
    }'''
        new = '''    float rhs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      rhs[i] = row < rows && row == panel + column_half + i ? 1.0f : 0.0f;'''
        if source.count(old) != 1:
            raise RuntimeError('E2369 implicit-identity tcgen anchor changed')
        source = source.replace(old, new, 1)
    return source


@memo(maxsize=None)
def _e2369_tcgen_trsm_kernel(n: int, implicit_identity: bool):
    suffix = 'inverse' if implicit_identity else 'trsm'
    name = f'e2369_{suffix}{n}_tcgen_raw'
    source = _e2369_tcgen_trsm_source(n, name, implicit_identity=implicit_identity)
    return CUDAKernel(_fast_nvrtc_compile(source, name), name)


def _e2369_tcgen_trsm160_kernel():
    return _e2369_tcgen_trsm_kernel(160, False)


def _e2373_tcgen_trsm176_kernel():
    return _e2369_tcgen_trsm_kernel(176, False)


def _e2369_tcgen_inverse128_kernel():
    return _e2369_tcgen_trsm_kernel(128, True)


def _e2369_tcgen_inverse192_kernel():
    return _e2369_tcgen_trsm_kernel(192, True)


@torch.no_grad()
def _e2369_tcgen_trsm160(matrix: torch.Tensor, lower: torch.Tensor):
    batch, rows, n = matrix.shape
    if n != 160:
        raise ValueError('E2369 tcgen TRSM expects n=160')
    output = torch.empty_like(matrix)
    _e2369_tcgen_trsm160_kernel().launch(
        (batch, (rows + 63) // 64, 1),
        (128, 1, 1),
        (matrix, lower, output, batch, rows, n, 0, 0, rows, n, 0),
    )
    return output


@torch.no_grad()
def _e2373_tcgen_trsm176(matrix: torch.Tensor, lower: torch.Tensor):
    batch, rows, n = matrix.shape
    if n != 176:
        raise ValueError('E2373 tcgen TRSM expects n=176')
    output = torch.empty_like(matrix)
    _e2373_tcgen_trsm176_kernel().launch(
        (batch, (rows + 63) // 64, 1),
        (128, 1, 1),
        (matrix, lower, output, batch, rows, n, 0, 0, rows, n, 0),
    )
    return output


@torch.no_grad()
def _e2369_tcgen_inverse_lt(lower: torch.Tensor):
    batch, n, _ = lower.shape
    if n == 128:
        implementation = _e2369_tcgen_inverse128_kernel()
    elif n == 192:
        implementation = _e2369_tcgen_inverse192_kernel()
    else:
        raise ValueError('E2369 tcgen inverse expects n=128 or n=192')
    output = torch.empty_like(lower)
    implementation.launch(
        (batch, (n + 63) // 64, 1),
        (128, 1, 1),
        (lower, lower, output, batch, n, n, 0, 0, n, n, 0),
    )
    return output
