# Submission source part 01: Fixed-shape QR assets, active completions, and geometric solver building blocks.
# Concatenated in lexical order by scripts/build_submission.py.

_N352_GAU_T_SOURCE = '\n\n#include <cuda_fp16.h>\n\n__device__ __host__\nconstexpr int cdiv(int a, int b) { return (a + b - 1) / b; }\n\nconstexpr unsigned FULL_MASK = 0xffffffffu;\n\n__device__ __forceinline__\nfloat warp_sum(float value, int size = 32) {\n  #pragma unroll\n  for (int offset = size / 2; offset > 0; offset >>= 1)\n    value += __shfl_xor_sync(FULL_MASK, value, offset);\n  return value;\n}\n\ntemplate <int vec>\n__device__ inline\nvoid ldg_f32(float* dst, const float* src) {\n  if constexpr (vec == 4)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])\n                : "l"(src));\n  if constexpr (vec == 8)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),\n                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])\n                : "l"(src));\n}\n\ntemplate <int vec>\n__device__ inline\nvoid stg_f32(float* dst, const float* src) {\n  if constexpr (vec == 2)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]));\n  if constexpr (vec == 4)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));\n  if constexpr (vec == 8)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),\n                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));\n}\n\n__device__ inline\nfloat sqrt_approx(float value) {\n  float result;\n  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nfloat rcp_approx(float value) {\n  float result;\n  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nvoid fma_f32x2(float* accumulator, const float* left, const float* right) {\n  asm volatile(\n    "{"\n    ".reg .b64 a, b, c, d;\\n"\n    "mov.b64 c, {%0, %1};\\n"\n    "mov.b64 a, {%2, %3};\\n"\n    "mov.b64 b, {%4, %5};\\n"\n    "fma.rn.f32x2 d, a, b, c;\\n"\n    "mov.b64 {%0, %1}, d;\\n"\n    "}"\n    : "+f"(accumulator[0]), "+f"(accumulator[1])\n    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));\n}\n\ntemplate <int STRIDE>\n__device__ inline\nvoid build_t32_inverse_block(\n    const float* lower,\n    const float* tau,\n    float* inverse,\n    float* mid) {\n  constexpr int K = 32;\n  constexpr int HALF = 16;\n  const int tid = threadIdx.x;\n  const int warp = tid / 32;\n  const int lane = tid & 31;\n  const int half = lane >> 4;\n  const int sublane = lane & 15;\n  const int block = warp >> 3;\n  const int local_warp = warp & 7;\n  const int local_col = local_warp * 2 + half;\n  const int block_base = block * HALF;\n\n  float x = 0.0f;\n\n  #pragma unroll\n  for (int solve_row = 0; solve_row < HALF; ++solve_row) {\n    float partial =\n        lower[(block_base + solve_row) * STRIDE + block_base + sublane] * x;\n    partial = warp_sum(partial, HALF);\n    const float diagonal = solve_row == local_col ? 1.0f : 0.0f;\n    const float value =\n        (diagonal - partial) * tau[block_base + solve_row];\n\n    if (solve_row == sublane) {\n      x = value;\n      inverse[(block_base + solve_row) * STRIDE + block_base + local_col] = value;\n    }\n  }\n  __syncthreads();\n\n  if (tid < HALF * HALF) {\n    const int row = tid >> 4;\n    const int col = tid & 15;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < HALF; ++k) {\n      accum += lower[(HALF + row) * STRIDE + k] * inverse[k * STRIDE + col];\n    }\n    mid[row * HALF + col] = accum;\n  }\n  __syncthreads();\n\n  if (tid < HALF * HALF) {\n    const int row = tid >> 4;\n    const int col = tid & 15;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < HALF; ++k) {\n      accum += inverse[(HALF + row) * STRIDE + HALF + k] * mid[k * HALF + col];\n    }\n    inverse[(HALF + row) * STRIDE + col] = -accum;\n  }\n}\n\n__device__ inline\nvoid build_t64_block(\n    const float* gram,\n    const float* tau,\n    float* output,\n    float* lower,\n    float* inverse,\n    float* mid,\n    int gram_ld,\n    int output_ld,\n    int base,\n    int tau_stride_offset) {\n  constexpr int K = 64;\n  constexpr int TB_SIZE = 16 * 32;\n  const int tid = threadIdx.x;\n  const float* tau_b = tau + tau_stride_offset;\n\n  {\n    const int pack = tid;\n    const int row = pack / (K / 8);\n    const int col = (pack - row * (K / 8)) * 8;\n    float values[8];\n    ldg_f32<8>(values, gram + (base + row) * gram_ld + base + col);\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      lower[row * K + item_col] = item_col < row ? values[item] : 0.0f;\n    }\n  }\n  __syncthreads();\n\n  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);\n  build_t32_inverse_block<K>(lower + (32 * K + 32), tau_b + 32, inverse + (32 * K + 32), mid);\n  __syncthreads();\n\n  #pragma unroll\n  for (int item = 0; item < 2; ++item) {\n    const int elem = item * TB_SIZE + tid;\n    const int row = elem / 32;\n    const int col = elem - row * 32;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < 32; ++k) {\n      if (k >= col) {\n        accum += lower[(row + 32) * K + k] * inverse[k * K + col];\n      }\n    }\n    mid[row * 32 + col] = accum;\n  }\n  __syncthreads();\n\n  #pragma unroll\n  for (int item = 0; item < 2; ++item) {\n    const int elem = item * TB_SIZE + tid;\n    const int row = elem / 32;\n    const int col = elem - row * 32;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < 32; ++k) {\n      if (k <= row) {\n        accum += inverse[(row + 32) * K + (k + 32)] * mid[k * 32 + col];\n      }\n    }\n    inverse[(row + 32) * K + col] = -accum;\n  }\n  __syncthreads();\n\n  {\n    const int pack = tid;\n    const int row = pack / (K / 8);\n    const int col = (pack - row * (K / 8)) * 8;\n    float values[8];\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      values[item] = item_col <= row ? inverse[row * K + item_col] : 0.0f;\n    }\n    stg_f32<8>(output + (base + row) * output_ld + base + col, values);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid qr2_gau_t96(const float* gram, const float* tau, float* output, long long tau_stride) {\n  constexpr int K = 64;\n  constexpr int N = 96;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const float* gram_b = gram + batch * N * N;\n  const float* tau_b = tau + batch * tau_stride;\n  float* out_b = output + batch * N * N;\n\n  extern __shared__ float storage[];\n  float* lower = storage;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  build_t64_block(gram_b, tau_b, out_b, lower, inverse, mid, N, N, 0, 0);\n\n  if (tid < (K * 32 / 8)) {\n    const int pack = tid;\n    const int row = pack / (32 / 8);\n    const int col = (pack - row * (32 / 8)) * 8;\n    float zeros[8] = {};\n    stg_f32<8>(out_b + row * N + K + col, zeros);\n  }\n  __syncthreads();\n\n  if (tid < (32 * 32 / 8)) {\n    const int pack = tid;\n    const int row = pack / (32 / 8);\n    const int col = (pack - row * (32 / 8)) * 8;\n    float values[8];\n    ldg_f32<8>(values, gram_b + (K + row) * N + K + col);\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      lower[row * K + item_col] = item_col < row ? values[item] : 0.0f;\n    }\n  }\n  __syncthreads();\n\n  build_t32_inverse_block<K>(lower, tau_b + K, inverse, mid);\n  __syncthreads();\n\n  if (tid < (32 * 32 / 8)) {\n    const int pack = tid;\n    const int row = pack / (32 / 8);\n    const int col = (pack - row * (32 / 8)) * 8;\n    float values[8];\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      values[item] = item_col <= row ? inverse[row * K + item_col] : 0.0f;\n    }\n    stg_f32<8>(out_b + (K + row) * N + K + col, values);\n  }\n}\n\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid qr2_gau_t128(const float* gram, const float* tau, float* output, long long tau_stride) {\n  constexpr int K = 64;\n  constexpr int N = 128;\n  const int tid = threadIdx.x;\n  const int block = blockIdx.x & 1;\n  const int batch = blockIdx.x >> 1;\n  const int base = block * K;\n  const float* gram_b = gram + batch * N * N;\n  const float* tau_b = tau + batch * tau_stride;\n  float* out_b = output + batch * N * N;\n\n  extern __shared__ float storage[];\n  float* lower = storage;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  build_t64_block(gram_b, tau_b, out_b, lower, inverse, mid, N, N, base, base);\n\n  if (block == 0) {\n    const int pack = tid;\n    const int row = pack / (K / 8);\n    const int col = (pack - row * (K / 8)) * 8;\n    float zeros[8] = {};\n    stg_f32<8>(out_b + row * N + K + col, zeros);\n  }\n}\n\n\n\n'


@memo(maxsize=1)
def _n352_gau_t_image():
    return _fast_nvrtc_compile(_N352_GAU_T_SOURCE, 'qr2_gau_t128')


@memo(maxsize=1)
def _n352_gau_t_kernels():
    image = _n352_gau_t_image()
    return CUDAKernel(image, 'qr2_gau_t128'), CUDAKernel(image, 'qr2_gau_t96')


def _n1024_rhh_direct_source(right: bool):
    source = _N1024_GAU_PANEL_SOURCE
    template = source.index('template <int ROWS, int COLS, int N, int VEC_SIZE>')
    begin = source.index("  // emit V when it's not the last square QR", template)
    end = source.index('\n\n  const int col = panel_id', begin)
    if not right:
        body = (
            source[begin:end]
            .replace('v_fp32 += batch * ROWS * COLS;', 'v_fp32 += (long long)batch * ROWS * 192;')
            .replace('v_fp16 += batch * ROWS * COLS;', 'v_fp16 += (long long)batch * ROWS * 192;')
        )
    else:
        body = '  // Direct right-leaf output into the 192-column parent.\n  if constexpr (ROWS > COLS) {\n    constexpr int PROWS=ROWS+96;\n    v_fp32 += (long long)batch * PROWS * 192;\n    v_fp16 += (long long)batch * PROWS * 192;\n    constexpr int PANEL_SIZE=VEC_SIZE*ROWS;\n    #pragma unroll\n    for(int i=0;i<cdiv(PANEL_SIZE,32*4);++i) {\n      const int idx=(i*32+lane)*4;\n      if(idx<PANEL_SIZE) {\n        const int local_col=idx/ROWS;\n        const int local_row=idx-local_col*ROWS;\n        const int target_col=96+panel_id*VEC_SIZE+local_col;\n        const int target=target_col*PROWS+96+local_row;\n        const float4 value=*reinterpret_cast<float4*>(\n            reflectors+local_panel_id*PANEL_SIZE+idx);\n        *reinterpret_cast<float4*>(v_fp32+target)=value;\n        reinterpret_cast<half2*>(v_fp16+target)[0]=\n            __float22half2_rn({value.x,value.y});\n        reinterpret_cast<half2*>(v_fp16+target)[1]=\n            __float22half2_rn({value.z,value.w});\n      }\n    }\n    for(int e=lane;e<VEC_SIZE*96;e+=32) {\n      const int local_col=e/96;\n      const int local_row=e-local_col*96;\n      const int target=(96+panel_id*VEC_SIZE+local_col)*PROWS+local_row;\n      v_fp32[target]=0.f;\n      v_fp16[target]=__float2half_rn(0.f);\n    }\n  }'
    return source[:begin] + body + source[end:]


@memo(maxsize=1)
def _n1024_rhh_left_kernels():
    source = _fast_only_cuda_kernels(_n1024_rhh_direct_source(False), _N1024_GAU_PANEL_NAMES[:4])
    image = _fast_nvrtc_compile(source, 'qr2_n1024_rhh_direct_left')
    return tuple(CUDAKernel(image, name) for name in _N1024_GAU_PANEL_NAMES[:4])


@memo(maxsize=1)
def _n1024_rhh_right_kernels():
    source = _fast_only_cuda_kernels(_n1024_rhh_direct_source(True), _N1024_GAU_PANEL_NAMES[:4])
    image = _fast_nvrtc_compile(source, 'qr2_n1024_rhh_direct_right')
    return tuple(CUDAKernel(image, name) for name in _N1024_GAU_PANEL_NAMES[:4])


_N1024_RHH_T_NAME = 'qr2_n1024_rhh_t192'
_N1024_RHH_T_SOURCE = '\nextern "C" __global__ __launch_bounds__(256,1) void\nqr2_n1024_rhh_t192(const float* __restrict__ t0,\n                   const float* __restrict__ t1,\n                   const float* __restrict__ bottom,\n                   float* __restrict__ parent) {\n  constexpr int P=96,P2=192;\n  const int batch=blockIdx.x,quadrant=blockIdx.y,tid=threadIdx.x;\n  t0+=(long long)batch*P*P;\n  t1+=(long long)batch*P*P;\n  bottom+=(long long)batch*P*P;\n  parent+=(long long)batch*P2*P2;\n  const int rb=(quadrant>>1)*P,cb=(quadrant&1)*P;\n  for(int q=tid;q<P*(P/4);q+=blockDim.x) {\n    const int row=q/(P/4),col=(q-row*(P/4))*4;\n    float4 value;\n    if(quadrant==0)\n      value=*reinterpret_cast<const float4*>(t0+row*P+col);\n    else if(quadrant==1)\n      value=make_float4(0.f,0.f,0.f,0.f);\n    else if(quadrant==2) {\n      value=*reinterpret_cast<const float4*>(bottom+row*P+col);\n      value=make_float4(-value.x,-value.y,-value.z,-value.w);\n    } else\n      value=*reinterpret_cast<const float4*>(t1+row*P+col);\n    *reinterpret_cast<float4*>(parent+(rb+row)*P2+cb+col)=value;\n  }\n}\n'


@memo(maxsize=1)
def _n1024_rhh_t_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_N1024_RHH_T_SOURCE, _N1024_RHH_T_NAME), _N1024_RHH_T_NAME
    )


def _n1024_rhh_leaf_factor(h, tau, index: int, offset: int, parent_v, parent_h, right: bool):
    batch = int(h.shape[0])
    rows = N1024 - int(offset)
    panel = h[:, offset:, offset : offset + 96]
    panel_tau = tau[:, offset : offset + 96]
    kernels = _n1024_rhh_right_kernels() if right else _n1024_rhh_left_kernels()
    kernels[index].launch(
        grid=(batch * 2, 1, 1),
        block=(384, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    if right:
        v = parent_v[:, 96:, 96:]
        vh = parent_h[:, 96:, 96:]
    else:
        v = parent_v[:, :, :96]
        vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.transpose(1, 2), vh, out_dtype=torch.float32)
    tt = torch.empty_like(gram)
    t96 = _n352_gau_t_kernels()[1]
    t96.launch(
        grid=(batch, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, tt, int(tau.stride(0))],
    )
    mid = torch.bmm(gram[:, 64:, :64], tt[:, :64, :64])
    torch.baddbmm(tt[:, 64:, :64], tt[:, 64:, 64:], mid, beta=0.0, alpha=-1.0, out=tt[:, 64:, :64])
    return v, vh, tt


_ACTIVE352_LEFT_NAME = 'active352_qr_left96_rows832_parent160'
_ACTIVE352_RIGHT_NAME = 'active352_qr_right64_rows736_parent160'
_ACTIVE352_T64_NAME = 'active352_qr_t64'
_ACTIVE352_T160_NAME = 'active352_qr_assemble_t160'


def _active352_left_source():
    source = _n1024_rhh_direct_source(False)
    source = source.replace('qr2_gau_n1024_p2', _ACTIVE352_LEFT_NAME, 1)
    source = source.replace(
        'v_fp32 += (long long)batch * ROWS * 192;', 'v_fp32 += (long long)batch * ROWS * 160;', 1
    ).replace(
        'v_fp16 += (long long)batch * ROWS * 192;', 'v_fp16 += (long long)batch * ROWS * 160;', 1
    )
    return source


def _active352_right_source():
    source = _n1024_rhh_direct_source(True)
    source = (
        source.replace('qr2_gau_n1024_p3', _ACTIVE352_RIGHT_NAME, 1)
        .replace('qr2_gau_panel_body<736, 96, 1024, 4>', 'qr2_gau_panel_body<736, 64, 1024, 4>', 1)
        .replace(
            'v_fp32 += (long long)batch * PROWS * 192;',
            'v_fp32 += (long long)batch * PROWS * 160;',
            1,
        )
        .replace(
            'v_fp16 += (long long)batch * PROWS * 192;',
            'v_fp16 += (long long)batch * PROWS * 160;',
            1,
        )
    )
    return source


_ACTIVE352_T64_WRAPPER = f'''
extern "C" __global__ __launch_bounds__(512, 1)
void {_ACTIVE352_T64_NAME}(
    const float* gram,
    const float* tau,
    float* output,
    long long tau_stride) {{
  constexpr int N = 64;
  const int batch = blockIdx.x;
  const float* gram_b = gram + (long long)batch * N * N;
  const float* tau_b = tau + batch * tau_stride;
  float* out_b = output + (long long)batch * N * N;
  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + N * N;
  float* mid = inverse + N * N;
  build_t64_block(
      gram_b, tau_b, out_b, lower, inverse, mid, N, N, 0, 0);
}}
'''
_ACTIVE352_T160_SOURCE = f'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 1)
void {_ACTIVE352_T160_NAME}(
    const float* t0,
    const float* t1,
    const float* bottom,
    float* output,
    int batch) {{
  constexpr int LEFT = 96;
  constexpr int RIGHT = 64;
  constexpr int N = 160;
  const int matrix = blockIdx.x;
  if (matrix >= batch) return;
  t0 += (long long)matrix * LEFT * LEFT;
  t1 += (long long)matrix * RIGHT * RIGHT;
  bottom += (long long)matrix * RIGHT * LEFT;
  output += (long long)matrix * N * N;
  for (int index = threadIdx.x; index < N * N; index += blockDim.x) {{
    const int row = index / N;
    const int column = index - row * N;
    float value = 0.0f;
    if (row < LEFT && column < LEFT)
      value = t0[row * LEFT + column];
    else if (row >= LEFT && column < LEFT)
      value = -bottom[(row - LEFT) * LEFT + column];
    else if (row >= LEFT && column >= LEFT)
      value = t1[(row - LEFT) * RIGHT + column - LEFT];
    output[index] = value;
  }}
}}
'''


@memo(maxsize=1)
def _active352_left_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_active352_left_source(), _ACTIVE352_LEFT_NAME), _ACTIVE352_LEFT_NAME
    )


@memo(maxsize=1)
def _active352_right_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_active352_right_source(), _ACTIVE352_RIGHT_NAME), _ACTIVE352_RIGHT_NAME
    )


@memo(maxsize=1)
def _active352_t64_kernel():
    source = _N352_GAU_T_SOURCE + _ACTIVE352_T64_WRAPPER
    return CUDAKernel(_fast_nvrtc_compile(source, _ACTIVE352_T64_NAME), _ACTIVE352_T64_NAME)


@memo(maxsize=1)
def _active352_t160_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_ACTIVE352_T160_SOURCE, _ACTIVE352_T160_NAME), _ACTIVE352_T160_NAME
    )


@torch.no_grad()
def _active352_factor_leaf96(h, tau, parent_v, parent_h):
    batch = h.shape[0]
    rows = 832
    panel = h[:, 192:, 192:288]
    panel_tau = tau[:, 192:288]
    _active352_left_kernel().launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
    )
    v = parent_v[:, :, :96]
    vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.mT, vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    _n352_gau_t_kernels()[1].launch(
        (batch, 1, 1),
        (512, 1, 1),
        (gram, panel_tau, triangular, int(tau.stride(0))),
        shared_mem=36864,
    )
    mid = torch.bmm(gram[:, 64:, :64], triangular[:, :64, :64])
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        mid,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    return v, vh, triangular


@torch.no_grad()
def _active352_factor_leaf64(h, tau, parent_v, parent_h):
    batch = h.shape[0]
    rows = 736
    panel = h[:, 288:, 288:352]
    panel_tau = tau[:, 288:352]
    _active352_right_kernel().launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 32 + 64) * 4 + 64 * 8,
    )
    v = parent_v[:, 96:, 96:160]
    vh = parent_h[:, 96:, 96:160]
    gram = torch.bmm(vh.mT, vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    _active352_t64_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (gram, panel_tau, triangular, int(tau.stride(0))),
        shared_mem=3 * 64 * 64 * 4,
    )
    return v, vh, triangular


@torch.no_grad()
def _active352_factor_pair160(h, tau):
    batch = h.shape[0]
    rows = 832
    v160 = torch.empty((batch, 160, rows), device=h.device).transpose(1, 2)
    h160 = torch.empty((batch, 160, rows), device=h.device, dtype=torch.float16).transpose(1, 2)
    v160.zero_()
    h160.zero_()
    v0, h0, t0 = _active352_factor_leaf96(h, tau, v160, h160)
    right_panel = h[:, 192:, 288:352]
    transformed = t0 @ (v0.mT @ right_panel)
    torch.baddbmm(
        right_panel,
        h0,
        transformed.half(),
        beta=1.0,
        alpha=-1.0,
        out=right_panel,
        out_dtype=torch.float32,
    )
    _, h1, t1 = _active352_factor_leaf64(h, tau, v160, h160)
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = t1 @ cross.mT @ t0
    t160 = torch.empty((batch, 160, 160), device=h.device)
    _active352_t160_kernel().launch((batch, 1, 1), (256, 1, 1), (t0, t1, bottom, t160, batch))
    return v160, t160


@torch.no_grad()
def _active352_completion(matrix: torch.Tensor):
    batch = matrix.shape[0]
    h = torch.empty((batch, 1024, 1024), device=matrix.device)
    h[:, :, :352] = matrix
    tau = torch.empty((batch, 1024), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        first = _factor_pair(None, h, tau, 0, 0, 352)
        second_v, second_t = _active352_factor_pair160(h, tau)
        result = _e392_batched_identity1024(batch, matrix.device)
        first_replay = True
        for offset, reflector, triangular in reversed(
            ((0, first[0], first[1]), (192, second_v, second_t))
        ):
            active = result[:, offset:, offset:] if offset else result
            projection = reflector.mT if first_replay else reflector.mT @ active
            transformed = triangular.mT @ projection
            torch.baddbmm(active, reflector, transformed, beta=1.0, alpha=-1.0, out=active)
            first_replay = False
        gram = result.mT @ result
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        result = result @ gram
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _normalize_columns_kernel(
    matrix,
    rows: tl.constexpr,
    columns: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    program = tl.program_id(0)
    column_blocks = triton.cdiv(columns, block_columns)
    batch = program // column_blocks
    column_block = program - batch * column_blocks
    row = tl.arange(0, block_rows)[:, None]
    column = column_block * block_columns + tl.arange(0, block_columns)[None, :]
    mask = (row < rows) & (column < columns)
    tl_cuda.gdc_wait()
    offsets = batch * rows * columns + row * columns + column
    value = tl.load(matrix + offsets, mask=mask, other=0.0).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.maximum(tl.sum(value * value, axis=0), 1e-40))
    tl.store(matrix + offsets, value * inverse_norm, mask=mask)
    tl_cuda.gdc_launch_dependents()


@triton.jit
def _e1977_normalize_columns_strided_kernel(
    matrix,
    batch_stride,
    row_stride,
    rows: tl.constexpr,
    columns: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    program = tl.program_id(0)
    column_blocks = triton.cdiv(columns, block_columns)
    batch = program // column_blocks
    column_block = program - batch * column_blocks
    row = tl.arange(0, block_rows)[:, None]
    column = column_block * block_columns + tl.arange(0, block_columns)[None, :]
    mask = (row < rows) & (column < columns)
    tl_cuda.gdc_wait()
    offsets = batch * batch_stride + row * row_stride + column
    value = tl.load(matrix + offsets, mask=mask, other=0.0).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.maximum(tl.sum(value * value, axis=0), 1e-40))
    tl.store(matrix + offsets, value * inverse_norm, mask=mask)
    tl_cuda.gdc_launch_dependents()


def _e1977_normalize_columns_strided_(matrix: torch.Tensor):
    batch, rows, columns = matrix.shape
    block_columns = 16
    _e1977_normalize_columns_strided_kernel[batch * triton.cdiv(columns, block_columns),](
        matrix,
        matrix.stride(0),
        matrix.stride(1),
        rows=rows,
        columns=columns,
        block_rows=triton.next_power_of_2(rows),
        block_columns=block_columns,
        num_warps=8,
        num_stages=1,
        launch_pdl=True,
    )
    return matrix


def normalize_columns_(matrix: torch.Tensor, *, use_pdl: bool = True):
    if matrix.ndim != 3 or matrix.dtype is not torch.float32 or not matrix.is_cuda:
        raise ValueError('matrix must be a rank-3 CUDA torch.float32 tensor')
    if not matrix.is_contiguous():
        raise ValueError('matrix must be contiguous')
    batch, rows, columns = matrix.shape
    if rows > 1024:
        raise ValueError('the prototype supports at most 1024 rows')
    launch_pdl = bool(use_pdl and torch.cuda.get_device_capability()[0] >= 9)
    block_columns = 16
    _normalize_columns_kernel[batch * triton.cdiv(columns, block_columns),](
        matrix,
        rows=rows,
        columns=columns,
        block_rows=triton.next_power_of_2(rows),
        block_columns=block_columns,
        num_warps=8,
        num_stages=1,
        launch_pdl=launch_pdl,
    )
    return matrix


@triton.jit
def _e1611_normalize_copy_strided_kernel(
    source,
    output,
    source_batch_stride,
    source_row_stride,
    rows: tl.constexpr,
    columns: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    program = tl.program_id(0)
    column_blocks = triton.cdiv(columns, block_columns)
    batch = program // column_blocks
    column_block = program - batch * column_blocks
    row = tl.arange(0, block_rows)[:, None]
    column = column_block * block_columns + tl.arange(0, block_columns)[None, :]
    mask = (row < rows) & (column < columns)
    tl_cuda.gdc_wait()
    value = tl.load(
        source + batch * source_batch_stride + row * source_row_stride + column,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.maximum(tl.sum(value * value, axis=0), 1e-40))
    tl.store(
        output + batch * rows * columns + row * columns + column, value * inverse_norm, mask=mask
    )
    tl_cuda.gdc_launch_dependents()


def _e1611_normalize_copy_strided(matrix: torch.Tensor):
    batch, rows, columns = matrix.shape
    output = torch.empty((batch, rows, columns), device=matrix.device, dtype=matrix.dtype)
    block_columns = 16
    _e1611_normalize_copy_strided_kernel[batch * triton.cdiv(columns, block_columns),](
        matrix,
        output,
        matrix.stride(0),
        matrix.stride(1),
        rows=rows,
        columns=columns,
        block_rows=triton.next_power_of_2(rows),
        block_columns=block_columns,
        num_warps=8,
        num_stages=1,
        launch_pdl=True,
    )
    return output


def _rademacher_probes(n: int, count: int, device: torch.device):
    if count > n:
        raise ValueError('Walsh probes require count <= n')
    index = torch.arange(n, device=device, dtype=torch.int64)[:, None]
    masks = torch.arange(count, device=device, dtype=torch.int64)[None, :]
    parity = index & masks
    parity = torch.bitwise_xor(parity, parity >> 4)
    parity = torch.bitwise_xor(parity, parity >> 2)
    parity = torch.bitwise_xor(parity, parity >> 1) & 1
    return torch.where(parity == 0, 1.0, -1.0) / n**0.5


@torch.no_grad()
def stochastic_lanczos_stats(matrix: torch.Tensor, *, steps: int = 32, probes: int = 8):
    batch, n, _ = matrix.shape
    current = _rademacher_probes(n, probes, matrix.device)[None].expand(batch, -1, -1).clone()
    previous = torch.zeros_like(current)
    beta = torch.zeros((batch, 1, probes), device=matrix.device)
    diagonal = []
    off_diagonal = []
    for iteration in range(steps):
        product = matrix @ current - beta * previous
        alpha = (current * product).sum(dim=1, keepdim=True)
        product -= current * alpha
        next_beta = torch.linalg.vector_norm(product, dim=1, keepdim=True).clamp_min_(1e-20)
        diagonal.append(alpha[:, 0])
        if iteration + 1 < steps:
            off_diagonal.append(next_beta[:, 0])
        previous, current, beta = current, product / next_beta, next_beta
    diagonal_tensor = torch.stack(diagonal, dim=-1)
    off_diagonal_tensor = torch.stack(off_diagonal, dim=-1)
    tridiagonal = (
        torch.diag_embed(diagonal_tensor)
        + torch.diag_embed(off_diagonal_tensor, offset=1)
        + torch.diag_embed(off_diagonal_tensor, offset=-1)
    )
    nodes, vectors = torch.linalg.eigh(tridiagonal.reshape(batch * probes, steps, steps))
    nodes = nodes.reshape(batch, probes, steps)
    weights = vectors[:, 0, :].square().reshape(batch, probes, steps)
    sorted_nodes, order = nodes.reshape(batch, -1).sort(dim=-1)
    sorted_weights = weights.reshape(batch, -1).gather(1, order) / probes
    median_index = (sorted_weights.cumsum(dim=-1) < 0.5).sum(dim=-1)
    median_index.clamp_max_(probes * steps - 1)
    median = sorted_nodes.gather(1, median_index[:, None])[:, 0]
    return median, sorted_nodes[:, 0], sorted_nodes[:, -1]


_BLOCK_INVERSE_RANKS = frozenset((128, 170, 256, 342))
_RECURSIVE_INVERSE_RANKS = frozenset((170, 342))
_RECURSIVE_INVERSE_MIN_BATCH = 128
_MIN_SPECTRAL_SPLIT_DIM = 64
_LAPACK_ROOT_DIM = 512
_LAPACK_CHILD_DIM = 256
_N512_ACTIVE_COLUMN_COUNTS = frozenset((384, 512))
_N1024_ACTIVE_COLUMN_COUNTS = frozenset((256, 320, 384))


@torch.no_grad()
def _owned_right_solve1024(matrix: torch.Tensor, lower: torch.Tensor, *, trsm_fn=None):
    _, rows, rank = matrix.shape
    if rank != 1024:
        raise ValueError('owned solve requires rank 1024')
    if trsm_fn is None:
        trsm_fn = _e084_trsm256_tensor_strided
    output = torch.empty_like(matrix)
    panel = 256
    for index in range(4):
        start = index * panel
        diagonal = lower[:, start : start + panel, start : start + panel].contiguous()
        if index == 0:
            source = matrix
            source_columns = 1024
        else:
            source = torch.baddbmm(
                matrix[:, :, start : start + panel],
                output[:, :, :start],
                lower[:, start : start + panel, :start].mT,
                beta=1.0,
                alpha=-1.0,
            )
            source_columns = panel
        trsm_fn(
            source,
            diagonal,
            source_rows=rows,
            source_columns=source_columns,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=start,
        )
    return output


@torch.no_grad()
def block_inverse_triangular_solve(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    precision: str = 'highest',
    trsm_fn=None,
):
    batch, _, rank = matrix.shape
    if rank == 1024:
        return _owned_right_solve1024(matrix, lower, trsm_fn=trsm_fn)
    if (
        rank not in _BLOCK_INVERSE_RANKS
        or rank in _RECURSIVE_INVERSE_RANKS
        and batch < _RECURSIVE_INVERSE_MIN_BATCH
    ):
        return torch.linalg.solve_triangular(lower, matrix.mT, upper=False).mT
    if rank in _RECURSIVE_INVERSE_RANKS:

        def recursive_inverse(factor: torch.Tensor):
            local_rank = factor.shape[-1]
            if local_rank <= 96:
                local_eye = torch.eye(local_rank, device=factor.device).expand(
                    factor.shape[0], -1, -1
                )
                return torch.linalg.solve_triangular(factor.contiguous(), local_eye, upper=False)
            split = (local_rank // 2 + 7) // 8 * 8
            left = recursive_inverse(factor[:, :split, :split].contiguous())
            right = recursive_inverse(factor[:, split:, split:].contiguous())
            inverse = torch.zeros_like(factor)
            inverse[:, :split, :split] = left
            inverse[:, split:, split:] = right
            inverse[:, split:, :split] = -(right @ factor[:, split:, :split]) @ left
            return inverse

        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(precision)
        inverse = recursive_inverse(lower)
        result = matrix @ inverse.mT
        torch.set_float32_matmul_precision(previous_precision)
        return result
    block = 64
    blocks = rank // block
    diagonal = (
        torch.stack(
            [
                lower[:, start : start + block, start : start + block]
                for start in range(0, rank, block)
            ],
            dim=1,
        )
        .reshape(batch * blocks, block, block)
        .contiguous()
    )
    eye = torch.eye(block, device=matrix.device).expand(batch * blocks, -1, -1)
    diagonal_inverse = torch.linalg.solve_triangular(diagonal, eye, upper=False).reshape(
        batch, blocks, block, block
    )
    inverse = torch.zeros_like(lower)
    for index, start in enumerate(range(0, rank, block)):
        inverse[:, start : start + block, start : start + block] = diagonal_inverse[:, index]
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    for start in range(0, rank, 2 * block):
        left = inverse[:, start : start + block, start : start + block]
        right = inverse[:, start + block : start + 2 * block, start + block : start + 2 * block]
        coupling = lower[:, start + block : start + 2 * block, start : start + block]
        inverse[:, start + block : start + 2 * block, start : start + block] = (
            -(right @ coupling) @ left
        )
    if rank == 256:
        inverse[:, 128:, :128] = (
            -(inverse[:, 128:, 128:] @ lower[:, 128:, :128]) @ inverse[:, :128, :128]
        )
    result = matrix @ inverse.mT
    torch.set_float32_matmul_precision(previous_precision)
    return result


@torch.no_grad()
def cholesky_orthonormalize(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1e-05,
    final_ridge: float = 1e-08,
    inverse_precision: str = 'highest',
    gram_precision: str = 'highest',
    check_cholesky_errors: bool = True,
    trsm_fn=None,
):
    result = matrix
    batch, _, rank = result.shape
    for pass_index in range(passes):
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous_precision)
        diagonal_scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        gram.diagonal(dim1=-2, dim2=-1).add_(pass_ridge * diagonal_scale[:, None])
        if check_cholesky_errors:
            lower = torch.linalg.cholesky(gram)
        else:
            lower = torch.linalg.cholesky_ex(gram, check_errors=False)[0]
        result = block_inverse_triangular_solve(
            result, lower, precision=inverse_precision, trsm_fn=trsm_fn
        )
    return result


@torch.no_grad()
def _dense2048_minimax4_orthonormalize(matrix: torch.Tensor):
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        gram = matrix.mT @ matrix
        batch, rank, _ = gram.shape
        identity = torch.eye(rank, device=matrix.device, dtype=matrix.dtype).expand(batch, -1, -1)
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
        # Absorb the Gram scale into the initial diagonal.  This is the same
        # minimax polynomial in unscaled coordinates, without materializing a
        # full divided operator or applying a final full-matrix scale pass.
        diagonal = (1.33634625 / alpha[:, 0]).sqrt()
        inverse_root = torch.diag_embed(diagonal[:, None].expand(-1, rank))
        for coefficient in (1.44951506, 1.35477029, 1.01066908, 0.34224671):
            inner = gram @ inverse_root
            error = torch.baddbmm(identity, inverse_root, inner, beta=1.0, alpha=-1.0)
            factor = torch.baddbmm(error, error, error, beta=0.5, alpha=coefficient)
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            inverse_root = inverse_root @ factor
        return matrix @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@torch.no_grad()
def _asymmetric_split_finish(
    matrix: torch.Tensor,
    eye: torch.Tensor,
    low_projector: torch.Tensor,
    low: torch.Tensor,
    *,
    range_iterations: int,
    reorthogonalize_every: int,
    orthogonalize_fn,
    power_range_iteration: bool,
    high_iterations: int,
    direct_complement: bool,
    normalize_high: bool,
    complete_qr: bool = False,
    skip_final_low_cqr: bool = False,
    minimax_high_checkpoint: bool = False,
    high_orthogonalize_fn=None,
    diagonal_children: bool = False,
    direct_qr_workspace: bool = False,
):
    qr_workspace = None
    if power_range_iteration:
        operator = low_projector
        power = 1
        while power < reorthogonalize_every:
            operator = operator @ operator
            power *= 2
        for _ in range(range_iterations // reorthogonalize_every):
            low = operator @ low
            low = orthogonalize_fn(
                low, passes=1, ridge=1e-06, final_ridge=1e-08, inverse_precision='highest'
            )
    else:
        for iteration in range(range_iterations):
            direct_workspace = (
                direct_qr_workspace
                and complete_qr
                and skip_final_low_cqr
                and matrix.shape[-1] == 1024
                and low.shape[-1] == 512
                and iteration + 1 == range_iterations
            )
            if direct_workspace:
                qr_workspace = torch.empty(
                    (low.shape[0], 1024, 1024), device=low.device, dtype=low.dtype
                )
                next_low = qr_workspace[:, :, :512]
                torch.bmm(low_projector, low, out=next_low)
                low = next_low
            else:
                low = low_projector @ low
            if (iteration + 1) % reorthogonalize_every == 0:
                if skip_final_low_cqr and complete_qr and iteration + 1 == range_iterations:
                    if qr_workspace is None:
                        normalize_columns_(low)
                    else:
                        _e1977_normalize_columns_strided_(low)
                else:
                    low = orthogonalize_fn(
                        low, passes=1, ridge=1e-06, final_ridge=1e-08, inverse_precision='highest'
                    )
            else:
                normalize_columns_(low)
    batch, n, rank = low.shape
    if complete_qr:
        if n == 1024 and rank == 512:
            basis = compact_wy_orthogonalize_1024x384(
                None,
                low if qr_workspace is not None else low.contiguous(),
                complete=True,
                newton_steps=0,
                paired_replay='first',
                prefilled_h=qr_workspace,
            )
        elif n == 768 and rank == 384:
            basis = _nearrank_complete_qr768(low.contiguous())
        elif n == 512 and rank == 256 and direct_complement:
            basis = _lapack_active256_complete(low.contiguous())
        else:
            raise ValueError('complete split QR requires 1024x512, 768x384, or 512x256')
        product = basis.mT @ matrix
        children = torch.empty(
            (2 * batch, rank, rank), device=matrix.device, dtype=matrix.dtype
        )
        torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=children[:batch])
        torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=children[batch:])
        return basis, children
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    if direct_complement:
        high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
    elif n > 1024 and n == 2 * rank and high_iterations == 1 and not normalize_high:
        high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
    else:
        high_projector = eye - low_projector
        high = eye[:, :, rank:].clone()
        torch.set_float32_matmul_precision(previous)
        for _ in range(high_iterations):
            high = high_projector @ high
            if normalize_high:
                normalize_columns_(high)
        torch.set_float32_matmul_precision('highest')
        high -= low @ (low.mT @ high)
    torch.set_float32_matmul_precision(previous)
    if minimax_high_checkpoint:
        high = _dense2048_minimax4_orthonormalize(high)
    else:
        high_fn = orthogonalize_fn if high_orthogonalize_fn is None else high_orthogonalize_fn
        high = high_fn(high, passes=1, ridge=1e-06, final_ridge=1e-08, inverse_precision='highest')
    basis = torch.cat((low, high), dim=-1)
    if diagonal_children:
        product = basis.mT @ matrix
        children = torch.empty(
            (2 * batch, rank, rank), device=matrix.device, dtype=matrix.dtype
        )
        torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=children[:batch])
        torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=children[batch:])
    else:
        transformed = basis.mT @ matrix @ basis
        children = torch.cat(
            (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
        ).contiguous()
    return basis, children


@torch.no_grad()
def _e2248_nonic_sign_step(sign: torch.Tensor, *, slope: float):
    cubic = 105.0 / 16.0 - 4.0 * slope
    quintic = 6.0 * slope - 189.0 / 16.0
    septic = 135.0 / 16.0 - 4.0 * slope
    nonic = slope - 35.0 / 16.0
    square = torch.bmm(sign, sign)
    fourth = torch.bmm(square, square)
    tail = square.mul(septic)
    tail.add_(fourth, alpha=nonic)
    polynomial = torch.bmm(fourth, tail)
    polynomial.add_(square, alpha=cubic)
    polynomial.add_(fourth, alpha=quintic)
    polynomial.diagonal(dim1=-2, dim2=-1).add_(slope)
    return torch.bmm(sign, polynomial)


@torch.no_grad()
def spectral_split_fast_cholesky(
    matrix: torch.Tensor,
    *,
    sign_iterations: int = 8,
    range_iterations: int = 6,
    reorthogonalize_every: int = 1,
    lanczos_steps: int = 32,
    lanczos_probes: int = 8,
    range_cholesky_passes: int = 2,
    fused_sign_update: bool = False,
    final_cholesky_passes: int = 2,
    skip_final_high_checkpoint: bool = False,
    center_mode: str = 'adaptive',
    center_probe_iterations: int = 7,
    block_inverse_precision: str = 'highest',
    center_trace_fraction: float | None = None,
    power_range_iteration: bool = False,
    known_lapack_bounds: bool = False,
    known_positive_logspace_bounds: bool = False,
    uniform_density_factor: float = 1.1,
    orthogonalize_fn=None,
    joined_power_range: bool = False,
    lanczos_stats_fn=None,
    low_precision_sign: bool = False,
    asymmetric_high_iterations: int | None = None,
    asymmetric_direct_complement: bool = False,
    asymmetric_normalize_high: bool = False,
    asymmetric_complete_qr: bool = False,
    asymmetric_skip_final_low_cqr: bool = False,
    asymmetric_minimax_high_checkpoint: bool = False,
    asymmetric_high_orthogonalize_fn=None,
    diagonal_children: bool = False,
    asymmetric_direct_qr_workspace: bool = False,
    nonic_sign: bool = False,
):
    batch, n, _ = matrix.shape
    if n < _MIN_SPECTRAL_SPLIT_DIM or n % 2:
        raise ValueError('matrix size must be even and at least 64')
    rank = n // 2
    if orthogonalize_fn is None:
        orthogonalize_fn = cholesky_orthonormalize
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    trace_center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    if known_positive_logspace_bounds:
        lanczos_median = trace_center
        total_rank = 384
        ratio = 1e1 ** (1.0 / (total_rank - 1))
        if n == total_rank:
            mean = 0.1 * (ratio**total_rank - 1.0) / ((ratio - 1.0) * total_rank)
            scale = trace_center / mean
            lower = 0.1 * scale
            upper = scale
        elif n == total_rank // 2 and batch % 2 == 0:
            parent_batch = batch // 2
            half = total_rank // 2
            low_min = 0.1
            low_max = 0.1 * ratio ** (half - 1)
            high_min = 0.1 * ratio**half
            high_max = 1.0
            low_mean = 0.1 * (ratio**half - 1.0) / ((ratio - 1.0) * half)
            high_mean = high_min * (ratio**half - 1.0) / ((ratio - 1.0) * half)
            low_scale = trace_center[:parent_batch] / low_mean
            high_scale = trace_center[parent_batch:] / high_mean
            lower = torch.cat((low_min * low_scale, high_min * high_scale))
            upper = torch.cat((low_max * low_scale, high_max * high_scale))
        else:
            raise ValueError('known positive logspace bounds require n=384 or paired n=192')
    elif known_lapack_bounds:
        lanczos_median = trace_center
        if n == _LAPACK_ROOT_DIM:
            lower = torch.full_like(trace_center, -1.0)
            upper = torch.full_like(trace_center, 1.0)
        elif n == _LAPACK_CHILD_DIM and batch % 2 == 0:
            parent_batch = batch // 2
            lower = torch.cat(
                (
                    torch.full_like(trace_center[:parent_batch], -1.0),
                    torch.full_like(trace_center[parent_batch:], -0.1),
                )
            )
            upper = torch.cat(
                (
                    torch.full_like(trace_center[:parent_batch], 0.1),
                    torch.full_like(trace_center[parent_batch:], 1.0),
                )
            )
        else:
            raise ValueError('known LAPACK bounds require n=512 or paired n=256')
    else:
        stats_fn = stochastic_lanczos_stats if lanczos_stats_fn is None else lanczos_stats_fn
        lanczos_median, lower, upper = stats_fn(matrix, steps=lanczos_steps, probes=lanczos_probes)
    spectral_scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1e-20)
    center = torch.where(
        (lower >= -0.01 * spectral_scale) | (upper <= 0.01 * spectral_scale),
        lanczos_median,
        trace_center,
    )

    def effective_rank(candidate: torch.Tensor, iterations: int | None = None):
        local_radius = (
            torch.maximum((lower - candidate).abs(), (upper - candidate).abs()).clamp_min(1e-20)
            * 1.2
        )
        estimate = _shift_scale_symmetric(matrix, candidate, local_radius)
        for _ in range(center_probe_iterations if iterations is None else iterations):
            if fused_sign_update:
                square = estimate @ estimate
                estimate = torch.baddbmm(estimate, estimate, square, beta=1.5, alpha=-0.5)
            else:
                estimate = 0.5 * estimate @ (3.0 * eye - estimate @ estimate)
                estimate = 0.5 * (estimate + estimate.mT)
        return 0.5 * (n - estimate.diagonal(dim1=-2, dim2=-1).sum(dim=-1))

    if center_mode == 'secant':
        trace_rank = effective_rank(trace_center)
        lanczos_rank = effective_rank(lanczos_median)
        denominator = lanczos_rank - trace_rank
        safe_denominator = torch.where(
            denominator.abs() > 0.5,
            denominator,
            torch.where(
                denominator >= 0.0, torch.ones_like(denominator), -torch.ones_like(denominator)
            ),
        )
        center = (
            trace_center + (rank - trace_rank) * (lanczos_median - trace_center) / safe_denominator
        )
        center = torch.maximum(lower, torch.minimum(upper, center))
    elif center_mode == 'zero_linear':
        zero = torch.zeros_like(trace_center)
        zero_rank = effective_rank(zero)
        center = (rank - zero_rank) * (1.1 * spectral_scale / rank)
        center = torch.maximum(lower, torch.minimum(upper, center))
    elif center_mode == 'uniform_newton':
        trace_rank = effective_rank(trace_center)
        center = trace_center + (rank - trace_rank) * (
            uniform_density_factor * (upper - lower) / float(n)
        )
        center = torch.maximum(lower, torch.minimum(upper, center))
    elif center_mode == 'uniform_newton2':
        trace_rank = effective_rank(trace_center)
        center = trace_center + (rank - trace_rank) * (
            uniform_density_factor * (upper - lower) / float(n)
        )
        center = torch.maximum(lower, torch.minimum(upper, center))
        corrected_rank = effective_rank(center, iterations=10)
        center = center + (rank - corrected_rank) * (1.25 * (upper - lower) / float(n))
        center = torch.maximum(lower, torch.minimum(upper, center))
    elif center_mode == 'trace':
        center = trace_center
    elif center_mode == 'trace_fraction':
        if center_trace_fraction is None:
            raise ValueError('trace_fraction requires center_trace_fraction')
        center = center_trace_fraction * trace_center
    elif center_mode == 'lanczos':
        center = lanczos_median
    elif center_mode != 'adaptive':
        raise ValueError(
            "center_mode must be 'adaptive', 'trace', 'lanczos', 'trace_fraction', 'zero_linear', 'uniform_newton', 'uniform_newton2', or 'secant'"
        )
    radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    radius = radius.clamp_min(1e-20) * 1.2
    if low_precision_sign:
        sign = _shift_scale_symmetric_half(matrix, center, radius)
        prefix_iterations = sign_iterations - 4 if nonic_sign and sign_iterations >= 4 else sign_iterations
        for _ in range(prefix_iterations):
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        if nonic_sign and sign_iterations >= 4:
            sign = _e2248_nonic_sign_step(sign, slope=3.28)
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        sign = sign.to(torch.float32)
    else:
        sign = _shift_scale_symmetric(matrix, center, radius)
        for _ in range(sign_iterations):
            if fused_sign_update:
                square = sign @ sign
                sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
            else:
                sign = 0.5 * sign @ (3.0 * eye - sign @ sign)
                sign = 0.5 * (sign + sign.mT)
    low_projector = _e485_float_sign_projector(sign)
    if asymmetric_high_iterations is not None:
        return _asymmetric_split_finish(
            matrix,
            eye,
            low_projector,
            eye[:, :, :rank],
            range_iterations=range_iterations,
            reorthogonalize_every=reorthogonalize_every,
            orthogonalize_fn=orthogonalize_fn,
            power_range_iteration=power_range_iteration,
            high_iterations=asymmetric_high_iterations,
            direct_complement=asymmetric_direct_complement,
            normalize_high=asymmetric_normalize_high,
            complete_qr=asymmetric_complete_qr,
            skip_final_low_cqr=asymmetric_skip_final_low_cqr,
            minimax_high_checkpoint=asymmetric_minimax_high_checkpoint,
            high_orthogonalize_fn=asymmetric_high_orthogonalize_fn,
            diagonal_children=diagonal_children,
            direct_qr_workspace=asymmetric_direct_qr_workspace,
        )
    high_projector = eye - low_projector
    low = eye[:, :, :rank]
    high = eye[:, :, rank:]
    can_power = (
        power_range_iteration
        and reorthogonalize_every > 1
        and range_iterations % reorthogonalize_every == 0
        and reorthogonalize_every & reorthogonalize_every - 1 == 0
    )
    if can_power:
        if joined_power_range:
            operators = torch.cat((low_projector, high_projector), dim=0)
            power = 1
            while power < reorthogonalize_every:
                operators = operators @ operators
                power *= 2
            joined = torch.cat((low, high), dim=0)
            checkpoints = range_iterations // reorthogonalize_every
            for checkpoint in range(checkpoints):
                joined = operators @ joined
                if skip_final_high_checkpoint and checkpoint + 1 == checkpoints:
                    low = orthogonalize_fn(
                        joined[:batch],
                        passes=range_cholesky_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision=block_inverse_precision,
                    )
                    high = joined[batch:]
                else:
                    joined = orthogonalize_fn(
                        joined,
                        passes=range_cholesky_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision=block_inverse_precision,
                    )
                    low, high = joined[:batch], joined[batch:]
        else:
            low_operator = low_projector
            high_operator = high_projector
            power = 1
            while power < reorthogonalize_every:
                low_operator = low_operator @ low_operator
                high_operator = high_operator @ high_operator
                power *= 2
            checkpoints = range_iterations // reorthogonalize_every
            for checkpoint in range(checkpoints):
                low = low_operator @ low
                high = high_operator @ high
                if skip_final_high_checkpoint and checkpoint + 1 == checkpoints:
                    low = orthogonalize_fn(
                        low,
                        passes=range_cholesky_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision=block_inverse_precision,
                    )
                else:
                    joined = orthogonalize_fn(
                        torch.cat((low, high), dim=0),
                        passes=range_cholesky_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision=block_inverse_precision,
                    )
                    low, high = joined[:batch], joined[batch:]
    else:
        for iteration in range(range_iterations):
            low = low_projector @ low
            high = high_projector @ high
            if (iteration + 1) % reorthogonalize_every == 0:
                if skip_final_high_checkpoint and iteration + 1 == range_iterations:
                    low = orthogonalize_fn(
                        low,
                        passes=range_cholesky_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision=block_inverse_precision,
                    )
                else:
                    joined = orthogonalize_fn(
                        torch.cat((low, high), dim=0),
                        passes=range_cholesky_passes,
                        ridge=1e-06,
                        final_ridge=1e-08,
                        inverse_precision=block_inverse_precision,
                    )
                    low, high = joined[:batch], joined[batch:]
            else:
                normalize_columns_(low)
                normalize_columns_(high)
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    high -= low @ (low.mT @ high)
    torch.set_float32_matmul_precision(previous_precision)
    high = orthogonalize_fn(
        high,
        passes=final_cholesky_passes,
        ridge=1e-06,
        final_ridge=1e-08,
        inverse_precision=block_inverse_precision,
    )
    split_basis = torch.cat((low, high), dim=-1)
    transformed = split_basis.mT @ matrix @ split_basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return split_basis, children


@torch.no_grad()
def _recursive_block_backtransform(basis: torch.Tensor, child_vectors: torch.Tensor):
    batch, n, _ = basis.shape
    rank = n // 2
    block_vectors = torch.zeros_like(basis)
    block_vectors[:, :rank, :rank] = child_vectors[:batch]
    block_vectors[:, rank:, rank:] = child_vectors[batch:]
    return basis @ block_vectors


@torch.no_grad()
def hybrid_eigh_512(
    matrix: torch.Tensor,
    *,
    reorthogonalize_every: int = 0,
    use_polar: bool = False,
    use_cholesky: bool = False,
    use_fast_cholesky: bool = False,
    split_levels: int = 1,
    polar_center_mode: str = 'adaptive',
    polar_range_iterations: int = 16,
    polar_sign_iterations: int = 8,
    polar_center_probe_iterations: int = 7,
    polar_iterations: int = 10,
    polar_final_iterations: int = 10,
    fast_cholesky_reorthogonalize_every: int = 1,
    child_sign_iterations: int | None = None,
    child_range_iterations: int | None = None,
    child_reorthogonalize_every: int | None = None,
    boundary_refine_width: int = 0,
    root_boundary_refine_width: int = 0,
    post_refine_width: int = 0,
    fast_lanczos_steps: int = 32,
    fast_lanczos_probes: int = 8,
    child_lanczos_steps: int | None = None,
    child_lanczos_probes: int | None = None,
    range_cholesky_passes: int = 2,
    finalize: bool = True,
    newton_precision: str = 'highest',
    fused_sign_update: bool = False,
    final_cholesky_passes: int = 2,
    skip_final_high_checkpoint: bool = False,
    fast_center_mode: str = 'adaptive',
    fast_center_probe_iterations: int = 7,
    child_center_mode: str | None = None,
    child_center_probe_iterations: int | None = None,
    leaf_eigh=None,
    block_inverse_precision: str = 'highest',
    fast_center_trace_fraction: float | None = None,
    child_center_trace_fraction: float | None = None,
    power_range_iteration: bool = False,
    child_power_range_iteration: bool | None = None,
    known_lapack_bounds: bool = False,
    known_positive_logspace_bounds: bool = False,
    uniform_density_factor: float = 1.1,
):
    batch, n, _ = matrix.shape
    recursive_split = (use_polar or use_fast_cholesky) and split_levels > 1
    if recursive_split:
        if use_fast_cholesky:
            basis, children = spectral_split_fast_cholesky(
                matrix,
                range_iterations=polar_range_iterations,
                sign_iterations=polar_sign_iterations,
                reorthogonalize_every=fast_cholesky_reorthogonalize_every,
                lanczos_steps=fast_lanczos_steps,
                lanczos_probes=fast_lanczos_probes,
                range_cholesky_passes=range_cholesky_passes,
                fused_sign_update=fused_sign_update,
                final_cholesky_passes=final_cholesky_passes,
                skip_final_high_checkpoint=skip_final_high_checkpoint,
                center_mode=fast_center_mode,
                center_probe_iterations=fast_center_probe_iterations,
                block_inverse_precision=block_inverse_precision,
                center_trace_fraction=fast_center_trace_fraction,
                power_range_iteration=power_range_iteration,
                known_lapack_bounds=known_lapack_bounds,
                known_positive_logspace_bounds=known_positive_logspace_bounds,
                uniform_density_factor=uniform_density_factor,
            )
        else:
            basis, children = spectral_split_polar_512(
                matrix,
                center_mode=polar_center_mode,
                range_iterations=polar_range_iterations,
                sign_iterations=polar_sign_iterations,
                center_probe_iterations=polar_center_probe_iterations,
                polar_iterations=polar_iterations,
                final_polar_iterations=polar_final_iterations,
            )
        child_vectors, child_values = hybrid_eigh_512(
            children,
            use_polar=use_polar,
            use_fast_cholesky=use_fast_cholesky,
            split_levels=split_levels - 1,
            polar_center_mode=polar_center_mode,
            polar_range_iterations=(
                polar_range_iterations if child_range_iterations is None else child_range_iterations
            ),
            polar_sign_iterations=(
                polar_sign_iterations if child_sign_iterations is None else child_sign_iterations
            ),
            polar_center_probe_iterations=polar_center_probe_iterations,
            polar_iterations=polar_iterations,
            polar_final_iterations=polar_final_iterations,
            fast_cholesky_reorthogonalize_every=(
                fast_cholesky_reorthogonalize_every
                if child_reorthogonalize_every is None
                else child_reorthogonalize_every
            ),
            boundary_refine_width=boundary_refine_width,
            root_boundary_refine_width=0,
            post_refine_width=0,
            fast_lanczos_steps=(
                fast_lanczos_steps if child_lanczos_steps is None else child_lanczos_steps
            ),
            fast_lanczos_probes=(
                fast_lanczos_probes if child_lanczos_probes is None else child_lanczos_probes
            ),
            range_cholesky_passes=range_cholesky_passes,
            finalize=False,
            newton_precision=newton_precision,
            fused_sign_update=fused_sign_update,
            final_cholesky_passes=final_cholesky_passes,
            skip_final_high_checkpoint=skip_final_high_checkpoint,
            fast_center_mode=fast_center_mode if child_center_mode is None else child_center_mode,
            fast_center_probe_iterations=(
                fast_center_probe_iterations
                if child_center_probe_iterations is None
                else child_center_probe_iterations
            ),
            leaf_eigh=leaf_eigh,
            block_inverse_precision=block_inverse_precision,
            fast_center_trace_fraction=(
                fast_center_trace_fraction
                if child_center_trace_fraction is None
                else child_center_trace_fraction
            ),
            child_center_trace_fraction=child_center_trace_fraction,
            power_range_iteration=(
                power_range_iteration
                if child_power_range_iteration is None
                else child_power_range_iteration
            ),
            child_power_range_iteration=child_power_range_iteration,
            known_lapack_bounds=known_lapack_bounds,
            known_positive_logspace_bounds=known_positive_logspace_bounds,
            uniform_density_factor=uniform_density_factor,
        )
        rank = n // 2
        backtransform_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(newton_precision)
        vectors = _recursive_block_backtransform(basis, child_vectors)
        torch.set_float32_matmul_precision(backtransform_precision)
        values = torch.cat((child_values[:batch], child_values[batch:]), dim=1)
    elif use_fast_cholesky:
        basis, children = spectral_split_fast_cholesky(
            matrix,
            range_iterations=polar_range_iterations,
            sign_iterations=polar_sign_iterations,
            reorthogonalize_every=fast_cholesky_reorthogonalize_every,
            lanczos_steps=fast_lanczos_steps,
            lanczos_probes=fast_lanczos_probes,
            range_cholesky_passes=range_cholesky_passes,
            fused_sign_update=fused_sign_update,
            final_cholesky_passes=final_cholesky_passes,
            skip_final_high_checkpoint=skip_final_high_checkpoint,
            center_mode=fast_center_mode,
            center_probe_iterations=fast_center_probe_iterations,
            block_inverse_precision=block_inverse_precision,
            center_trace_fraction=fast_center_trace_fraction,
            power_range_iteration=power_range_iteration,
            known_lapack_bounds=known_lapack_bounds,
            known_positive_logspace_bounds=known_positive_logspace_bounds,
            uniform_density_factor=uniform_density_factor,
        )
    elif use_cholesky:
        basis, children = spectral_split_cholesky_512(matrix)
    elif use_polar:
        basis, children = spectral_split_polar_512(
            matrix,
            center_mode=polar_center_mode,
            range_iterations=polar_range_iterations,
            sign_iterations=polar_sign_iterations,
            center_probe_iterations=polar_center_probe_iterations,
            polar_iterations=polar_iterations,
            final_polar_iterations=polar_final_iterations,
        )
    else:
        basis, children = spectral_split_512(matrix, reorthogonalize_every=reorthogonalize_every)
    if not recursive_split:
        if leaf_eigh is None:
            _, child_vectors = torch.linalg.eigh(children)
        else:
            child_vectors, _ = leaf_eigh(children)
        rank = n // 2
        backtransform_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(newton_precision)
        vectors = _recursive_block_backtransform(basis, child_vectors)
        torch.set_float32_matmul_precision(backtransform_precision)
    refine_width = (
        boundary_refine_width
        if use_fast_cholesky and (not finalize or n <= _LAPACK_CHILD_DIM)
        else root_boundary_refine_width if use_fast_cholesky else 0
    )
    if refine_width:
        width = min(refine_width, n // 2)
        begin = n // 2 - width
        end = n // 2 + width
        window = vectors[:, :, begin:end]
        projected = window.mT @ matrix @ window
        _, rotation = torch.linalg.eigh(projected)
        repaired_window = window @ rotation
        vectors[:, :, begin:end] = repaired_window
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(newton_precision)
    if use_polar or use_fast_cholesky:
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    if not finalize:
        torch.set_float32_matmul_precision(previous_precision)
        return vectors, torch.empty((batch, n), device=matrix.device, dtype=torch.float32)
    if post_refine_width:
        width = min(post_refine_width, n // 8)
        for boundary in (n // 4, n // 2, 3 * n // 4):
            begin = boundary - width
            end = boundary + width
            window = vectors[:, :, begin:end]
            projected = window.mT @ matrix @ window
            _, rotation = torch.linalg.eigh(projected)
            vectors = vectors.clone()
            vectors[:, :, begin:end] = window @ rotation
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    values = (vectors * (matrix @ vectors)).sum(dim=1)
    torch.set_float32_matmul_precision(previous_precision)
    values, order = values.sort(dim=1)
    vectors = torch.gather(vectors, 2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


@triton.jit
def _clustered_projector_seeds_kernel(
    matrix, low, high, n: tl.constexpr, rank: tl.constexpr, block: tl.constexpr
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    total = tl.num_programs(0) * block
    matrix_index = offsets // (n * n)
    element = offsets - matrix_index * n * n
    row = element // n
    column = element - row * n
    source_column = (column + rank // 4 + 1) % n
    source = matrix + matrix_index * n * n + row * n + source_column
    value = tl.load(source)
    diagonal = row == source_column
    is_low = column < rank
    low_column = column
    high_column = column - rank
    low_value = 0.5 * (tl.where(diagonal, 1.0, 0.0) - value)
    high_value = 0.5 * (tl.where(diagonal, 1.0, 0.0) + value)
    tl.store(low + matrix_index * n * rank + row * rank + low_column, low_value, mask=is_low)
    tl.store(
        high + matrix_index * n * (n - rank) + row * (n - rank) + high_column,
        high_value,
        mask=~is_low,
    )


def clustered_projector_seeds_512(matrix: torch.Tensor, *, rank: int = 170):
    if matrix.ndim != 3 or matrix.shape[-2:] != (512, 512):
        raise ValueError('matrix must have shape (batch, 512, 512)')
    if matrix.dtype != torch.float32 or not matrix.is_cuda or not matrix.is_contiguous():
        raise ValueError('matrix must be contiguous CUDA torch.float32')
    if not 0 < rank < 512:
        raise ValueError('rank must be between 1 and 511')
    batch = matrix.shape[0]
    low = torch.empty((batch, 512, rank), device=matrix.device, dtype=torch.float32)
    high = torch.empty((batch, 512, 512 - rank), device=matrix.device, dtype=torch.float32)
    block = 256
    grid = (triton.cdiv(matrix.numel(), block),)
    _clustered_projector_seeds_kernel[grid](
        matrix, low, high, n=512, rank=rank, block=block, num_warps=8
    )
    return low, high


@triton.jit
def _clustered_low_projector_kernel(
    matrix, low, total, n: tl.constexpr, rank: tl.constexpr, block: tl.constexpr
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    matrix_index = offsets // (n * rank)
    element = offsets - matrix_index * n * rank
    row = element // rank
    column = element - row * rank
    source = matrix + matrix_index * n * n + row * n + column
    value = tl.load(source, mask=offsets < total, other=0.0)
    diagonal = row == column
    projected = 0.5 * (tl.where(diagonal, 1.0, 0.0) - value)
    tl.store(low + offsets, projected, mask=offsets < total)


@triton.jit
def _clustered_low_projector_gram_kernel(
    matrix, low, gram, total, n: tl.constexpr, rank: tl.constexpr, block: tl.constexpr
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    matrix_index = offsets // (n * rank)
    element = offsets - matrix_index * n * rank
    row = element // rank
    column = element - row * rank
    source = matrix + matrix_index * n * n + row * n + column
    value = tl.load(source, mask=offsets < total, other=0.0)
    projected = 0.5 * (tl.where(row == column, 1.0, 0.0) - value)
    tl.store(low + offsets, projected, mask=offsets < total)
    gram_offsets = matrix_index * rank * rank + row * rank + column
    tl.store(gram + gram_offsets, projected, mask=(offsets < total) & (row < rank))


def clustered_low_projector_512(matrix: torch.Tensor, *, rank: int = 170):
    batch = matrix.shape[0]
    low = torch.empty((batch, 512, rank), device=matrix.device, dtype=torch.float32)
    total = low.numel()
    block = 256
    _clustered_low_projector_kernel[triton.cdiv(total, block),](
        matrix, low, total, n=512, rank=rank, block=block, num_warps=8
    )
    return low


def clustered_low_projector_gram_512(matrix: torch.Tensor, *, rank: int = 170):
    batch = matrix.shape[0]
    low = torch.empty((batch, 512, rank), device=matrix.device, dtype=torch.float32)
    gram = torch.empty((batch, rank, rank), device=matrix.device, dtype=torch.float32)
    total = low.numel()
    block = 256
    _clustered_low_projector_gram_kernel[triton.cdiv(total, block),](
        matrix, low, gram, total, n=512, rank=rank, block=block, num_warps=8
    )
    return low, gram


@triton.jit
def _clustered_pack_seed_kernel(
    low, seed, total, n: tl.constexpr, rank: tl.constexpr, width: tl.constexpr, block: tl.constexpr
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    matrix_index = offsets // (n * width)
    element = offsets - matrix_index * n * width
    row = element // width
    column = element - row * width
    low_offsets = matrix_index * n * rank + row * rank + column
    from_low = column < rank
    value = tl.load(low + low_offsets, mask=(offsets < total) & from_low, other=0.0)
    value = tl.where(from_low, value, tl.where(row == column, 1.0, 0.0))
    tl.store(seed + offsets, value, mask=offsets < total)


def clustered_pack_qr_seed176(low: torch.Tensor):
    batch, n, rank = low.shape
    width = 176
    seed = torch.empty((batch, n, width), device=low.device, dtype=low.dtype)
    total = seed.numel()
    block = 256
    _clustered_pack_seed_kernel[triton.cdiv(total, block),](
        low, seed, total, n=n, rank=rank, width=width, block=block, num_warps=8
    )
    return seed


@triton.jit
def _e2546_clustered_projector_finish_seed_kernel(
    padded,
    product,
    total,
    n: tl.constexpr,
    rank: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < total
    matrix_index = offsets // (n * width)
    element = offsets - matrix_index * n * width
    row = element // width
    column = element - row * width
    source = tl.load(padded + offsets, mask=mask, other=0.0)
    projected = tl.load(product + offsets, mask=mask, other=0.0)
    value = tl.where(
        column < rank,
        0.5 * (source - projected),
        tl.where(row == column, 1.0, 0.0),
    )
    tl.store(product + offsets, value, mask=mask)


def _e2546_clustered_projector_refine_seed176(data: torch.Tensor, low: torch.Tensor):
    """Use an aligned width so SM100 handles the clustered projector GEMM."""
    batch, n, rank = low.shape
    width = 176
    padded = clustered_pack_qr_seed176(low)
    seed = torch.bmm(data, padded)
    total = seed.numel()
    block = 256
    _e2546_clustered_projector_finish_seed_kernel[triton.cdiv(total, block),](
        padded,
        seed,
        total,
        n=n,
        rank=rank,
        width=width,
        block=block,
        num_warps=8,
        num_stages=1,
    )
    return seed


@triton.jit
def _e162_batched_identity512_kernel(output, total, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (N * N)
    row = element // N
    column = element - row * N
    tl.store(output + offsets, tl.where(row == column, 1.0, 0.0), mask=mask)


@torch.no_grad()
def _e162_batched_identity512(batch: int, device: torch.device):
    output = torch.empty((batch, 512, 512), device=device, dtype=torch.float32)
    total = output.numel()
    _e162_batched_identity512_kernel[triton.cdiv(total, 1024),](
        output, total, N=512, BLOCK=1024, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def _e392_batched_identity1024(batch: int, device: torch.device):
    output = torch.empty((batch, 1024, 1024), device=device, dtype=torch.float32)
    total = output.numel()
    _e162_batched_identity512_kernel[triton.cdiv(total, 4096),](
        output, total, N=1024, BLOCK=4096, num_warps=8, num_stages=1
    )
    return output


@torch.no_grad()
def clustered_eigh_512(matrix: torch.Tensor):
    batch, n, _ = matrix.shape
    rank = 170
    low, high = clustered_projector_seeds_512(matrix, rank=rank)
    low = cholesky_orthonormalize(low, passes=1, ridge=1e-06, inverse_precision='high')
    high = cholesky_orthonormalize(high, passes=1, ridge=1e-06, inverse_precision='high')
    low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)
    high = torch.baddbmm(high, matrix, high, beta=0.5, alpha=0.5)
    low = cholesky_orthonormalize(low, passes=1, ridge=1e-07, inverse_precision='high')
    high = cholesky_orthonormalize(high, passes=1, ridge=1e-07, inverse_precision='high')
    vectors = torch.cat((low, high), dim=-1)
    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
    values = torch.cat(
        (
            -torch.ones((batch, rank), device=matrix.device),
            torch.ones((batch, n - rank), device=matrix.device),
        ),
        dim=1,
    )
    return vectors, values


@torch.no_grad()
def geometric_participation(data: torch.Tensor, *, probes: int = 8):
    n = data.shape[-1]
    scale = data.abs().amax(dim=(-2, -1)).clamp_min(1e-30)
    normalized = data / scale[:, None, None]
    trace2 = normalized.square().sum(dim=(-2, -1))
    probe = _rademacher_probes(n, probes, data.device)
    twice = normalized @ (normalized @ probe)
    trace4 = float(n) * twice.square().sum(dim=1).mean(dim=-1)
    return trace2.square() / trace4.clamp_min(1e-30)


@torch.no_grad()
def is_lapack_geometric_1024(data: torch.Tensor):
    if data.shape[-1] != 1024:
        return False
    participation = geometric_participation(data)
    return bool(((participation > 45.0) & (participation < 9e1)).all().item())


@torch.no_grad()
def _factor_pair(module, h, tau, index: int, offset: int, active_cols: int):
    batch = h.shape[0]
    rows = 1024 - offset
    v192 = torch.empty((batch, 192, rows), device=h.device).transpose(1, 2)
    h192 = torch.empty((batch, 192, rows), device=h.device, dtype=torch.float16).transpose(1, 2)
    leaf_factor = _n1024_rhh_leaf_factor if module is None else module._n1024_rhh_leaf_factor
    v0, h0, t0 = leaf_factor(h, tau, index, offset, v192, h192, False)
    right_panel = h[:, offset:, offset + 96 : offset + 192]
    transformed = t0 @ (v0.mT @ right_panel)
    torch.baddbmm(
        right_panel,
        h0,
        transformed.half(),
        beta=1.0,
        alpha=-1.0,
        out=right_panel,
        out_dtype=torch.float32,
    )
    v1, h1, t1 = leaf_factor(h, tau, index + 1, offset + 96, v192, h192, True)
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = t1 @ cross.mT @ t0
    t192 = torch.empty((batch, 192, 192), device=h.device)
    t_kernel = _n1024_rhh_t_kernel if module is None else module._n1024_rhh_t_kernel
    t_kernel().launch(grid=(batch, 4, 1), block=(256, 1, 1), args=[t0, t1, bottom, t192])
    if offset + 192 < active_cols:
        trailing = h[:, offset:, offset + 192 : active_cols]
        transformed = t192 @ (v192.mT @ trailing)
        torch.baddbmm(
            trailing,
            h192,
            transformed.half(),
            beta=1.0,
            alpha=-1.0,
            out=trailing,
            out_dtype=torch.float32,
        )
    return v192, t192, ((offset, v0, t0), (offset + 96, v1, t1))


@memo(maxsize=1)
def _dense1024_qr_tail128_kernel():
    name = _N1024_GAU_PANEL_NAMES[4]
    source = _fast_only_cuda_kernel(_N1024_GAU_PANEL_SOURCE, name)
    image = _fast_nvrtc_compile(source, name)
    return CUDAKernel(image, name)


@torch.no_grad()
def _dense1024_qr_tail128_factor(h, tau):
    batch = h.shape[0]
    offset, width, rows = 384, 128, 640
    panel = h[:, offset:, offset : offset + width]
    panel_tau = tau[:, offset : offset + width]
    v32 = h.new_empty(batch, width, rows).transpose(1, 2)
    v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
    _dense1024_qr_tail128_kernel().launch(
        grid=(batch * 2, 1, 1),
        block=(256, 1, 1),
        shared_mem=(rows * 64 + width) * 4 + width * 8,
        args=[panel, panel, panel_tau, v32, v16],
    )
    gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    _n352_gau_t_kernels()[0].launch(
        grid=(batch * 2, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, triangular, int(tau.stride(0))],
    )
    middle = torch.bmm(gram[:, 64:, :64], triangular[:, :64, :64])
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        middle,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    return v32, v16, triangular


@torch.no_grad()
def compact_wy_orthogonalize_1024x384(
    module,
    matrix: torch.Tensor,
    *,
    complete: bool = False,
    newton_steps: int = 2,
    newton_precision: str = 'highest',
    paired_replay: bool | str = False,
    prefilled_h: torch.Tensor | None = None,
):
    batch = matrix.shape[0]
    active_cols = matrix.shape[-1]
    if active_cols not in _N512_ACTIVE_COLUMN_COUNTS:
        raise ValueError('compact-WY adapter supports 384 or 512 active columns')
    h = (
        prefilled_h
        if prefilled_h is not None
        else torch.empty((batch, 1024, 1024), device=matrix.device)
    )
    if prefilled_h is None:
        h[:, :, :active_cols] = matrix
    tau = torch.empty((batch, 1024), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    first = _factor_pair(module, h, tau, 0, 0, active_cols)
    second = _factor_pair(module, h, tau, 2, 192, active_cols)
    trailing_node = None
    if active_cols == 512:
        trailing_node = (
            _dense1024_qr_tail128_factor(h, tau)
            if module is None
            else module._n1024_recursive_factor(h, tau, 4, 384, 128)
        )
    width = 1024 if complete else active_cols
    if complete:
        result = _e392_batched_identity1024(batch, matrix.device)
    else:
        result = torch.eye(1024, device=matrix.device)[:, :width]
        result = result.expand(batch, -1, -1).clone()
    if paired_replay == 'first':
        nodes = [(0, first[0], first[1])] + list(second[2])
        if trailing_node is not None:
            nodes.append((384, trailing_node[0], trailing_node[2]))
    elif paired_replay and trailing_node is None:
        nodes = [(0, first[0], first[1]), (192, second[0], second[1])]
    else:
        nodes = list(first[2] + second[2])
        if trailing_node is not None:
            nodes.append((384, trailing_node[0], trailing_node[2]))
    first_replay = True
    for offset, reflector, triangular in reversed(nodes):
        if complete and offset:
            active = result[:, offset:, offset:]
            projection = reflector.mT if first_replay else reflector.mT @ active
        else:
            active = result[:, offset:, :]
            projection = reflector.mT @ active
        transformed = triangular.mT @ projection
        torch.baddbmm(active, reflector, transformed, beta=1.0, alpha=-1.0, out=active)
        first_replay = False
    torch.set_float32_matmul_precision(newton_precision)
    for _ in range(newton_steps):
        gram = result.mT @ result
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        result = result @ gram
    torch.set_float32_matmul_precision(previous)
    return result


_E1186_QR768_LEFT_NAMES = tuple(f"e1186_qr768_left_p{i}" for i in range(4))
_E1186_QR768_RIGHT_NAMES = tuple(f"e1186_qr768_right_p{i}" for i in range(4))


def _e1186_qr768_panel_source(right: bool):
    source = _n1024_rhh_direct_source(right)
    names = _E1186_QR768_RIGHT_NAMES if right else _E1186_QR768_LEFT_NAMES
    for index, (name, rows) in enumerate(zip(names, (768, 672, 576, 480))):
        old_name = _N1024_GAU_PANEL_NAMES[index]
        old_body = f"qr2_gau_panel_body<{1024-index*96}, 96, 1024, 4>"
        new_body = f"qr2_gau_panel_body<{rows}, 96, 768, 4>"
        if source.count(old_name) != 1 or source.count(old_body) != 1:
            raise RuntimeError('native n768 panel template changed')
        source = source.replace(old_name, name, 1).replace(old_body, new_body, 1)
    return source


@memo(maxsize=1)
def _e1186_qr768_left_kernels():
    source = _fast_only_cuda_kernels(_e1186_qr768_panel_source(False), _E1186_QR768_LEFT_NAMES)
    image = _fast_nvrtc_compile(source, _E1186_QR768_LEFT_NAMES[0])
    return tuple(CUDAKernel(image, name) for name in _E1186_QR768_LEFT_NAMES)


@memo(maxsize=1)
def _e1186_qr768_right_kernels():
    source = _fast_only_cuda_kernels(_e1186_qr768_panel_source(True), _E1186_QR768_RIGHT_NAMES)
    image = _fast_nvrtc_compile(source, _E1186_QR768_RIGHT_NAMES[0])
    return tuple(CUDAKernel(image, name) for name in _E1186_QR768_RIGHT_NAMES)


@torch.no_grad()
def _e1186_qr768_leaf_factor(h, tau, index: int, offset: int, parent_v, parent_h, right: bool):
    batch = int(h.shape[0])
    rows = 768 - offset
    panel = h[:, offset:, offset : offset + 96]
    panel_tau = tau[:, offset : offset + 96]
    kernels = _e1186_qr768_right_kernels() if right else _e1186_qr768_left_kernels()
    kernels[index].launch(
        grid=(batch * 2, 1, 1),
        block=(384, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    if right:
        v = parent_v[:, 96:, 96:]
        vh = parent_h[:, 96:, 96:]
    else:
        v = parent_v[:, :, :96]
        vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.transpose(1, 2), vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    _n352_gau_t_kernels()[1].launch(
        grid=(batch, 1, 1),
        block=(512, 1, 1),
        shared_mem=36864,
        args=[gram, panel_tau, triangular, int(tau.stride(0))],
    )
    middle = torch.bmm(gram[:, 64:, :64], triangular[:, :64, :64])
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        middle,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    return v, vh, triangular


@torch.no_grad()
def _e1186_qr768_factor_pair(h, tau, index: int, offset: int):
    batch = h.shape[0]
    rows = 768 - offset
    v192 = torch.empty((batch, 192, rows), device=h.device).transpose(1, 2)
    h192 = torch.empty((batch, 192, rows), device=h.device, dtype=torch.float16).transpose(1, 2)
    v0, h0, t0 = _e1186_qr768_leaf_factor(h, tau, index, offset, v192, h192, False)
    right_panel = h[:, offset:, offset + 96 : offset + 192]
    transformed = t0 @ (v0.mT @ right_panel)
    torch.baddbmm(
        right_panel,
        h0,
        transformed.half(),
        beta=1.0,
        alpha=-1.0,
        out=right_panel,
        out_dtype=torch.float32,
    )
    _, h1, t1 = _e1186_qr768_leaf_factor(h, tau, index + 1, offset + 96, v192, h192, True)
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = t1 @ cross.mT @ t0
    t192 = torch.empty((batch, 192, 192), device=h.device)
    _n1024_rhh_t_kernel().launch(grid=(batch, 4, 1), block=(256, 1, 1), args=[t0, t1, bottom, t192])
    if offset + 192 < 384:
        trailing = h[:, offset:, offset + 192 : 384]
        transformed = t192 @ (v192.mT @ trailing)
        torch.baddbmm(
            trailing,
            h192,
            transformed.half(),
            beta=1.0,
            alpha=-1.0,
            out=trailing,
            out_dtype=torch.float32,
        )
    return v192, t192


@torch.no_grad()
def _nearrank_complete_qr768(low: torch.Tensor):
    batch = low.shape[0]
    h = torch.empty((batch, 768, 768), device=low.device)
    h[:, :, :384] = low
    tau = torch.empty((batch, 768), device=low.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        first = _e1186_qr768_factor_pair(h, tau, 0, 0)
        second = _e1186_qr768_factor_pair(h, tau, 2, 192)
        result = torch.empty((batch, 768, 768), device=low.device, dtype=low.dtype)
        total = result.numel()
        _e162_batched_identity512_kernel[triton.cdiv(total, 1024),](
            result, total, N=768, BLOCK=1024, num_warps=8, num_stages=1
        )
        first_replay = True
        for offset, reflector, triangular in reversed(
            ((0, first[0], first[1]), (192, second[0], second[1]))
        ):
            if offset:
                active = result[:, offset:, offset:]
                projection = reflector.mT if first_replay else reflector.mT @ active
            else:
                active = result
                projection = reflector.mT @ active
            transformed = triangular.mT @ projection
            torch.baddbmm(active, reflector, transformed, beta=1.0, alpha=-1.0, out=active)
            first_replay = False
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _geometric_merge_values_kernel(
    dominant_values,
    counts,
    output_values,
    rank: tl.constexpr,
    tail: tl.constexpr,
    n: tl.constexpr,
    block: tl.constexpr,
):
    matrix = tl.program_id(0)
    dominant_columns = tl.arange(0, block)
    dominant = tl.load(
        dominant_values + matrix * rank + dominant_columns, mask=dominant_columns < rank, other=0.0
    )
    negative = tl.sum(((dominant_columns < rank) & (dominant < 0.0)).to(tl.int32), axis=0)
    tl.store(counts + matrix, negative)
    columns = tl.arange(0, n)
    from_low = columns < negative
    from_high = columns >= negative + tail
    dominant_column = tl.where(from_low, columns, columns - tail)
    values = tl.load(
        dominant_values + matrix * rank + dominant_column, mask=from_low | from_high, other=0.0
    )
    tl.store(output_values + matrix * n + columns, values)


@triton.jit
def _geometric_merge_vectors_kernel(
    complement,
    dominant,
    counts,
    output,
    total,
    complement_matrix_stride,
    complement_row_stride,
    dominant_matrix_stride,
    dominant_row_stride,
    rank: tl.constexpr,
    tail: tl.constexpr,
    n: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    matrix = offsets // (n * n)
    element = offsets - matrix * n * n
    row = element // n
    column = element - row * n
    negative = tl.load(counts + matrix, mask=offsets < total, other=0)
    from_low = column < negative
    from_high = column >= negative + tail
    from_dominant = from_low | from_high
    dominant_column = tl.where(from_low, column, column - tail)
    complement_column = column - negative
    dominant_value = tl.load(
        dominant + matrix * dominant_matrix_stride + row * dominant_row_stride + dominant_column,
        mask=(offsets < total) & from_dominant,
        other=0.0,
    )
    complement_value = tl.load(
        complement
        + matrix * complement_matrix_stride
        + row * complement_row_stride
        + complement_column,
        mask=(offsets < total) & ~from_dominant,
        other=0.0,
    )
    value = tl.where(from_dominant, dominant_value, complement_value)
    tl.store(output + offsets, value, mask=offsets < total)


def _merge_geometric352_output(
    complement: torch.Tensor, dominant: torch.Tensor, dominant_values: torch.Tensor
):
    batch, n, tail = complement.shape
    rank = dominant.shape[-1]
    counts = torch.empty((batch,), device=dominant.device, dtype=torch.int32)
    values = torch.empty((batch, n), device=dominant.device, dtype=torch.float32)
    _geometric_merge_values_kernel[batch,](
        dominant_values, counts, values, rank=rank, tail=tail, n=n, block=512, num_warps=8
    )
    vectors = torch.empty((batch, n, n), device=dominant.device, dtype=torch.float32)
    total = vectors.numel()
    block = 4096
    _geometric_merge_vectors_kernel[triton.cdiv(total, block),](
        complement,
        dominant,
        counts,
        vectors,
        total,
        complement.stride(0),
        complement.stride(1),
        dominant.stride(0),
        dominant.stride(1),
        rank=rank,
        tail=tail,
        n=n,
        block=block,
        num_warps=8,
    )
    return vectors, values


@torch.no_grad()
def _e209_geometric_magnitude_split_n352(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        squared = data @ data
        ratio = (2.0 * torch.finfo(torch.float32).eps) ** (1.0 / 1023.0)
        squared_ratio = ratio * ratio
        geometric_energy = (1.0 - squared_ratio**n) / (1.0 - squared_ratio)
        leading = data.square().sum(dim=(-2, -1)).sqrt() / geometric_energy**0.5
        threshold = leading * ratio ** (rank - 0.5)
        center = threshold.square()
        upper = (1.05 * leading).square()
        radius = torch.maximum(center, upper - center).clamp_min(1e-20) * 1.2
        sign = _shift_scale_symmetric_half(squared, center, radius)
        sign = _e202_n352_symmetric_sign(sign, 15, growth_alpha=1.9, growth_steps=13)
        low_projector = _e483_half_sign_projector(sign)
        operator = _e202_n352_symmetric_square(low_projector)
        operator = _e202_n352_symmetric_square(operator)
        leverage = operator.diagonal(dim1=-2, dim2=-1)
        indices = leverage.topk(rank, dim=-1).indices
        low = operator.gather(2, indices[:, None, :].expand(-1, n, -1)).contiguous()
        high_operator = eye - operator
        high_indices = high_operator.diagonal(dim1=-2, dim2=-1).topk(rank, dim=-1).indices
        high = high_operator.gather(2, high_indices[:, None, :].expand(-1, n, -1)).contiguous()
        # The initial low/high seeds are independent.  A single batch-2B CQR
        # owner preserves each block's arithmetic while removing one launch
        # boundary from the geometric critical path.
        paired = torch.cat((low, high), dim=0)
        paired = _e202_n352_cqr176(
            paired, 'high', trsm_fn=_e2373_tcgen_trsm176
        )
        low, high = paired[:batch], paired[batch:]
        low = operator @ low
        low = _e202_n352_cqr176(low, 'high', trsm_fn=_e2373_tcgen_trsm176)
        torch.set_float32_matmul_precision('highest')
        high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
        high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
        torch.set_float32_matmul_precision('high')
        high = _e202_n352_cqr176(high, trsm_fn=_e2373_tcgen_trsm176)
        basis = torch.cat((low, high), dim=-1)
        product = basis.mT @ data
        children = torch.empty(
            (2 * batch, rank, rank), device=data.device, dtype=data.dtype
        )
        torch.bmm(product[:, :rank, :], basis[:, :, :rank], out=children[:batch])
        torch.bmm(product[:, rank:, :], basis[:, :, rank:], out=children[batch:])
        child_vectors, child_values = _e202_n352_child176_eigh(children)
        vectors = torch.empty_like(data)
        torch.bmm(basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank])
        torch.bmm(basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:])
        values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        torch.set_float32_matmul_precision('highest')
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@triton.jit
def _e475_pack_geometric_gram_blocks_kernel(
    gram, packed, elements: tl.constexpr, BLOCK: tl.constexpr
):
    batch = tl.program_id(0)
    block_id = tl.program_id(1)
    linear = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < elements
    row = linear // 176
    column = linear - row * 176
    source_row = row + tl.where(block_id == 0, 0, 176)
    source_column = column + tl.where(block_id == 2, 176, 0)
    value = tl.load(
        gram + batch * 352 * 352 + source_row * 352 + source_column, mask=mask, other=0.0
    )
    tl.store(packed + (block_id * tl.num_programs(0) + batch) * elements + linear, value, mask=mask)
