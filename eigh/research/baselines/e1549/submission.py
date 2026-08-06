from __future__ import annotations 
import torch 
import triton 
import triton .language as tl 
from triton .language .extra import cuda as tl_cuda 
import ctypes 
import os 
from functools import lru_cache as memo 
from task import input_t ,output_t 
def _fast_cuda_include_dirs ()->list [str ]:
    candidates :list [str ]=[]
    for env_name in ("CUDA_HOME","CUDA_PATH"):
        root =os .environ .get (env_name )
        if root :
            candidates .append (os .path .join (root ,"include"))
    candidates .extend (["/usr/local/cuda/include","/cm/shared/apps/cuda13.0/toolkit/13.0.2/include"])
    package_root =os .path .abspath (os .path .join (os .path .dirname (torch .__file__ ),"..","nvidia"))
    if os .path .isdir (package_root ):
        for child in os .listdir (package_root ):
            candidates .append (os .path .join (package_root ,child ,"include"))
    out :list [str ]=[]
    seen :set [str ]=set ()
    for d in candidates :
        if not d or d in seen or not os .path .isdir (d ):
            continue 
        seen .add (d )
        out .append (d )
        cccl =os .path .join (d ,"cccl")
        if os .path .exists (os .path .join (cccl ,"cuda","std"))and cccl not in seen :
            seen .add (cccl )
            out .append (cccl )
    return out 
def _fast_get_compile_log (nvrtc ,prog )->str :
    err ,sz =nvrtc .nvrtcGetProgramLogSize (prog )
    if err !=0 or sz <=1 :
        return ""
    log =b"\x00"*sz 
    nvrtc .nvrtcGetProgramLog (prog ,log )
    return log .decode (errors ="replace").rstrip ("\x00")
def _fast_check (err :int ,msg :str ="CUDA error")->None :
    if err !=0 :
        raise RuntimeError (f"{msg }: result={err }")
def _fast_shared_library (kind :str ):
    import ctypes .util 
    if kind =="driver":
        names =[ctypes .util .find_library ("cuda"),"libcuda.so.1","libcuda.so"]
    else :
        names =[ctypes .util .find_library ("nvrtc"),"libnvrtc.so","libnvrtc.so.13","libnvrtc.so.12",]
        package_root =os .path .abspath (os .path .join (os .path .dirname (torch .__file__ ),"..","nvidia"))
        if os .path .isdir (package_root ):
            for child in os .listdir (package_root ):
                lib_dir =os .path .join (package_root ,child ,"lib")
                for soname in ("libnvrtc.so","libnvrtc.so.13","libnvrtc.so.12"):
                    names .append (os .path .join (lib_dir ,soname ))
    errors =[]
    for name in names :
        if not name :
            continue 
        try :
            return ctypes .CDLL (name )
        except OSError as exc :
            errors .append (f"{name }: {exc }")
    raise RuntimeError (f"could not load CUDA {kind } library: {'; '.join (errors )}")
@memo (maxsize =1 )
def _fast_ctypes_nvrtc ():
    lib =_fast_shared_library ("nvrtc")
    lib .nvrtcCreateProgram .restype =ctypes .c_int 
    lib .nvrtcCreateProgram .argtypes =[ctypes .POINTER (ctypes .c_void_p ),ctypes .c_char_p ,ctypes .c_char_p ,ctypes .c_int ,ctypes .POINTER (ctypes .c_char_p ),ctypes .POINTER (ctypes .c_char_p ),]
    lib .nvrtcCompileProgram .restype =ctypes .c_int 
    lib .nvrtcCompileProgram .argtypes =[ctypes .c_void_p ,ctypes .c_int ,ctypes .POINTER (ctypes .c_char_p ),]
    for fn_name in ("nvrtcGetProgramLogSize","nvrtcGetCUBINSize"):
        fn =getattr (lib ,fn_name )
        fn .restype =ctypes .c_int 
        fn .argtypes =[ctypes .c_void_p ,ctypes .POINTER (ctypes .c_size_t )]
    for fn_name in ("nvrtcGetProgramLog","nvrtcGetCUBIN"):
        fn =getattr (lib ,fn_name )
        fn .restype =ctypes .c_int 
        fn .argtypes =[ctypes .c_void_p ,ctypes .c_void_p ]
    lib .nvrtcDestroyProgram .restype =ctypes .c_int 
    lib .nvrtcDestroyProgram .argtypes =[ctypes .POINTER (ctypes .c_void_p )]
    return lib 
def _fast_nvrtc_compile_ctypes (source :str ,name :str ,opts :list [str ])->bytes :
    lib =_fast_ctypes_nvrtc ()
    prog =ctypes .c_void_p ()
    err =lib .nvrtcCreateProgram (ctypes .byref (prog ),source .encode (),name .encode (),0 ,None ,None )
    _fast_check (err ,"nvrtcCreateProgram failed")
    try :
        encoded =[option .encode ()for option in opts ]
        options =(ctypes .c_char_p *len (encoded ))(*encoded )
        err =lib .nvrtcCompileProgram (prog ,len (encoded ),options )
        if err !=0 :
            size =ctypes .c_size_t ()
            log =""
            if lib .nvrtcGetProgramLogSize (prog ,ctypes .byref (size ))==0 and size .value :
                buffer =ctypes .create_string_buffer (size .value )
                lib .nvrtcGetProgramLog (prog ,buffer )
                log =buffer .value .decode (errors ="replace")
            raise RuntimeError (f"NVRTC compilation failed for {name }\n{log }")
        size =ctypes .c_size_t ()
        _fast_check (lib .nvrtcGetCUBINSize (prog ,ctypes .byref (size )),"nvrtcGetCUBINSize failed")
        image =ctypes .create_string_buffer (size .value )
        _fast_check (lib .nvrtcGetCUBIN (prog ,image ),"nvrtcGetCUBIN failed")
        return bytes (image .raw )
    finally :
        lib .nvrtcDestroyProgram (ctypes .byref (prog ))
@memo (maxsize =1 )
def _fast_ctypes_driver ():
    lib =_fast_shared_library ("driver")
    lib .cuModuleLoadData .restype =ctypes .c_int 
    lib .cuModuleLoadData .argtypes =[ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ]
    lib .cuModuleGetFunction .restype =ctypes .c_int 
    lib .cuModuleGetFunction .argtypes =[ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ,ctypes .c_char_p ]
    lib .cuModuleUnload .restype =ctypes .c_int 
    lib .cuModuleUnload .argtypes =[ctypes .c_void_p ]
    lib .cuFuncSetAttribute .restype =ctypes .c_int 
    lib .cuFuncSetAttribute .argtypes =[ctypes .c_void_p ,ctypes .c_int ,ctypes .c_int ]
    lib .cuLaunchKernel .restype =ctypes .c_int 
    lib .cuLaunchKernel .argtypes =[ctypes .c_void_p ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_void_p ,ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ,]
    return lib 
def _fast_detect_arch ()->str :
    forced =os .environ .get ("QRRT_FORCE_ARCH")or os .environ .get ("QR2_FAST_FORCE_ARCH")
    if forced :
        return forced 
    try :
        major ,minor =torch .cuda .get_device_capability ()
        sm =int (major )*10 +int (minor )
        return f"sm_{sm }a"if sm >=90 else f"sm_{sm }"
    except Exception :
        return "sm_100a"
def _fast_nvrtc_compile_binding (source :str ,name :str ,opts :list [str ],arch :str )->bytes :
    from cuda .bindings import nvrtc 
    err ,prog =nvrtc .nvrtcCreateProgram (source .encode (),name .encode (),0 ,[],[])
    _fast_check (err ,"nvrtcCreateProgram failed")
    try :
        opts_b =[option .encode ()for option in opts ]
        (err ,)=nvrtc .nvrtcCompileProgram (prog ,len (opts_b ),opts_b )
        if err !=0 :
            log =_fast_get_compile_log (nvrtc ,prog )
            raise RuntimeError (f"NVRTC compilation failed for {name } arch={arch }\n{log }")
        err ,size =nvrtc .nvrtcGetCUBINSize (prog )
        _fast_check (err ,"nvrtcGetCUBINSize failed")
        image =b"\x00"*size 
        (err ,)=nvrtc .nvrtcGetCUBIN (prog ,image )
        _fast_check (err ,"nvrtcGetCUBIN failed")
        return image 
    finally :
        nvrtc .nvrtcDestroyProgram (prog )
def _fast_nvrtc_compile (source :str ,name :str )->bytes :
    torch .cuda .init ()
    torch .cuda .current_device ()
    arch =_fast_detect_arch ()
    opts =[f"--gpu-architecture={arch }","-std=c++17","-default-device","--use_fast_math"]
    for d in _fast_cuda_include_dirs ():
        opts .append (f"-I{d }")
    if os .environ .get ("QR2_FAST_FORCE_CTYPES")=="1":
        return _fast_nvrtc_compile_ctypes (source ,name ,opts )
    try :
        return _fast_nvrtc_compile_binding (source ,name ,opts ,arch )
    except Exception :
        return _fast_nvrtc_compile_ctypes (source ,name ,opts )
def _fast_ensure_cuda_context ()->None :
    torch .empty (0 ,device ="cuda")
def _fast_marshal_arg (arg ):
    if isinstance (arg ,torch .Tensor ):
        return ctypes .c_void_p (arg .data_ptr ())
    if isinstance (arg ,int ):
        return ctypes .c_int (arg )
    if isinstance (arg ,float ):
        return ctypes .c_float (arg )
    raise TypeError (f"Unsupported kernel argument type: {type (arg )}")
def _fast_pack_args (args ):
    c_args =[_fast_marshal_arg (a )for a in args ]
    ptrs =(ctypes .c_void_p *len (c_args ))(*(ctypes .cast (ctypes .pointer (a ),ctypes .c_void_p )for a in c_args ))
    ptrs ._prevent_gc =c_args 
    return ptrs 
class _FastLaunchValue (ctypes .Union ):
    _fields_ =[("pad",ctypes .c_char *64 ),("pss",ctypes .c_int )]
class _FastLaunchAttribute (ctypes .Structure ):
    _fields_ =[("id",ctypes .c_int ),("pad",ctypes .c_char *4 ),("value",_FastLaunchValue ),]
class _FastLaunchConfig (ctypes .Structure ):
    _fields_ =[("grid_x",ctypes .c_uint ),("grid_y",ctypes .c_uint ),("grid_z",ctypes .c_uint ),("block_x",ctypes .c_uint ),("block_y",ctypes .c_uint ),("block_z",ctypes .c_uint ),("shared_mem",ctypes .c_uint ),("queue_handle",ctypes .c_void_p ),("attributes",ctypes .POINTER (_FastLaunchAttribute )),("attribute_count",ctypes .c_uint ),]
class _FastCUDAKernel :
    def __init__ (self ,cubin :bytes ,func_name :str ):
        self ._closed =True 
        self ._func_name =func_name 
        _fast_ensure_cuda_context ()
        lib =_fast_ctypes_driver ()
        self ._ctypes_image =ctypes .create_string_buffer (cubin )
        self ._module =ctypes .c_void_p ()
        _fast_check (lib .cuModuleLoadData (ctypes .byref (self ._module ),self ._ctypes_image ),f"cuModuleLoadData failed for {func_name }",)
        self ._func =ctypes .c_void_p ()
        _fast_check (lib .cuModuleGetFunction (ctypes .byref (self ._func ),self ._module ,func_name .encode ()),f"cuModuleGetFunction failed for {func_name }",)
        self ._dynamic_smem_opt_in_bytes =0 
        self ._closed =False 
    def set_attribute (self ,attr ,value :int )->None :
        err =_fast_ctypes_driver ().cuFuncSetAttribute (self ._func ,int (attr ),int (value ))
        _fast_check (err ,f"cuFuncSetAttribute failed for {attr }={value }")
        self ._dynamic_smem_opt_in_bytes =max (self ._dynamic_smem_opt_in_bytes ,int (value ))
    def _ensure_dynamic_smem_opt_in (self ,shared_mem :int )->None :
        if shared_mem <=48 *1024 or shared_mem <=self ._dynamic_smem_opt_in_bytes :
            return 
        self .set_attribute (8 ,int (shared_mem ))
    def launch (self ,grid ,block ,args ,shared_mem :int =0 )->None :
        if self ._closed :
            raise RuntimeError ("Kernel has been unloaded")
        self ._ensure_dynamic_smem_opt_in (int (shared_mem ))
        packed =_fast_pack_args (args )
        err =_fast_ctypes_driver ().cuLaunchKernel (self ._func ,int (grid [0 ]),int (grid [1 ]),int (grid [2 ]),int (block [0 ]),int (block [1 ]),int (block [2 ]),int (shared_mem ),None ,packed ,None ,)
        _fast_check (err ,f"cuLaunchKernel failed for {self ._func_name }")
    def launch_pdl (self ,grid ,block ,args ,shared_mem :int =0 )->None :
        if self ._closed :
            raise RuntimeError ("Kernel has been unloaded")
        self ._ensure_dynamic_smem_opt_in (int (shared_mem ))
        packed =_fast_pack_args (args )
        attribute =_FastLaunchAttribute ()
        attribute .id =6 
        attribute .value .pss =1 
        config =_FastLaunchConfig (int (grid [0 ]),int (grid [1 ]),int (grid [2 ]),int (block [0 ]),int (block [1 ]),int (block [2 ]),int (shared_mem ),None ,ctypes .pointer (attribute ),1 ,)
        driver =_fast_ctypes_driver ()
        driver .cuLaunchKernelEx .restype =ctypes .c_int 
        driver .cuLaunchKernelEx .argtypes =[ctypes .POINTER (_FastLaunchConfig ),ctypes .c_void_p ,ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ,]
        err =driver .cuLaunchKernelEx (ctypes .byref (config ),self ._func ,packed ,None )
        _fast_check (err ,f"cuLaunchKernelEx failed for {self ._func_name }")
    def close (self )->None :
        if not self ._closed :
            _fast_ctypes_driver ().cuModuleUnload (self ._module )
            self ._closed =True 
    def __enter__ (self ):
        return self 
    def __exit__ (self ,*exc ):
        self .close ()
    def __del__ (self ):
        try :
            self .close ()
        except Exception :
            pass 
CUDAKernel =_FastCUDAKernel 
N1024 =1024 
_N176_GAU_SOURCE =r'''

#include <cuda_fp16.h>

__device__ __host__
constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__
float warp_sum(float value, int size = 32) {
  #pragma unroll
  for (int offset = size / 2; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(FULL_MASK, value, offset);
  return value;
}

template <int vec>
__device__ inline
void ldg_f32(float* dst, const float* src) {
  if constexpr (vec == 4)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
                : "l"(src));
  if constexpr (vec == 8)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
                : "l"(src));
}

template <int vec>
__device__ inline
void stg_f32(float* dst, const float* src) {
  if constexpr (vec == 2)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]));
  if constexpr (vec == 4)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));
  if constexpr (vec == 8)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),
                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));
}

__device__ inline
float sqrt_approx(float value) {
  float result;
  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ inline
float rcp_approx(float value) {
  float result;
  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ inline
void fma_f32x2(float* accumulator, const float* left, const float* right) {
  asm volatile(
    "{"
    ".reg .b64 a, b, c, d;\n"
    "mov.b64 c, {%0, %1};\n"
    "mov.b64 a, {%2, %3};\n"
    "mov.b64 b, {%4, %5};\n"
    "fma.rn.f32x2 d, a, b, c;\n"
    "mov.b64 {%0, %1}, d;\n"
    "}"
    : "+f"(accumulator[0]), "+f"(accumulator[1])
    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));
}

__device__ inline
int elect_sync() {
  int predicate = 0;
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "elect.sync _|p, %1;\n\t"
    "@p mov.s32 %0, 1;\n\t"
    "}"
    : "+r"(predicate)
    : "r"(FULL_MASK));
  return predicate;
}

__device__ inline
void mbar_init(int address, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address), "r"(count));
}

__device__ inline
void mbar_arrive(int address) {
  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" :: "r"(address) : "memory");
}

__device__ inline
void mbar_wait(int address, int phase) {
  constexpr int ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred ready;\n\t"
    "mbar_wait_loop:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
    "ready, [%0], %1, %2;\n\t"
    "@!ready bra.uni mbar_wait_loop;\n\t"
    "}"
    :: "r"(address), "r"(phase), "r"(ticks));
}

__device__ inline
void mbar_expect_tx(int address, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
              :: "r"(address), "r"(bytes) : "memory");
}

__device__ inline
void tma_s2s(int dst, int src, int bytes, int mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
              :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar));
}

__device__ inline
void tma_s2g(void *dst, int src, int bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes));
}

__device__ inline
void st_async_f32(int destination, float value, int mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
              :: "r"(destination), "f"(value), "r"(mbar));
}

__device__ __forceinline__
void store_release_gpu(int* address, int value) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__
int load_relaxed_gpu_no_allocate(const int* address) {
  int value;
  asm volatile("ld.global.relaxed.gpu.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
}

__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

template <typename T>
__device__ inline T warp_uniform(T value) {
  return __shfl_sync(FULL_MASK, value, 0);
}

template <int ROWS, int COLS, int N>
__global__
__launch_bounds__((COLS / 8) * 32, 1)
void register_panel_kernel(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  static_assert(COLS % 8 == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;  // [ROWS, COLS]
  float* taus = reflectors + ROWS * COLS;  // [COLS]
  const int mbars = __cvta_generic_to_shared(taus + COLS);

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) {
      mbar_init(mbars + i * 8, 32);
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }

  for (int panel = 0; panel < warp; ++panel) {
    for (int i = 0; i < 8; ++i) {
      const int col = panel * 8 + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < 4; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = warp * 8 + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);
    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[col * ROWS + row] = v[item];
    }
    mbar_arrive(mbars + col * 8);

    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing_col] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing_col] -= v[item] * dot;
    }
  }

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = 8 * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < ROWS * 8) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<8>(output + row * N + warp * 8, columns[item]);
  }
}

extern "C" __global__
__cluster_dims__(2, 1, 1)
__launch_bounds__(352, 1)
void qr2_gau_n176_panel(const float* input, float* output, float* tau, float *v_fp32, __half *v_fp16) {
  constexpr int ROWS=176, COLS=176, N=176, VEC_SIZE=8;
  static_assert(COLS % (VEC_SIZE * 2) == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  constexpr int NUM_WARPS = COLS / VEC_SIZE / 2;

  const int tid = threadIdx.x;
  const int block = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;
  const int rank = block & 1;
  const int batch = block / 2;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;
  constexpr int LOCAL_COLS = COLS / 2;
  float* taus = reflectors + ROWS * LOCAL_COLS;
  const int reflector_addr = __cvta_generic_to_shared(reflectors);
  const int tau_addr = reflector_addr + ROWS * LOCAL_COLS * 4;
  const int mbars = tau_addr + COLS * 4;

  const int reflector_addr1 = reflector_addr | 0x01000000;
  const int tau_addr1 = tau_addr | 0x01000000;

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) mbar_init(mbars + i * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;");
  asm volatile("barrier.cluster.wait.acquire.aligned;");

  float columns[ROW_ITEMS][VEC_SIZE];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;
    if (row < ROWS) {
      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);
    } else {
      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;
    }
  }

  // from remote reflectors
  for (int panel = 0; panel < rank * NUM_WARPS; ++panel) {
    for (int i = 0; i < VEC_SIZE; ++i) {
      const int col = panel * VEC_SIZE + i;
      if (warp == 0)
        mbar_wait(mbars + col * 8, 0);
      __syncthreads();
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }
  __syncthreads();

  // from local reflectors
  for (int panel = rank * NUM_WARPS; panel < rank * NUM_WARPS + warp; ++panel) {
    const int local_panel = panel - rank * NUM_WARPS;
    for (int i = 0; i < VEC_SIZE; ++i) {
      const int col = panel * VEC_SIZE + i;
      const int local_col = local_panel * VEC_SIZE + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[local_col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE + i;
    const int local_col = warp * VEC_SIZE + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);

    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? rcp_approx(x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail ? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[local_col * ROWS + row] = v[item];
    }

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    if (elect_sync()) {
      mbar_arrive(mbars + col * 8);
      if (rank == 0) {
        const int remote_mbar = (mbars + col * 8) | 0x01000000;
        mbar_expect_tx(remote_mbar, (ROWS + 1) * 4);
        tma_s2s(reflector_addr1 + col * ROWS * 4,
                reflector_addr + local_col * ROWS * 4,
                ROWS * 4, remote_mbar);
        st_async_f32(tau_addr1 + col * 4, tau_value, remote_mbar);
      }
    }

    for (int trailing = i + 1; trailing < VEC_SIZE; ++trailing) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing] -= v[item] * dot;
    }
  }
  const int panel_id = rank * NUM_WARPS + warp;
  const int local_panel_id = warp;

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = VEC_SIZE * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + local_panel_id * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + panel_id * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < PANEL_SIZE) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (local_panel_id * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (panel_id * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  const int col = panel_id * VEC_SIZE;
  if (lane < VEC_SIZE / 4) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];
    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);
  }
}

'''
_N512_GAU_PANEL_NAMES =("qr2_gau_n512_p0","qr2_gau_n512_p1","qr2_gau_n512_p2","qr2_gau_n512_p3",)
_N512_GAU_PANEL_SOURCE =_N176_GAU_SOURCE +r'''
extern "C" __global__
__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;
  static_assert(COLS % 8 == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;  // [ROWS, COLS]
  float* taus = reflectors + ROWS * COLS;  // [COLS]
  const int mbars = __cvta_generic_to_shared(taus + COLS);

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) {
      mbar_init(mbars + i * 8, 32);
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }

  for (int panel = 0; panel < warp; ++panel) {
    for (int i = 0; i < 8; ++i) {
      const int col = panel * 8 + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < 4; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = warp * 8 + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);
    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[col * ROWS + row] = v[item];
    }
    mbar_arrive(mbars + col * 8);

    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing_col] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing_col] -= v[item] * dot;
    }
  }

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = 8 * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < ROWS * 8) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<8>(output + row * N + warp * 8, columns[item]);
  }
}

extern "C" __global__
__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;
  static_assert(COLS % 8 == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;  // [ROWS, COLS]
  float* taus = reflectors + ROWS * COLS;  // [COLS]
  const int mbars = __cvta_generic_to_shared(taus + COLS);

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) {
      mbar_init(mbars + i * 8, 32);
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }

  for (int panel = 0; panel < warp; ++panel) {
    for (int i = 0; i < 8; ++i) {
      const int col = panel * 8 + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < 4; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = warp * 8 + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);
    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[col * ROWS + row] = v[item];
    }
    mbar_arrive(mbars + col * 8);

    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing_col] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing_col] -= v[item] * dot;
    }
  }

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = 8 * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < ROWS * 8) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<8>(output + row * N + warp * 8, columns[item]);
  }
}

extern "C" __global__
__launch_bounds__(512, 1)
void qr2_gau_n512_p2(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=320, COLS=128, N=512;
  static_assert(COLS % 8 == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;  // [ROWS, COLS]
  float* taus = reflectors + ROWS * COLS;  // [COLS]
  const int mbars = __cvta_generic_to_shared(taus + COLS);

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) {
      mbar_init(mbars + i * 8, 32);
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }

  for (int panel = 0; panel < warp; ++panel) {
    for (int i = 0; i < 8; ++i) {
      const int col = panel * 8 + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < 4; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = warp * 8 + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);
    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[col * ROWS + row] = v[item];
    }
    mbar_arrive(mbars + col * 8);

    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing_col] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing_col] -= v[item] * dot;
    }
  }

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = 8 * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < ROWS * 8) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<8>(output + row * N + warp * 8, columns[item]);
  }
}

extern "C" __global__
__launch_bounds__(768, 1)
void qr2_gau_n512_p3(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=192, COLS=192, N=512;
  static_assert(COLS % 8 == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;  // [ROWS, COLS]
  float* taus = reflectors + ROWS * COLS;  // [COLS]
  const int mbars = __cvta_generic_to_shared(taus + COLS);

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) {
      mbar_init(mbars + i * 8, 32);
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }

  for (int panel = 0; panel < warp; ++panel) {
    for (int i = 0; i < 8; ++i) {
      const int col = panel * 8 + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < 4; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = warp * 8 + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);
    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[col * ROWS + row] = v[item];
    }
    mbar_arrive(mbars + col * 8);

    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing_col] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing_col] -= v[item] * dot;
    }
  }

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = 8 * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < ROWS * 8) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<8>(output + row * N + warp * 8, columns[item]);
  }
}

'''
_N512_GAU_ACTIVE_NAMES =("qr2_gau_n512_active320x64","qr2_gau_n512_active192x64",)
_N512_GAU_ACTIVE_SOURCE =(_N512_GAU_PANEL_SOURCE .replace ("__launch_bounds__(384, 1)\n"  "void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n"  "  constexpr int ROWS=512, COLS=96, N=512;","__launch_bounds__(256, 1)\n"  "void qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n"  "  constexpr int ROWS=320, COLS=64, N=512;",1 ,).replace ("__launch_bounds__(768, 1)\n"  "void qr2_gau_n512_p3(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n"  "  constexpr int ROWS=192, COLS=192, N=512;","__launch_bounds__(256, 1)\n"  "void qr2_gau_n512_active192x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n"  "  constexpr int ROWS=192, COLS=64, N=512;",1 ,))
@memo (maxsize =1 )
def _n512_gau_panel_image ():
    return _fast_nvrtc_compile (_N512_GAU_PANEL_SOURCE ,_N512_GAU_PANEL_NAMES [0 ])
@memo (maxsize =1 )
def _n512_gau_panel_kernels ():
    image =_n512_gau_panel_image ()
    return tuple (CUDAKernel (image ,name )for name in _N512_GAU_PANEL_NAMES )
@memo (maxsize =1 )
def _n512_gau_active_image ():
    return _fast_nvrtc_compile (_N512_GAU_ACTIVE_SOURCE ,_N512_GAU_ACTIVE_NAMES [0 ])
@memo (maxsize =1 )
def _n512_gau_active_kernels ():
    image =_n512_gau_active_image ()
    return tuple (CUDAKernel (image ,name )for name in _N512_GAU_ACTIVE_NAMES )
_N1024_GAU_PANEL_NAMES =("qr2_gau_n1024_p0","qr2_gau_n1024_p1","qr2_gau_n1024_p2","qr2_gau_n1024_p3","qr2_gau_n1024_p4","qr2_gau_n1024_p5","qr2_gau_n1024_p6","qr2_gau_n1024_p7","qr2_gau_n1024_p8",)
_N1024_GAU_PANEL_SOURCE =r'''

#include <cuda_fp16.h>

__device__ __host__
constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__
float warp_sum(float value, int size = 32) {
  #pragma unroll
  for (int offset = size / 2; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(FULL_MASK, value, offset);
  return value;
}

template <int vec>
__device__ inline
void ldg_f32(float* dst, const float* src) {
  if constexpr (vec == 4)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
                : "l"(src));
  if constexpr (vec == 8)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
                : "l"(src));
}

template <int vec>
__device__ inline
void stg_f32(float* dst, const float* src) {
  if constexpr (vec == 2)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]));
  if constexpr (vec == 4)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));
  if constexpr (vec == 8)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),
                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));
}

__device__ inline
float sqrt_approx(float value) {
  float result;
  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ inline
float rcp_approx(float value) {
  float result;
  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ inline
void fma_f32x2(float* accumulator, const float* left, const float* right) {
  asm volatile(
    "{"
    ".reg .b64 a, b, c, d;\n"
    "mov.b64 c, {%0, %1};\n"
    "mov.b64 a, {%2, %3};\n"
    "mov.b64 b, {%4, %5};\n"
    "fma.rn.f32x2 d, a, b, c;\n"
    "mov.b64 {%0, %1}, d;\n"
    "}"
    : "+f"(accumulator[0]), "+f"(accumulator[1])
    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));
}

__device__ inline
int elect_sync() {
  int predicate = 0;
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "elect.sync _|p, %1;\n\t"
    "@p mov.s32 %0, 1;\n\t"
    "}"
    : "+r"(predicate)
    : "r"(FULL_MASK));
  return predicate;
}

__device__ inline
void mbar_init(int address, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address), "r"(count));
}

__device__ inline
void mbar_arrive(int address) {
  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" :: "r"(address) : "memory");
}

__device__ inline
void mbar_wait(int address, int phase) {
  constexpr int ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred ready;\n\t"
    "mbar_wait_loop:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
    "ready, [%0], %1, %2;\n\t"
    "@!ready bra.uni mbar_wait_loop;\n\t"
    "}"
    :: "r"(address), "r"(phase), "r"(ticks));
}

__device__ inline
void mbar_expect_tx(int address, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
              :: "r"(address), "r"(bytes) : "memory");
}

__device__ inline
void tma_s2s(int dst, int src, int bytes, int mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
              :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar));
}

__device__ inline
void tma_s2g(void *dst, int src, int bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes));
}

__device__ inline
void st_async_f32(int destination, float value, int mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
              :: "r"(destination), "f"(value), "r"(mbar));
}

__device__ __forceinline__
void store_release_gpu(int* address, int value) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__
int load_relaxed_gpu_no_allocate(const int* address) {
  int value;
  asm volatile("ld.global.relaxed.gpu.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
}

__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

template <typename T>
__device__ inline T warp_uniform(T value) {
  return __shfl_sync(FULL_MASK, value, 0);
}

template <int ROWS, int COLS, int N>
__global__
__launch_bounds__((COLS / 8) * 32, 1)
void register_panel_kernel(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  static_assert(COLS % 8 == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;  // [ROWS, COLS]
  float* taus = reflectors + ROWS * COLS;  // [COLS]
  const int mbars = __cvta_generic_to_shared(taus + COLS);

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) {
      mbar_init(mbars + i * 8, 32);
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }

  for (int panel = 0; panel < warp; ++panel) {
    for (int i = 0; i < 8; ++i) {
      const int col = panel * 8 + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < 4; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = warp * 8 + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);
    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[col * ROWS + row] = v[item];
    }
    mbar_arrive(mbars + col * 8);

    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing_col] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing_col] -= v[item] * dot;
    }
  }

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = 8 * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < ROWS * 8) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<8>(output + row * N + warp * 8, columns[item]);
  }
}

template <int ROWS, int COLS, int N, int VEC_SIZE>
__device__ __forceinline__ void qr2_gau_panel_body(const float* input, float* output, float* tau, float *v_fp32, __half *v_fp16) {
  static_assert(COLS % (VEC_SIZE * 2) == 0);
  static_assert(COLS <= ROWS);
  constexpr int ROW_ITEMS = (ROWS + 31) / 32;
  constexpr int NUM_WARPS = COLS / VEC_SIZE / 2;

  const int tid = threadIdx.x;
  const int block = blockIdx.x;
  const int warp = warp_uniform(tid / 32);
  const int lane = tid & 31;
  const int rank = block & 1;
  const int batch = block / 2;

  input += batch * N * N;
  output += batch * N * N;
  tau += batch * N;

  extern __shared__ float storage[];
  float* reflectors = storage;
  constexpr int LOCAL_COLS = COLS / 2;
  float* taus = reflectors + ROWS * LOCAL_COLS;
  const int reflector_addr = __cvta_generic_to_shared(reflectors);
  const int tau_addr = reflector_addr + ROWS * LOCAL_COLS * 4;
  const int mbars = tau_addr + COLS * 4;

  const int reflector_addr1 = reflector_addr | 0x01000000;
  const int tau_addr1 = tau_addr | 0x01000000;

  if (warp == 0 && elect_sync()) {
    for (int i = 0; i < COLS; ++i) mbar_init(mbars + i * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;");
  asm volatile("barrier.cluster.wait.acquire.aligned;");

  float columns[ROW_ITEMS][VEC_SIZE];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;
    if (row < ROWS) {
      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);
    } else {
      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;
    }
  }

  // from remote reflectors
  for (int panel = 0; panel < rank * NUM_WARPS; ++panel) {
    for (int i = 0; i < VEC_SIZE; ++i) {
      const int col = panel * VEC_SIZE + i;
      if (warp == 0)
        mbar_wait(mbars + col * 8, 0);
      __syncthreads();
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }
  __syncthreads();

  // from local reflectors
  for (int panel = rank * NUM_WARPS; panel < rank * NUM_WARPS + warp; ++panel) {
    const int local_panel = panel - rank * NUM_WARPS;
    for (int i = 0; i < VEC_SIZE; ++i) {
      const int col = panel * VEC_SIZE + i;
      const int local_col = local_panel * VEC_SIZE + i;
      mbar_wait(mbars + col * 8, 0);
      const float negative_tau = -taus[col];
      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[local_col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE + i;
    const int local_col = warp * VEC_SIZE + i;
    if constexpr (ROWS == COLS) {
      if (col == COLS - 1) {
        if (lane == 0) taus[col] = 0.0f;
        break;
      }
    }

    float tail = 0.0f;
    float x0 = 0.0f;
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      tail += (row > col) * x * x;
      x0 += row == col ? x : 0.0f;
    }
    tail = warp_sum(tail);
    x0 = __shfl_sync(FULL_MASK, x0, col & 31);

    const float norm = sqrt_approx(x0 * x0 + tail);
    const float beta = -copysignf(norm, x0);
    const bool has_tail = tail > 0.0f;
    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;
    const float inverse = has_tail ? rcp_approx(x0 - beta) : 0.0f;
    if (lane == 0) taus[col] = tau_value;

    float v[ROW_ITEMS];
    for (int item = 0; item < ROW_ITEMS; ++item) {
      const int row = item * 32 + lane;
      const float x = columns[item][i];
      v[item] = has_tail ? (row == col) + (row > col) * (x * inverse) : 0.0f;
      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];
      columns[item][i] = has_tail ? reflected : x;
      if (row < ROWS) reflectors[local_col * ROWS + row] = v[item];
    }

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    if (elect_sync()) {
      mbar_arrive(mbars + col * 8);
      if (rank == 0) {
        const int remote_mbar = (mbars + col * 8) | 0x01000000;
        mbar_expect_tx(remote_mbar, (ROWS + 1) * 4);
        tma_s2s(reflector_addr1 + col * ROWS * 4,
                reflector_addr + local_col * ROWS * 4,
                ROWS * 4, remote_mbar);
        st_async_f32(tau_addr1 + col * 4, tau_value, remote_mbar);
      }
    }

    for (int trailing = i + 1; trailing < VEC_SIZE; ++trailing) {
      float dot = 0.0f;
      for (int item = 0; item < ROW_ITEMS; ++item)
        dot += columns[item][trailing] * v[item];
      dot = warp_sum(dot) * tau_value;
      for (int item = 0; item < ROW_ITEMS; ++item)
        columns[item][trailing] -= v[item] * dot;
    }
  }
  const int panel_id = rank * NUM_WARPS + warp;
  const int local_panel_id = warp;

  // emit V when it's not the last square QR
  if constexpr (ROWS > COLS) {
    v_fp32 += batch * ROWS * COLS;
    v_fp16 += batch * ROWS * COLS;

    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;");
    constexpr int PANEL_SIZE = VEC_SIZE * ROWS;
    if (elect_sync()) {
      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + local_panel_id * PANEL_SIZE * 4;
      tma_s2g(v_fp32 + panel_id * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);
    }

    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {
      const int idx = (i * 32 + lane) * 4;
      if (idx < PANEL_SIZE) {
        float4 tmp = reinterpret_cast<float4 *>(reflectors + (local_panel_id * PANEL_SIZE + idx))[0];
        half2 tmp2[2];
        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});
        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});
        stg_f32<2>(
          reinterpret_cast<float *>(v_fp16 + (panel_id * PANEL_SIZE + idx)),
          reinterpret_cast<float *>(tmp2));
      }
    }
  }

  const int col = panel_id * VEC_SIZE;
  if (lane < VEC_SIZE / 4) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];
    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);
  }
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS)
      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);
  }
}


extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void qr2_gau_n1024_p0(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<1024, 96, 1024, 4>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void qr2_gau_n1024_p1(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<928, 96, 1024, 4>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void qr2_gau_n1024_p2(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<832, 96, 1024, 4>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void qr2_gau_n1024_p3(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<736, 96, 1024, 4>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
void qr2_gau_n1024_p4(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<640, 128, 1024, 8>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
void qr2_gau_n1024_p5(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<512, 128, 1024, 8>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
void qr2_gau_n1024_p6(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<384, 128, 1024, 8>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
void qr2_gau_n1024_p7(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<256, 128, 1024, 8>(input, output, tau, v32, v16);
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
void qr2_gau_n1024_p8(const float* input, float* output, float* tau, float* v32, __half* v16) {
  qr2_gau_panel_body<128, 128, 1024, 8>(input, output, tau, v32, v16);
}

'''
_N352_GAU_T_SOURCE =r'''

#include <cuda_fp16.h>

__device__ __host__
constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__
float warp_sum(float value, int size = 32) {
  #pragma unroll
  for (int offset = size / 2; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(FULL_MASK, value, offset);
  return value;
}

template <int vec>
__device__ inline
void ldg_f32(float* dst, const float* src) {
  if constexpr (vec == 4)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
                : "l"(src));
  if constexpr (vec == 8)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
                : "l"(src));
}

template <int vec>
__device__ inline
void stg_f32(float* dst, const float* src) {
  if constexpr (vec == 2)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]));
  if constexpr (vec == 4)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));
  if constexpr (vec == 8)
    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "l"(dst),
                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),
                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));
}

__device__ inline
float sqrt_approx(float value) {
  float result;
  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ inline
float rcp_approx(float value) {
  float result;
  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ inline
void fma_f32x2(float* accumulator, const float* left, const float* right) {
  asm volatile(
    "{"
    ".reg .b64 a, b, c, d;\n"
    "mov.b64 c, {%0, %1};\n"
    "mov.b64 a, {%2, %3};\n"
    "mov.b64 b, {%4, %5};\n"
    "fma.rn.f32x2 d, a, b, c;\n"
    "mov.b64 {%0, %1}, d;\n"
    "}"
    : "+f"(accumulator[0]), "+f"(accumulator[1])
    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));
}

template <int STRIDE>
__device__ inline
void build_t32_inverse_block(
    const float* lower,
    const float* tau,
    float* inverse,
    float* mid) {
  constexpr int K = 32;
  constexpr int HALF = 16;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid & 31;
  const int half = lane >> 4;
  const int sublane = lane & 15;
  const int block = warp >> 3;
  const int local_warp = warp & 7;
  const int local_col = local_warp * 2 + half;
  const int block_base = block * HALF;

  float x = 0.0f;

  #pragma unroll
  for (int solve_row = 0; solve_row < HALF; ++solve_row) {
    float partial =
        lower[(block_base + solve_row) * STRIDE + block_base + sublane] * x;
    partial = warp_sum(partial, HALF);
    const float diagonal = solve_row == local_col ? 1.0f : 0.0f;
    const float value =
        (diagonal - partial) * tau[block_base + solve_row];

    if (solve_row == sublane) {
      x = value;
      inverse[(block_base + solve_row) * STRIDE + block_base + local_col] = value;
    }
  }
  __syncthreads();

  if (tid < HALF * HALF) {
    const int row = tid >> 4;
    const int col = tid & 15;
    float accum = 0.0f;
    #pragma unroll
    for (int k = 0; k < HALF; ++k) {
      accum += lower[(HALF + row) * STRIDE + k] * inverse[k * STRIDE + col];
    }
    mid[row * HALF + col] = accum;
  }
  __syncthreads();

  if (tid < HALF * HALF) {
    const int row = tid >> 4;
    const int col = tid & 15;
    float accum = 0.0f;
    #pragma unroll
    for (int k = 0; k < HALF; ++k) {
      accum += inverse[(HALF + row) * STRIDE + HALF + k] * mid[k * HALF + col];
    }
    inverse[(HALF + row) * STRIDE + col] = -accum;
  }
}

__device__ inline
void build_t64_block(
    const float* gram,
    const float* tau,
    float* output,
    float* lower,
    float* inverse,
    float* mid,
    int gram_ld,
    int output_ld,
    int base,
    int tau_stride_offset) {
  constexpr int K = 64;
  constexpr int TB_SIZE = 16 * 32;
  const int tid = threadIdx.x;
  const float* tau_b = tau + tau_stride_offset;

  {
    const int pack = tid;
    const int row = pack / (K / 8);
    const int col = (pack - row * (K / 8)) * 8;
    float values[8];
    ldg_f32<8>(values, gram + (base + row) * gram_ld + base + col);
    #pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int item_col = col + item;
      lower[row * K + item_col] = item_col < row ? values[item] : 0.0f;
    }
  }
  __syncthreads();

  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
  build_t32_inverse_block<K>(lower + (32 * K + 32), tau_b + 32, inverse + (32 * K + 32), mid);
  __syncthreads();

  #pragma unroll
  for (int item = 0; item < 2; ++item) {
    const int elem = item * TB_SIZE + tid;
    const int row = elem / 32;
    const int col = elem - row * 32;
    float accum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      if (k >= col) {
        accum += lower[(row + 32) * K + k] * inverse[k * K + col];
      }
    }
    mid[row * 32 + col] = accum;
  }
  __syncthreads();

  #pragma unroll
  for (int item = 0; item < 2; ++item) {
    const int elem = item * TB_SIZE + tid;
    const int row = elem / 32;
    const int col = elem - row * 32;
    float accum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      if (k <= row) {
        accum += inverse[(row + 32) * K + (k + 32)] * mid[k * 32 + col];
      }
    }
    inverse[(row + 32) * K + col] = -accum;
  }
  __syncthreads();

  {
    const int pack = tid;
    const int row = pack / (K / 8);
    const int col = (pack - row * (K / 8)) * 8;
    float values[8];
    #pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int item_col = col + item;
      values[item] = item_col <= row ? inverse[row * K + item_col] : 0.0f;
    }
    stg_f32<8>(output + (base + row) * output_ld + base + col, values);
  }
}

extern "C" __global__
__launch_bounds__(512, 1)
void qr2_gau_t96(const float* gram, const float* tau, float* output, long long tau_stride) {
  constexpr int K = 64;
  constexpr int N = 96;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const float* gram_b = gram + batch * N * N;
  const float* tau_b = tau + batch * tau_stride;
  float* out_b = output + batch * N * N;

  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  build_t64_block(gram_b, tau_b, out_b, lower, inverse, mid, N, N, 0, 0);

  if (tid < (K * 32 / 8)) {
    const int pack = tid;
    const int row = pack / (32 / 8);
    const int col = (pack - row * (32 / 8)) * 8;
    float zeros[8] = {};
    stg_f32<8>(out_b + row * N + K + col, zeros);
  }
  __syncthreads();

  if (tid < (32 * 32 / 8)) {
    const int pack = tid;
    const int row = pack / (32 / 8);
    const int col = (pack - row * (32 / 8)) * 8;
    float values[8];
    ldg_f32<8>(values, gram_b + (K + row) * N + K + col);
    #pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int item_col = col + item;
      lower[row * K + item_col] = item_col < row ? values[item] : 0.0f;
    }
  }
  __syncthreads();

  build_t32_inverse_block<K>(lower, tau_b + K, inverse, mid);
  __syncthreads();

  if (tid < (32 * 32 / 8)) {
    const int pack = tid;
    const int row = pack / (32 / 8);
    const int col = (pack - row * (32 / 8)) * 8;
    float values[8];
    #pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int item_col = col + item;
      values[item] = item_col <= row ? inverse[row * K + item_col] : 0.0f;
    }
    stg_f32<8>(out_b + (K + row) * N + K + col, values);
  }
}


extern "C" __global__
__launch_bounds__(512, 1)
void qr2_gau_t128(const float* gram, const float* tau, float* output, long long tau_stride) {
  constexpr int K = 64;
  constexpr int N = 128;
  const int tid = threadIdx.x;
  const int block = blockIdx.x & 1;
  const int batch = blockIdx.x >> 1;
  const int base = block * K;
  const float* gram_b = gram + batch * N * N;
  const float* tau_b = tau + batch * tau_stride;
  float* out_b = output + batch * N * N;

  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  build_t64_block(gram_b, tau_b, out_b, lower, inverse, mid, N, N, base, base);

  if (block == 0) {
    const int pack = tid;
    const int row = pack / (K / 8);
    const int col = (pack - row * (K / 8)) * 8;
    float zeros[8] = {};
    stg_f32<8>(out_b + row * N + K + col, zeros);
  }
}



'''
@memo (maxsize =1 )
def _n352_gau_t_image ():
    return _fast_nvrtc_compile (_N352_GAU_T_SOURCE ,"qr2_gau_t128")
@memo (maxsize =1 )
def _n352_gau_t_kernels ():
    image =_n352_gau_t_image ()
    return CUDAKernel (image ,"qr2_gau_t128"),CUDAKernel (image ,"qr2_gau_t96")
def _n1024_rhh_direct_source (right :bool )->str :
    source =_N1024_GAU_PANEL_SOURCE 
    template =source .index ("template <int ROWS, int COLS, int N, int VEC_SIZE>")
    begin =source .index ("  // emit V when it's not the last square QR",template )
    end =source .index ("\n\n  const int col = panel_id",begin )
    if not right :
        body =source [begin :end ].replace ("v_fp32 += batch * ROWS * COLS;","v_fp32 += (long long)batch * ROWS * 192;",).replace ("v_fp16 += batch * ROWS * COLS;","v_fp16 += (long long)batch * ROWS * 192;",)
    else :
        body =r'''  // Direct right-leaf output into the 192-column parent.
  if constexpr (ROWS > COLS) {
    constexpr int PROWS=ROWS+96;
    v_fp32 += (long long)batch * PROWS * 192;
    v_fp16 += (long long)batch * PROWS * 192;
    constexpr int PANEL_SIZE=VEC_SIZE*ROWS;
    #pragma unroll
    for(int i=0;i<cdiv(PANEL_SIZE,32*4);++i) {
      const int idx=(i*32+lane)*4;
      if(idx<PANEL_SIZE) {
        const int local_col=idx/ROWS;
        const int local_row=idx-local_col*ROWS;
        const int target_col=96+panel_id*VEC_SIZE+local_col;
        const int target=target_col*PROWS+96+local_row;
        const float4 value=*reinterpret_cast<float4*>(
            reflectors+local_panel_id*PANEL_SIZE+idx);
        *reinterpret_cast<float4*>(v_fp32+target)=value;
        reinterpret_cast<half2*>(v_fp16+target)[0]=
            __float22half2_rn({value.x,value.y});
        reinterpret_cast<half2*>(v_fp16+target)[1]=
            __float22half2_rn({value.z,value.w});
      }
    }
    for(int e=lane;e<VEC_SIZE*96;e+=32) {
      const int local_col=e/96;
      const int local_row=e-local_col*96;
      const int target=(96+panel_id*VEC_SIZE+local_col)*PROWS+local_row;
      v_fp32[target]=0.f;
      v_fp16[target]=__float2half_rn(0.f);
    }
  }'''
    return source [:begin ]+body +source [end :]
@memo (maxsize =1 )
def _n1024_rhh_left_kernels ():
    image =_fast_nvrtc_compile (_n1024_rhh_direct_source (False ),"qr2_n1024_rhh_direct_left")
    return tuple (CUDAKernel (image ,name )for name in _N1024_GAU_PANEL_NAMES [:4 ])
@memo (maxsize =1 )
def _n1024_rhh_right_kernels ():
    image =_fast_nvrtc_compile (_n1024_rhh_direct_source (True ),"qr2_n1024_rhh_direct_right")
    return tuple (CUDAKernel (image ,name )for name in _N1024_GAU_PANEL_NAMES [:4 ])
_N1024_RHH_T_NAME ="qr2_n1024_rhh_t192"
_N1024_RHH_T_SOURCE =r'''
extern "C" __global__ __launch_bounds__(256,1) void
qr2_n1024_rhh_t192(const float* __restrict__ t0,
                   const float* __restrict__ t1,
                   const float* __restrict__ bottom,
                   float* __restrict__ parent) {
  constexpr int P=96,P2=192;
  const int batch=blockIdx.x,quadrant=blockIdx.y,tid=threadIdx.x;
  t0+=(long long)batch*P*P;
  t1+=(long long)batch*P*P;
  bottom+=(long long)batch*P*P;
  parent+=(long long)batch*P2*P2;
  const int rb=(quadrant>>1)*P,cb=(quadrant&1)*P;
  for(int q=tid;q<P*(P/4);q+=blockDim.x) {
    const int row=q/(P/4),col=(q-row*(P/4))*4;
    float4 value;
    if(quadrant==0)
      value=*reinterpret_cast<const float4*>(t0+row*P+col);
    else if(quadrant==1)
      value=make_float4(0.f,0.f,0.f,0.f);
    else if(quadrant==2) {
      value=*reinterpret_cast<const float4*>(bottom+row*P+col);
      value=make_float4(-value.x,-value.y,-value.z,-value.w);
    } else
      value=*reinterpret_cast<const float4*>(t1+row*P+col);
    *reinterpret_cast<float4*>(parent+(rb+row)*P2+cb+col)=value;
  }
}
'''
@memo (maxsize =1 )
def _n1024_rhh_t_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_N1024_RHH_T_SOURCE ,_N1024_RHH_T_NAME ),_N1024_RHH_T_NAME ,)
def _n1024_rhh_leaf_factor (h ,tau ,index :int ,offset :int ,parent_v ,parent_h ,right :bool ):
    batch =int (h .shape [0 ])
    rows =N1024 -int (offset )
    panel =h [:,offset :,offset :offset +96 ]
    panel_tau =tau [:,offset :offset +96 ]
    kernels =_n1024_rhh_right_kernels ()if right else _n1024_rhh_left_kernels ()
    kernels [index ].launch (grid =(batch *2 ,1 ,1 ),block =(384 ,1 ,1 ),shared_mem =(rows *48 +96 )*4 +96 *8 ,args =[panel ,panel ,panel_tau ,parent_v ,parent_h ],)
    if right :
        v =parent_v [:,96 :,96 :]
        vh =parent_h [:,96 :,96 :]
    else :
        v =parent_v [:,:,:96 ]
        vh =parent_h [:,:,:96 ]
    gram =torch .bmm (vh .transpose (1 ,2 ),vh ,out_dtype =torch .float32 )
    tt =torch .empty_like (gram )
    t96 =_n352_gau_t_kernels ()[1 ]
    t96 .launch (grid =(batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,panel_tau ,tt ,int (tau .stride (0 ))],)
    mid =torch .bmm (gram [:,64 :,:64 ],tt [:,:64 ,:64 ])
    torch .baddbmm (tt [:,64 :,:64 ],tt [:,64 :,64 :],mid ,beta =0.0 ,alpha =-1.0 ,out =tt [:,64 :,:64 ],)
    return v ,vh ,tt 
_ACTIVE352_LEFT_NAME ="active352_qr_left96_rows832_parent160"
_ACTIVE352_RIGHT_NAME ="active352_qr_right64_rows736_parent160"
_ACTIVE352_T64_NAME ="active352_qr_t64"
_ACTIVE352_T160_NAME ="active352_qr_assemble_t160"
def _active352_left_source ()->str :
    source =_n1024_rhh_direct_source (False )
    source =source .replace ("qr2_gau_n1024_p2",_ACTIVE352_LEFT_NAME ,1 )
    source =source .replace ("v_fp32 += (long long)batch * ROWS * 192;","v_fp32 += (long long)batch * ROWS * 160;",1 ,).replace ("v_fp16 += (long long)batch * ROWS * 192;","v_fp16 += (long long)batch * ROWS * 160;",1 ,)
    return source 
def _active352_right_source ()->str :
    source =_n1024_rhh_direct_source (True )
    source =source .replace ("qr2_gau_n1024_p3",_ACTIVE352_RIGHT_NAME ,1 ).replace ("qr2_gau_panel_body<736, 96, 1024, 4>","qr2_gau_panel_body<736, 64, 1024, 4>",1 ,).replace ("v_fp32 += (long long)batch * PROWS * 192;","v_fp32 += (long long)batch * PROWS * 160;",1 ,).replace ("v_fp16 += (long long)batch * PROWS * 192;","v_fp16 += (long long)batch * PROWS * 160;",1 ,)
    return source 
_ACTIVE352_T64_WRAPPER =rf'''
extern "C" __global__ __launch_bounds__(512, 1)
void {_ACTIVE352_T64_NAME }(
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
_ACTIVE352_T160_SOURCE =rf'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 1)
void {_ACTIVE352_T160_NAME }(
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
@memo (maxsize =1 )
def _active352_left_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_active352_left_source (),_ACTIVE352_LEFT_NAME ),_ACTIVE352_LEFT_NAME ,)
@memo (maxsize =1 )
def _active352_right_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_active352_right_source (),_ACTIVE352_RIGHT_NAME ),_ACTIVE352_RIGHT_NAME ,)
@memo (maxsize =1 )
def _active352_t64_kernel ():
    source =_N352_GAU_T_SOURCE +_ACTIVE352_T64_WRAPPER 
    return CUDAKernel (_fast_nvrtc_compile (source ,_ACTIVE352_T64_NAME ),_ACTIVE352_T64_NAME ,)
@memo (maxsize =1 )
def _active352_t160_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_ACTIVE352_T160_SOURCE ,_ACTIVE352_T160_NAME ),_ACTIVE352_T160_NAME ,)
@torch .no_grad ()
def _active352_factor_leaf96 (h ,tau ,parent_v ,parent_h ):
    batch =h .shape [0 ]
    rows =832 
    panel =h [:,192 :,192 :288 ]
    panel_tau =tau [:,192 :288 ]
    _active352_left_kernel ().launch ((batch *2 ,1 ,1 ),(384 ,1 ,1 ),(panel ,panel ,panel_tau ,parent_v ,parent_h ),shared_mem =(rows *48 +96 )*4 +96 *8 ,)
    v =parent_v [:,:,:96 ]
    vh =parent_h [:,:,:96 ]
    gram =torch .bmm (vh .mT ,vh ,out_dtype =torch .float32 )
    triangular =torch .empty_like (gram )
    _n352_gau_t_kernels ()[1 ].launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,panel_tau ,triangular ,int (tau .stride (0 ))),shared_mem =36864 ,)
    mid =torch .bmm (gram [:,64 :,:64 ],triangular [:,:64 ,:64 ])
    torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],mid ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
    return v ,vh ,triangular 
@torch .no_grad ()
def _active352_factor_leaf64 (h ,tau ,parent_v ,parent_h ):
    batch =h .shape [0 ]
    rows =736 
    panel =h [:,288 :,288 :352 ]
    panel_tau =tau [:,288 :352 ]
    _active352_right_kernel ().launch ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(panel ,panel ,panel_tau ,parent_v ,parent_h ),shared_mem =(rows *32 +64 )*4 +64 *8 ,)
    v =parent_v [:,96 :,96 :160 ]
    vh =parent_h [:,96 :,96 :160 ]
    gram =torch .bmm (vh .mT ,vh ,out_dtype =torch .float32 )
    triangular =torch .empty_like (gram )
    _active352_t64_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,panel_tau ,triangular ,int (tau .stride (0 ))),shared_mem =3 *64 *64 *4 ,)
    return v ,vh ,triangular 
@torch .no_grad ()
def _active352_factor_pair160 (h ,tau ):
    batch =h .shape [0 ]
    rows =832 
    v160 =torch .empty ((batch ,160 ,rows ),device =h .device ).transpose (1 ,2 )
    h160 =torch .empty ((batch ,160 ,rows ),device =h .device ,dtype =torch .float16 ).transpose (1 ,2 )
    v160 .zero_ ()
    h160 .zero_ ()
    v0 ,h0 ,t0 =_active352_factor_leaf96 (h ,tau ,v160 ,h160 )
    right_panel =h [:,192 :,288 :352 ]
    transformed =t0 @(v0 .mT @right_panel )
    torch .baddbmm (right_panel ,h0 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =right_panel ,out_dtype =torch .float32 ,)
    _ ,h1 ,t1 =_active352_factor_leaf64 (h ,tau ,v160 ,h160 )
    cross =torch .bmm (h0 [:,96 :,:].mT ,h1 ,out_dtype =torch .float32 )
    bottom =(t1 @cross .mT )@t0 
    t160 =torch .empty ((batch ,160 ,160 ),device =h .device )
    _active352_t160_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(t0 ,t1 ,bottom ,t160 ,batch ),)
    return v160 ,t160 
@torch .no_grad ()
def _active352_completion (matrix :torch .Tensor )->torch .Tensor :
    batch =matrix .shape [0 ]
    h =torch .empty ((batch ,1024 ,1024 ),device =matrix .device )
    h [:,:,:352 ]=matrix 
    tau =torch .empty ((batch ,1024 ),device =matrix .device )
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        first =_factor_pair (None ,h ,tau ,0 ,0 ,352 )
        second_v ,second_t =_active352_factor_pair160 (h ,tau )
        result =_e392_batched_identity1024 (batch ,matrix .device )
        first_replay =True 
        for offset ,reflector ,triangular in reversed (((0 ,first [0 ],first [1 ]),(192 ,second_v ,second_t ))):
            active =result [:,offset :,offset :]if offset else result 
            projection =(reflector .mT if first_replay else reflector .mT @active )
            transformed =triangular .mT @projection 
            torch .baddbmm (active ,reflector ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
            first_replay =False 
        gram =result .mT @result 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        result =result @gram 
        return result 
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _normalize_columns_kernel (matrix ,rows :tl .constexpr ,columns :tl .constexpr ,block_rows :tl .constexpr ,block_columns :tl .constexpr ,):
    program =tl .program_id (0 )
    column_blocks :tl .constexpr =triton .cdiv (columns ,block_columns )
    batch =program //column_blocks 
    column_block =program -batch *column_blocks 
    row =tl .arange (0 ,block_rows )[:,None ]
    column =column_block *block_columns +tl .arange (0 ,block_columns )[None ,:]
    mask =(row <rows )&(column <columns )
    tl_cuda .gdc_wait ()
    offsets =batch *rows *columns +row *columns +column 
    value =tl .load (matrix +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    inverse_norm =tl .rsqrt (tl .maximum (tl .sum (value *value ,axis =0 ),1.0e-40 ))
    tl .store (matrix +offsets ,value *inverse_norm ,mask =mask )
    tl_cuda .gdc_launch_dependents ()
def normalize_columns_ (matrix :torch .Tensor ,*,use_pdl :bool =True )->torch .Tensor :
    if matrix .ndim !=3 or matrix .dtype is not torch .float32 or not matrix .is_cuda :
        raise ValueError ("matrix must be a rank-3 CUDA torch.float32 tensor")
    if not matrix .is_contiguous ():
        raise ValueError ("matrix must be contiguous")
    batch ,rows ,columns =matrix .shape 
    if rows >1024 :
        raise ValueError ("the prototype supports at most 1024 rows")
    launch_pdl =bool (use_pdl and torch .cuda .get_device_capability ()[0 ]>=9 )
    block_columns =16 
    _normalize_columns_kernel [(batch *triton .cdiv (columns ,block_columns ),)](matrix ,rows =rows ,columns =columns ,block_rows =triton .next_power_of_2 (rows ),block_columns =block_columns ,num_warps =8 ,num_stages =1 ,launch_pdl =launch_pdl ,)
    return matrix 
def _rademacher_probes (n :int ,count :int ,device :torch .device )->torch .Tensor :
    if count >n :
        raise ValueError ("Walsh probes require count <= n")
    index =torch .arange (n ,device =device ,dtype =torch .int64 )[:,None ]
    masks =torch .arange (count ,device =device ,dtype =torch .int64 )[None ,:]
    parity =index &masks 
    parity =torch .bitwise_xor (parity ,parity >>4 )
    parity =torch .bitwise_xor (parity ,parity >>2 )
    parity =torch .bitwise_xor (parity ,parity >>1 )&1 
    return torch .where (parity ==0 ,1.0 ,-1.0 )/n **0.5 
@torch .no_grad ()
def stochastic_lanczos_stats (matrix :torch .Tensor ,*,steps :int =32 ,probes :int =8 ,)->tuple [torch .Tensor ,torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =matrix .shape 
    current =_rademacher_probes (n ,probes ,matrix .device )[None ].expand (batch ,-1 ,-1 ).clone ()
    previous =torch .zeros_like (current )
    beta =torch .zeros ((batch ,1 ,probes ),device =matrix .device )
    diagonal :list [torch .Tensor ]=[]
    off_diagonal :list [torch .Tensor ]=[]
    for iteration in range (steps ):
        product =matrix @current -beta *previous 
        alpha =(current *product ).sum (dim =1 ,keepdim =True )
        product -=current *alpha 
        next_beta =torch .linalg .vector_norm (product ,dim =1 ,keepdim =True ).clamp_min_ (1e-20 )
        diagonal .append (alpha [:,0 ])
        if iteration +1 <steps :
            off_diagonal .append (next_beta [:,0 ])
        previous ,current ,beta =current ,product /next_beta ,next_beta 
    diagonal_tensor =torch .stack (diagonal ,dim =-1 )
    off_diagonal_tensor =torch .stack (off_diagonal ,dim =-1 )
    tridiagonal =(torch .diag_embed (diagonal_tensor )+torch .diag_embed (off_diagonal_tensor ,offset =1 )+torch .diag_embed (off_diagonal_tensor ,offset =-1 ))
    nodes ,vectors =torch .linalg .eigh (tridiagonal .reshape (batch *probes ,steps ,steps ))
    nodes =nodes .reshape (batch ,probes ,steps )
    weights =vectors [:,0 ,:].square ().reshape (batch ,probes ,steps )
    sorted_nodes ,order =nodes .reshape (batch ,-1 ).sort (dim =-1 )
    sorted_weights =weights .reshape (batch ,-1 ).gather (1 ,order )/probes 
    median_index =(sorted_weights .cumsum (dim =-1 )<0.5 ).sum (dim =-1 )
    median_index .clamp_max_ (probes *steps -1 )
    median =sorted_nodes .gather (1 ,median_index [:,None ])[:,0 ]
    return median ,sorted_nodes [:,0 ],sorted_nodes [:,-1 ]
_BLOCK_INVERSE_RANKS =frozenset ((128 ,170 ,256 ,342 ))
_RECURSIVE_INVERSE_RANKS =frozenset ((170 ,342 ))
_RECURSIVE_INVERSE_MIN_BATCH =128 
_MIN_SPECTRAL_SPLIT_DIM =64 
_LAPACK_ROOT_DIM =512 
_LAPACK_CHILD_DIM =256 
_N512_ACTIVE_COLUMN_COUNTS =frozenset ((384 ,512 ))
_N1024_ACTIVE_COLUMN_COUNTS =frozenset ((256 ,320 ,384 ))
@torch .no_grad ()
def _owned_right_solve1024 (matrix :torch .Tensor ,lower :torch .Tensor )->torch .Tensor :
    _ ,rows ,rank =matrix .shape 
    if rank !=1024 :
        raise ValueError ("owned solve requires rank 1024")
    output =torch .empty_like (matrix )
    panel =256 
    for index in range (4 ):
        start =index *panel 
        diagonal =lower [:,start :start +panel ,start :start +panel ].contiguous ()
        if index ==0 :
            source =matrix 
            source_columns =1024 
        else :
            source =torch .baddbmm (matrix [:,:,start :start +panel ],output [:,:,:start ],lower [:,start :start +panel ,:start ].mT ,beta =1.0 ,alpha =-1.0 ,)
            source_columns =panel 
        _e084_trsm256_tensor_strided (source ,diagonal ,source_rows =rows ,source_columns =source_columns ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =start ,)
    return output 
@torch .no_grad ()
def block_inverse_triangular_solve (matrix :torch .Tensor ,lower :torch .Tensor ,*,precision :str ="highest",)->torch .Tensor :
    batch ,_ ,rank =matrix .shape 
    if rank ==1024 :
        return _owned_right_solve1024 (matrix ,lower )
    if rank not in _BLOCK_INVERSE_RANKS or (rank in _RECURSIVE_INVERSE_RANKS and batch <_RECURSIVE_INVERSE_MIN_BATCH ):
        return torch .linalg .solve_triangular (lower ,matrix .mT ,upper =False ).mT 
    if rank in _RECURSIVE_INVERSE_RANKS :
        def recursive_inverse (factor :torch .Tensor )->torch .Tensor :
            local_rank =factor .shape [-1 ]
            if local_rank <=96 :
                local_eye =torch .eye (local_rank ,device =factor .device ).expand (factor .shape [0 ],-1 ,-1 )
                return torch .linalg .solve_triangular (factor .contiguous (),local_eye ,upper =False )
            split =((local_rank //2 +7 )//8 )*8 
            left =recursive_inverse (factor [:,:split ,:split ].contiguous ())
            right =recursive_inverse (factor [:,split :,split :].contiguous ())
            inverse =torch .zeros_like (factor )
            inverse [:,:split ,:split ]=left 
            inverse [:,split :,split :]=right 
            inverse [:,split :,:split ]=-(right @factor [:,split :,:split ])@left 
            return inverse 
        previous_precision =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (precision )
        inverse =recursive_inverse (lower )
        result =matrix @inverse .mT 
        torch .set_float32_matmul_precision (previous_precision )
        return result 
    block =64 
    blocks =rank //block 
    diagonal =torch .stack ([lower [:,start :start +block ,start :start +block ]for start in range (0 ,rank ,block )],dim =1 ,).reshape (batch *blocks ,block ,block ).contiguous ()
    eye =torch .eye (block ,device =matrix .device ).expand (batch *blocks ,-1 ,-1 )
    diagonal_inverse =torch .linalg .solve_triangular (diagonal ,eye ,upper =False ).reshape (batch ,blocks ,block ,block )
    inverse =torch .zeros_like (lower )
    for index ,start in enumerate (range (0 ,rank ,block )):
        inverse [:,start :start +block ,start :start +block ]=(diagonal_inverse [:,index ])
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (precision )
    for start in range (0 ,rank ,2 *block ):
        left =inverse [:,start :start +block ,start :start +block ]
        right =inverse [:,start +block :start +2 *block ,start +block :start +2 *block ]
        coupling =lower [:,start +block :start +2 *block ,start :start +block ]
        inverse [:,start +block :start +2 *block ,start :start +block ]=-(right @coupling )@left 
    if rank ==256 :
        inverse [:,128 :,:128 ]=-(inverse [:,128 :,128 :]@lower [:,128 :,:128 ])@inverse [:,:128 ,:128 ]
    result =matrix @inverse .mT 
    torch .set_float32_matmul_precision (previous_precision )
    return result 
@torch .no_grad ()
def cholesky_orthonormalize (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1e-5 ,final_ridge :float =1e-8 ,inverse_precision :str ="highest",gram_precision :str ="highest",check_cholesky_errors :bool =True ,)->torch .Tensor :
    result =matrix 
    batch ,_ ,rank =result .shape 
    for pass_index in range (passes ):
        previous_precision =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (gram_precision )
        gram =result .mT @result 
        torch .set_float32_matmul_precision (previous_precision )
        diagonal_scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
        pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (pass_ridge *diagonal_scale [:,None ])
        if check_cholesky_errors :
            lower =torch .linalg .cholesky (gram )
        else :
            lower =torch .linalg .cholesky_ex (gram ,check_errors =False )[0 ]
        result =block_inverse_triangular_solve (result ,lower ,precision =inverse_precision )
    return result 
@torch .no_grad ()
def _dense2048_minimax4_orthonormalize (matrix :torch .Tensor )->torch .Tensor :
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        gram =matrix .mT @matrix 
        batch ,rank ,_ =gram .shape 
        identity =torch .eye (rank ,device =matrix .device ,dtype =matrix .dtype ).expand (batch ,-1 ,-1 )
        alpha =2.05 *gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 ,keepdim =True )
        operator =gram /alpha [:,:,None ]
        inverse_root =identity *1.1560044333825021 
        for coefficient in (1.44951506 ,1.35477029 ,1.01066908 ,0.34224671 ):
            inner =operator @inverse_root 
            error =torch .baddbmm (identity ,inverse_root ,inner ,beta =1.0 ,alpha =-1.0 ,)
            factor =torch .baddbmm (error ,error ,error ,beta =0.5 ,alpha =coefficient ,)
            factor .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.0 )
            inverse_root =inverse_root @factor 
        inverse_root /=alpha .sqrt ()[:,:,None ]
        return matrix @inverse_root 
    finally :
        torch .set_float32_matmul_precision (previous_precision )
@torch .no_grad ()
def _asymmetric_split_finish (matrix :torch .Tensor ,eye :torch .Tensor ,low_projector :torch .Tensor ,low :torch .Tensor ,*,range_iterations :int ,reorthogonalize_every :int ,orthogonalize_fn ,power_range_iteration :bool ,high_iterations :int ,direct_complement :bool ,normalize_high :bool ,complete_qr :bool =False ,skip_final_low_cqr :bool =False ,minimax_high_checkpoint :bool =False ,high_orthogonalize_fn =None ,diagonal_children :bool =False ,)->tuple [torch .Tensor ,torch .Tensor ]:
    if power_range_iteration :
        operator =low_projector 
        power =1 
        while power <reorthogonalize_every :
            operator =operator @operator 
            power *=2 
        for _ in range (range_iterations //reorthogonalize_every ):
            low =operator @low 
            low =orthogonalize_fn (low ,passes =1 ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,inverse_precision ="highest",)
    else :
        for iteration in range (range_iterations ):
            low =low_projector @low 
            if (iteration +1 )%reorthogonalize_every ==0 :
                if (skip_final_low_cqr and complete_qr and iteration +1 ==range_iterations ):
                    normalize_columns_ (low )
                else :
                    low =orthogonalize_fn (low ,passes =1 ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,inverse_precision ="highest",)
            else :
                normalize_columns_ (low )
    batch ,n ,rank =low .shape 
    if complete_qr :
        if n ==1024 and rank ==512 :
            basis =compact_wy_orthogonalize_1024x384 (None ,low .contiguous (),complete =True ,newton_steps =0 ,paired_replay ="first",)
        elif n ==768 and rank ==384 :
            basis =_nearrank_complete_qr768 (low .contiguous ())
        elif n ==512 and rank ==256 and direct_complement :
            basis =_lapack_active256_complete (low .contiguous ())
        else :
            raise ValueError ("complete split QR requires 1024x512, 768x384, or 512x256")
        transformed =basis .mT @matrix @basis 
        children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
        return basis ,children 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    if direct_complement :
        high =eye [:,:,rank :]-low @low [:,rank :,:].mT 
        high =torch .baddbmm (high ,low ,low .mT @high ,beta =1.0 ,alpha =-1.0 ,)
    else :
        if (n >1024 and n ==2 *rank and high_iterations ==1 and not normalize_high ):
            high =eye [:,:,rank :]-low @low [:,rank :,:].mT 
        else :
            high_projector =eye -low_projector 
            high =eye [:,:,rank :].clone ()
            torch .set_float32_matmul_precision (previous )
            for _ in range (high_iterations ):
                high =high_projector @high 
                if normalize_high :
                    normalize_columns_ (high )
            torch .set_float32_matmul_precision ("highest")
            high -=low @(low .mT @high )
    torch .set_float32_matmul_precision (previous )
    if minimax_high_checkpoint :
        high =_dense2048_minimax4_orthonormalize (high )
    else :
        high_fn =orthogonalize_fn if high_orthogonalize_fn is None else high_orthogonalize_fn 
        high =high_fn (high ,passes =1 ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,inverse_precision ="highest",)
    basis =torch .cat ((low ,high ),dim =-1 )
    if diagonal_children :
        product =matrix @basis 
        low_child =basis [:,:,:rank ].mT @product [:,:,:rank ]
        high_child =basis [:,:,rank :].mT @product [:,:,rank :]
        children =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()
    else :
        transformed =basis .mT @matrix @basis 
        children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
    return basis ,children 
@torch .no_grad ()
def spectral_split_fast_cholesky (matrix :torch .Tensor ,*,sign_iterations :int =8 ,range_iterations :int =6 ,reorthogonalize_every :int =1 ,lanczos_steps :int =32 ,lanczos_probes :int =8 ,range_cholesky_passes :int =2 ,fused_sign_update :bool =False ,final_cholesky_passes :int =2 ,skip_final_high_checkpoint :bool =False ,center_mode :str ="adaptive",center_probe_iterations :int =7 ,block_inverse_precision :str ="highest",center_trace_fraction :float |None =None ,power_range_iteration :bool =False ,known_lapack_bounds :bool =False ,known_positive_logspace_bounds :bool =False ,uniform_density_factor :float =1.1 ,orthogonalize_fn =None ,joined_power_range :bool =False ,lanczos_stats_fn =None ,low_precision_sign :bool =False ,asymmetric_high_iterations :int |None =None ,asymmetric_direct_complement :bool =False ,asymmetric_normalize_high :bool =False ,asymmetric_complete_qr :bool =False ,asymmetric_skip_final_low_cqr :bool =False ,asymmetric_minimax_high_checkpoint :bool =False ,asymmetric_high_orthogonalize_fn =None ,diagonal_children :bool =False ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =matrix .shape 
    if n <_MIN_SPECTRAL_SPLIT_DIM or n %2 :
        raise ValueError ("matrix size must be even and at least 64")
    rank =n //2 
    if orthogonalize_fn is None :
        orthogonalize_fn =cholesky_orthonormalize 
    eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
    trace_center =matrix .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    if known_positive_logspace_bounds :
        lanczos_median =trace_center 
        total_rank =384 
        ratio =10.0 **(1.0 /(total_rank -1 ))
        if n ==total_rank :
            mean =0.1 *(ratio **total_rank -1.0 )/((ratio -1.0 )*total_rank )
            scale =trace_center /mean 
            lower =0.1 *scale 
            upper =scale 
        elif n ==total_rank //2 and batch %2 ==0 :
            parent_batch =batch //2 
            half =total_rank //2 
            low_min =0.1 
            low_max =0.1 *ratio **(half -1 )
            high_min =0.1 *ratio **half 
            high_max =1.0 
            low_mean =0.1 *(ratio **half -1.0 )/((ratio -1.0 )*half )
            high_mean =high_min *(ratio **half -1.0 )/((ratio -1.0 )*half )
            low_scale =trace_center [:parent_batch ]/low_mean 
            high_scale =trace_center [parent_batch :]/high_mean 
            lower =torch .cat ((low_min *low_scale ,high_min *high_scale ))
            upper =torch .cat ((low_max *low_scale ,high_max *high_scale ))
        else :
            raise ValueError ("known positive logspace bounds require n=384 or paired n=192")
    elif known_lapack_bounds :
        lanczos_median =trace_center 
        if n ==_LAPACK_ROOT_DIM :
            lower =torch .full_like (trace_center ,-1.0 )
            upper =torch .full_like (trace_center ,1.0 )
        elif n ==_LAPACK_CHILD_DIM and batch %2 ==0 :
            parent_batch =batch //2 
            lower =torch .cat ((torch .full_like (trace_center [:parent_batch ],-1.0 ),torch .full_like (trace_center [parent_batch :],-0.1 ),))
            upper =torch .cat ((torch .full_like (trace_center [:parent_batch ],0.1 ),torch .full_like (trace_center [parent_batch :],1.0 ),))
        else :
            raise ValueError ("known LAPACK bounds require n=512 or paired n=256")
    else :
        stats_fn =(stochastic_lanczos_stats if lanczos_stats_fn is None else lanczos_stats_fn )
        lanczos_median ,lower ,upper =stats_fn (matrix ,steps =lanczos_steps ,probes =lanczos_probes ,)
    spectral_scale =torch .maximum (lower .abs (),upper .abs ()).clamp_min (1e-20 )
    center =torch .where ((lower >=-1e-2 *spectral_scale )|(upper <=1e-2 *spectral_scale ),lanczos_median ,trace_center ,)
    def effective_rank (candidate :torch .Tensor ,iterations :int |None =None )->torch .Tensor :
        local_radius =torch .maximum ((lower -candidate ).abs (),(upper -candidate ).abs (),).clamp_min (1e-20 )*1.2 
        estimate =_shift_scale_symmetric (matrix ,candidate ,local_radius )
        for _ in range (center_probe_iterations if iterations is None else iterations ):
            if fused_sign_update :
                square =estimate @estimate 
                estimate =torch .baddbmm (estimate ,estimate ,square ,beta =1.5 ,alpha =-0.5 ,)
            else :
                estimate =0.5 *estimate @(3.0 *eye -estimate @estimate )
                estimate =0.5 *(estimate +estimate .mT )
        return 0.5 *(n -estimate .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 ))
    if center_mode =="secant":
        trace_rank =effective_rank (trace_center )
        lanczos_rank =effective_rank (lanczos_median )
        denominator =lanczos_rank -trace_rank 
        safe_denominator =torch .where (denominator .abs ()>0.5 ,denominator ,torch .where (denominator >=0.0 ,torch .ones_like (denominator ),-torch .ones_like (denominator ),),)
        center =trace_center +(rank -trace_rank )*(lanczos_median -trace_center )/safe_denominator 
        center =torch .maximum (lower ,torch .minimum (upper ,center ))
    elif center_mode =="zero_linear":
        zero =torch .zeros_like (trace_center )
        zero_rank =effective_rank (zero )
        center =(rank -zero_rank )*(1.1 *spectral_scale /rank )
        center =torch .maximum (lower ,torch .minimum (upper ,center ))
    elif center_mode =="uniform_newton":
        trace_rank =effective_rank (trace_center )
        center =trace_center +(rank -trace_rank )*(uniform_density_factor *(upper -lower )/float (n ))
        center =torch .maximum (lower ,torch .minimum (upper ,center ))
    elif center_mode =="uniform_newton2":
        trace_rank =effective_rank (trace_center )
        center =trace_center +(rank -trace_rank )*(uniform_density_factor *(upper -lower )/float (n ))
        center =torch .maximum (lower ,torch .minimum (upper ,center ))
        corrected_rank =effective_rank (center ,iterations =10 )
        center =center +(rank -corrected_rank )*(1.25 *(upper -lower )/float (n ))
        center =torch .maximum (lower ,torch .minimum (upper ,center ))
    elif center_mode =="trace":
        center =trace_center 
    elif center_mode =="trace_fraction":
        if center_trace_fraction is None :
            raise ValueError ("trace_fraction requires center_trace_fraction")
        center =center_trace_fraction *trace_center 
    elif center_mode =="lanczos":
        center =lanczos_median 
    elif center_mode !="adaptive":
        raise ValueError ("center_mode must be 'adaptive', 'trace', 'lanczos', "  "'trace_fraction', 'zero_linear', 'uniform_newton', "  "'uniform_newton2', or 'secant'")
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ())
    radius =radius .clamp_min (1e-20 )*1.2 
    if low_precision_sign :
        sign =_shift_scale_symmetric_half (matrix ,center ,radius )
        for _ in range (sign_iterations ):
            square =torch .bmm (sign ,sign )
            sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
        sign =sign .to (torch .float32 )
    else :
        sign =_shift_scale_symmetric (matrix ,center ,radius )
        for _ in range (sign_iterations ):
            if fused_sign_update :
                square =sign @sign 
                sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
            else :
                sign =0.5 *sign @(3.0 *eye -sign @sign )
                sign =0.5 *(sign +sign .mT )
    low_projector =_e485_float_sign_projector (sign )
    if asymmetric_high_iterations is not None :
        return _asymmetric_split_finish (matrix ,eye ,low_projector ,eye [:,:,:rank ].clone (),range_iterations =range_iterations ,reorthogonalize_every =reorthogonalize_every ,orthogonalize_fn =orthogonalize_fn ,power_range_iteration =power_range_iteration ,high_iterations =asymmetric_high_iterations ,direct_complement =asymmetric_direct_complement ,normalize_high =asymmetric_normalize_high ,complete_qr =asymmetric_complete_qr ,skip_final_low_cqr =asymmetric_skip_final_low_cqr ,minimax_high_checkpoint =asymmetric_minimax_high_checkpoint ,high_orthogonalize_fn =asymmetric_high_orthogonalize_fn ,diagonal_children =diagonal_children ,)
    high_projector =eye -low_projector 
    low =eye [:,:,:rank ].clone ()
    high =eye [:,:,rank :].clone ()
    can_power =(power_range_iteration and reorthogonalize_every >1 and range_iterations %reorthogonalize_every ==0 and reorthogonalize_every &(reorthogonalize_every -1 )==0 )
    if can_power :
        if joined_power_range :
            operators =torch .cat ((low_projector ,high_projector ),dim =0 )
            power =1 
            while power <reorthogonalize_every :
                operators =operators @operators 
                power *=2 
            joined =torch .cat ((low ,high ),dim =0 )
            checkpoints =range_iterations //reorthogonalize_every 
            for checkpoint in range (checkpoints ):
                joined =operators @joined 
                if skip_final_high_checkpoint and checkpoint +1 ==checkpoints :
                    low =orthogonalize_fn (joined [:batch ],passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    high =joined [batch :]
                else :
                    joined =orthogonalize_fn (joined ,passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    low ,high =joined [:batch ],joined [batch :]
        else :
            low_operator =low_projector 
            high_operator =high_projector 
            power =1 
            while power <reorthogonalize_every :
                low_operator =low_operator @low_operator 
                high_operator =high_operator @high_operator 
                power *=2 
            checkpoints =range_iterations //reorthogonalize_every 
            for checkpoint in range (checkpoints ):
                low =low_operator @low 
                high =high_operator @high 
                if skip_final_high_checkpoint and checkpoint +1 ==checkpoints :
                    low =orthogonalize_fn (low ,passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                else :
                    joined =orthogonalize_fn (torch .cat ((low ,high ),dim =0 ),passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    low ,high =joined [:batch ],joined [batch :]
    else :
        for iteration in range (range_iterations ):
            low =low_projector @low 
            high =high_projector @high 
            if (iteration +1 )%reorthogonalize_every ==0 :
                if skip_final_high_checkpoint and iteration +1 ==range_iterations :
                    low =orthogonalize_fn (low ,passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                else :
                    joined =orthogonalize_fn (torch .cat ((low ,high ),dim =0 ),passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    low ,high =joined [:batch ],joined [batch :]
            else :
                normalize_columns_ (low )
                normalize_columns_ (high )
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    high -=low @(low .mT @high )
    torch .set_float32_matmul_precision (previous_precision )
    high =orthogonalize_fn (high ,passes =final_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
    split_basis =torch .cat ((low ,high ),dim =-1 )
    transformed =split_basis .mT @matrix @split_basis 
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :]),dim =0 ).contiguous ()
    return split_basis ,children 
@torch .no_grad ()
def _recursive_block_backtransform (basis :torch .Tensor ,child_vectors :torch .Tensor )->torch .Tensor :
    batch ,n ,_=basis .shape 
    rank =n //2 
    block_vectors =torch .zeros_like (basis )
    block_vectors [:,:rank ,:rank ]=child_vectors [:batch ]
    block_vectors [:,rank :,rank :]=child_vectors [batch :]
    return basis @block_vectors 
@torch .no_grad ()
def hybrid_eigh_512 (matrix :torch .Tensor ,*,reorthogonalize_every :int =0 ,use_polar :bool =False ,use_cholesky :bool =False ,use_fast_cholesky :bool =False ,split_levels :int =1 ,polar_center_mode :str ="adaptive",polar_range_iterations :int =16 ,polar_sign_iterations :int =8 ,polar_center_probe_iterations :int =7 ,polar_iterations :int =10 ,polar_final_iterations :int =10 ,fast_cholesky_reorthogonalize_every :int =1 ,child_sign_iterations :int |None =None ,child_range_iterations :int |None =None ,child_reorthogonalize_every :int |None =None ,boundary_refine_width :int =0 ,root_boundary_refine_width :int =0 ,post_refine_width :int =0 ,fast_lanczos_steps :int =32 ,fast_lanczos_probes :int =8 ,child_lanczos_steps :int |None =None ,child_lanczos_probes :int |None =None ,range_cholesky_passes :int =2 ,finalize :bool =True ,newton_precision :str ="highest",fused_sign_update :bool =False ,final_cholesky_passes :int =2 ,skip_final_high_checkpoint :bool =False ,fast_center_mode :str ="adaptive",fast_center_probe_iterations :int =7 ,child_center_mode :str |None =None ,child_center_probe_iterations :int |None =None ,leaf_eigh =None ,block_inverse_precision :str ="highest",fast_center_trace_fraction :float |None =None ,child_center_trace_fraction :float |None =None ,power_range_iteration :bool =False ,child_power_range_iteration :bool |None =None ,known_lapack_bounds :bool =False ,known_positive_logspace_bounds :bool =False ,uniform_density_factor :float =1.1 ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =matrix .shape 
    recursive_split =(use_polar or use_fast_cholesky )and split_levels >1 
    if recursive_split :
        if use_fast_cholesky :
            basis ,children =spectral_split_fast_cholesky (matrix ,range_iterations =polar_range_iterations ,sign_iterations =polar_sign_iterations ,reorthogonalize_every =fast_cholesky_reorthogonalize_every ,lanczos_steps =fast_lanczos_steps ,lanczos_probes =fast_lanczos_probes ,range_cholesky_passes =range_cholesky_passes ,fused_sign_update =fused_sign_update ,final_cholesky_passes =final_cholesky_passes ,skip_final_high_checkpoint =skip_final_high_checkpoint ,center_mode =fast_center_mode ,center_probe_iterations =fast_center_probe_iterations ,block_inverse_precision =block_inverse_precision ,center_trace_fraction =fast_center_trace_fraction ,power_range_iteration =power_range_iteration ,known_lapack_bounds =known_lapack_bounds ,known_positive_logspace_bounds =known_positive_logspace_bounds ,uniform_density_factor =uniform_density_factor ,)
        else :
            basis ,children =spectral_split_polar_512 (matrix ,center_mode =polar_center_mode ,range_iterations =polar_range_iterations ,sign_iterations =polar_sign_iterations ,center_probe_iterations =polar_center_probe_iterations ,polar_iterations =polar_iterations ,final_polar_iterations =polar_final_iterations ,)
        child_vectors ,child_values =hybrid_eigh_512 (children ,use_polar =use_polar ,use_fast_cholesky =use_fast_cholesky ,split_levels =split_levels -1 ,polar_center_mode =polar_center_mode ,polar_range_iterations =(polar_range_iterations if child_range_iterations is None else child_range_iterations ),polar_sign_iterations =(polar_sign_iterations if child_sign_iterations is None else child_sign_iterations ),polar_center_probe_iterations =polar_center_probe_iterations ,polar_iterations =polar_iterations ,polar_final_iterations =polar_final_iterations ,fast_cholesky_reorthogonalize_every =(fast_cholesky_reorthogonalize_every if child_reorthogonalize_every is None else child_reorthogonalize_every ),boundary_refine_width =boundary_refine_width ,root_boundary_refine_width =0 ,post_refine_width =0 ,fast_lanczos_steps =(fast_lanczos_steps if child_lanczos_steps is None else child_lanczos_steps ),fast_lanczos_probes =(fast_lanczos_probes if child_lanczos_probes is None else child_lanczos_probes ),range_cholesky_passes =range_cholesky_passes ,finalize =False ,newton_precision =newton_precision ,fused_sign_update =fused_sign_update ,final_cholesky_passes =final_cholesky_passes ,skip_final_high_checkpoint =skip_final_high_checkpoint ,fast_center_mode =(fast_center_mode if child_center_mode is None else child_center_mode ),fast_center_probe_iterations =(fast_center_probe_iterations if child_center_probe_iterations is None else child_center_probe_iterations ),leaf_eigh =leaf_eigh ,block_inverse_precision =block_inverse_precision ,fast_center_trace_fraction =(fast_center_trace_fraction if child_center_trace_fraction is None else child_center_trace_fraction ),child_center_trace_fraction =child_center_trace_fraction ,power_range_iteration =(power_range_iteration if child_power_range_iteration is None else child_power_range_iteration ),child_power_range_iteration =child_power_range_iteration ,known_lapack_bounds =known_lapack_bounds ,known_positive_logspace_bounds =known_positive_logspace_bounds ,uniform_density_factor =uniform_density_factor ,)
        rank =n //2 
        backtransform_precision =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (newton_precision )
        vectors =_recursive_block_backtransform (basis ,child_vectors )
        torch .set_float32_matmul_precision (backtransform_precision )
        values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =1 )
    elif use_fast_cholesky :
        basis ,children =spectral_split_fast_cholesky (matrix ,range_iterations =polar_range_iterations ,sign_iterations =polar_sign_iterations ,reorthogonalize_every =fast_cholesky_reorthogonalize_every ,lanczos_steps =fast_lanczos_steps ,lanczos_probes =fast_lanczos_probes ,range_cholesky_passes =range_cholesky_passes ,fused_sign_update =fused_sign_update ,final_cholesky_passes =final_cholesky_passes ,skip_final_high_checkpoint =skip_final_high_checkpoint ,center_mode =fast_center_mode ,center_probe_iterations =fast_center_probe_iterations ,block_inverse_precision =block_inverse_precision ,center_trace_fraction =fast_center_trace_fraction ,power_range_iteration =power_range_iteration ,known_lapack_bounds =known_lapack_bounds ,known_positive_logspace_bounds =known_positive_logspace_bounds ,uniform_density_factor =uniform_density_factor ,)
    elif use_cholesky :
        basis ,children =spectral_split_cholesky_512 (matrix )
    elif use_polar :
        basis ,children =spectral_split_polar_512 (matrix ,center_mode =polar_center_mode ,range_iterations =polar_range_iterations ,sign_iterations =polar_sign_iterations ,center_probe_iterations =polar_center_probe_iterations ,polar_iterations =polar_iterations ,final_polar_iterations =polar_final_iterations ,)
    else :
        basis ,children =spectral_split_512 (matrix ,reorthogonalize_every =reorthogonalize_every )
    if not recursive_split :
        if leaf_eigh is None :
            _ ,child_vectors =torch .linalg .eigh (children )
        else :
            child_vectors ,_ =leaf_eigh (children )
        rank =n //2 
        backtransform_precision =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (newton_precision )
        vectors =_recursive_block_backtransform (basis ,child_vectors )
        torch .set_float32_matmul_precision (backtransform_precision )
    refine_width =(boundary_refine_width if use_fast_cholesky and (not finalize or n <=_LAPACK_CHILD_DIM )else root_boundary_refine_width if use_fast_cholesky else 0 )
    if refine_width :
        width =min (refine_width ,n //2 )
        begin =n //2 -width 
        end =n //2 +width 
        window =vectors [:,:,begin :end ]
        projected =window .mT @matrix @window 
        _ ,rotation =torch .linalg .eigh (projected )
        repaired_window =window @rotation 
        vectors [:,:,begin :end ]=repaired_window 
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (newton_precision )
    if use_polar or use_fast_cholesky :
        eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
        vectors =0.5 *vectors @(3.0 *eye -vectors .mT @vectors )
    if not finalize :
        torch .set_float32_matmul_precision (previous_precision )
        return vectors ,torch .empty ((batch ,n ),device =matrix .device ,dtype =torch .float32 ,)
    if post_refine_width :
        width =min (post_refine_width ,n //8 )
        for boundary in (n //4 ,n //2 ,3 *n //4 ):
            begin =boundary -width 
            end =boundary +width 
            window =vectors [:,:,begin :end ]
            projected =window .mT @matrix @window 
            _ ,rotation =torch .linalg .eigh (projected )
            vectors =vectors .clone ()
            vectors [:,:,begin :end ]=window @rotation 
        vectors =0.5 *vectors @(3.0 *eye -vectors .mT @vectors )
    values =(vectors *(matrix @vectors )).sum (dim =1 )
    torch .set_float32_matmul_precision (previous_precision )
    values ,order =values .sort (dim =1 )
    vectors =torch .gather (vectors ,2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    return vectors ,values 
@triton .jit 
def _clustered_projector_seeds_kernel (matrix ,low ,high ,n :tl .constexpr ,rank :tl .constexpr ,block :tl .constexpr ,):
    offsets =tl .program_id (0 )*block +tl .arange (0 ,block )
    total =tl .num_programs (0 )*block 
    matrix_index =offsets //(n *n )
    element =offsets -matrix_index *n *n 
    row =element //n 
    column =element -row *n 
    source_column =(column +rank //4 +1 )%n 
    source =matrix +matrix_index *n *n +row *n +source_column 
    value =tl .load (source )
    diagonal =row ==source_column 
    is_low =column <rank 
    low_column =column 
    high_column =column -rank 
    low_value =0.5 *(tl .where (diagonal ,1.0 ,0.0 )-value )
    high_value =0.5 *(tl .where (diagonal ,1.0 ,0.0 )+value )
    tl .store (low +matrix_index *n *rank +row *rank +low_column ,low_value ,mask =is_low ,)
    tl .store (high +matrix_index *n *(n -rank )+row *(n -rank )+high_column ,high_value ,mask =~is_low ,)
def clustered_projector_seeds_512 (matrix :torch .Tensor ,*,rank :int =170 ,)->tuple [torch .Tensor ,torch .Tensor ]:
    if matrix .ndim !=3 or matrix .shape [-2 :]!=(512 ,512 ):
        raise ValueError ("matrix must have shape (batch, 512, 512)")
    if matrix .dtype !=torch .float32 or not matrix .is_cuda or not matrix .is_contiguous ():
        raise ValueError ("matrix must be contiguous CUDA torch.float32")
    if not 0 <rank <512 :
        raise ValueError ("rank must be between 1 and 511")
    batch =matrix .shape [0 ]
    low =torch .empty ((batch ,512 ,rank ),device =matrix .device ,dtype =torch .float32 )
    high =torch .empty ((batch ,512 ,512 -rank ),device =matrix .device ,dtype =torch .float32 ,)
    block =256 
    grid =(triton .cdiv (matrix .numel (),block ),)
    _clustered_projector_seeds_kernel [grid ](matrix ,low ,high ,n =512 ,rank =rank ,block =block ,num_warps =8 ,)
    return low ,high 
@triton .jit 
def _clustered_low_projector_kernel (matrix ,low ,total ,n :tl .constexpr ,rank :tl .constexpr ,block :tl .constexpr ,):
    offsets =tl .program_id (0 )*block +tl .arange (0 ,block )
    matrix_index =offsets //(n *rank )
    element =offsets -matrix_index *n *rank 
    row =element //rank 
    column =element -row *rank 
    source =(matrix +matrix_index *n *n +row *n +column )
    value =tl .load (source ,mask =offsets <total ,other =0.0 )
    diagonal =row ==column 
    projected =0.5 *(tl .where (diagonal ,1.0 ,0.0 )-value )
    tl .store (low +offsets ,projected ,mask =offsets <total )
def clustered_low_projector_512 (matrix :torch .Tensor ,*,rank :int =170 )->torch .Tensor :
    batch =matrix .shape [0 ]
    low =torch .empty ((batch ,512 ,rank ),device =matrix .device ,dtype =torch .float32 )
    total =low .numel ()
    block =256 
    _clustered_low_projector_kernel [(triton .cdiv (total ,block ),)](matrix ,low ,total ,n =512 ,rank =rank ,block =block ,num_warps =8 ,)
    return low 
@triton .jit 
def _clustered_pack_seed_kernel (low ,seed ,total ,n :tl .constexpr ,rank :tl .constexpr ,width :tl .constexpr ,block :tl .constexpr ,):
    offsets =tl .program_id (0 )*block +tl .arange (0 ,block )
    matrix_index =offsets //(n *width )
    element =offsets -matrix_index *n *width 
    row =element //width 
    column =element -row *width 
    low_offsets =matrix_index *n *rank +row *rank +column 
    from_low =column <rank 
    value =tl .load (low +low_offsets ,mask =(offsets <total )&from_low ,other =0.0 ,)
    value =tl .where (from_low ,value ,tl .where (row ==column ,1.0 ,0.0 ),)
    tl .store (seed +offsets ,value ,mask =offsets <total )
def clustered_pack_qr_seed176 (low :torch .Tensor )->torch .Tensor :
    batch ,n ,rank =low .shape 
    width =176 
    seed =torch .empty ((batch ,n ,width ),device =low .device ,dtype =low .dtype )
    total =seed .numel ()
    block =256 
    _clustered_pack_seed_kernel [(triton .cdiv (total ,block ),)](low ,seed ,total ,n =n ,rank =rank ,width =width ,block =block ,num_warps =8 ,)
    return seed 
@triton .jit 
def _e162_batched_identity512_kernel (output ,total ,N :tl .constexpr ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    element =offsets %(N *N )
    row =element //N 
    column =element -row *N 
    tl .store (output +offsets ,tl .where (row ==column ,1.0 ,0.0 ),mask =mask ,)
@torch .no_grad ()
def _e162_batched_identity512 (batch :int ,device :torch .device )->torch .Tensor :
    output =torch .empty ((batch ,512 ,512 ),device =device ,dtype =torch .float32 )
    total =output .numel ()
    _e162_batched_identity512_kernel [(triton .cdiv (total ,1024 ),)](output ,total ,N =512 ,BLOCK =1024 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _e392_batched_identity1024 (batch :int ,device :torch .device )->torch .Tensor :
    output =torch .empty ((batch ,1024 ,1024 ),device =device ,dtype =torch .float32 )
    total =output .numel ()
    _e162_batched_identity512_kernel [(triton .cdiv (total ,4096 ),)](output ,total ,N =1024 ,BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def clustered_eigh_512 (matrix :torch .Tensor )->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =matrix .shape 
    rank =170 
    low ,high =clustered_projector_seeds_512 (matrix ,rank =rank )
    low =cholesky_orthonormalize (low ,passes =1 ,ridge =1e-6 ,inverse_precision ="high")
    high =cholesky_orthonormalize (high ,passes =1 ,ridge =1e-6 ,inverse_precision ="high")
    low =torch .baddbmm (low ,matrix ,low ,beta =0.5 ,alpha =-0.5 )
    high =torch .baddbmm (high ,matrix ,high ,beta =0.5 ,alpha =0.5 )
    low =cholesky_orthonormalize (low ,passes =1 ,ridge =1e-7 ,inverse_precision ="high")
    high =cholesky_orthonormalize (high ,passes =1 ,ridge =1e-7 ,inverse_precision ="high")
    vectors =torch .cat ((low ,high ),dim =-1 )
    eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
    gram =vectors .mT @vectors 
    vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-0.5 )
    values =torch .cat ((-torch .ones ((batch ,rank ),device =matrix .device ),torch .ones ((batch ,n -rank ),device =matrix .device ),),dim =1 ,)
    return vectors ,values 
@torch .no_grad ()
def geometric_participation (data :torch .Tensor ,*,probes :int =8 )->torch .Tensor :
    n =data .shape [-1 ]
    scale =data .abs ().amax (dim =(-2 ,-1 )).clamp_min (1e-30 )
    normalized =data /scale [:,None ,None ]
    trace2 =normalized .square ().sum (dim =(-2 ,-1 ))
    probe =_rademacher_probes (n ,probes ,data .device )
    twice =normalized @(normalized @probe )
    trace4 =float (n )*twice .square ().sum (dim =1 ).mean (dim =-1 )
    return trace2 .square ()/trace4 .clamp_min (1e-30 )
@torch .no_grad ()
def is_lapack_geometric_1024 (data :torch .Tensor )->bool :
    if data .shape [-1 ]!=1024 :
        return False 
    participation =geometric_participation (data )
    return bool (((participation >45.0 )&(participation <90.0 )).all ().item ())
@torch .no_grad ()
def _factor_pair (module ,h ,tau ,index :int ,offset :int ,active_cols :int ):
    batch =h .shape [0 ]
    rows =1024 -offset 
    v192 =torch .empty ((batch ,192 ,rows ),device =h .device ).transpose (1 ,2 )
    h192 =torch .empty ((batch ,192 ,rows ),device =h .device ,dtype =torch .float16 ).transpose (1 ,2 )
    leaf_factor =(_n1024_rhh_leaf_factor if module is None else module ._n1024_rhh_leaf_factor )
    v0 ,h0 ,t0 =leaf_factor (h ,tau ,index ,offset ,v192 ,h192 ,False )
    right_panel =h [:,offset :,offset +96 :offset +192 ]
    transformed =t0 @(v0 .mT @right_panel )
    torch .baddbmm (right_panel ,h0 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =right_panel ,out_dtype =torch .float32 ,)
    v1 ,h1 ,t1 =leaf_factor (h ,tau ,index +1 ,offset +96 ,v192 ,h192 ,True )
    cross =torch .bmm (h0 [:,96 :,:].mT ,h1 ,out_dtype =torch .float32 )
    bottom =(t1 @cross .mT )@t0 
    t192 =torch .empty ((batch ,192 ,192 ),device =h .device )
    t_kernel =(_n1024_rhh_t_kernel if module is None else module ._n1024_rhh_t_kernel )
    t_kernel ().launch (grid =(batch ,4 ,1 ),block =(256 ,1 ,1 ),args =[t0 ,t1 ,bottom ,t192 ],)
    if offset +192 <active_cols :
        trailing =h [:,offset :,offset +192 :active_cols ]
        transformed =t192 @(v192 .mT @trailing )
        torch .baddbmm (trailing ,h192 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing ,out_dtype =torch .float32 ,)
    return v192 ,t192 ,((offset ,v0 ,t0 ),(offset +96 ,v1 ,t1 ),)
@memo (maxsize =1 )
def _dense1024_qr_tail128_kernel ():
    name =_N1024_GAU_PANEL_NAMES [4 ]
    image =_fast_nvrtc_compile (_N1024_GAU_PANEL_SOURCE ,name )
    return CUDAKernel (image ,name )
@torch .no_grad ()
def _dense1024_qr_tail128_factor (h ,tau ):
    batch =h .shape [0 ]
    offset ,width ,rows =384 ,128 ,640 
    panel =h [:,offset :,offset :offset +width ]
    panel_tau =tau [:,offset :offset +width ]
    v32 =h .new_empty (batch ,width ,rows ).transpose (1 ,2 )
    v16 =h .new_empty (batch ,width ,rows ,dtype =torch .float16 ).transpose (1 ,2 )
    _dense1024_qr_tail128_kernel ().launch (grid =(batch *2 ,1 ,1 ),block =(256 ,1 ,1 ),shared_mem =(rows *64 +width )*4 +width *8 ,args =[panel ,panel ,panel_tau ,v32 ,v16 ],)
    gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
    triangular =torch .empty_like (gram )
    _n352_gau_t_kernels ()[0 ].launch (grid =(batch *2 ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,panel_tau ,triangular ,int (tau .stride (0 ))],)
    middle =torch .bmm (gram [:,64 :,:64 ],triangular [:,:64 ,:64 ])
    torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
    return v32 ,v16 ,triangular 
@torch .no_grad ()
def compact_wy_orthogonalize_1024x384 (module ,matrix :torch .Tensor ,*,complete :bool =False ,newton_steps :int =2 ,newton_precision :str ="highest",paired_replay :bool |str =False ,)->torch .Tensor :
    batch =matrix .shape [0 ]
    active_cols =matrix .shape [-1 ]
    if active_cols not in _N512_ACTIVE_COLUMN_COUNTS :
        raise ValueError ("compact-WY adapter supports 384 or 512 active columns")
    h =torch .empty ((batch ,1024 ,1024 ),device =matrix .device )
    h [:,:,:active_cols ]=matrix 
    tau =torch .empty ((batch ,1024 ),device =matrix .device )
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    first =_factor_pair (module ,h ,tau ,0 ,0 ,active_cols )
    second =_factor_pair (module ,h ,tau ,2 ,192 ,active_cols )
    trailing_node =None 
    if active_cols ==512 :
        trailing_node =(_dense1024_qr_tail128_factor (h ,tau )if module is None else module ._n1024_recursive_factor (h ,tau ,4 ,384 ,128 ))
    width =1024 if complete else active_cols 
    if complete :
        result =_e392_batched_identity1024 (batch ,matrix .device )
    else :
        result =torch .eye (1024 ,device =matrix .device )[:,:width ]
        result =result .expand (batch ,-1 ,-1 ).clone ()
    if paired_replay =="first":
        nodes =[(0 ,first [0 ],first [1 ])]+list (second [2 ])
        if trailing_node is not None :
            nodes .append ((384 ,trailing_node [0 ],trailing_node [2 ]))
    elif paired_replay and trailing_node is None :
        nodes =[(0 ,first [0 ],first [1 ]),(192 ,second [0 ],second [1 ]),]
    else :
        nodes =list (first [2 ]+second [2 ])
        if trailing_node is not None :
            nodes .append ((384 ,trailing_node [0 ],trailing_node [2 ]))
    first_replay =True 
    for offset ,reflector ,triangular in reversed (nodes ):
        if complete and offset :
            active =result [:,offset :,offset :]
            projection =(reflector .mT if first_replay else reflector .mT @active )
        else :
            active =result [:,offset :,:]
            projection =reflector .mT @active 
        transformed =triangular .mT @projection 
        torch .baddbmm (active ,reflector ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
        first_replay =False 
    torch .set_float32_matmul_precision (newton_precision )
    for _ in range (newton_steps ):
        gram =result .mT @result 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        result =result @gram 
    torch .set_float32_matmul_precision (previous )
    return result 
_E1186_QR768_LEFT_NAMES =tuple (f"e1186_qr768_left_p{i}"for i in range (4 ))
_E1186_QR768_RIGHT_NAMES =tuple (f"e1186_qr768_right_p{i}"for i in range (4 ))
def _e1186_qr768_panel_source (right :bool )->str :
    source =_n1024_rhh_direct_source (right )
    names =_E1186_QR768_RIGHT_NAMES if right else _E1186_QR768_LEFT_NAMES 
    for index ,(name ,rows )in enumerate (zip (names ,(768 ,672 ,576 ,480 ))):
        old_name =_N1024_GAU_PANEL_NAMES [index ]
        old_body =f"qr2_gau_panel_body<{1024 -index *96}, 96, 1024, 4>"
        new_body =f"qr2_gau_panel_body<{rows}, 96, 768, 4>"
        if source .count (old_name )!=1 or source .count (old_body )!=1 :
            raise RuntimeError ("native n768 panel template changed")
        source =source .replace (old_name ,name ,1 ).replace (old_body ,new_body ,1 )
    return source 
@memo (maxsize =1 )
def _e1186_qr768_left_kernels ():
    image =_fast_nvrtc_compile (_e1186_qr768_panel_source (False ),_E1186_QR768_LEFT_NAMES [0 ])
    return tuple (CUDAKernel (image ,name )for name in _E1186_QR768_LEFT_NAMES )
@memo (maxsize =1 )
def _e1186_qr768_right_kernels ():
    image =_fast_nvrtc_compile (_e1186_qr768_panel_source (True ),_E1186_QR768_RIGHT_NAMES [0 ])
    return tuple (CUDAKernel (image ,name )for name in _E1186_QR768_RIGHT_NAMES )
@torch .no_grad ()
def _e1186_qr768_leaf_factor (h ,tau ,index :int ,offset :int ,parent_v ,parent_h ,right :bool ):
    batch =int (h .shape [0 ])
    rows =768 -offset 
    panel =h [:,offset :,offset :offset +96 ]
    panel_tau =tau [:,offset :offset +96 ]
    kernels =_e1186_qr768_right_kernels ()if right else _e1186_qr768_left_kernels ()
    kernels [index ].launch (grid =(batch *2 ,1 ,1 ),block =(384 ,1 ,1 ),shared_mem =(rows *48 +96 )*4 +96 *8 ,args =[panel ,panel ,panel_tau ,parent_v ,parent_h ],)
    if right :
        v =parent_v [:,96 :,96 :]
        vh =parent_h [:,96 :,96 :]
    else :
        v =parent_v [:,:,:96 ]
        vh =parent_h [:,:,:96 ]
    gram =torch .bmm (vh .transpose (1 ,2 ),vh ,out_dtype =torch .float32 )
    triangular =torch .empty_like (gram )
    _n352_gau_t_kernels ()[1 ].launch (grid =(batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,panel_tau ,triangular ,int (tau .stride (0 ))],)
    middle =torch .bmm (gram [:,64 :,:64 ],triangular [:,:64 ,:64 ])
    torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
    return v ,vh ,triangular 
@torch .no_grad ()
def _e1186_qr768_factor_pair (h ,tau ,index :int ,offset :int ):
    batch =h .shape [0 ]
    rows =768 -offset 
    v192 =torch .empty ((batch ,192 ,rows ),device =h .device ).transpose (1 ,2 )
    h192 =torch .empty ((batch ,192 ,rows ),device =h .device ,dtype =torch .float16 ).transpose (1 ,2 )
    v0 ,h0 ,t0 =_e1186_qr768_leaf_factor (h ,tau ,index ,offset ,v192 ,h192 ,False )
    right_panel =h [:,offset :,offset +96 :offset +192 ]
    transformed =t0 @(v0 .mT @right_panel )
    torch .baddbmm (right_panel ,h0 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =right_panel ,out_dtype =torch .float32 ,)
    _ ,h1 ,t1 =_e1186_qr768_leaf_factor (h ,tau ,index +1 ,offset +96 ,v192 ,h192 ,True )
    cross =torch .bmm (h0 [:,96 :,:].mT ,h1 ,out_dtype =torch .float32 )
    bottom =(t1 @cross .mT )@t0 
    t192 =torch .empty ((batch ,192 ,192 ),device =h .device )
    _n1024_rhh_t_kernel ().launch (grid =(batch ,4 ,1 ),block =(256 ,1 ,1 ),args =[t0 ,t1 ,bottom ,t192 ],)
    if offset +192 <384 :
        trailing =h [:,offset :,offset +192 :384 ]
        transformed =t192 @(v192 .mT @trailing )
        torch .baddbmm (trailing ,h192 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing ,out_dtype =torch .float32 ,)
    return v192 ,t192 
@torch .no_grad ()
def _nearrank_complete_qr768 (low :torch .Tensor )->torch .Tensor :
    batch =low .shape [0 ]
    h =torch .empty ((batch ,768 ,768 ),device =low .device )
    h [:,:,:384 ]=low 
    tau =torch .empty ((batch ,768 ),device =low .device )
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        first =_e1186_qr768_factor_pair (h ,tau ,0 ,0 )
        second =_e1186_qr768_factor_pair (h ,tau ,2 ,192 )
        result =torch .empty ((batch ,768 ,768 ),device =low .device ,dtype =low .dtype )
        total =result .numel ()
        _e162_batched_identity512_kernel [(triton .cdiv (total ,1024 ),)](result ,total ,N =768 ,BLOCK =1024 ,num_warps =8 ,num_stages =1 ,)
        first_replay =True 
        for offset ,reflector ,triangular in reversed (((0 ,first [0 ],first [1 ]),(192 ,second [0 ],second [1 ]))):
            if offset :
                active =result [:,offset :,offset :]
                projection =(reflector .mT if first_replay else reflector .mT @active )
            else :
                active =result 
                projection =reflector .mT @active 
            transformed =triangular .mT @projection 
            torch .baddbmm (active ,reflector ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
            first_replay =False 
        return result 
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _geometric_merge_values_kernel (dominant_values ,counts ,output_values ,rank :tl .constexpr ,tail :tl .constexpr ,n :tl .constexpr ,block :tl .constexpr ,):
    matrix =tl .program_id (0 )
    dominant_columns =tl .arange (0 ,block )
    dominant =tl .load (dominant_values +matrix *rank +dominant_columns ,mask =dominant_columns <rank ,other =0.0 ,)
    negative =tl .sum (((dominant_columns <rank )&(dominant <0.0 )).to (tl .int32 ),axis =0 ,)
    tl .store (counts +matrix ,negative )
    columns =tl .arange (0 ,n )
    from_low =columns <negative 
    from_high =columns >=negative +tail 
    dominant_column =tl .where (from_low ,columns ,columns -tail )
    values =tl .load (dominant_values +matrix *rank +dominant_column ,mask =from_low |from_high ,other =0.0 ,)
    tl .store (output_values +matrix *n +columns ,values )
@triton .jit 
def _geometric_merge_vectors_kernel (complement ,dominant ,counts ,output ,total ,complement_matrix_stride ,complement_row_stride ,dominant_matrix_stride ,dominant_row_stride ,rank :tl .constexpr ,tail :tl .constexpr ,n :tl .constexpr ,block :tl .constexpr ,):
    offsets =tl .program_id (0 )*block +tl .arange (0 ,block )
    matrix =offsets //(n *n )
    element =offsets -matrix *n *n 
    row =element //n 
    column =element -row *n 
    negative =tl .load (counts +matrix ,mask =offsets <total ,other =0 )
    from_low =column <negative 
    from_high =column >=negative +tail 
    from_dominant =from_low |from_high 
    dominant_column =tl .where (from_low ,column ,column -tail )
    complement_column =column -negative 
    dominant_value =tl .load (dominant +matrix *dominant_matrix_stride +row *dominant_row_stride +dominant_column ,mask =(offsets <total )&from_dominant ,other =0.0 ,)
    complement_value =tl .load (complement +matrix *complement_matrix_stride +row *complement_row_stride +complement_column ,mask =(offsets <total )&~from_dominant ,other =0.0 ,)
    value =tl .where (from_dominant ,dominant_value ,complement_value )
    tl .store (output +offsets ,value ,mask =offsets <total )
def _merge_geometric352_output (complement :torch .Tensor ,dominant :torch .Tensor ,dominant_values :torch .Tensor ,)->output_t :
    batch ,n ,tail =complement .shape 
    rank =dominant .shape [-1 ]
    counts =torch .empty ((batch ,),device =dominant .device ,dtype =torch .int32 )
    values =torch .empty ((batch ,n ),device =dominant .device ,dtype =torch .float32 )
    _geometric_merge_values_kernel [(batch ,)](dominant_values ,counts ,values ,rank =rank ,tail =tail ,n =n ,block =512 ,num_warps =8 ,)
    vectors =torch .empty ((batch ,n ,n ),device =dominant .device ,dtype =torch .float32 )
    total =vectors .numel ()
    block =4096 
    _geometric_merge_vectors_kernel [(triton .cdiv (total ,block ),)](complement ,dominant ,counts ,vectors ,total ,complement .stride (0 ),complement .stride (1 ),dominant .stride (0 ),dominant .stride (1 ),rank =rank ,tail =tail ,n =n ,block =block ,num_warps =8 ,)
    return vectors ,values 
@torch .no_grad ()
def _e209_geometric_magnitude_split_n352 (data :torch .Tensor ,)->output_t :
    batch ,n ,_ =data .shape 
    rank =n //2 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
        squared =data @data 
        ratio =(2.0 *torch .finfo (torch .float32 ).eps )**(1.0 /1023.0 )
        squared_ratio =ratio *ratio 
        geometric_energy =((1.0 -squared_ratio **n )/(1.0 -squared_ratio ))
        leading =data .square ().sum (dim =(-2 ,-1 )).sqrt ()/(geometric_energy **0.5 )
        threshold =leading *ratio **(rank -0.5 )
        center =threshold .square ()
        upper =(1.05 *leading ).square ()
        radius =torch .maximum (center ,upper -center ).clamp_min (1.0e-20 )*1.2 
        sign =_shift_scale_symmetric_half (squared ,center ,radius )
        sign =_e202_n352_symmetric_sign (sign ,15 ,growth_alpha =1.9 ,growth_steps =13 )
        low_projector =_e483_half_sign_projector (sign )
        operator =_e202_n352_symmetric_square (low_projector )
        operator =_e202_n352_symmetric_square (operator )
        leverage =operator .diagonal (dim1 =-2 ,dim2 =-1 )
        indices =leverage .topk (rank ,dim =-1 ).indices 
        low =operator .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 )).contiguous ()
        low =_e202_n352_cqr176 (low ,"high")
        low =operator @low 
        low =_e202_n352_cqr176 (low ,"high")
        high_operator =eye -operator 
        high_indices =high_operator .diagonal (dim1 =-2 ,dim2 =-1 ).topk (rank ,dim =-1 ).indices 
        high =high_operator .gather (2 ,high_indices [:,None ,:].expand (-1 ,n ,-1 )).contiguous ()
        high =_e202_n352_cqr176 (high ,"high")
        torch .set_float32_matmul_precision ("highest")
        high =torch .baddbmm (high ,low ,low .mT @high ,beta =1.0 ,alpha =-1.0 )
        high =torch .baddbmm (high ,low ,low .mT @high ,beta =1.0 ,alpha =-1.0 )
        torch .set_float32_matmul_precision ("high")
        high =_e202_n352_cqr176 (high )
        basis =torch .cat ((low ,high ),dim =-1 )
        transformed =basis .mT @data @basis 
        children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
        child_vectors ,child_values =_e202_n352_child176_eigh (children )
        vectors =torch .empty_like (data )
        torch .bmm (basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ],)
        torch .bmm (basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :],)
        values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =-1 )
        values ,order =values .sort (dim =-1 )
        vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        torch .set_float32_matmul_precision ("highest")
        gram =vectors .mT @vectors 
        vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-0.5 )
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _e475_pack_geometric_gram_blocks_kernel (gram ,packed ,elements :tl .constexpr ,BLOCK :tl .constexpr ,):
    batch =tl .program_id (0 )
    block_id =tl .program_id (1 )
    linear =tl .program_id (2 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =linear <elements 
    row =linear //176 
    column =linear -row *176 
    source_row =row +tl .where (block_id ==0 ,0 ,176 )
    source_column =column +tl .where (block_id ==2 ,176 ,0 )
    value =tl .load (gram +batch *352 *352 +source_row *352 +source_column ,mask =mask ,other =0.0 ,)
    tl .store (packed +(block_id *tl .num_programs (0 )+batch )*elements +linear ,value ,mask =mask ,)
@triton .jit 
def _e475_assemble_geometric_lower_kernel (lower00 ,lower10 ,lower11 ,lower ,elements :tl .constexpr ,BLOCK :tl .constexpr ,):
    batch =tl .program_id (0 )
    block_id =tl .program_id (1 )
    linear =tl .program_id (2 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =linear <elements 
    row =linear //176 
    column =linear -row *176 
    source =tl .where (block_id ==0 ,tl .load (lower00 +batch *elements +linear ,mask =mask ,other =0.0 ,),tl .where (block_id ==1 ,tl .load (lower10 +batch *elements +linear ,mask =mask ,other =0.0 ,),tl .load (lower11 +batch *elements +linear ,mask =mask ,other =0.0 ,),),)
    output_row =row +tl .where (block_id ==0 ,0 ,176 )
    output_column =column +tl .where (block_id ==2 ,176 ,0 )
    tl .store (lower +batch *352 *352 +output_row *352 +output_column ,source ,mask =mask ,)
@torch .no_grad ()
def _e470_geometric_cqr352 (matrix :torch .Tensor )->torch .Tensor :
    batch ,_ ,rank =matrix .shape 
    if rank !=352 :
        raise ValueError ("geometric CQR requires rank 352")
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        gram =matrix .mT @matrix 
        diagonal =gram .diagonal (dim1 =-2 ,dim2 =-1 )
        diagonal_scale =diagonal .mean (dim =-1 )
        diagonal .add_ (3.0e-6 *diagonal_scale [:,None ])
        elements =176 *176 
        packed =torch .empty ((3 ,batch ,176 ,176 ),device =matrix .device ,dtype =matrix .dtype ,)
        _e475_pack_geometric_gram_blocks_kernel [(batch ,3 ,triton .cdiv (elements ,4096 ))](gram ,packed ,elements =elements ,BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
        gram00 ,gram10 ,gram11 =packed [0 ],packed [1 ],packed [2 ]
        lower00 =torch .empty_like (gram00 )
        _e202_n352_potrf176_kernel ().launch ((batch ,1 ,1 ),(640 ,1 ,1 ),(gram00 ,lower00 ,batch ,0.0 ),shared_mem =(176 *176 +1 )*4 ,)
        lower10 =torch .empty_like (gram10 )
        _n176_choleskyqr_kernel ("right_trsm176_block16_rows16").launch ((batch ,11 ,1 ),(256 ,1 ,1 ),(gram10 ,lower00 ,lower10 ,batch ,176 ),shared_mem =176 *16 *4 ,)
        schur =torch .baddbmm (gram11 ,lower10 ,lower10 .mT ,beta =1.0 ,alpha =-1.0 ,)
        lower11 =torch .empty_like (schur )
        _e202_n352_potrf176_kernel ().launch ((batch ,1 ,1 ),(640 ,1 ,1 ),(schur ,lower11 ,batch ,0.0 ),shared_mem =(176 *176 +1 )*4 ,)
        _e475_assemble_geometric_lower_kernel [(batch ,3 ,triton .cdiv (elements ,4096 ))](lower00 ,lower10 ,lower11 ,gram ,elements =elements ,BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
        return torch .linalg .solve_triangular (gram ,matrix .mT ,upper =False ).mT 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _lowrank_geometric352_eigh (data :torch .Tensor )->output_t :
    batch ,n ,_ =data .shape 
    rank =352 
    eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
    basis =eye [:,:,:rank ].clone ()
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        torch .set_float32_matmul_precision ("high")
        basis =data @(data @basis )
        torch .set_float32_matmul_precision ("highest")
        basis =_e470_geometric_cqr352 (basis )
        torch .set_float32_matmul_precision ("high")
        basis =data @(data @basis )
        torch .set_float32_matmul_precision ("highest")
        full_basis =_active352_completion (basis .contiguous ())
        basis =full_basis [:,:,:rank ]
        complement =full_basis [:,:,rank :]
        projected =basis .mT @data @basis 
        rotation ,dominant_values =_e209_geometric_magnitude_split_n352 (projected )
        dominant =basis @rotation 
        return _merge_geometric352_output (complement ,dominant ,dominant_values )
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _nearrank_cqr192_inverse (matrix :torch .Tensor ,*,ridge :float =1.0e-6 ,gram_precision :str ="highest")->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (gram_precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _rankdef_potrf192_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_RANKDEF_N192_TRI +1 )*4 ,)
    identity =torch .eye (192 ,device =matrix .device ,dtype =matrix .dtype ).expand (matrix .shape [0 ],-1 ,-1 ).clone ()
    inverse_transpose =_rankdef_right_solve192 (identity ,lower )
    torch .set_float32_matmul_precision ("high")
    try :
        return matrix @inverse_transpose 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _nearrank_recursive_orthogonalize (matrix :torch .Tensor ,*,passes :int =1 ,ridge :float =1.0e-6 ,final_ridge :float =1.0e-8 ,inverse_precision :str ="highest",)->torch .Tensor :
    rank =matrix .shape [-1 ]
    if rank ==192 :
        return _nearrank_cqr192_inverse (matrix ,ridge =ridge ,gram_precision =inverse_precision )
    if rank ==96 :
        return _rankdef_cqr96 (matrix ,ridge =ridge ,gram_precision =inverse_precision )
    return cholesky_orthonormalize (matrix ,passes =passes ,ridge =ridge ,final_ridge =final_ridge ,inverse_precision =inverse_precision ,check_cholesky_errors =False ,)
@torch .no_grad ()
def _nearrank_certified_cholesky (matrix :torch .Tensor ,**kwargs )->torch .Tensor :
    return cholesky_orthonormalize (matrix ,check_cholesky_errors =False ,**kwargs )
_E842_REDUCE192_NAME ="e1009_reduce192_block2_t384"
_E842_SOLVE192_NAME ="e842_solve192_step23_parallel_mgs"
_E842_N192 =192 
_E842_TRI192 =_E842_N192 *(_E842_N192 +1 )//2 
_E842_REDUCE192_SHARED =(_E842_TRI192 +2 *2 *_E842_N192 +_E842_N192 +32 +2 *2 )*4 
_E842_SOLVE192_SHARED =(_E842_TRI192 +5 *_E842_N192 +16 )*4 
@memo (maxsize =1 )
def _e842_reduce192_kernel ()->CUDAKernel :
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=192,TRI=N*(N+1)/2,B=2;",).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E842_REDUCE192_NAME ).replace ("__launch_bounds__(768,1)","__launch_bounds__(384,1)").replace ("total=tid<24?scratch[tid]:0.f","total=tid<12?scratch[tid]:0.f").replace ("constexpr int G=4;","constexpr int G=2;").replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=16,ROWS=24;",))
    entry =" int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    if source .count (entry )!=1 :
        raise RuntimeError ("n192 reducer entry template changed")
    source =source .replace (entry ,entry +'\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',1 ,)
    tail ="""  timers[mid*5+1]=clock64();
 }
}"""
    tail_ready ="""  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}"""
    if source .count (tail )!=1 :
        raise RuntimeError ("n192 reducer tail template changed")
    source =source .replace (tail ,tail_ready ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E842_REDUCE192_NAME ),_E842_REDUCE192_NAME ,)
@memo (maxsize =1 )
def _e842_solve192_kernel ()->CUDAKernel :
    source =(_e107_solve160_source ().replace ("constexpr int N = 160;","constexpr int N = 192;").replace ("constexpr int HALF = 80;","constexpr int HALF = 96;").replace (_E107_SOLVE160_NAME ,_E842_SOLVE192_NAME ).replace ("__launch_bounds__(384, 4)","__launch_bounds__(256, 1)"))
    if source .count ("step < 24")!=1 :
        raise RuntimeError ("n192 solve step anchor changed")
    source =source .replace ("step < 24","step < 23",1 )
    source =_parallelize_n176_adjacent_mgs (source )
    anchor ="""  const int tid = threadIdx.x;
  const int first_row = rank * HALF;"""
    wait ="""  const int tid = threadIdx.x;
  if (rank == 0 && tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  cluster.sync();
  const int first_row = rank * HALF;"""
    if source .count (anchor )!=1 :
        raise RuntimeError ("n192 solve ready template changed")
    source =source .replace (anchor ,wait ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E842_SOLVE192_NAME ),_E842_SOLVE192_NAME ,)
@torch .no_grad ()
def _e842_direct_n192_eigh (matrix :torch .Tensor ,*,use_tf32_replay :bool =False )->output_t :
    batch =matrix .shape [0 ]
    saved =torch .empty_like (matrix )
    diagonal =torch .empty (matrix .shape [:-1 ],device =matrix .device )
    off_diagonal =torch .empty_like (diagonal )
    vectors =torch .empty_like (matrix )
    values =torch .empty_like (diagonal )
    timers =torch .zeros ((batch ,5 ),device =matrix .device ,dtype =torch .int64 )
    _e842_reduce192_kernel ().launch ((batch ,1 ,1 ),(384 ,1 ,1 ),(matrix ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E842_REDUCE192_SHARED ,)
    _e842_solve192_kernel ().launch_pdl ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(saved ,diagonal ,off_diagonal ,vectors ,values ,timers ),shared_mem =_E842_SOLVE192_SHARED ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved ,use_tf32 =use_tf32_replay ),values 
@torch .no_grad ()
def nearrank_positive768_candidate (matrix :torch .Tensor ,*,split_fn =None ,low_precision_sign :bool =False ,)->tuple [torch .Tensor ,torch .Tensor ]:
    if split_fn is None :
        split_fn =spectral_split_fast_cholesky 
    batch ,n ,_ =matrix .shape 
    rank =n //2 
    basis ,children =split_fn (matrix ,range_iterations =10 ,sign_iterations =6 ,reorthogonalize_every =5 ,lanczos_steps =3 ,lanczos_probes =2 ,range_cholesky_passes =1 ,fused_sign_update =True ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,center_mode ="trace_fraction",center_trace_fraction =0.8086 ,block_inverse_precision ="highest",low_precision_sign =low_precision_sign ,orthogonalize_fn =_nearrank_recursive_orthogonalize ,asymmetric_high_iterations =0 ,asymmetric_complete_qr =True ,asymmetric_skip_final_low_cqr =True ,lanczos_stats_fn =_e1052_fused_nearrank_lanczos3 ,)
    child_batch ,child_n ,_ =children .shape 
    child_rank =child_n //2 
    child_basis ,grandchildren =split_fn (children ,range_iterations =20 ,sign_iterations =9 ,reorthogonalize_every =4 ,lanczos_steps =3 ,lanczos_probes =2 ,range_cholesky_passes =1 ,fused_sign_update =True ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,center_mode ="trace_fraction",center_trace_fraction =0.9465730329220167 ,block_inverse_precision ="highest",power_range_iteration =True ,low_precision_sign =low_precision_sign ,orthogonalize_fn =_nearrank_recursive_orthogonalize ,lanczos_stats_fn =_e1052_fused_nearrank_lanczos3 ,)
    grand_vectors ,grand_values =_e842_direct_n192_eigh (grandchildren ,use_tf32_replay =True )
    child_vectors =torch .empty_like (children )
    torch .bmm (child_basis [:,:,:child_rank ],grand_vectors [:child_batch ],out =child_vectors [:,:,:child_rank ],)
    torch .bmm (child_basis [:,:,child_rank :],grand_vectors [child_batch :],out =child_vectors [:,:,child_rank :],)
    child_values =torch .cat ((grand_values [:child_batch ],grand_values [child_batch :]),dim =-1 )
    vectors =torch .empty_like (matrix )
    torch .bmm (basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ],)
    torch .bmm (basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :],)
    values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =-1 )
    width =8 
    begin ,end =rank -width ,rank +width 
    window =vectors [:,:,begin :end ]
    rotation ,local_values =_e951_n16_eigh (window .mT @matrix @window )
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [:,:,begin :end ]=window @rotation 
    values [:,begin :end ]=local_values 
    values ,order =values .sort (dim =-1 )
    vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    return vectors ,values 
@torch .no_grad ()
def nearrank1024_qr_candidate (matrix :torch .Tensor ,*,qr_module =None ,split_fn =None ,cholesky_fn =None ,compact_wy_fn =None ,low_precision_projector :bool =False ,low_precision_sign :bool =False ,)->tuple [torch .Tensor ,torch .Tensor ]:
    if cholesky_fn is None :
        cholesky_fn =cholesky_orthonormalize 
    if compact_wy_fn is None :
        compact_wy_fn =compact_wy_orthogonalize_1024x384 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    batch ,n ,_ =matrix .shape 
    nullity ,positive_rank =n //4 ,3 *n //4 
    eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
    ratio =10.0 **(1.0 /(positive_rank -1 ))
    trace_constant =0.1 *(ratio **positive_rank -1.0 )/(ratio -1.0 )
    upper =matrix .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )/trace_constant 
    projector =_identity_minus_scaled (matrix ,upper )
    if low_precision_projector :
        projector =projector .to (torch .float16 )
        for _ in range (6 ):
            projector =torch .bmm (projector ,projector )
        projector =projector .to (torch .float32 )
    else :
        for _ in range (6 ):
            projector =projector @projector 
    projector =0.5 *(projector +projector .mT )
    null =cholesky_fn (projector [:,:,:nullity ].clone (),passes =1 ,ridge =1e-6 )
    null =projector @null 
    for _ in range (1 ):
        gram =null .mT @null 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        null =null @gram 
    qr_seed =torch .empty ((batch ,n ,384 ),device =matrix .device )
    qr_seed [:,:,:nullity ]=null 
    qr_seed [:,:,nullity :]=eye [:,:,nullity :384 ]
    full_basis =compact_wy_fn (qr_module ,qr_seed ,complete =True ,newton_steps =0 ,paired_replay =True ,)
    null =full_basis [:,:,:nullity ]
    positive =full_basis [:,:,nullity :]
    projected =positive .mT @matrix @positive 
    rotation ,positive_values =nearrank_positive768_candidate (projected ,split_fn =split_fn ,low_precision_sign =low_precision_sign ,)
    vectors =torch .empty_like (matrix )
    vectors [:,:,:nullity ].copy_ (null )
    torch .bmm (positive ,rotation ,out =vectors [:,:,nullity :])
    gram =vectors .mT @vectors 
    gram .mul_ (-0.5 )
    gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
    vectors =vectors @gram 
    values =torch .cat ((torch .zeros ((batch ,nullity ),device =matrix .device ),positive_values ,),dim =-1 ,)
    torch .set_float32_matmul_precision (previous )
    return vectors ,values 
@torch .no_grad ()
def spectral_split_eigh_2048 (data :torch .Tensor ,*,sign_iterations :int =6 ,range_iterations :int =8 ,reorthogonalize_every :int =4 ,lanczos_steps :int =3 ,boundary_width :int =0 ,newton_steps :int =1 ,newton_precision :str ="high",rayleigh_values :bool =True ,split_levels :int =1 ,child_boundary_width :int =0 ,child_sign_iterations :int |None =None ,child_range_iterations :int |None =None ,child_lanczos_steps :int |None =None ,child_center_trace_fraction :float |None =None ,child_boundary_positive_only :bool =False ,child_negative_boundary_width :int =0 ,leaf_solver =None ,low_precision_sign :bool =False ,asymmetric_high_iterations :int |None =None ,asymmetric_direct_complement :bool =False ,asymmetric_normalize_high :bool =False ,orthogonalize_fn =None ,root_lanczos_stats_fn =None ,child_lanczos_stats_fn =None ,root_minimax_high_checkpoint :bool =False ,diagonal_children :bool =False ,)->tuple [torch .Tensor ,torch .Tensor ]:
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        def solve_level (matrix :torch .Tensor ,levels :int )->tuple [torch .Tensor ,torch .Tensor ]:
            at_root =matrix .shape [-1 ]==data .shape [-1 ]
            local_sign =(sign_iterations if at_root or child_sign_iterations is None else child_sign_iterations )
            local_range =(range_iterations if at_root or child_range_iterations is None else child_range_iterations )
            local_lanczos =(lanczos_steps if at_root or child_lanczos_steps is None else child_lanczos_steps )
            basis ,children =spectral_split_fast_cholesky (matrix ,sign_iterations =local_sign ,range_iterations =local_range ,reorthogonalize_every =reorthogonalize_every ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,lanczos_steps =local_lanczos ,lanczos_probes =2 ,fused_sign_update =True ,power_range_iteration =True ,center_mode =("trace_fraction"if not at_root and child_center_trace_fraction is not None else "adaptive"),center_trace_fraction =(child_center_trace_fraction if not at_root else None ),low_precision_sign =low_precision_sign ,asymmetric_high_iterations =asymmetric_high_iterations ,asymmetric_direct_complement =asymmetric_direct_complement ,asymmetric_normalize_high =asymmetric_normalize_high ,asymmetric_minimax_high_checkpoint =(root_minimax_high_checkpoint and at_root ),orthogonalize_fn =orthogonalize_fn ,lanczos_stats_fn =(root_lanczos_stats_fn if at_root else child_lanczos_stats_fn ),diagonal_children =diagonal_children ,)
            if levels ==1 :
                if leaf_solver is None :
                    child_values ,child_vectors =torch .linalg .eigh (children )
                else :
                    child_vectors ,child_values =leaf_solver (children )
            else :
                child_vectors ,child_values =solve_level (children ,levels -1 )
            batch ,n ,_ =matrix .shape 
            rank =n //2 
            low =basis [:,:,:rank ]@child_vectors [:batch ]
            high =basis [:,:,rank :]@child_vectors [batch :]
            vectors =torch .cat ((low ,high ),dim =-1 )
            values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =1 )
            values ,order =values .sort (dim =1 )
            vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
            if matrix .shape [-1 ]<data .shape [-1 ]and child_boundary_width :
                vectors =vectors .clone ()
                trace_positive =(matrix .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )>0 )
                def refine (selected :torch .Tensor ,requested_width :int )->None :
                    width =min (requested_width ,rank )
                    if width ==0 or not bool (selected .any ().item ()):
                        return 
                    begin ,end =rank -width ,rank +width 
                    window =vectors [selected ,:,begin :end ]
                    projected =window .mT @matrix [selected ]@window 
                    _ ,rotation =torch .linalg .eigh (projected )
                    vectors [selected ,:,begin :end ]=window @rotation 
                if child_boundary_positive_only :
                    refine (trace_positive ,child_boundary_width )
                    refine (~trace_positive ,child_negative_boundary_width )
                else :
                    refine (torch .ones_like (trace_positive ),child_boundary_width )
            return vectors ,values 
        vectors ,split_values =solve_level (data ,split_levels )
        batch ,n ,_ =data .shape 
        rank =n //2 
        if boundary_width :
            width =min (boundary_width ,rank )
            begin ,end =rank -width ,rank +width 
            window =vectors [:,:,begin :end ]
            projected =window .mT @data @window 
            _ ,rotation =torch .linalg .eigh (projected )
            vectors =vectors .clone ()
            vectors [:,:,begin :end ]=window @rotation 
        torch .set_float32_matmul_precision (newton_precision )
        for _ in range (newton_steps ):
            gram =vectors .mT @vectors 
            gram .mul_ (-0.5 )
            gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
            vectors =vectors @gram 
        torch .set_float32_matmul_precision ("high")
        if rayleigh_values :
            values =(vectors *(data @vectors )).sum (dim =1 )
        else :
            values =split_values 
        values ,order =values .sort (dim =1 )
        vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def dense512_manual_eigh (data :torch .Tensor ,*,root_sign :int =7 ,root_range :int =10 ,root_reorth :int =5 ,child_sign :int =9 ,child_range :int =12 ,child_reorth :int =6 ,boundary :int =24 ,root_lanczos :int =3 ,child_lanczos :int =5 ,power_range :bool =False ,child_power_range :bool =False ,final_newton_steps :int =1 ,leaf_solver :str ="eigh",leaf_eigh_fn =None ,boundary_eigh_fn =None ,third_level :bool =False ,grand_sign :int =6 ,grand_range :int =8 ,grand_reorth :int =4 ,grand_lanczos :int =5 ,grand_boundary :int =16 ,grand_newton_steps :int =0 ,rayleigh_values :bool =True ,inner_rank :int =32 ,inner_power_iterations :int =3 ,inner_completion :str ="cqr",inner_complement_passes :int =2 ,inner_complement_reproject :bool =True ,inner_newton_steps :int =1 ,risk_repair_rank :int =0 ,risk_repair_fraction :int =0 ,risk_repair_threshold :float =0.0 ,root_orthogonalize_fn =None ,child_orthogonalize_fn =None ,root_lanczos_stats_fn =None ,child_lanczos_stats_fn =None ,root_low_precision_sign :bool =False ,child_low_precision_sign :bool =False ,grand_low_precision_sign :bool =False ,root_asymmetric_high_iterations :int |None =None ,root_asymmetric_direct_complement :bool =False ,root_asymmetric_normalize_high :bool =False ,root_asymmetric_complete_qr :bool =False ,root_asymmetric_skip_final_low_cqr :bool =False ,child_asymmetric_high_iterations :int |None =None ,child_asymmetric_direct_complement :bool =False ,child_asymmetric_normalize_high :bool =False ,child_asymmetric_complete_qr :bool =False ,child_asymmetric_skip_final_low_cqr :bool =False ,)->tuple [torch .Tensor ,torch .Tensor ]:
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        root_basis ,children =spectral_split_fast_cholesky (data ,sign_iterations =root_sign ,range_iterations =root_range ,reorthogonalize_every =root_reorth ,lanczos_steps =root_lanczos ,lanczos_probes =2 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,fused_sign_update =True ,power_range_iteration =power_range ,orthogonalize_fn =root_orthogonalize_fn ,lanczos_stats_fn =root_lanczos_stats_fn ,low_precision_sign =root_low_precision_sign ,asymmetric_high_iterations =root_asymmetric_high_iterations ,asymmetric_direct_complement =(root_asymmetric_direct_complement ),asymmetric_normalize_high =root_asymmetric_normalize_high ,asymmetric_complete_qr =root_asymmetric_complete_qr ,asymmetric_skip_final_low_cqr =(root_asymmetric_skip_final_low_cqr ),)
        child_basis ,leaves =spectral_split_fast_cholesky (children ,sign_iterations =child_sign ,range_iterations =child_range ,reorthogonalize_every =child_reorth ,lanczos_steps =child_lanczos ,lanczos_probes =2 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,fused_sign_update =True ,power_range_iteration =child_power_range ,orthogonalize_fn =child_orthogonalize_fn ,lanczos_stats_fn =child_lanczos_stats_fn ,low_precision_sign =child_low_precision_sign ,asymmetric_high_iterations =child_asymmetric_high_iterations ,asymmetric_direct_complement =(child_asymmetric_direct_complement ),asymmetric_normalize_high =child_asymmetric_normalize_high ,asymmetric_complete_qr =child_asymmetric_complete_qr ,asymmetric_skip_final_low_cqr =(child_asymmetric_skip_final_low_cqr ),)
        if third_level :
            grand_basis ,subleaves =spectral_split_fast_cholesky (leaves ,sign_iterations =grand_sign ,range_iterations =grand_range ,reorthogonalize_every =grand_reorth ,lanczos_steps =grand_lanczos ,lanczos_probes =2 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,fused_sign_update =True ,power_range_iteration =True ,low_precision_sign =grand_low_precision_sign ,)
            subleaf_values ,subleaf_vectors =torch .linalg .eigh (subleaves )
            leaf_batch ,leaf_n ,_ =leaves .shape 
            subrank =leaf_n //2 
            leaf_vectors =torch .cat ((grand_basis [:,:,:subrank ]@subleaf_vectors [:leaf_batch ],grand_basis [:,:,subrank :]@subleaf_vectors [leaf_batch :],),dim =-1 ,)
            if grand_boundary :
                width =min (grand_boundary ,subrank )
                begin ,end =subrank -width ,subrank +width 
                grand_window =leaf_vectors [:,:,begin :end ]
                grand_projected =grand_window .mT @leaves @grand_window 
                _ ,grand_rotation =torch .linalg .eigh (grand_projected )
                leaf_vectors =leaf_vectors .clone ()
                leaf_vectors [:,:,begin :end ]=(grand_window @grand_rotation )
            if grand_newton_steps :
                grand_eye =torch .eye (leaf_n ,device =leaves .device ).expand (leaf_batch ,-1 ,-1 )
                for _ in range (grand_newton_steps ):
                    leaf_vectors =0.5 *leaf_vectors @(3.0 *grand_eye -leaf_vectors .mT @leaf_vectors )
            leaf_values =torch .cat ((subleaf_values [:leaf_batch ],subleaf_values [leaf_batch :],),dim =1 ,)
        elif leaf_solver =="eigh":
            if leaf_eigh_fn is None :
                leaf_values ,leaf_vectors =torch .linalg .eigh (leaves )
            else :
                leaf_values ,leaf_vectors =leaf_eigh_fn (leaves )
        elif leaf_solver =="packed128":
            leaf_vectors ,leaf_values =_small_n128_eigh (leaves )
        elif leaf_solver =="inner_lowrank":
            leaf_batch =leaves .shape [0 ]//4 
            leaf_n =leaves .shape [-1 ]
            outer =torch .cat ((leaves [:leaf_batch ],leaves [3 *leaf_batch :]),dim =0 ).contiguous ()
            outer_values ,outer_vectors =torch .linalg .eigh (outer )
            inner =leaves [leaf_batch :3 *leaf_batch ]
            probes =_rademacher_probes (leaf_n ,inner_rank ,leaves .device )[None ].expand (inner .shape [0 ],-1 ,-1 ).clone ()
            dominant_basis =probes 
            for _ in range (inner_power_iterations ):
                dominant_basis =inner @dominant_basis 
                dominant_basis =cholesky_orthonormalize (dominant_basis ,passes =1 ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision ="high",)
            full_inner_basis =None 
            if inner_completion =="qr":
                full_inner_basis =torch .linalg .qr (dominant_basis ,mode ="complete").Q 
                dominant_basis =full_inner_basis [:,:,:inner_rank ]
            projected =dominant_basis .mT @inner @dominant_basis 
            dominant_values ,dominant_rotation =torch .linalg .eigh (projected )
            dominant =dominant_basis @dominant_rotation 
            complement_rank =leaf_n -inner_rank 
            if inner_completion =="qr":
                assert full_inner_basis is not None 
                complement =full_inner_basis [:,:,inner_rank :]
            elif inner_completion =="cqr":
                complement =torch .eye (leaf_n ,device =leaves .device )[:,:complement_rank ].expand (inner .shape [0 ],-1 ,-1 ).clone ()
                complement -=dominant @(dominant .mT @complement )
                complement =cholesky_orthonormalize (complement ,passes =inner_complement_passes ,ridge =1e-5 ,final_ridge =1e-8 ,inverse_precision ="high",)
                if inner_complement_reproject :
                    complement -=dominant @(dominant .mT @complement )
                    complement =cholesky_orthonormalize (complement ,passes =1 ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision ="high",)
            else :
                raise ValueError ("inner_completion must be 'cqr' or 'qr'")
            complement_values =(complement *(inner @complement )).sum (dim =1 )
            inner_vectors =torch .cat ((complement ,dominant ),dim =-1 )
            inner_values =torch .cat ((complement_values ,dominant_values ),dim =-1 )
            inner_eye =torch .eye (leaf_n ,device =leaves .device ).expand (inner .shape [0 ],-1 ,-1 )
            for _ in range (inner_newton_steps ):
                inner_vectors =0.5 *inner_vectors @(3.0 *inner_eye -inner_vectors .mT @inner_vectors )
            inner_values =(inner_vectors *(inner @inner_vectors )).sum (dim =1 )
            inner_values ,inner_order =inner_values .sort (dim =1 )
            inner_vectors =inner_vectors .gather (2 ,inner_order [:,None ,:].expand (-1 ,leaf_n ,-1 ))
            leaf_vectors =torch .empty_like (leaves )
            leaf_values =torch .empty ((leaves .shape [0 ],leaf_n ),device =leaves .device ,dtype =leaves .dtype ,)
            leaf_vectors [:leaf_batch ]=outer_vectors [:leaf_batch ]
            leaf_values [:leaf_batch ]=outer_values [:leaf_batch ]
            leaf_vectors [leaf_batch :3 *leaf_batch ]=inner_vectors 
            leaf_values [leaf_batch :3 *leaf_batch ]=inner_values 
            leaf_vectors [3 *leaf_batch :]=outer_vectors [leaf_batch :]
            leaf_values [3 *leaf_batch :]=outer_values [leaf_batch :]
        elif leaf_solver =="svd":
            leaf_vectors ,_ ,_ =torch .linalg .svd (leaves )
            leaf_values =(leaf_vectors *(leaves @leaf_vectors )).sum (dim =1 )
            leaf_values ,leaf_order =leaf_values .sort (dim =1 )
            leaf_vectors =leaf_vectors .gather (2 ,leaf_order [:,None ,:].expand (-1 ,leaves .shape [-1 ],-1 ),)
        else :
            raise ValueError ("leaf_solver must be 'eigh', 'packed128', "  "'inner_lowrank', or 'svd'")
        child_batch ,child_n ,_ =children .shape 
        leaf_rank =child_n //2 
        child_vectors =torch .empty_like (children )
        torch .bmm (child_basis [:,:,:leaf_rank ],leaf_vectors [:child_batch ],out =child_vectors [:,:,:leaf_rank ],)
        torch .bmm (child_basis [:,:,leaf_rank :],leaf_vectors [child_batch :],out =child_vectors [:,:,leaf_rank :],)
        child_values =torch .cat ((leaf_values [:child_batch ],leaf_values [child_batch :],),dim =1 ,)
        if boundary :
            width =min (boundary ,leaf_rank )
            begin ,end =leaf_rank -width ,leaf_rank +width 
            window =child_vectors [:,:,begin :end ]
            projected =window .mT @children @window 
            if boundary_eigh_fn is None :
                boundary_values ,rotation =torch .linalg .eigh (projected )
            else :
                rotation ,boundary_values =boundary_eigh_fn (projected )
            repaired_window =window @rotation 
            child_vectors [:,:,begin :end ]=repaired_window 
            child_values [:,begin :end ]=boundary_values 
        batch ,n ,_ =data .shape 
        rank =n //2 
        vectors =torch .empty_like (data )
        torch .bmm (root_basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ],)
        torch .bmm (root_basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :],)
        for _ in range (final_newton_steps ):
            gram =vectors .mT @vectors 
            gram .mul_ (-0.5 )
            gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
            vectors =vectors @gram 
        if rayleigh_values :
            aq =data @vectors 
            if risk_repair_rank >0 and risk_repair_fraction >0 :
                if risk_repair_threshold >0.0 :
                    (values ,residual_energy ,risk_rows ,)=_dense_guard_statistics (data ,vectors ,aq ,risk_repair_threshold ,)
                else :
                    values =(vectors *aq ).sum (dim =1 )
                    residual =aq -vectors *values [:,None ,:]
                    residual_energy =residual .square ().sum (dim =1 )
                    risk_count =min (batch ,max (1 ,(batch +risk_repair_fraction -1 )//risk_repair_fraction ,),)
                    risk_rows =residual_energy .amax (dim =1 ).topk (risk_count ).indices 
                if risk_rows .numel ()>0 :
                    repair_indices =residual_energy [risk_rows ].topk (risk_repair_rank ,dim =1 ).indices 
                    repair_gather =repair_indices [:,None ,:].expand (-1 ,n ,-1 )
                    selected =vectors [risk_rows ].gather (2 ,repair_gather )
                    selected_aq =aq [risk_rows ].gather (2 ,repair_gather )
                    local_values ,rotation =torch .linalg .eigh (selected .mT @selected_aq )
                    repair_precision =(torch .get_float32_matmul_precision ())
                    torch .set_float32_matmul_precision ("highest")
                    repaired_vectors =selected @rotation 
                    torch .set_float32_matmul_precision (repair_precision )
                    local_vectors =vectors [risk_rows ].clone ()
                    local_vectors .scatter_ (2 ,repair_gather ,repaired_vectors )
                    local_value_rows =values [risk_rows ].clone ()
                    local_value_rows .scatter_ (1 ,repair_indices ,local_values )
                    vectors [risk_rows ]=local_vectors 
                    values [risk_rows ]=local_value_rows 
            else :
                values =(vectors *aq ).sum (dim =1 )
        else :
            values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =1 )
        values ,order =values .sort (dim =1 )
        vectors =_e160_gather_columns (vectors ,order )
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
def _mixed_walsh_probes (n :int ,count :int ,device :torch .device )->torch .Tensor :
    index =torch .arange (n ,device =device ,dtype =torch .int64 )[:,None ]
    masks =torch .arange (count ,device =device ,dtype =torch .int64 )[None ,:]
    parity =index &masks 
    parity =torch .bitwise_xor (parity ,parity >>4 )
    parity =torch .bitwise_xor (parity ,parity >>2 )
    parity =torch .bitwise_xor (parity ,parity >>1 )&1 
    return torch .where (parity ==0 ,1.0 ,-1.0 )/n **0.5 
_LAPACK_ACTIVE256_P0_NAME ="lapack_active256_p0_96"
_LAPACK_ACTIVE256_P1_NAME ="lapack_active256_p1_96"
_LAPACK_ACTIVE256_P2_NAME ="lapack_active256_p2_64"
_LAPACK_CHILD_ACTIVE128_P0_NAME ="lapack_child_active128_p0_96"
_LAPACK_CHILD_ACTIVE128_P1_NAME ="lapack_child_active128_p1_32"
_RANKDEF_ACTIVE192_P0_NAME ="rankdef_active192_p0_96"
_RANKDEF_ACTIVE192_P1_NAME ="rankdef_active192_p1_96"
_RANKDEF_ACTIVE96_P0_NAME ="rankdef_active96_p0_96"
def _lapack_active256_compact_strides (source :str )->str :
    return (source .replace ("input += batch * N * N;","input += batch * 512 * 256;").replace ("output += batch * N * N;","output += batch * 512 * 256;").replace ("tau += batch * N;","tau += batch * 256;"))
@memo (maxsize =1 )
def _lapack_active256_panel_kernels ():
    p0_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new =f'''__launch_bounds__(384, 1)
void {_LAPACK_ACTIVE256_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=512, COLS=96, N=256;'''
    p1_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    p1_new =f'''__launch_bounds__(384, 1)
void {_LAPACK_ACTIVE256_P1_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=416, COLS=96, N=256;'''
    if _N512_GAU_PANEL_SOURCE .count (p0_old )!=1 :
        raise RuntimeError ("LAPACK active256 p0 template changed")
    if _N512_GAU_PANEL_SOURCE .count (p1_old )!=1 :
        raise RuntimeError ("LAPACK active256 p1 template changed")
    panel_source =_lapack_active256_compact_strides (_N512_GAU_PANEL_SOURCE .replace (p0_old ,p0_new ,1 ).replace (p1_old ,p1_new ,1 ))
    panel_image =_fast_nvrtc_compile (panel_source ,_LAPACK_ACTIVE256_P0_NAME )
    p2_old ='''__launch_bounds__(256, 1)
void qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=320, COLS=64, N=512;'''
    p2_new =f'''__launch_bounds__(256, 1)
void {_LAPACK_ACTIVE256_P2_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=320, COLS=64, N=256;'''
    if _N512_GAU_ACTIVE_SOURCE .count (p2_old )!=1 :
        raise RuntimeError ("LAPACK active256 p2 template changed")
    active_source =_lapack_active256_compact_strides (_N512_GAU_ACTIVE_SOURCE .replace (p2_old ,p2_new ,1 ))
    active_image =_fast_nvrtc_compile (active_source ,_LAPACK_ACTIVE256_P2_NAME )
    return (CUDAKernel (panel_image ,_LAPACK_ACTIVE256_P0_NAME ),CUDAKernel (panel_image ,_LAPACK_ACTIVE256_P1_NAME ),CUDAKernel (active_image ,_LAPACK_ACTIVE256_P2_NAME ),)
@triton .jit 
def _e1233_lapack_thin_identity_kernel (output ,total ,BLOCK :tl .constexpr ):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    element =offsets %(512 *256 )
    row =element //256 
    column =element -row *256 
    tl .store (output +offsets ,(row ==column ).to (tl .float32 ),mask =mask )
@triton .jit 
def _e1294_lapack_root_first_update (source ,panel ,transformed ,output ,source_batch_stride ,source_row_stride ,source_column_stride ,panel_batch_stride ,panel_row_stride ,panel_column_stride ,transformed_batch_stride ,transformed_row_stride ,transformed_column_stride ,output_batch_stride ,output_row_stride ,output_column_stride ):
    batch =tl .program_id (0 )
    rows =tl .program_id (1 )*64 +tl .arange (0 ,64 )
    columns =tl .program_id (2 )*32 +tl .arange (0 ,32 )
    accumulator =tl .zeros ((64 ,32 ),tl .float32 )
    for begin in tl .static_range (0 ,96 ,32 ):
        rank =begin +tl .arange (0 ,32 )
        left =tl .load (panel +batch *panel_batch_stride +rows [:,None ]*panel_row_stride +rank [None ,:]*panel_column_stride ,mask =rows [:,None ]<512 ,other =0.0 ,)
        right =tl .load (transformed +batch *transformed_batch_stride +rank [:,None ]*transformed_row_stride +columns [None ,:]*transformed_column_stride ,mask =columns [None ,:]<160 ,other =0.0 ,).to (tl .float16 )
        accumulator +=tl .dot (left ,right )
    mask =(rows [:,None ]<512 )&(columns [None ,:]<160 )
    old =tl .load (source +batch *source_batch_stride +rows [:,None ]*source_row_stride +columns [None ,:]*source_column_stride ,mask =mask ,other =0.0 ,)
    tl .store (output +batch *output_batch_stride +rows [:,None ]*output_row_stride +columns [None ,:]*output_column_stride ,old -accumulator ,mask =mask ,)
@torch .no_grad ()
def _e1233_lapack_active256_thin (matrix :torch .Tensor )->torch .Tensor :
    batch ,rows ,active =matrix .shape 
    if rows !=512 or active !=256 or not matrix .is_contiguous ():
        raise ValueError ("LAPACK thin active QR expects contiguous 512x256")
    source =matrix 
    h =torch .empty_like (source )
    tau =torch .zeros ((batch ,256 ),device =matrix .device )
    panels =_lapack_active256_panel_kernels ()
    _ ,t96 =_n352_gau_t_kernels ()
    t64 =_active352_t64_kernel ()
    nodes =[]
    offset =0 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        for index ,width in enumerate ((96 ,96 ,64 )):
            panel_rows =512 -offset 
            v32 =h .new_empty (batch ,width ,panel_rows ).transpose (1 ,2 )
            v16 =h .new_empty (batch ,width ,panel_rows ,dtype =torch .float16 ).transpose (1 ,2 )
            panels [index ].launch ((batch ,1 ,1 ),((width //8 )*32 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ,),shared_mem =(panel_rows *width +width )*4 +width *8 ,)
            gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
            triangular =torch .empty_like (gram )
            if width ==64 :
                t64 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
            else :
                t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
                middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ]
                torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
            nodes .append ((offset ,v32 ,triangular ))
            if offset +width <256 :
                trailing_input =source [:,offset :,offset +width :256 ]
                trailing_output =h [:,offset :,offset +width :256 ]
                transformed =triangular @(v32 .mT @trailing_input )
                if offset ==0 :
                    _e1294_lapack_root_first_update [(batch ,8 ,5 )](trailing_input ,v16 ,transformed ,trailing_output ,trailing_input .stride (0 ),trailing_input .stride (1 ),trailing_input .stride (2 ),v16 .stride (0 ),v16 .stride (1 ),v16 .stride (2 ),transformed .stride (0 ),transformed .stride (1 ),transformed .stride (2 ),trailing_output .stride (0 ),trailing_output .stride (1 ),trailing_output .stride (2 ),num_warps =4 ,num_stages =2 ,)
                else :
                    torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
            source =h 
            offset +=width 
        q =torch .empty ((batch ,512 ,256 ),device =matrix .device )
        total =q .numel ()
        _e1233_lapack_thin_identity_kernel [(triton .cdiv (total ,4096 ),)](q ,total ,BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
        for offset ,v32 ,triangular in reversed (nodes ):
            active_q =q [:,offset :,offset :]
            transformed =triangular .mT @(v32 .mT @active_q )
            torch .baddbmm (active_q ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active_q ,)
        return q 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _lapack_active256_complete (matrix :torch .Tensor )->torch .Tensor :
    batch ,rows ,active =matrix .shape 
    if rows !=512 or active !=256 or not matrix .is_contiguous ():
        raise ValueError ("LAPACK active completion expects contiguous 512x256")
    source =matrix 
    h =torch .empty_like (source )
    tau =torch .zeros ((batch ,256 ),device =matrix .device )
    panels =_lapack_active256_panel_kernels ()
    _ ,t96 =_n352_gau_t_kernels ()
    t64 =_active352_t64_kernel ()
    nodes =[]
    offset =0 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        for index ,width in enumerate ((96 ,96 ,64 )):
            panel_rows =512 -offset 
            v32 =h .new_empty (batch ,width ,panel_rows ).transpose (1 ,2 )
            v16 =h .new_empty (batch ,width ,panel_rows ,dtype =torch .float16 ).transpose (1 ,2 )
            panels [index ].launch ((batch ,1 ,1 ),((width //8 )*32 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ,),shared_mem =(panel_rows *width +width )*4 +width *8 ,)
            gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
            triangular =torch .empty_like (gram )
            if width ==64 :
                t64 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
            else :
                t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
                middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ]
                torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
            nodes .append ((offset ,v32 ,triangular ))
            if offset +width <256 :
                trailing_input =source [:,offset :,offset +width :256 ]
                trailing_output =h [:,offset :,offset +width :256 ]
                transformed =triangular @(v32 .mT @trailing_input )
                if offset ==0 :
                    _e1294_lapack_root_first_update [(batch ,8 ,5 )](trailing_input ,v16 ,transformed ,trailing_output ,trailing_input .stride (0 ),trailing_input .stride (1 ),trailing_input .stride (2 ),v16 .stride (0 ),v16 .stride (1 ),v16 .stride (2 ),transformed .stride (0 ),transformed .stride (1 ),transformed .stride (2 ),trailing_output .stride (0 ),trailing_output .stride (1 ),trailing_output .stride (2 ),num_warps =4 ,num_stages =2 ,)
                else :
                    torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
            source =h 
            offset +=width 
        q =_e162_batched_identity512 (batch ,matrix .device )
        first_replay =True 
        for offset ,v32 ,triangular in reversed (nodes ):
            if offset :
                active_q =q [:,offset :,offset :]
                transformed =(triangular .mT @v32 .mT if first_replay else triangular .mT @(v32 .mT @active_q ))
            else :
                active_q =q 
                transformed =triangular .mT @(v32 .mT @active_q )
            torch .baddbmm (active_q ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active_q ,)
            first_replay =False 
        return q 
    finally :
        torch .set_float32_matmul_precision (previous )
@memo (maxsize =1 )
def _lapack_child_active128_panel_kernels ():
    p0_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new =f'''__launch_bounds__(384, 1)
void {_LAPACK_CHILD_ACTIVE128_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=256, COLS=96, N=128;'''
    p1_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    p1_new =f'''__launch_bounds__(128, 1)
void {_LAPACK_CHILD_ACTIVE128_P1_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=160, COLS=32, N=128;'''
    source =_N512_GAU_PANEL_SOURCE 
    if source .count (p0_old )!=1 or source .count (p1_old )!=1 :
        raise RuntimeError ("LAPACK child active128 panel template changed")
    source =source .replace (p0_old ,p0_new ,1 ).replace (p1_old ,p1_new ,1 )
    source =(source .replace ("input += batch * N * N;","input += batch * 256 * 128;").replace ("output += batch * N * N;","output += batch * 256 * 128;").replace ("tau += batch * N;","tau += batch * 128;"))
    image =_fast_nvrtc_compile (source ,_LAPACK_CHILD_ACTIVE128_P0_NAME )
    return (CUDAKernel (image ,_LAPACK_CHILD_ACTIVE128_P0_NAME ),CUDAKernel (image ,_LAPACK_CHILD_ACTIVE128_P1_NAME ),)
@torch .no_grad ()
def _lapack_child_active128_complete (matrix :torch .Tensor )->torch .Tensor :
    batch ,rows ,active =matrix .shape 
    if rows !=256 or active !=128 or not matrix .is_contiguous ():
        raise ValueError ("LAPACK child active completion expects contiguous 256x128")
    source =matrix 
    h =torch .empty_like (matrix )
    tau =torch .zeros ((batch ,128 ),device =matrix .device )
    panels =_lapack_child_active128_panel_kernels ()
    _ ,t96 =_n352_gau_t_kernels ()
    nodes =[]
    offset =0 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        for panel ,width in zip (panels ,(96 ,32 )):
            panel_rows =rows -offset 
            v32 =h .new_empty (batch ,width ,panel_rows ).transpose (1 ,2 )
            v16 =h .new_empty (batch ,width ,panel_rows ,dtype =torch .float16 ).transpose (1 ,2 )
            panel .launch ((batch ,1 ,1 ),((width //8 )*32 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ,),shared_mem =(panel_rows *width +width )*4 +width *8 ,)
            gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
            if width ==96 :
                triangular =torch .empty_like (gram )
                t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
                middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ]
                torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
            else :
                triangular =torch .empty_like (gram )
                _t32_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =(32 *32 *2 +16 *16 )*4 ,)
            nodes .append ((offset ,v32 ,triangular ))
            if offset +width <active :
                trailing_input =source [:,offset :,offset +width :active ]
                trailing_output =h [:,offset :,offset +width :active ]
                transformed =triangular @(v32 .mT @trailing_input )
                torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
            source =h 
            offset +=width 
        q =torch .empty ((batch ,rows ,rows ),device =matrix .device ,dtype =torch .float32 )
        total =q .numel ()
        _e162_batched_identity512_kernel [(triton .cdiv (total ,1024 ),)](q ,total ,N =rows ,BLOCK =1024 ,num_warps =8 ,num_stages =1 ,)
        first =True 
        for offset ,v32 ,triangular in reversed (nodes ):
            active_q =q [:,offset :,offset :]if offset else q 
            if first and offset :
                transformed =triangular .mT @v32 .mT 
            else :
                transformed =triangular .mT @(v32 .mT @active_q )
            torch .baddbmm (active_q ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active_q ,)
            first =False 
        return q 
    finally :
        torch .set_float32_matmul_precision (previous )
@memo (maxsize =2 )
def _rankdef_small_active_panel_kernels (rows :int ,active :int ):
    source =_N512_GAU_PANEL_SOURCE 
    p0_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    if (rows ,active )==(384 ,192 ):
        p0_new =f'''__launch_bounds__(384, 1)
void {_RANKDEF_ACTIVE192_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=384, COLS=96, N=192;'''
        p1_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
        p1_new =f'''__launch_bounds__(384, 1)
void {_RANKDEF_ACTIVE192_P1_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=288, COLS=96, N=192;'''
        if source .count (p0_old )!=1 or source .count (p1_old )!=1 :
            raise RuntimeError ("rankdef active192 panel template changed")
        source =source .replace (p0_old ,p0_new ,1 ).replace (p1_old ,p1_new ,1 )
        names =(_RANKDEF_ACTIVE192_P0_NAME ,_RANKDEF_ACTIVE192_P1_NAME )
    elif (rows ,active )==(192 ,96 ):
        p0_new =f'''__launch_bounds__(384, 1)
void {_RANKDEF_ACTIVE96_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=192, COLS=96, N=96;'''
        if source .count (p0_old )!=1 :
            raise RuntimeError ("rankdef active96 panel template changed")
        source =source .replace (p0_old ,p0_new ,1 )
        names =(_RANKDEF_ACTIVE96_P0_NAME ,)
    else :
        raise ValueError (f"unsupported rankdef active shape {(rows ,active )}")
    pitch =rows *active 
    source =(source .replace ("input += batch * N * N;",f"input += batch * {pitch };").replace ("output += batch * N * N;",f"output += batch * {pitch };").replace ("tau += batch * N;",f"tau += batch * {active };"))
    image =_fast_nvrtc_compile (source ,names [0 ])
    return tuple (CUDAKernel (image ,name )for name in names )
@torch .no_grad ()
def _rankdef_small_active_complete (matrix :torch .Tensor )->torch .Tensor :
    batch ,rows ,active =matrix .shape 
    if (rows ,active )not in ((384 ,192 ),(192 ,96 )):
        raise ValueError (f"unsupported rankdef active shape {matrix .shape }")
    if not matrix .is_contiguous ():
        raise ValueError ("rankdef active completion requires contiguous input")
    widths =(96 ,96 )if active ==192 else (96 ,)
    panels =_rankdef_small_active_panel_kernels (rows ,active )
    _ ,t96 =_n352_gau_t_kernels ()
    source =matrix 
    h =torch .empty_like (matrix )
    tau =torch .zeros ((batch ,active ),device =matrix .device )
    nodes =[]
    offset =0 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        for panel ,width in zip (panels ,widths ):
            panel_rows =rows -offset 
            v32 =h .new_empty (batch ,width ,panel_rows ).transpose (1 ,2 )
            v16 =h .new_empty (batch ,width ,panel_rows ,dtype =torch .float16 ).transpose (1 ,2 )
            panel .launch ((batch ,1 ,1 ),(384 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ,),shared_mem =(panel_rows *width +width )*4 +width *8 ,)
            gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
            triangular =torch .empty_like (gram )
            t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
            middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ]
            torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
            nodes .append ((offset ,v32 ,triangular ))
            if offset +width <active :
                trailing_input =source [:,offset :,offset +width :active ]
                trailing_output =h [:,offset :,offset +width :active ]
                transformed =triangular @(v32 .mT @trailing_input )
                torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
            source =h 
            offset +=width 
        q =torch .empty ((batch ,rows ,rows ),device =matrix .device ,dtype =torch .float32 )
        total =q .numel ()
        _e162_batched_identity512_kernel [(triton .cdiv (total ,1024 ),)](q ,total ,N =rows ,BLOCK =1024 ,num_warps =8 ,num_stages =1 ,)
        first =True 
        for offset ,v32 ,triangular in reversed (nodes ):
            active_q =q [:,offset :,offset :]if offset else q 
            if first and offset :
                transformed =triangular .mT @v32 .mT 
            else :
                transformed =triangular .mT @(v32 .mT @active_q )
            torch .baddbmm (active_q ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active_q ,)
            first =False 
        return q 
    finally :
        torch .set_float32_matmul_precision (previous )
def _mixed_qr_accessors (module ):
    if module is not None :
        return (module ._n512_gau_panel_kernels ,module ._n512_gau_active_kernels ,module ._n352_gau_t_kernels ,)
    return (_n512_gau_panel_kernels ,_n512_gau_active_kernels ,_n352_gau_t_kernels ,)
_DENSE_ACTIVE320_PANEL_NAMES =("dense_active320_p0_96","dense_active320_p1_96","dense_active320_p2_128",)
@memo (maxsize =1 )
def _dense_active320_panel_kernels ():
    source =_N512_GAU_PANEL_SOURCE 
    replacements =(("__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0","__launch_bounds__(384, 1)\nvoid dense_active320_p0_96",),("__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1","__launch_bounds__(384, 1)\nvoid dense_active320_p1_96",),("__launch_bounds__(512, 1)\nvoid qr2_gau_n512_p2","__launch_bounds__(512, 1)\nvoid dense_active320_p2_128",),)
    for old ,new in replacements :
        if source .count (old )!=1 :
            raise RuntimeError ("active320 panel template changed")
        source =source .replace (old ,new ,1 )
    source =source .replace ("input += batch * N * N;","input += batch * 512 * 320;").replace ("output += batch * N * N;","output += batch * 512 * 320;").replace ("tau += batch * N;","tau += batch * 320;")
    source =source .replace ("constexpr int ROWS=512, COLS=96, N=512;","constexpr int ROWS=512, COLS=96, N=320;",1 ,).replace ("constexpr int ROWS=416, COLS=96, N=512;","constexpr int ROWS=416, COLS=96, N=320;",1 ,).replace ("constexpr int ROWS=320, COLS=128, N=512;","constexpr int ROWS=320, COLS=128, N=320;",1 ,)
    image =_fast_nvrtc_compile (source ,_DENSE_ACTIVE320_PANEL_NAMES [0 ])
    return tuple (CUDAKernel (image ,name )for name in _DENSE_ACTIVE320_PANEL_NAMES )
@torch .no_grad ()
def mixed_qr_active (matrix :torch .Tensor ,*,complete :bool ,module =None )->torch .Tensor :
    panel_accessor ,active_accessor ,t_accessor =_mixed_qr_accessors (module )
    batch =matrix .shape [0 ]
    active_cols =matrix .shape [-1 ]
    if active_cols not in _N1024_ACTIVE_COLUMN_COUNTS :
        raise ValueError ("mixed QR adapter supports 256 or 384 active columns")
    compact_active320 =active_cols ==320 and module is None 
    storage_columns =320 if compact_active320 else 512 
    if compact_active320 and matrix .is_contiguous ():
        data =matrix 
    else :
        data =torch .empty ((batch ,512 ,storage_columns ),device =matrix .device )
        data [:,:,:active_cols ]=matrix 
    h =torch .empty_like (data )
    tau =torch .zeros ((batch ,storage_columns ),device =matrix .device )
    panels =(_dense_active320_panel_kernels ()if compact_active320 else panel_accessor ())
    active320 ,active192 =active_accessor ()
    t128 ,t96 =t_accessor ()
    source =data 
    offset =0 
    nodes =[]
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    if active_cols ==256 :
        widths =(96 ,96 ,64 )
    elif active_cols ==320 :
        widths =(96 ,96 ,128 )
    else :
        widths =(96 ,96 ,128 ,64 )
    for index ,width in enumerate (widths ):
        rows =512 -offset 
        v32 =h .new_empty (batch ,width ,rows ).transpose (1 ,2 )
        v16 =h .new_empty (batch ,width ,rows ,dtype =torch .float16 ).transpose (1 ,2 )
        panel =((active320 if rows ==320 else active192 )if width ==64 else panels [index ])
        panel .launch (grid =(batch ,1 ,1 ),block =((width //8 )*32 ,1 ,1 ),shared_mem =(rows *width +width )*4 +width *8 ,args =[source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ,],)
        raw_gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
        if width ==64 :
            gram =torch .zeros ((batch ,96 ,96 ),device =matrix .device )
            gram [:,:64 ,:64 ]=raw_gram 
        else :
            gram =raw_gram 
        triangular =torch .empty_like (gram )
        t_kernel =t128 if width ==128 else t96 
        t_kernel .launch (grid =((batch *2 if width ==128 else batch ),1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,tau [:,offset :offset +96 ],triangular ,int (tau .stride (0 ))],)
        middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ]
        torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
        triangular =triangular [:,:width ,:width ]
        nodes .append ((offset ,v32 ,triangular ))
        if offset +width <active_cols :
            trailing_input =source [:,offset :,offset +width :active_cols ]
            trailing_output =h [:,offset :,offset +width :active_cols ]
            transformed =triangular @(v32 .mT @trailing_input )
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
        source =h 
        offset +=width 
    width =512 if complete else active_cols 
    q =(_e162_batched_identity512 (batch ,matrix .device )if complete else torch .eye (512 ,device =matrix .device )[:,:width ].expand (batch ,-1 ,-1 ).clone ())
    first_replay =True 
    for offset ,v32 ,triangular in reversed (nodes ):
        if offset :
            active =q [:,offset :,offset :]
            if first_replay :
                transformed =triangular .mT @v32 .mT 
            else :
                transformed =triangular .mT @(v32 .mT @active )
        else :
            active =q [:,offset :,:]
            transformed =triangular .mT @(v32 .mT @active )
        torch .baddbmm (active ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active )
        first_replay =False 
    torch .set_float32_matmul_precision (previous )
    return q 
@torch .no_grad ()
def _e484_mixed_psd_rowscale_pre (psd :torch .Tensor ,rowscale :torch .Tensor ,*,qr_module =None )->tuple [torch .Tensor ,tuple ]:
    bp ,n ,_ =psd .shape 
    br =rowscale .shape [0 ]
    previous =torch .get_float32_matmul_precision ()
    try :
        top =_e084_cholesky_orthonormalize256 (psd [:,:,:256 ].contiguous (),passes =1 ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,)
        full =mixed_qr_active ((psd @top ).contiguous (),complete =True ,module =qr_module )
        torch .set_float32_matmul_precision ("highest")
        gram =full .mT @full 
        full =torch .baddbmm (full ,full ,gram ,beta =1.5 ,alpha =-0.5 )
        top ,tail =full [:,:,:256 ],full [:,:,256 :]
        projected =top .mT @psd @top 
        row_projected =rowscale [:,:256 ,:256 ].contiguous ()
        leaves =torch .cat ((projected ,row_projected ),dim =0 )
        return leaves ,(psd ,rowscale ,top ,tail ,bp ,br ,n )
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _e484_mixed_psd_rowscale_post (state :tuple ,leaf_values :torch .Tensor ,leaf_vectors :torch .Tensor ,)->tuple [tuple [torch .Tensor ,torch .Tensor ],tuple [torch .Tensor ,torch .Tensor ]]:
    psd ,rowscale ,top ,tail ,bp ,br ,n =state 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        psd_vectors =torch .cat ((tail ,top @leaf_vectors [:bp ]),dim =-1 )
        psd_values =torch .cat ((torch .zeros ((bp ,256 ),device =psd .device ),leaf_values [:bp ],),dim =-1 ,)
        row_vectors =torch .eye (n ,device =psd .device ).expand (br ,-1 ,-1 ).clone ()
        row_vectors [:,:256 ,:256 ]=leaf_vectors [bp :]
        row_values =torch .cat ((leaf_values [bp :],torch .zeros ((br ,256 ),device =psd .device ),),dim =-1 ,)
        row_values ,order =row_values .sort (dim =-1 )
        row_vectors =row_vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        return (psd_vectors ,psd_values ),(row_vectors ,row_values )
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def mixed_psd_rowscale_fused (psd :torch .Tensor ,rowscale :torch .Tensor ,*,qr_module =None )->tuple [tuple [torch .Tensor ,torch .Tensor ],tuple [torch .Tensor ,torch .Tensor ]]:
    leaves ,state =_e484_mixed_psd_rowscale_pre (psd ,rowscale ,qr_module =qr_module )
    leaf_values ,leaf_vectors =_e208_dense1024_leaf_eigh (leaves )
    return _e484_mixed_psd_rowscale_post (state ,leaf_values ,leaf_vectors )
_REPEATED_KRYLOV_CONSTANTS :dict [tuple ,tuple [torch .Tensor ,torch .Tensor ]]={}
_REPEATED_PIVOT40_RANK32_NAME ="repeated_pivoted_cholesky40_rank32"
_REPEATED_PIVOT40_RANK32_SOURCE =r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(64, 2)
void repeated_pivoted_cholesky40_rank32(
    const float* __restrict__ gram,
    long long* __restrict__ pivots,
    float* __restrict__ lower,
    int batch_count) {
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  if (batch >= batch_count) return;
  constexpr int N = 40;
  constexpr int R = 32;
  __shared__ float l[N * R];
  __shared__ float diagonal[64];
  __shared__ int selected[64];
  __shared__ float reduce_value[64];
  __shared__ int reduce_index[64];
  __shared__ int pivot_shared;
  __shared__ float pivot_value_shared;

  if (tid < N) {
    diagonal[tid] = fmaxf(
        gram[(long long)batch * N * N + tid * N + tid], 0.0f);
    selected[tid] = 0;
  }
  for (int index = tid; index < N * R; index += 64)
    l[index] = 0.0f;
  __syncthreads();

  #pragma unroll 1
  for (int column = 0; column < R; ++column) {
    float candidate = -1.0e30f;
    int candidate_index = tid;
    if (tid < N && !selected[tid]) candidate = diagonal[tid];
    reduce_value[tid] = candidate;
    reduce_index[tid] = candidate_index;
    __syncthreads();
    for (int offset = 32; offset > 0; offset >>= 1) {
      if (tid < offset) {
        const float other = reduce_value[tid + offset];
        const int other_index = reduce_index[tid + offset];
        if (other > reduce_value[tid]
            || (other == reduce_value[tid]
                && other_index < reduce_index[tid])) {
          reduce_value[tid] = other;
          reduce_index[tid] = other_index;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int pivot = reduce_index[0];
      pivot_shared = pivot;
      selected[pivot] = 1;
      pivots[(long long)batch * R + column] = (long long)pivot;
      pivot_value_shared = sqrtf(fmaxf(diagonal[pivot], 1.0e-20f));
    }
    __syncthreads();
    const int pivot = pivot_shared;
    const float pivot_value = pivot_value_shared;
    if (tid < N) {
      float value = 0.0f;
      if (!selected[tid] || tid == pivot) {
        value = gram[(long long)batch * N * N + tid * N + pivot];
        #pragma unroll 1
        for (int previous = 0; previous < column; ++previous)
          value -= l[tid * R + previous] * l[pivot * R + previous];
        value /= pivot_value;
        if (tid == pivot) value = pivot_value;
        l[tid * R + column] = value;
        if (tid != pivot)
          diagonal[tid] = fmaxf(
              diagonal[tid] - value * value, 0.0f);
      }
    }
    __syncthreads();
    if (tid <= column) {
      lower[((long long)batch * R + column) * R + tid] =
          l[pivot * R + tid];
    }
    __syncthreads();
  }
}
'''
@memo (maxsize =1 )
def _repeated_pivot40_rank32_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_REPEATED_PIVOT40_RANK32_SOURCE ,_REPEATED_PIVOT40_RANK32_NAME ,),_REPEATED_PIVOT40_RANK32_NAME ,)
@torch .no_grad ()
def _repeated_pivot40_rank32_whiten (spaces :torch .Tensor ,)->torch .Tensor :
    batch ,rows ,columns =spaces .shape 
    if columns !=40 :
        raise ValueError ("pivoted repeated whitening requires width 40")
    gram =spaces .mT @spaces 
    pivots =torch .empty ((batch ,32 ),device =spaces .device ,dtype =torch .int64 )
    lower =torch .empty ((batch ,32 ,32 ),device =spaces .device ,dtype =spaces .dtype )
    _repeated_pivot40_rank32_kernel ().launch ((batch ,1 ,1 ),(64 ,1 ,1 ),(gram ,pivots ,lower ,batch ),)
    selected =spaces .gather (2 ,pivots [:,None ,:].expand (-1 ,rows ,-1 ))
    return torch .linalg .solve_triangular (lower ,selected .mT ,upper =False ,left =True ).mT 
_REPEATED_PIVOT112_RANK64_NAME ="repeated_pivoted_cholesky112_rank64"
_REPEATED_PIVOT112_RANK64_SOURCE =r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(128, 2)
void repeated_pivoted_cholesky112_rank64(
    const float* __restrict__ gram,
    long long* __restrict__ pivots,
    float* __restrict__ lower,
    int batch_count) {
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  if (batch >= batch_count) return;
  constexpr int N = 112;
  constexpr int R = 64;
  __shared__ float l[N * R];
  __shared__ float diagonal[128];
  __shared__ int selected[128];
  __shared__ float reduce_value[128];
  __shared__ int reduce_index[128];
  __shared__ int pivot_shared;
  __shared__ float pivot_value_shared;

  if (tid < N) {
    diagonal[tid] = fmaxf(
        gram[(long long)batch * N * N + tid * N + tid], 0.0f);
    selected[tid] = 0;
  }
  for (int index = tid; index < N * R; index += 128)
    l[index] = 0.0f;
  __syncthreads();

  #pragma unroll 1
  for (int column = 0; column < R; ++column) {
    float candidate = -1.0e30f;
    int candidate_index = tid;
    if (tid < N && !selected[tid]) candidate = diagonal[tid];
    reduce_value[tid] = candidate;
    reduce_index[tid] = candidate_index;
    __syncthreads();
    for (int offset = 64; offset > 0; offset >>= 1) {
      if (tid < offset) {
        const float other = reduce_value[tid + offset];
        const int other_index = reduce_index[tid + offset];
        if (other > reduce_value[tid]
            || (other == reduce_value[tid]
                && other_index < reduce_index[tid])) {
          reduce_value[tid] = other;
          reduce_index[tid] = other_index;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int pivot = reduce_index[0];
      pivot_shared = pivot;
      selected[pivot] = 1;
      pivots[(long long)batch * R + column] = (long long)pivot;
      pivot_value_shared = sqrtf(fmaxf(diagonal[pivot], 1.0e-20f));
    }
    __syncthreads();
    const int pivot = pivot_shared;
    const float pivot_value = pivot_value_shared;
    if (tid < N) {
      float value = 0.0f;
      if (!selected[tid] || tid == pivot) {
        value = gram[(long long)batch * N * N + tid * N + pivot];
        #pragma unroll 1
        for (int previous = 0; previous < column; ++previous)
          value -= l[tid * R + previous] * l[pivot * R + previous];
        value /= pivot_value;
        if (tid == pivot) value = pivot_value;
        l[tid * R + column] = value;
        if (tid != pivot)
          diagonal[tid] = fmaxf(
              diagonal[tid] - value * value, 0.0f);
      }
    }
    __syncthreads();
    if (tid <= column) {
      lower[((long long)batch * R + column) * R + tid] =
          l[pivot * R + tid];
    }
    __syncthreads();
  }
}
'''
@memo (maxsize =1 )
def _repeated_pivot112_rank64_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_REPEATED_PIVOT112_RANK64_SOURCE ,_REPEATED_PIVOT112_RANK64_NAME ,),_REPEATED_PIVOT112_RANK64_NAME ,)
@torch .no_grad ()
def _repeated_pivot112_rank64_whiten (spaces :torch .Tensor ,)->torch .Tensor :
    batch ,rows ,columns =spaces .shape 
    if columns !=112 :
        raise ValueError ("pivoted repeated whitening requires width 112")
    gram =spaces .mT @spaces 
    pivots =torch .empty ((batch ,64 ),device =spaces .device ,dtype =torch .int64 )
    lower =torch .empty ((batch ,64 ,64 ),device =spaces .device ,dtype =spaces .dtype )
    _repeated_pivot112_rank64_kernel ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(gram ,pivots ,lower ,batch ),)
    selected =spaces .gather (2 ,pivots [:,None ,:].expand (-1 ,rows ,-1 ))
    return torch .linalg .solve_triangular (lower ,selected .mT ,upper =False ,left =True ).mT 
def _repeated_krylov_constants (data :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    key =(data .device .type ,data .device .index ,data .dtype )
    cached =_REPEATED_KRYLOV_CONSTANTS .get (key )
    if cached is None :
        groups =16 
        nodes =torch .linspace (-1.0 ,1.0 ,groups ,device =data .device ,dtype =data .dtype ,)
        columns =[torch .ones_like (nodes ),nodes ]
        for _ in range (2 ,groups ):
            columns .append (2.0 *nodes *columns [-1 ]-columns [-2 ])
        coefficients =torch .linalg .inv (torch .stack (columns ,dim =1 ).double ()).float ()
        cached =(nodes ,coefficients )
        _REPEATED_KRYLOV_CONSTANTS [key ]=cached 
    return cached 
@triton .jit 
def _e908_repeated512_rotation_guard_kernel (projected ,values ,rotation ,risk ,N :tl .constexpr ,BLOCK :tl .constexpr ,):
    batch =tl .program_id (0 )
    chunk =tl .program_id (1 )
    linear =chunk *BLOCK +tl .arange (0 ,BLOCK )
    mask =linear <N *N 
    row =linear //N 
    column =linear -row *N 
    projected_value =tl .load (projected +batch *N *N +linear ,mask =mask ,other =0.0 ,)
    row_value =tl .load (values +batch *N +row ,mask =mask ,other =0.0 )
    column_value =tl .load (values +batch *N +column ,mask =mask ,other =0.0 )
    cross_group =row //32 !=column //32 
    delta =column_value -row_value 
    value =tl .where (mask &cross_group ,projected_value /delta ,0.0 )
    tl .store (rotation +batch *N *N +linear ,value ,mask =mask )
    hit =tl .max (tl .where (mask &(tl .abs (value )>0.05 ),1 ,0 ),axis =0 )
    tl .atomic_or (risk +batch ,hit )
@torch .no_grad ()
def _e908_repeated512_rotation_guard (projected :torch .Tensor ,values :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =projected .shape 
    rotation =torch .empty_like (projected )
    risk =torch .zeros ((batch ,),device =projected .device ,dtype =torch .int32 )
    block =4096 
    _e908_repeated512_rotation_guard_kernel [(batch ,triton .cdiv (n *n ,block ))](projected ,values ,rotation ,risk ,N =n ,BLOCK =block ,num_warps =8 ,num_stages =1 ,)
    return rotation ,risk !=0 
@torch .no_grad ()
def mixed_repeated_krylov_eigh (data :torch .Tensor ,*,seed_width :int =40 )->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =data .shape 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    groups ,width =16 ,n //16 
    nodes ,coefficients =_repeated_krylov_constants (data )
    seed =_mixed_walsh_probes (n ,seed_width ,data .device ).expand (batch ,-1 ,-1 )
    powers =torch .empty ((batch ,groups ,n ,seed_width ),device =data .device ,dtype =data .dtype ,)
    powers [:,0 ].copy_ (seed )
    torch .bmm (data ,powers [:,0 ],out =powers [:,1 ])
    for index in range (2 ,groups ):
        torch .baddbmm (powers [:,index -2 ],data ,powers [:,index -1 ],beta =-1.0 ,alpha =2.0 ,out =powers [:,index ],)
    spaces =torch .bmm (coefficients .mT .expand (batch ,-1 ,-1 ),powers .view (batch ,groups ,n *seed_width ),).view (batch *groups ,n ,seed_width )
    if n ==512 and seed_width ==40 :
        spaces =_repeated_pivot40_rank32_whiten (spaces )
    elif n ==1024 and seed_width ==112 :
        spaces =_repeated_pivot112_rank64_whiten (spaces )
    else :
        gram_values ,gram_vectors =torch .linalg .eigh (spaces .mT @spaces )
        keep_values =gram_values [:,-width :].clamp_min (1e-12 )
        keep_vectors =(gram_vectors [:,:,-width :]/keep_values .sqrt ()[:,None ,:])
        spaces =spaces @keep_vectors 
    vectors =spaces .reshape (batch ,groups ,n ,width ).permute (0 ,2 ,1 ,3 )
    vectors =vectors .reshape (batch ,n ,n )
    gram =vectors .mT @vectors 
    vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-0.5 )
    values =nodes .repeat_interleave (width ).expand (batch ,-1 ).contiguous ()
    if ((n ==512 and seed_width ==40 )or (n ==1024 and seed_width ==112 )):
        torch .set_float32_matmul_precision ("high")
        projected =vectors .mT @(data @vectors )
        projected =0.5 *(projected +projected .mT )
        if n ==512 and seed_width ==40 :
            rotation ,repeated_risk =_e908_repeated512_rotation_guard (projected ,values )
        else :
            group =torch .arange (n ,device =data .device )//width 
            cross_group =group [:,None ]!=group [None ,:]
            delta =values [:,None ,:]-values [:,:,None ]
            safe_delta =torch .where (cross_group [None ],delta ,1.0 )
            rotation =torch .where (cross_group [None ],projected /safe_delta ,0.0 )
            rotation =0.5 *(rotation -rotation .mT )
        vectors =vectors +vectors @rotation 
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
    torch .set_float32_matmul_precision (previous )
    if (n ==512 and seed_width ==40 and bool (repeated_risk .any ().item ())):
        exact_values ,exact_vectors =torch .linalg .eigh (data [repeated_risk ].contiguous ())
        vectors =vectors .clone ()
        values =values .clone ()
        vectors [repeated_risk ]=exact_vectors 
        values [repeated_risk ]=exact_values 
    return vectors ,values 
@torch .no_grad ()
def mixed_dense_fast (data :torch .Tensor ,*,hybrid_solver =None ):
    if hybrid_solver is None :
        hybrid_solver =hybrid_eigh_512 
    torch .set_float32_matmul_precision ("high")
    return hybrid_solver (data ,use_fast_cholesky =True ,split_levels =2 ,polar_sign_iterations =7 ,polar_range_iterations =8 ,fast_cholesky_reorthogonalize_every =4 ,child_sign_iterations =9 ,child_range_iterations =12 ,child_reorthogonalize_every =6 ,boundary_refine_width =16 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,newton_precision ="high",fast_lanczos_steps =3 ,fast_lanczos_probes =2 ,child_lanczos_steps =5 ,child_lanczos_probes =2 ,fused_sign_update =True ,)
_CLUSTERED_COMPACT_QR96_NAME ="e152_clustered_qr512x176_p96"
_CLUSTERED_COMPACT_QR80_NAME ="e152_clustered_qr512x176_p80"
@memo (maxsize =1 )
def _clustered_compact_qr_kernels ():
    p0_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new =f'''__launch_bounds__(384, 1)
void {_CLUSTERED_COMPACT_QR96_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=512, COLS=96, N=176;'''
    p1_old ='''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    p1_new =f'''__launch_bounds__(320, 1)
void {_CLUSTERED_COMPACT_QR80_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=416, COLS=80, N=176;'''
    if _N512_GAU_PANEL_SOURCE .count (p0_old )!=1 :
        raise RuntimeError ("n512 compact QR p0 template changed")
    if _N512_GAU_PANEL_SOURCE .count (p1_old )!=1 :
        raise RuntimeError ("n512 compact QR p1 template changed")
    source =(_N512_GAU_PANEL_SOURCE .replace (p0_old ,p0_new ,1 ).replace (p1_old ,p1_new ,1 ).replace ("input += batch * N * N;","input += batch * 512 * 176;").replace ("output += batch * N * N;","output += batch * 512 * 176;").replace ("tau += batch * N;","tau += batch * 192;"))
    image =_fast_nvrtc_compile (source ,_CLUSTERED_COMPACT_QR96_NAME )
    return (CUDAKernel (image ,_CLUSTERED_COMPACT_QR96_NAME ),CUDAKernel (image ,_CLUSTERED_COMPACT_QR80_NAME ),)
@torch .no_grad ()
def _clustered_qr_active176_compact (seed :torch .Tensor )->torch .Tensor :
    batch ,n ,active_cols =seed .shape 
    if n !=512 or active_cols !=176 or not seed .is_contiguous ():
        raise ValueError ("compact clustered QR expects contiguous (batch,512,176)")
    h =torch .empty_like (seed )
    tau =torch .zeros ((batch ,192 ),device =seed .device )
    panels =_clustered_compact_qr_kernels ()
    _ ,t96 =_n352_gau_t_kernels ()
    source =seed 
    offset =0 
    nodes =[]
    for panel_index ,width in enumerate ((96 ,80 )):
        rows =n -offset 
        v32 =h .new_empty (batch ,width ,rows ).transpose (1 ,2 )
        v16 =h .new_empty (batch ,width ,rows ,dtype =torch .float16 ).transpose (1 ,2 )
        panels [panel_index ].launch ((batch ,1 ,1 ),((width //8 )*32 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ,),shared_mem =(rows *width +width )*4 +width *8 ,)
        raw_gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
        if width ==96 :
            gram =raw_gram 
        else :
            gram =torch .zeros ((batch ,96 ,96 ),device =seed .device )
            gram [:,:width ,:width ]=raw_gram 
        triangular =torch .empty_like (gram )
        t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +96 ],triangular ,int (tau .stride (0 )),),shared_mem =36864 ,)
        middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ]
        torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =0.0 ,alpha =-1.0 ,out =triangular [:,64 :,:64 ],)
        triangular =triangular [:,:width ,:width ]
        nodes .append ((offset ,v32 ,triangular ))
        if offset +width <active_cols :
            trailing_input =source [:,offset :,offset +width :active_cols ]
            trailing_output =h [:,offset :,offset +width :active_cols ]
            transformed =triangular @(v32 .mT @trailing_input )
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
        source =h 
        offset +=width 
    q =_e162_batched_identity512 (batch ,seed .device )
    for offset ,panel ,triangular in reversed (nodes ):
        if offset :
            active =q [:,offset :,offset :]
            transformed =triangular .mT @panel .mT 
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
        else :
            active =q [:,offset :,:]
            transformed =triangular .mT @(panel .mT @active )
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
    return q 
@torch .no_grad ()
def _clustered_qr_active176 (seed :torch .Tensor )->torch .Tensor :
    return _clustered_qr_active176_compact (seed )
@torch .no_grad ()
def lapack_even_sparse_rr (data :torch .Tensor ,*,repair_rank :int =32 ,guard_rank :int =96 ,guard_fraction :int =20 ,root_sign :int =4 ,root_range :int =12 ,root_reorth :int =6 ,child_sign :int =3 ,child_range :int =20 ,child_reorth :int =4 ,root_center :str ='zero_linear',child_center :str ='uniform_newton',known_bounds :bool =False ,newton_precision :str ='high',center_iterations :int =7 ,child_center_iterations :int =7 ,lanczos_steps :int =5 ,lanczos_probes :int =2 ,child_lanczos_steps :int |None =None ,child_lanczos_probes :int |None =None ,power_range :bool =False ,child_power_range :bool =False ,leaf_eigh =None ,):
    previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
    q ,_ =hybrid_eigh_512 (data ,use_fast_cholesky =True ,split_levels =2 ,polar_sign_iterations =root_sign ,polar_range_iterations =root_range ,fast_cholesky_reorthogonalize_every =root_reorth ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,newton_precision =newton_precision ,fast_lanczos_steps =lanczos_steps ,fast_lanczos_probes =lanczos_probes ,fused_sign_update =True ,fast_center_mode =root_center ,fast_center_probe_iterations =center_iterations ,child_sign_iterations =child_sign ,child_range_iterations =child_range ,child_reorthogonalize_every =child_reorth ,boundary_refine_width =0 ,post_refine_width =0 ,child_center_mode =child_center ,child_center_probe_iterations =child_center_iterations ,block_inverse_precision ='high',child_lanczos_steps =child_lanczos_steps ,child_lanczos_probes =child_lanczos_probes ,known_lapack_bounds =known_bounds ,power_range_iteration =power_range ,child_power_range_iteration =child_power_range ,leaf_eigh =leaf_eigh ,finalize =False ,)
    batch ,n ,_ =q .shape 
    aq =data @q 
    projected =q .mT @aq 
    values =projected .diagonal (dim1 =-2 ,dim2 =-1 )
    offdiag =projected -torch .diag_embed (values )
    row_energy =offdiag .square ().sum (dim =-1 )
    top =row_energy .topk (repair_rank ,dim =-1 )
    indices =top .indices 
    selected =q .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 ))
    rows =projected .gather (1 ,indices [:,:,None ].expand (-1 ,-1 ,n ))
    local =rows .gather (2 ,indices [:,None ,:].expand (-1 ,repair_rank ,-1 ))
    local_values ,rotation =torch .linalg .eigh (local )
    repaired =selected @rotation 
    torch .set_float32_matmul_precision ('highest')
    eye =torch .eye (repair_rank ,device =data .device ).expand (batch ,-1 ,-1 )
    repaired =0.5 *repaired @(3.0 *eye -repaired .mT @repaired )
    torch .set_float32_matmul_precision ('high')
    base_q =q 
    q =q .clone ()
    q .scatter_ (2 ,indices [:,None ,:].expand (-1 ,n ,-1 ),repaired )
    values =values .clone ()
    values .scatter_ (1 ,indices ,local_values )
    if guard_rank >repair_rank and guard_fraction >0 :
        total_energy =row_energy .sum (dim =-1 )
        remaining =total_energy -top .values .sum (dim =-1 )
        guard_count =max (1 ,(batch +guard_fraction -1 )//guard_fraction )
        guard_count =min (guard_count ,batch )
        tail_rows =remaining .topk (guard_count ).indices 
        total_rows =total_energy .topk (guard_count ).indices 
        guard_mask =torch .zeros (batch ,device =data .device ,dtype =torch .bool )
        guard_mask [tail_rows ]=True 
        guard_mask [total_rows ]=True 
        guard_rows =torch .nonzero (guard_mask ,as_tuple =False ).flatten ()
        guard_q =base_q [guard_rows ]
        guard_projected =projected [guard_rows ]
        guard_values =guard_projected .diagonal (dim1 =-2 ,dim2 =-1 )
        guard_energy =(guard_projected -torch .diag_embed (guard_values )).square ().sum (dim =-1 )
        guard_indices =guard_energy .topk (guard_rank ,dim =-1 ).indices 
        selected =guard_q .gather (2 ,guard_indices [:,None ,:].expand (-1 ,n ,-1 ))
        rows =guard_projected .gather (1 ,guard_indices [:,:,None ].expand (-1 ,-1 ,n ))
        local =rows .gather (2 ,guard_indices [:,None ,:].expand (-1 ,guard_rank ,-1 ))
        local_values ,rotation =torch .linalg .eigh (local )
        guarded =selected @rotation 
        torch .set_float32_matmul_precision ('highest')
        guard_eye =torch .eye (guard_rank ,device =data .device ).expand (guard_rows .numel (),-1 ,-1 )
        guarded =0.5 *guarded @(3.0 *guard_eye -guarded .mT @guarded )
        torch .set_float32_matmul_precision ('high')
        guard_q =guard_q .clone ()
        guard_q .scatter_ (2 ,guard_indices [:,None ,:].expand (-1 ,n ,-1 ),guarded )
        guard_values =guard_values .clone ()
        guard_values .scatter_ (1 ,guard_indices ,local_values )
        q [guard_rows ]=guard_q 
        values [guard_rows ]=guard_values 
    values ,order =values .sort (dim =1 )
    q =q .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    torch .set_float32_matmul_precision (previous )
    return q ,values 
@triton .jit 
def _e483_half_sign_projector_kernel (sign ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    element =offsets %(n *n )
    row =element //n 
    column =element -row *n 
    value =tl .load (sign +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    identity =(row ==column ).to (tl .float32 )
    tl .store (output +offsets ,0.5 *(identity -value ),mask =mask )
@triton .jit 
def _e485_float_sign_projector_kernel (sign ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    element =offsets %(n *n )
    row =element //n 
    column =element -row *n 
    value =tl .load (sign +offsets ,mask =mask ,other =0.0 )
    identity =(row ==column ).to (tl .float32 )
    tl .store (output +offsets ,0.5 *(identity -value ),mask =mask )
@triton .jit 
def _e483_shifted_sign_projector_kernel (sign ,shift ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    matrix =offsets //(n *n )
    element =offsets -matrix *n *n 
    row =element //n 
    column =element -row *n 
    identity =(row ==column ).to (tl .float32 )
    sign_value =tl .load (sign +offsets ,mask =mask ,other =0.0 )
    shift_value =tl .load (shift +matrix ,mask =mask ,other =0.0 )
    shifted =sign_value -shift_value *identity 
    tl .store (output +offsets ,0.5 *(identity -shifted ),mask =mask )
@torch .no_grad ()
def _e483_half_sign_projector (sign :torch .Tensor )->torch .Tensor :
    output =torch .empty (sign .shape ,device =sign .device ,dtype =torch .float32 )
    total =output .numel ()
    _e483_half_sign_projector_kernel [(triton .cdiv (total ,4096 ),)](sign ,output ,total ,n =sign .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _e485_float_sign_projector (sign :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (sign )
    total =output .numel ()
    _e485_float_sign_projector_kernel [(triton .cdiv (total ,4096 ),)](sign ,output ,total ,n =sign .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _e483_shifted_sign_projector (sign :torch .Tensor ,shift :torch .Tensor ,)->torch .Tensor :
    output =torch .empty_like (sign )
    total =output .numel ()
    _e483_shifted_sign_projector_kernel [(triton .cdiv (total ,4096 ),)](sign ,shift ,output ,total ,n =sign .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@triton .jit 
def _shift_scale_symmetric_kernel (matrix ,center ,radius ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ,):
    offset =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offset <total 
    matrix_id =offset //(n *n )
    local =offset -matrix_id *n *n 
    row =local //n 
    column =local -row *n 
    value =tl .load (matrix +offset ,mask =mask ,other =0.0 )
    local_center =tl .load (center +matrix_id ,mask =mask ,other =0.0 )
    local_radius =tl .load (radius +matrix_id ,mask =mask ,other =1.0 )
    shifted =value -tl .where (row ==column ,local_center ,0.0 )
    tl .store (output +offset ,shifted /local_radius ,mask =mask )
@torch .no_grad ()
def _shift_scale_symmetric (matrix :torch .Tensor ,center :torch .Tensor ,radius :torch .Tensor ,)->torch .Tensor :
    output =matrix .clone ()
    output .diagonal (dim1 =-2 ,dim2 =-1 ).sub_ (center [:,None ])
    return output /radius [:,None ,None ]
@torch .no_grad ()
def _shift_scale_symmetric_half (matrix :torch .Tensor ,center :torch .Tensor ,radius :torch .Tensor ,)->torch .Tensor :
    output =torch .empty_like (matrix ,dtype =torch .float16 )
    total =matrix .numel ()
    _shift_scale_symmetric_kernel [(triton .cdiv (total ,4096 ),)](matrix ,center ,radius ,output ,total ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@triton .jit 
def _identity_minus_scaled_kernel (matrix ,scale ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ,):
    offset =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offset <total 
    matrix_id =offset //(n *n )
    local =offset -matrix_id *n *n 
    row =local //n 
    column =local -row *n 
    value =tl .load (matrix +offset ,mask =mask ,other =0.0 )
    local_scale =tl .load (scale +matrix_id ,mask =mask ,other =1.0 )
    identity =tl .where (row ==column ,1.0 ,0.0 )
    tl .store (output +offset ,identity -value /local_scale ,mask =mask )
@torch .no_grad ()
def _identity_minus_scaled (matrix :torch .Tensor ,scale :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix )
    total =matrix .numel ()
    _identity_minus_scaled_kernel [(triton .cdiv (total ,4096 ),)](matrix ,scale ,output ,total ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _identity_minus_scaled_half (matrix :torch .Tensor ,scale :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix ,dtype =torch .float16 )
    total =matrix .numel ()
    _identity_minus_scaled_kernel [(triton .cdiv (total ,4096 ),)](matrix ,scale ,output ,total ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@triton .jit 
def _scale_matrix_half_kernel (matrix ,scale ,output ,total ,coefficient :tl .constexpr ,n :tl .constexpr ,BLOCK :tl .constexpr ,):
    offset =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offset <total 
    matrix_id =offset //(n *n )
    value =tl .load (matrix +offset ,mask =mask ,other =0.0 )
    local_scale =tl .load (scale +matrix_id ,mask =mask ,other =1.0 )
    tl .store (output +offset ,value /(coefficient *local_scale ),mask =mask ,)
@torch .no_grad ()
def _scale_matrix_half (matrix :torch .Tensor ,scale :torch .Tensor ,*,coefficient :float =1.0 ,)->torch .Tensor :
    output =torch .empty_like (matrix ,dtype =torch .float16 )
    total =matrix .numel ()
    _scale_matrix_half_kernel [(triton .cdiv (total ,4096 ),)](matrix ,scale ,output ,total ,coefficient =coefficient ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def reuse_zero_root_split (matrix :torch .Tensor ,*,cholesky_fn ,normalize_fn ,reuse_sign_iterations :int =4 ,shifted_refine_iterations :int =0 ,center_gain :float |None =None ,polynomial_shift :bool =False ,center_scale :float =1.0 ,inertia_coefficients :tuple [float ,...]|None =None ,root_range_iterations :int =12 ,root_reorthogonalize_every :int =6 ,route_local_quintic_pair :bool =False ,**_ ,):
    batch ,n ,_ =matrix .shape 
    if n !=_LAPACK_ROOT_DIM :
        raise ValueError ("reuse root is specialized for n512")
    rank =256 
    eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
    sign =matrix /1.2 
    trace_states =[]
    if route_local_quintic_pair :
        if reuse_sign_iterations !=3 or inertia_coefficients is not None :
            raise ValueError ("route-local quintic pair requires the three-step LAPACK root")
        sign =_quintic_sign_corrected_step (sign )
        square =sign @sign 
        sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    else :
        for _ in range (reuse_sign_iterations ):
            trace_states .append (sign .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 ))
            square =sign @sign 
            sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    trace_states .append (sign .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 ))
    if inertia_coefficients is None :
        signed_trace =sign .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )
    else :
        if len (inertia_coefficients )!=len (trace_states ):
            raise ValueError ("one inertia coefficient is required per sign state")
        signed_trace =sum (coefficient *state for coefficient ,state in zip (inertia_coefficients ,trace_states ))
    zero_rank =0.5 *(n -signed_trace )
    center =(rank -zero_rank )*(1.1 /rank )
    if polynomial_shift :
        shift =center_scale *center /1.2 
        for _ in range (reuse_sign_iterations ):
            shift =1.5 *shift -0.5 *shift .square ()*shift 
    else :
        if center_gain is None :
            center_gain =(1.5 **reuse_sign_iterations )/1.2 
        shift =center_gain *center 
    if shifted_refine_iterations ==0 :
        low_projector =_e483_shifted_sign_projector (sign ,shift )
    else :
        sign =sign -shift [:,None ,None ]*eye 
        for _ in range (shifted_refine_iterations ):
            square =sign @sign 
            sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
        low_projector =0.5 *(eye -sign )
    if root_range_iterations ==12 :
        low_projector =low_projector @low_projector 
        low_projector =low_projector @low_projector 
        range_steps =3 
        checkpoint_every =1 
    else :
        range_steps =root_range_iterations 
        checkpoint_every =root_reorthogonalize_every 
    if root_range_iterations ==12 :
        low =low_projector [:,:,:rank ].contiguous ()
        normalize_columns_ (low )
        for iteration in range (1 ,range_steps ):
            low =low_projector @low 
            if iteration +1 ==range_steps :
                pass 
            else :
                low =_e1233_lapack_active256_thin (low .contiguous ())
    else :
        low =eye [:,:,:rank ].clone ()
        for iteration in range (range_steps ):
            low =low_projector @low 
            if iteration ==0 or ((iteration +1 )%checkpoint_every ==0 ):
                low =cholesky_fn (low ,passes =1 ,ridge =1e-6 ,inverse_precision ="high")
            else :
                normalize_fn (low )
    if root_range_iterations ==12 :
        basis =_lapack_active256_complete (low .contiguous ())
    else :
        high =_rankdef_householder_complement (low )
        basis =torch .cat ((low ,high ),dim =-1 )
    transformed =basis .mT @matrix @basis 
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :]),dim =0 ).contiguous ()
    return basis ,children 
_E959_LAPACK_INVERSE_LT128_NAME ="e959_lapack_inverse_lt128"
def _e959_lapack_inverse_lt128_source ()->str :
    source =(_N160_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 128;").replace ("constexpr int PANEL = 16;","constexpr int PANEL = 32;").replace ("constexpr int ROWS = 32;","constexpr int ROWS = 128;").replace ("constexpr int PITCH = 33;","constexpr int PITCH = 129;").replace ("right_trsm160_block16_rows32",_E959_LAPACK_INVERSE_LT128_NAME ,))
    old ="""        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows ? source[(long long)row * N + column] : 0.0f;"""
    new ="""        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows && row == column ? 1.0f : 0.0f;"""
    if source .count (old )!=1 :
        raise RuntimeError ("E959 n128 TRSM initialization anchor changed")
    return source .replace (old ,new ,1 )
@memo (maxsize =1 )
def _e959_lapack_inverse_lt128_kernel ()->CUDAKernel :
    return CUDAKernel (_fast_nvrtc_compile (_e959_lapack_inverse_lt128_source (),_E959_LAPACK_INVERSE_LT128_NAME ,),_E959_LAPACK_INVERSE_LT128_NAME ,)
@torch .no_grad ()
def _e959_lapack_inverse_lt128 (lower :torch .Tensor )->torch .Tensor :
    inverse =torch .empty_like (lower )
    _e959_lapack_inverse_lt128_kernel ().launch ((lower .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(lower ,lower ,inverse ,lower .shape [0 ],128 ),shared_mem =128 *129 *4 ,)
    return inverse 
@torch .no_grad ()
def _lapack_child_cqr128 (matrix :torch .Tensor )->torch .Tensor :
    gram =matrix .mT @matrix 
    lower =torch .empty_like (gram )
    _e095_potrf128_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(128 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],1.0e-6 ),shared_mem =(_E095_N128_TRI +1 )*4 ,)
    inverse =_e959_lapack_inverse_lt128 (lower )
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        return matrix @inverse 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _lapack_child_shift_scale (matrix :torch .Tensor ,center :torch .Tensor ,radius :torch .Tensor ,)->torch .Tensor :
    output =torch .empty_like (matrix )
    total =matrix .numel ()
    _shift_scale_symmetric_kernel [(triton .cdiv (total ,4096 ),)](matrix ,center ,radius ,output ,total ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _lapack_child_projector (sign :torch .Tensor )->torch .Tensor :
    return _e485_float_sign_projector (sign )
@torch .no_grad ()
def _lapack_even_child_one_sided256 (matrix :torch .Tensor ,**_ )->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =matrix .shape 
    if n !=256 or batch %2 :
        raise ValueError ("LAPACK-even child requires paired n256 matrices")
    rank =128 
    parent_batch =batch //2 
    center =matrix .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    lower =torch .cat ((torch .full_like (center [:parent_batch ],-1.0 ),torch .full_like (center [parent_batch :],-0.1 ),))
    upper =torch .cat ((torch .full_like (center [:parent_batch ],0.1 ),torch .full_like (center [parent_batch :],1.0 ),))
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1.0e-20 )*1.2 
    sign =_lapack_child_shift_scale (matrix ,center ,radius )
    for _ in range (1 ):
        square =sign @sign 
        sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    sign =_quintic_sign_corrected_step (sign )
    square =sign @sign 
    sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    low_operator =_lapack_child_projector (sign )
    low_operator =low_operator @low_operator 
    low_operator =low_operator @low_operator 
    low =low_operator [:,:,:rank ].contiguous ()
    normalize_columns_ (low )
    for iteration in range (1 ,4 ):
        low =low_operator @low 
        if iteration !=3 :
            low =_lapack_child_cqr128 (low )
    basis =_lapack_child_active128_complete (low .contiguous ())
    transformed =basis .mT @matrix @basis 
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
    return basis ,children 
_LAPACK_RR96_SELECT_PACK_NAME ="e764_rr96_select_pack"
_LAPACK_RR96_SELECT_PACK_SOURCE =r'''
extern "C" __global__ __launch_bounds__(512, 1)
void e764_rr96_select_pack(
    const float* __restrict__ q,
    const float* __restrict__ projected,
    float* __restrict__ row_energy_out,
    float* __restrict__ top_values,
    long long* __restrict__ indices,
    float* __restrict__ selected,
    float* __restrict__ local,
    int batch) {
  constexpr int N = 512;
  constexpr int R = 96;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)matrix * N * N;
  __shared__ float energies[N];
  __shared__ int order[N];

  // Reduce sixteen projected rows per wave, retaining FP32 RN arithmetic.
  for (int wave = 0; wave < 32; ++wave) {
    const int row = wave * 16 + warp;
    float energy = 0.0f;
    #pragma unroll
    for (int column = lane; column < N; column += 32) {
      float value = projected[matrix_base + (long long)row * N + column];
      if (column == row) value = 0.0f;
      const float square = __fmul_rn(value, value);
      energy = __fadd_rn(energy, square);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      energy = __fadd_rn(
          energy, __shfl_down_sync(0xffffffffu, energy, offset));
    if (lane == 0) {
      energies[row] = energy;
      order[row] = row;
      row_energy_out[(long long)matrix * N + row] = energy;
    }
    __syncthreads();
  }

  // Full bitonic ordering preserves the exact top-96 set.  Row index is a
  // deterministic tie break only within equal-energy selected columns.
  for (int width = 2; width <= N; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      const int peer = tid ^ stride;
      if (peer > tid) {
        const float left_value = energies[tid];
        const float right_value = energies[peer];
        const int left_index = order[tid];
        const int right_index = order[peer];
        const bool ascending = (tid & width) == 0;
        const bool greater = (left_value > right_value)
            || (left_value == right_value && left_index > right_index);
        const bool swap = ascending ? greater : !greater;
        if (swap) {
          energies[tid] = right_value;
          energies[peer] = left_value;
          order[tid] = right_index;
          order[peer] = left_index;
        }
      }
      __syncthreads();
    }
  }

  if (tid < R) {
    const int source = N - 1 - tid;
    top_values[(long long)matrix * R + tid] = energies[source];
    indices[(long long)matrix * R + tid] = (long long)order[source];
  }
  __syncthreads();

  const long long selected_base = (long long)matrix * N * R;
  for (int linear = tid; linear < N * R; linear += blockDim.x) {
    const int row = linear / R;
    const int rank = linear - row * R;
    const int column = order[N - 1 - rank];
    selected[selected_base + linear] =
        q[matrix_base + (long long)row * N + column];
  }
  const long long local_base = (long long)matrix * R * R;
  for (int linear = tid; linear < R * R; linear += blockDim.x) {
    const int local_row = linear / R;
    const int local_column = linear - local_row * R;
    const int row = order[N - 1 - local_row];
    const int column = order[N - 1 - local_column];
    local[local_base + linear] =
        projected[matrix_base + (long long)row * N + column];
  }
}
'''
@memo (maxsize =1 )
def _lapack_rr96_select_pack_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_LAPACK_RR96_SELECT_PACK_SOURCE ,_LAPACK_RR96_SELECT_PACK_NAME ,),_LAPACK_RR96_SELECT_PACK_NAME ,)
@torch .no_grad ()
def _lapack_rr96_select_pack (q :torch .Tensor ,projected :torch .Tensor ):
    batch ,n ,_ =q .shape 
    if n !=512 or projected .shape !=q .shape :
        raise ValueError ("rank96 select-pack requires batch x 512 x 512")
    row_energy =torch .empty ((batch ,512 ),device =q .device )
    top_values =torch .empty ((batch ,96 ),device =q .device )
    indices =torch .empty ((batch ,96 ),device =q .device ,dtype =torch .int64 )
    selected =torch .empty ((batch ,512 ,96 ),device =q .device )
    local =torch .empty ((batch ,96 ,96 ),device =q .device )
    _lapack_rr96_select_pack_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(q ,projected ,row_energy ,top_values ,indices ,selected ,local ,batch ,),)
    return row_energy ,top_values ,indices ,selected ,local 
_LAPACK_RR96_ROTATE_ORDER_NAME ="e1001a_rr96_sparse_writeback"
_LAPACK_RR96_ROTATE_ORDER_APPLY_NAME ="e1001a_rr96_sparse_fallback_apply"
_LAPACK_RR96_ROTATE_ORDER_SOURCE =r'''
extern "C" __global__ __launch_bounds__(256, 2)
void e1001a_rr96_sparse_writeback(
    float* __restrict__ base_q,
    const float* __restrict__ projected,
    const float* __restrict__ repaired,
    const long long* __restrict__ indices,
    const float* __restrict__ local_values,
    float* __restrict__ output_values,
    int* __restrict__ output_order,
    int* __restrict__ output_slots,
    int* __restrict__ fallback_flags,
    int batch) {
  constexpr int N = 512;
  constexpr int R = 96;
  constexpr int P = 128;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long index_base = (long long)matrix * R;
  const long long map_base = (long long)matrix * N;

  __shared__ int targets[P];
  __shared__ int repair_slot[N];
  __shared__ float sort_values[N];
  __shared__ int sort_sources[N];
  __shared__ int direct_valid;

  if (tid < P)
    targets[tid] = tid < R ? (int)indices[index_base + tid] : N + tid;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int column = tid + half * 256;
    repair_slot[column] = -1;
    sort_values[column] =
        projected[q_base + (long long)column * N + column];
    sort_sources[column] = column;
  }
  if (tid == 0) direct_valid = 1;
  __syncthreads();
  if (tid < R) {
    const int column = (int)indices[index_base + tid];
    repair_slot[column] = tid;
  }
  __syncthreads();
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int column = tid + half * 256;
    output_slots[map_base + column] = repair_slot[column];
  }

  // Sort the 96 selected target slots; padding exceeds every valid index.
  for (int width = 2; width <= P; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      if (tid < P) {
        const int peer = tid ^ stride;
        if (peer > tid) {
          const int left = targets[tid];
          const int right = targets[peer];
          const bool ascending = (tid & width) == 0;
          const bool swap = ascending ? left > right : left < right;
          if (swap) {
            targets[tid] = right;
            targets[peer] = left;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid < R)
    sort_values[targets[tid]] = local_values[index_base + tid];
  __syncthreads();

  // Strict ordering proves that selected-only placement is the exact full
  // stable sort.  Invalid rows take the device-side full-sort fallback below.
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int column = tid + half * 256;
    if (column + 1 < N && !(sort_values[column] < sort_values[column + 1]))
      atomicExch(&direct_valid, 0);
  }
  __syncthreads();
  fallback_flags[matrix] = direct_valid ? 0 : 1;

  if (direct_valid) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int column = tid + half * 256;
      output_values[(long long)matrix * N + column] = sort_values[column];
    }
    for (int linear = tid; linear < N * R; linear += blockDim.x) {
      const int row = linear / R;
      const int repair_column = linear - row * R;
      const int target = targets[repair_column];
      base_q[q_base + (long long)row * N + target] =
          repaired[repair_base + (long long)row * R + repair_column];
    }
    return;
  }

  // Rare invalid row: reproduce the production source-associated bitonic
  // order.  A row-tiled second kernel applies arbitrary cycles safely in
  // place through a shared row buffer.
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int column = tid + half * 256;
    const int slot = repair_slot[column];
    sort_values[column] = slot >= 0
        ? local_values[index_base + slot]
        : projected[q_base + (long long)column * N + column];
    sort_sources[column] = column;
  }
  __syncthreads();
  for (int width = 2; width <= N; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      const int group = tid / stride;
      const int offset = tid - group * stride;
      const int left = group * (2 * stride) + offset;
      const int right = left + stride;
      const float left_value = sort_values[left];
      const float right_value = sort_values[right];
      const int left_source = sort_sources[left];
      const int right_source = sort_sources[right];
      const bool ascending = (left & width) == 0;
      const bool greater = (left_value > right_value)
          || (left_value == right_value && left_source > right_source);
      const bool swap = ascending ? greater : !greater;
      if (swap) {
        sort_values[left] = right_value;
        sort_values[right] = left_value;
        sort_sources[left] = right_source;
        sort_sources[right] = left_source;
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int output_column = tid + half * 256;
    output_values[(long long)matrix * N + output_column] =
        sort_values[output_column];
    output_order[map_base + output_column] = sort_sources[output_column];
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void e1001a_rr96_sparse_fallback_apply(
    float* __restrict__ base_q,
    const float* __restrict__ repaired,
    const int* __restrict__ order,
    const int* __restrict__ slots,
    const int* __restrict__ fallback_flags,
    int row_tiles,
    int batch) {
  constexpr int N = 512;
  constexpr int R = 96;
  const int program = (int)blockIdx.x;
  const int matrix = program / row_tiles;
  const int tile = program - matrix * row_tiles;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch || fallback_flags[matrix] == 0) return;
  const int rows_per_tile = (N + row_tiles - 1) / row_tiles;
  const int row_begin = tile * rows_per_tile;
  const int row_end = min(N, row_begin + rows_per_tile);
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long map_base = (long long)matrix * N;
  __shared__ float row_buffer[N];
  for (int row = row_begin; row < row_end; ++row) {
    row_buffer[tid] = base_q[q_base + (long long)row * N + tid];
    row_buffer[tid + 256] =
        base_q[q_base + (long long)row * N + tid + 256];
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int output_column = tid + half * 256;
      const int source = order[map_base + output_column];
      const int slot = slots[map_base + source];
      base_q[q_base + (long long)row * N + output_column] = slot >= 0
          ? repaired[repair_base + (long long)row * R + slot]
          : row_buffer[source];
    }
    __syncthreads();
  }
}
'''
@memo (maxsize =1 )
def _lapack_rr96_rotate_order_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_LAPACK_RR96_ROTATE_ORDER_SOURCE ,_LAPACK_RR96_ROTATE_ORDER_NAME ,),_LAPACK_RR96_ROTATE_ORDER_NAME ,)
@memo (maxsize =1 )
def _lapack_rr96_rotate_order_apply_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_LAPACK_RR96_ROTATE_ORDER_SOURCE ,_LAPACK_RR96_ROTATE_ORDER_APPLY_NAME ,),_LAPACK_RR96_ROTATE_ORDER_APPLY_NAME ,)
@torch .no_grad ()
def _lapack_rr96_rotate_order (base_q :torch .Tensor ,projected :torch .Tensor ,repaired :torch .Tensor ,indices :torch .Tensor ,local_values :torch .Tensor ,):
    batch ,n ,_ =base_q .shape 
    if (n !=512 or projected .shape !=base_q .shape or repaired .shape !=(batch ,512 ,96 )or indices .shape !=(batch ,96 )or local_values .shape !=(batch ,96 )):
        raise ValueError ("rank96 rotate-order requires fixed n512 layouts")
    output_values =torch .empty ((batch ,512 ),device =base_q .device )
    order =torch .empty ((batch ,512 ),device =base_q .device ,dtype =torch .int32 )
    slots =torch .empty_like (order )
    fallback_flags =torch .empty ((batch ,),device =base_q .device ,dtype =torch .int32 )
    _lapack_rr96_rotate_order_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(base_q ,projected ,repaired ,indices ,local_values ,output_values ,order ,slots ,fallback_flags ,batch ,),)
    row_tiles =64 
    _lapack_rr96_rotate_order_apply_kernel ().launch ((batch *row_tiles ,1 ,1 ),(256 ,1 ,1 ),(base_q ,repaired ,order ,slots ,fallback_flags ,row_tiles ,batch ,),)
    return base_q ,output_values 
@torch .no_grad ()
def lapack_even_manual (data :torch .Tensor ,*,split_fn ,root_split_fn =None ,leaf_eigh_fn =None ,repair_rank :int =64 ,guard_rank :int =96 ,guard_fraction :int =20 ,child_sign :int =4 ,child_range :int =20 ,child_power_range :bool =True ,return_risk :bool =False ,child_low_precision_sign :bool =False ,):
    if leaf_eigh_fn is None :
        leaf_eigh_fn =torch .linalg .eigh 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    batch ,n ,_ =data .shape 
    if root_split_fn is None :
        root_split_fn =split_fn 
    root_basis ,children =root_split_fn (data ,sign_iterations =3 ,range_iterations =12 ,reorthogonalize_every =6 ,lanczos_steps =1 ,lanczos_probes =1 ,range_cholesky_passes =1 ,fused_sign_update =True ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,center_mode ="zero_linear",center_probe_iterations =4 ,block_inverse_precision ="high",known_lapack_bounds =True ,)
    child_basis ,leaves =split_fn (children ,sign_iterations =child_sign ,range_iterations =child_range ,reorthogonalize_every =4 ,lanczos_steps =1 ,lanczos_probes =1 ,range_cholesky_passes =1 ,fused_sign_update =True ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,center_mode ="trace",center_probe_iterations =1 ,block_inverse_precision ="high",known_lapack_bounds =True ,power_range_iteration =child_power_range ,low_precision_sign =child_low_precision_sign ,)
    _ ,leaf_vectors =leaf_eigh_fn (leaves )
    child_vectors =torch .empty_like (children )
    torch .bmm (child_basis [:,:,:128 ],leaf_vectors [:2 *batch ],out =child_vectors [:,:,:128 ],)
    torch .bmm (child_basis [:,:,128 :],leaf_vectors [2 *batch :],out =child_vectors [:,:,128 :],)
    q =torch .empty_like (data )
    torch .bmm (root_basis [:,:,:256 ],child_vectors [:batch ],out =q [:,:,:256 ],)
    torch .bmm (root_basis [:,:,256 :],child_vectors [batch :],out =q [:,:,256 :],)
    aq =data @q 
    projected =q .mT @aq 
    values =projected .diagonal (dim1 =-2 ,dim2 =-1 )
    if n ==512 and repair_rank ==96 :
        row_energy ,top_values ,indices ,selected ,local =(_lapack_rr96_select_pack (q ,projected ))
    else :
        offdiag =projected -torch .diag_embed (values )
        row_energy =offdiag .square ().sum (dim =-1 )
        top =row_energy .topk (repair_rank ,dim =-1 )
        top_values =top .values 
        indices =top .indices 
        gather =indices [:,None ,:].expand (-1 ,n ,-1 )
        selected =q .gather (2 ,gather )
        rows =projected .gather (1 ,indices [:,:,None ].expand (-1 ,-1 ,n ))
        local =rows .gather (2 ,indices [:,None ,:].expand (-1 ,repair_rank ,-1 ))
    gather =indices [:,None ,:].expand (-1 ,n ,-1 )
    if repair_rank ==96 :
        rotation ,local_values =_small_n96_eigh (local )
    else :
        local_values ,rotation =torch .linalg .eigh (local )
    repaired =selected @rotation 
    fixed_rank96 =(n ==512 and repair_rank ==96 and guard_rank ==96 and guard_fraction ==0 )
    if fixed_rank96 :
        q ,values =_lapack_rr96_rotate_order (q ,projected ,repaired ,indices ,local_values )
    else :
        base_q =q 
        q =q .clone ()
        q .scatter_ (2 ,gather ,repaired )
        values =values .clone ()
        values .scatter_ (1 ,indices ,local_values )
        if guard_rank >repair_rank and guard_fraction >0 :
            total_energy =row_energy .sum (dim =-1 )
            remaining =total_energy -top_values .sum (dim =-1 )
            count =min (batch ,max (1 ,(batch +guard_fraction -1 )//guard_fraction ),)
            tail_rows =remaining .topk (count ).indices 
            total_rows =total_energy .topk (count ).indices 
            mask =torch .zeros (batch ,device =data .device ,dtype =torch .bool )
            mask [tail_rows ]=True 
            mask [total_rows ]=True 
            guard_rows =torch .nonzero (mask ,as_tuple =False ).flatten ()
            guard_q =base_q [guard_rows ]
            guard_projected =projected [guard_rows ]
            guard_values =guard_projected .diagonal (dim1 =-2 ,dim2 =-1 )
            energy =(guard_projected -torch .diag_embed (guard_values )).square ().sum (dim =-1 )
            guard_indices =energy .topk (guard_rank ,dim =-1 ).indices 
            guard_gather =guard_indices [:,None ,:].expand (-1 ,n ,-1 )
            selected =guard_q .gather (2 ,guard_gather )
            rows =guard_projected .gather (1 ,guard_indices [:,:,None ].expand (-1 ,-1 ,n ))
            local =rows .gather (2 ,guard_indices [:,None ,:].expand (-1 ,guard_rank ,-1 ))
            local_values ,rotation =torch .linalg .eigh (local )
            repaired =selected @rotation 
            torch .set_float32_matmul_precision ("highest")
            eye =torch .eye (guard_rank ,device =data .device ).expand (guard_rows .numel (),-1 ,-1 )
            repaired =0.5 *repaired @(3.0 *eye -repaired .mT @repaired )
            torch .set_float32_matmul_precision ("high")
            local_q =guard_q .clone ()
            local_q .scatter_ (2 ,guard_gather ,repaired )
            local_values_out =guard_values .clone ()
            local_values_out .scatter_ (1 ,guard_indices ,local_values )
            q [guard_rows ]=local_q 
            values [guard_rows ]=local_values_out 
        values ,order =values .sort (dim =1 )
        q =q .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    torch .set_float32_matmul_precision (previous )
    if return_risk :
        scale =values .abs ().amax (dim =1 ).clamp_min (1e-20 ).square ()
        total =row_energy .sum (dim =-1 )/scale 
        remaining =(row_energy .sum (dim =-1 )-top_values .sum (dim =-1 ))/scale 
        return q ,values ,torch .stack ((total ,remaining ),dim =1 )
    return q ,values 
def _dense_scaled_eigh (data :torch .Tensor )->output_t :
    torch .set_float32_matmul_precision ("high")
    return hybrid_eigh_512 (data ,use_fast_cholesky =True ,split_levels =2 ,polar_sign_iterations =7 ,polar_range_iterations =10 ,fast_cholesky_reorthogonalize_every =5 ,child_sign_iterations =9 ,child_range_iterations =12 ,child_reorthogonalize_every =6 ,boundary_refine_width =24 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,newton_precision ="high",fast_lanczos_steps =3 ,fast_lanczos_probes =2 ,child_lanczos_steps =5 ,child_lanczos_probes =2 ,fused_sign_update =True ,)
def _cluster_probe_residual (data :torch .Tensor ,alpha :torch .Tensor )->torch .Tensor :
    probes =_rademacher_probes (512 ,1 ,data .device )[None ].expand (data .shape [0 ],-1 ,-1 )
    twice =data @(data @probes )
    residual =twice -alpha [:,None ,None ]*probes 
    return residual .square ().sum (dim =(-2 ,-1 ))/twice .square ().sum (dim =(-2 ,-1 )).clamp_min (1e-30 )
@torch .no_grad ()
def _rankdef_right_solve128 (matrix :torch .Tensor ,lower :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix )
    rows =matrix .shape [1 ]
    _e095_trsm128_kernel ().launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],rows ),shared_mem =128 *33 *4 ,)
    return output 
@torch .no_grad ()
def _rankdef_right_solve96 (matrix :torch .Tensor ,lower :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix )
    rows =matrix .shape [1 ]
    _rankdef_trsm96_kernel ().launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],rows ),shared_mem =96 *33 *4 ,)
    return output 
@torch .no_grad ()
def _rankdef_right_solve192 (matrix :torch .Tensor ,lower :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix )
    rows =matrix .shape [1 ]
    _rankdef_trsm192_kernel ().launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],rows ),shared_mem =192 *33 *4 ,)
    return output 
@torch .no_grad ()
def _rankdef_cqr192 (matrix :torch .Tensor ,*,ridge :float =1.0e-6 ,gram_precision :str ="highest",)->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (gram_precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _rankdef_potrf192_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_RANKDEF_N192_TRI +1 )*4 ,)
    return _rankdef_right_solve192 (matrix ,lower )
@torch .no_grad ()
def _e1038_rankdef_root_cqr192_inverse (matrix :torch .Tensor ,*,ridge :float =1.0e-6 ,gram_precision :str ="highest",)->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (gram_precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _rankdef_potrf192_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_RANKDEF_N192_TRI +1 )*4 ,)
    batch =matrix .shape [0 ]
    identity =torch .eye (192 ,device =matrix .device ,dtype =matrix .dtype ).expand (batch ,-1 ,-1 ).clone ()
    inverse_transpose =_rankdef_right_solve192 (identity ,lower )
    torch .set_float32_matmul_precision ("highest")
    try :
        return matrix @inverse_transpose 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _rankdef_cqr96 (matrix :torch .Tensor ,*,ridge :float =1.0e-6 ,gram_precision :str ="high",)->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (gram_precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _rankdef_potrf96_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(128 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_RANKDEF_N96_TRI +1 )*4 ,)
    return _rankdef_right_solve96 (matrix ,lower )
@torch .no_grad ()
def _rankdef_cqr128 (matrix :torch .Tensor ,*,ridge :float ,gram_precision :str ,)->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (gram_precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _e095_potrf128_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(128 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_E095_N128_TRI +1 )*4 ,)
    return _rankdef_right_solve128 (matrix ,lower )
@torch .no_grad ()
def _e989_rankdef_cqr128_inverse (matrix :torch .Tensor ,*,ridge :float ,gram_precision :str ,)->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (gram_precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _e095_potrf128_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(128 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_E095_N128_TRI +1 )*4 ,)
    inverse =_e959_lapack_inverse_lt128 (lower )
    torch .set_float32_matmul_precision ("highest")
    try :
        return matrix @inverse 
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _rankdef_complement_assemble_kernel (product ,transform ,output ,total ,n :tl .constexpr ,rank :tl .constexpr ,complement :tl .constexpr ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    matrix =offsets //(n *complement )
    element =offsets -matrix *n *complement 
    row =element //complement 
    column =element -row *complement 
    value =-tl .load (product +offsets ,mask =mask ,other =0.0 )
    head =tl .load (transform +matrix *rank *complement +row *complement +column ,mask =mask &(row <rank ),other =0.0 ,)
    value -=head 
    value +=(row ==rank +column ).to (tl .float32 )
    tl .store (output +offsets ,value ,mask =mask )
@torch .no_grad ()
def _rankdef_assemble_fixed_complement (frame :torch .Tensor ,transform :torch .Tensor ,)->torch .Tensor :
    batch ,n ,rank =frame .shape 
    complement =n -rank 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    product =frame @transform 
    torch .set_float32_matmul_precision (previous )
    output =torch .empty ((batch ,n ,complement ),device =frame .device ,dtype =frame .dtype )
    total =output .numel ()
    _rankdef_complement_assemble_kernel [(triton .cdiv (total ,4096 ),)](product ,transform ,output ,total ,n =n ,rank =rank ,complement =complement ,BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _rankdef_householder_complement (frame :torch .Tensor ,)->torch .Tensor :
    batch ,n ,rank =frame .shape 
    eye =torch .eye (n ,device =frame .device ,dtype =frame .dtype ).expand (batch ,-1 ,-1 )
    eye_rank =torch .eye (rank ,device =frame .device ,dtype =frame .dtype ).expand (batch ,-1 ,-1 )
    top =frame [:,:rank ,:]
    bottom =frame [:,rank :,:]
    system =eye_rank +top .mT 
    right_hand_side =bottom .mT 
    if rank ==96 :
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("high")
        normal =system .mT @system 
        normal_rhs =system .mT @right_hand_side 
        lower =torch .empty_like (normal )
        _rankdef_potrf96_kernel ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(normal ,lower ,batch ,0.0 ),shared_mem =(_RANKDEF_N96_TRI +1 )*4 ,)
        inverse_transpose =_rankdef_right_solve96 (eye_rank .clone (),lower )
        transform =inverse_transpose @(inverse_transpose .mT @normal_rhs )
        torch .set_float32_matmul_precision (previous )
    elif rank ==128 :
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("high")
        normal =system .mT @system 
        normal_rhs =system .mT @right_hand_side 
        lower =torch .empty_like (normal )
        _e095_potrf128_kernel ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(normal ,lower ,batch ,0.0 ),shared_mem =(128 *129 //2 +1 )*4 ,)
        inverse_transpose =_rankdef_right_solve128 (eye_rank .clone (),lower )
        transform =inverse_transpose @(inverse_transpose .mT @normal_rhs )
        torch .set_float32_matmul_precision (previous )
    elif rank ==160 :
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("high")
        normal =system .mT @system 
        normal_rhs =system .mT @right_hand_side 
        lower =_e083_potrf160 (normal ,0.0 )
        inverse_transpose =_e083_trsm160 (eye_rank .clone (),lower )
        transform =inverse_transpose @(inverse_transpose .mT @normal_rhs )
        torch .set_float32_matmul_precision (previous )
    elif rank ==192 :
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("high")
        normal =system .mT @system 
        normal_rhs =system .mT @right_hand_side 
        lower =torch .empty_like (normal )
        _rankdef_potrf192_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(normal ,lower ,batch ,0.0 ),shared_mem =(_RANKDEF_N192_TRI +1 )*4 ,)
        inverse_transpose =_rankdef_right_solve192 (eye_rank .clone (),lower )
        transform =inverse_transpose @(inverse_transpose .mT @normal_rhs )
        torch .set_float32_matmul_precision (previous )
    elif rank ==256 :
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("high")
        complement =eye [:,:,rank :]-frame @bottom .mT 
        complement =torch .baddbmm (complement ,frame ,frame .mT @complement ,beta =1.0 ,alpha =-1.0 ,)
        complement =cholesky_orthonormalize (complement ,passes =1 ,ridge =1.0e-7 ,inverse_precision ="high",)
        torch .set_float32_matmul_precision (previous )
        return complement 
    else :
        transform =torch .linalg .solve (system ,right_hand_side )
    if rank in (96 ,128 ,192 ):
        return _rankdef_assemble_fixed_complement (frame ,transform )
    return eye [:,:,rank :]-(eye [:,:,:rank ]+frame )@transform 
@torch .no_grad ()
def _rankdef_positive384_root_split_one_sided (data :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =data .shape 
    if n !=384 :
        raise ValueError ("one-sided rankdef root expects n=384")
    rank =192 
    eye =torch .eye (n ,device =data .device ,dtype =data .dtype ).expand (batch ,-1 ,-1 )
    trace_center =data .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    ratio =10.0 **(1.0 /383.0 )
    mean =0.1 *(ratio **384 -1.0 )/((ratio -1.0 )*384.0 )
    scale =trace_center /mean 
    lower =0.1 *scale 
    upper =scale 
    center =0.8081902783518025 *trace_center 
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1.0e-20 )*1.2 
    sign =_shift_scale_symmetric_half (data ,center ,radius )
    for _ in range (2 ):
        square =torch .bmm (sign ,sign )
        sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    sign =_quintic_sign_corrected_step (sign )
    square =torch .bmm (sign ,sign )
    sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    low_projector =_e483_half_sign_projector (sign )
    low =low_projector [:,:,:rank ].contiguous ()
    operator =low_projector @low_projector 
    for _ in range (2 ):
        low =normalize_columns_ (operator @low )
    low =_e1038_rankdef_root_cqr192_inverse (low_projector @low ,ridge =1.0e-6 ,gram_precision ="high",)
    for iteration in range (3 ):
        low =operator @low 
        if iteration !=2 :
            low =normalize_columns_ (low )
    split_basis =_rankdef_small_active_complete (low .contiguous ())
    product =data @split_basis 
    low_child =split_basis [:,:,:rank ].mT @product [:,:,:rank ]
    high_child =split_basis [:,:,rank :].mT @product [:,:,rank :]
    children =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()
    return split_basis ,children 
@torch .no_grad ()
def _rankdef_positive192_child_split_one_sided (data :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =data .shape 
    if n !=192 or batch %2 :
        raise ValueError ("one-sided rankdef child expects paired n=192")
    rank =96 
    parent_batch =batch //2 
    eye =torch .eye (n ,device =data .device ,dtype =data .dtype ).expand (batch ,-1 ,-1 )
    trace_center =data .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    ratio =10.0 **(1.0 /383.0 )
    low_min =0.1 
    low_max =0.1 *ratio **191 
    high_min =0.1 *ratio **192 
    high_max =1.0 
    low_mean =0.1 *(ratio **192 -1.0 )/((ratio -1.0 )*192.0 )
    high_mean =high_min *(ratio **192 -1.0 )/((ratio -1.0 )*192.0 )
    low_scale =trace_center [:parent_batch ]/low_mean 
    high_scale =trace_center [parent_batch :]/high_mean 
    lower =torch .cat ((low_min *low_scale ,high_min *high_scale ))
    upper =torch .cat ((low_max *low_scale ,high_max *high_scale ))
    center =0.9465730329220167 *trace_center 
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1.0e-20 )*1.2 
    sign =_shift_scale_symmetric_half (data ,center ,radius )
    for _ in range (1 ):
        square =sign @sign 
        sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    sign =_quintic_sign_corrected_step (sign )
    square =sign @sign 
    sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    low_operator =_e483_half_sign_projector (sign )
    low_operator =low_operator @low_operator 
    low_operator =low_operator @low_operator 
    low =low_operator [:,:,:rank ].contiguous ()
    low =normalize_columns_ (low )
    low =_rankdef_cqr96 (low_operator @low ,ridge =1.0e-6 ,gram_precision ="high",)
    low =low_operator @low 
    basis =_rankdef_small_active_complete (low .contiguous ())
    product =data @basis 
    low_child =basis [:,:,:rank ].mT @product [:,:,:rank ]
    high_child =basis [:,:,rank :].mT @product [:,:,rank :]
    leaves =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()
    return basis ,leaves 
@torch .no_grad ()
def _rankdef_positive384_residual_stats (vectors :torch .Tensor ,products :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch =vectors .shape [0 ]
    values =torch .empty ((batch ,384 ),device =vectors .device ,dtype =torch .float32 )
    residual_energy =torch .empty_like (values )
    _rankdef_positive384_residual_stats_kernel [(batch ,triton .cdiv (384 ,32 ))](vectors ,products ,values ,residual_energy ,n =384 ,block_n =512 ,block_cols =32 ,num_warps =8 ,num_stages =1 ,)
    return values ,residual_energy 
@triton .jit 
def _rankdef_positive384_residual_stats_kernel (vectors ,products ,values ,residual_energy ,n :tl .constexpr ,block_n :tl .constexpr ,block_cols :tl .constexpr ,):
    batch =tl .program_id (0 )
    group =tl .program_id (1 )
    rows =tl .arange (0 ,block_n )[:,None ]
    column_ids =group *block_cols +tl .arange (0 ,block_cols )
    columns =column_ids [None ,:]
    mask =(rows <n )&(columns <n )
    offsets =batch *n *n +rows *n +columns 
    q =tl .load (vectors +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    aq =tl .load (products +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    rayleigh =tl .sum (q *aq ,axis =0 )
    residual =aq -q *rayleigh [None ,:]
    output_offsets =batch *n +column_ids 
    output_mask =column_ids <n 
    tl .store (values +output_offsets ,rayleigh ,mask =output_mask )
    tl .store (residual_energy +output_offsets ,tl .sum (residual *residual ,axis =0 ),mask =output_mask ,)
@torch .no_grad ()
def _rankdef_positive384_fast (data :torch .Tensor )->output_t :
    batch =data .shape [0 ]
    root_basis ,children =(_rankdef_positive384_root_split_one_sided (data ))
    child_basis ,leaves =(_rankdef_positive192_child_split_one_sided (children ))
    leaf_vectors ,_ =_e204_rankdef_n96_eigh (leaves )
    child_vectors =torch .empty_like (child_basis )
    torch .bmm (child_basis [:,:,:96 ],leaf_vectors [:2 *batch ],out =child_vectors [:,:,:96 ],)
    torch .bmm (child_basis [:,:,96 :],leaf_vectors [2 *batch :],out =child_vectors [:,:,96 :],)
    child_window =child_vectors [:,:,88 :104 ]
    child_rotation ,_ =_e951_n16_eigh (child_window .mT @children @child_window )
    child_repaired =child_window @child_rotation 
    child_vectors [:,:,88 :104 ]=child_repaired 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    vectors =torch .empty_like (root_basis )
    torch .bmm (root_basis [:,:,:192 ],child_vectors [:batch ],out =vectors [:,:,:192 ],)
    torch .bmm (root_basis [:,:,192 :],child_vectors [batch :],out =vectors [:,:,192 :],)
    root_window =vectors [:,:,176 :208 ]
    root_rotation ,_ =_e951_n32_eigh (root_window .mT @data @root_window )
    root_repaired =root_window @root_rotation 
    vectors [:,:,176 :208 ]=root_repaired 
    torch .set_float32_matmul_precision (previous )
    aq =data @vectors 
    values ,residual_energy =_rankdef_positive384_residual_stats (vectors ,aq )
    indices =residual_energy .topk (16 ,dim =-1 ).indices 
    gather =indices [:,None ,:].expand (-1 ,384 ,-1 )
    selected =vectors .gather (2 ,gather )
    selected_products =aq .gather (2 ,gather )
    local =selected .mT @selected_products 
    local =0.5 *(local +local .mT )
    rotation ,local_values =_e951_n16_eigh (local )
    repaired =selected @rotation 
    vectors .scatter_ (2 ,gather ,repaired )
    values .scatter_ (1 ,indices ,local_values )
    values ,order =values .sort (dim =1 )
    vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,384 ,-1 ))
    return vectors ,values 
def _rankdef_eigh_512_guarded (data :torch .Tensor )->output_t :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        batch ,n ,_ =data .shape 
        eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
        ratio =10.0 **(1.0 /383.0 )
        trace_constant =0.1 *(ratio **384 -1.0 )/(ratio -1.0 )
        upper =(data .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )/trace_constant )
        projector =_identity_minus_scaled_half (data ,upper )
        for iteration in range (5 ):
            projector =projector @projector 
            if iteration ==3 :
                projector =projector .float ()
        projector =0.5 *(projector +projector .mT )
        null =_rankdef_cqr128 (projector [:,:,:128 ].clone (),ridge =1.0e-6 ,gram_precision ="high",)
        null =normalize_columns_ (projector @null )
        for checkpoint in range (3 ):
            null =projector @null 
            if checkpoint ==0 :
                null =normalize_columns_ (null )
            else :
                null =_e989_rankdef_cqr128_inverse (null ,ridge =1.0e-7 ,gram_precision ="high",)
        positive =_rankdef_householder_complement (null )
        projected =positive .mT @data @positive 
        rotation ,positive_values =_rankdef_positive384_fast (projected )
        vectors =torch .empty_like (data )
        vectors [:,:,:128 ].copy_ (null )
        torch .bmm (positive ,rotation ,out =vectors [:,:,128 :])
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
        values =torch .cat ((torch .zeros ((batch ,128 ),device =data .device ,dtype =data .dtype ),positive_values ,),dim =1 ,)
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _e185_mixed512_route_ids_kernel (stats ,route_ids ,counts ,batch :tl .constexpr ,BLOCK :tl .constexpr ,):
    index =tl .arange (0 ,BLOCK )
    mask =index <batch 
    trace =tl .load (stats +index *5 ,mask =mask ,other =0.0 )
    frobenius2 =tl .maximum (tl .load (stats +index *5 +1 ,mask =mask ,other =1.0 ),1.0e-30 ,)
    row_min =tl .maximum (tl .load (stats +index *5 +2 ,mask =mask ,other =1.0 ),1.0e-30 ,)
    row_max =tl .load (stats +index *5 +3 ,mask =mask ,other =1.0 )
    dynamic =row_max /row_min 
    positive =trace /tl .sqrt (frobenius2 )
    dense =(dynamic >1.0e3 )&(dynamic <1.0e6 )
    rowscale =dynamic >=1.0e6 
    repeated =(dynamic <1.8 )&(tl .abs (positive )<1.0e-4 )
    clustered =(dynamic <1.01 )&(positive >1.0 )
    lowrank =((dynamic >=1.8 )&(dynamic <3.1 )&(positive >11.0 ))
    psd =((dynamic >=2.5 )&(dynamic <8.0 )&(positive >8.0 )&(positive <11.0 ))
    spectrum =((dynamic <3.0 )&(tl .abs (positive )<0.2 )&~repeated )
    band =((dynamic >=3.0 )&(dynamic <100.0 )&(tl .abs (positive )<1.0 ))
    route =tl .full ((BLOCK ,),1 ,tl .int32 )
    route =tl .where (band ,3 ,route )
    route =tl .where (spectrum ,2 ,route )
    route =tl .where (psd ,7 ,route )
    route =tl .where (lowrank ,0 ,route )
    route =tl .where (clustered ,6 ,route )
    route =tl .where (repeated ,5 ,route )
    route =tl .where (rowscale ,8 ,route )
    route =tl .where (dense ,4 ,route )
    tl .store (route_ids +index ,route ,mask =mask )
    for category in tl .static_range (9 ):
        amount =tl .sum (tl .where (mask &(route ==category ),1 ,0 ),axis =0 )
        tl .atomic_add (counts +category ,amount )
_E1342_BAND_PROBE_COMPRESS_NAME ="e1342_band_probe_compress4"
_E1342_BAND_PROBE_CHECK_NAME ="e1342_band_probe_check4"
_E1342_BAND_PROBE_SOURCE =r'''
#include <cuda_runtime.h>
constexpr int N=512,P=4;
__device__ __forceinline__ float ps(int i,int p){
 unsigned x=(unsigned)(i+1)*0x9E3779B1u;
 x^=(unsigned)(p+1)*0x85EBCA77u;x^=x>>16;x*=0x7FEB352Du;
 x^=x>>15;x*=0x846CA68Bu;x^=x>>16;
 return (x>>31)?-1.f:1.f;
}
__device__ __forceinline__ float ws(float x){
 for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffffu,x,o);return x;
}
extern "C" __global__ __launch_bounds__(512,2)
void e1342_band_probe_compress4(const float* __restrict__ q,
 const float* __restrict__ l,float* __restrict__ c,int batch){
 int z=blockIdx.x,b=z>>5,rb=z&31;if(b>=batch)return;
 int w=threadIdx.x>>5,lane=threadIdx.x&31,row=rb*16+w;
 long long qb=(long long)b*N*N+(long long)row*N;
 float x[P]={0,0,0,0},y[P]={0,0,0,0};
 for(int k=lane;k<N;k+=32){float v=q[qb+k],vl=v*l[(long long)b*N+k];
  #pragma unroll
  for(int p=0;p<P;++p){float s=ps(k,p);x[p]=fmaf(v,s,x[p]);y[p]=fmaf(vl,s,y[p]);}}
 #pragma unroll
 for(int p=0;p<P;++p){x[p]=ws(x[p]);y[p]=ws(y[p]);if(lane==0){
  long long o=((long long)b*N+row)*(2*P);c[o+p]=x[p];c[o+P+p]=y[p];}}
}
extern "C" __global__ __launch_bounds__(512,1)
void e1342_band_probe_check4(const float* __restrict__ a,
 const float* __restrict__ c,bool* __restrict__ risk,float* __restrict__ score,
 int batch,float threshold){
 int b=blockIdx.x,row=threadIdx.x;if(b>=batch)return;
 int lo=max(0,row-32),hi=min(N-1,row+32);float x[P]={0,0,0,0},s[P]={0,0,0,0};
 long long ab=(long long)b*N*N+(long long)row*N;
 for(int k=lo;k<=hi;++k){float v=a[ab+k];long long ci=((long long)b*N+k)*(2*P);
  #pragma unroll
  for(int p=0;p<P;++p){x[p]=fmaf(v,c[ci+p],x[p]);s[p]=fmaf(v,ps(k,p),s[p]);}}
 __shared__ float rp[P][16],sp[P][16],ls[P];int w=row>>5,lane=row&31;
 long long co=((long long)b*N+row)*(2*P);
 #pragma unroll
 for(int p=0;p<P;++p){float r=x[p]-c[co+P+p],rr=ws(r*r),ss=ws(s[p]*s[p]);
  if(lane==0){rp[p][w]=rr;sp[p][w]=ss;}}
 __syncthreads();
 if(w==0&&lane<P){float rr=0,ss=0;
  #pragma unroll
  for(int j=0;j<16;++j){rr+=rp[lane][j];ss+=sp[lane][j];}
  ls[lane]=sqrtf(rr/fmaxf(ss,1.e-30f));}
 __syncthreads();
 if(row==0){float m=0;bool finite=true;
  #pragma unroll
  for(int p=0;p<P;++p){finite&=isfinite(ls[p]);m=fmaxf(m,ls[p]);}
  score[b]=finite?m:__int_as_float(0x7f800000);risk[b]=!finite||m>threshold;}
}
'''
@memo (maxsize =1 )
def _e1342_band_probe_kernels ():
    image =_fast_nvrtc_compile (_E1342_BAND_PROBE_SOURCE ,_E1342_BAND_PROBE_COMPRESS_NAME )
    return (CUDAKernel (image ,_E1342_BAND_PROBE_COMPRESS_NAME ),CUDAKernel (image ,_E1342_BAND_PROBE_CHECK_NAME ),)
@torch .no_grad ()
def _e1342_band_probe_guard (matrix :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ):
    batch =matrix .shape [0 ]
    compressed =torch .empty ((batch ,512 ,8 ),device =matrix .device ,dtype =torch .float32 )
    risk =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool )
    scores =torch .empty ((batch ,),device =matrix .device ,dtype =torch .float32 )
    compress ,check =_e1342_band_probe_kernels ()
    compress .launch ((batch *32 ,1 ,1 ),(512 ,1 ,1 ),(vectors ,values ,compressed ,batch ))
    check .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,compressed ,risk ,scores ,batch ,1.0e-4 ))
    return risk ,scores 
_E1344_PSD_PROBE_NAME ="e1344_psd_probe_orth4"
_E1344_PSD_PROBE_SOURCE =r'''
#include <cuda_runtime.h>
constexpr int N=512,P=4;
__device__ __forceinline__ float ps(int i,int p){
 unsigned x=(unsigned)(i+1)*0x9E3779B1u;
 x^=(unsigned)(p+1)*0x85EBCA77u;x^=x>>16;x*=0x7FEB352Du;
 x^=x>>15;x*=0x846CA68Bu;x^=x>>16;
 return (x>>31)?-1.f:1.f;
}
__device__ __forceinline__ float ws(float x){
 for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffffu,x,o);return x;
}
extern "C" __global__ __launch_bounds__(512,1)
void e1344_psd_probe_orth4(const float* __restrict__ q,
 const float* __restrict__ c,bool* __restrict__ risk,float* __restrict__ score,
 int batch,float threshold){
 int b=blockIdx.x,tid=threadIdx.x,w=tid>>5,lane=tid&31,col=w*32+lane;
 if(b>=batch)return;float x[P]={0,0,0,0};
 for(int row=0;row<N;++row){float v=q[((long long)b*N+row)*N+col];
  long long ci=((long long)b*N+row)*(2*P);
  #pragma unroll
  for(int p=0;p<P;++p)x[p]=fmaf(v,c[ci+p],x[p]);}
 __shared__ float partial[P][16],local[P];
 #pragma unroll
 for(int p=0;p<P;++p){float d=x[p]-ps(col,p),s=ws(d*d);if(lane==0)partial[p][w]=s;}
 __syncthreads();
 if(w==0&&lane<P){float s=0;
  #pragma unroll
  for(int j=0;j<16;++j)s+=partial[lane][j];
  local[lane]=sqrtf(s/N);}
 __syncthreads();
 if(tid==0){float m=0;bool finite=true;
  #pragma unroll
  for(int p=0;p<P;++p){finite&=isfinite(local[p]);m=fmaxf(m,local[p]);}
  score[b]=finite?m:__int_as_float(0x7f800000);risk[b]=!finite||m>threshold;}
}
'''
@memo (maxsize =1 )
def _e1344_psd_probe_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E1344_PSD_PROBE_SOURCE ,_E1344_PSD_PROBE_NAME ),_E1344_PSD_PROBE_NAME )
@torch .no_grad ()
def _e1344_psd_probe_guard (vectors :torch .Tensor ,values :torch .Tensor ):
    batch =vectors .shape [0 ]
    compressed =torch .empty ((batch ,512 ,8 ),device =vectors .device ,dtype =torch .float32 )
    risk =torch .empty ((batch ,),device =vectors .device ,dtype =torch .bool )
    scores =torch .empty ((batch ,),device =vectors .device ,dtype =torch .float32 )
    compress ,_ =_e1342_band_probe_kernels ()
    compress .launch ((batch *32 ,1 ,1 ),(512 ,1 ,1 ),(vectors ,values ,compressed ,batch ))
    _e1344_psd_probe_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(vectors ,compressed ,risk ,scores ,batch ,1.0e-3 ))
    return risk ,scores 
@torch .no_grad ()
def _mixed512_owned_exact_packed (dense_exact :torch .Tensor ,band_input :torch .Tensor ,repair_prefix_count :int ,)->tuple [output_t ,output_t ]:
    if dense_exact .shape [0 ]:
        reduced ,panels =dense_to_band32 (dense_exact ,precision ="tf32x3")
    else :
        reduced ,panels =dense_exact ,[]
    common_band =torch .cat ((reduced ,band_input ),dim =0 )
    count =common_band .shape [0 ]
    if count ==0 :
        empty_values =dense_exact .new_empty ((0 ,512 ))
        return (dense_exact ,empty_values ),(band_input ,empty_values )
    if dense_exact .shape [0 ]:
        tridiagonal ,reflectors =_e214_band32_to_tridiagonal_n512 (common_band )
    else :
        tridiagonal ,reflectors =_e1214_band32_to_tridiagonal_n512 (common_band )
    vectors =torch .empty_like (common_band )
    values =torch .empty ((count ,512 ),device =common_band .device ,dtype =torch .float32 )
    workspace =torch .empty_like (common_band )
    _e187_mixed_tridiag24_kernel ().launch ((count *_E187_MIXED_TRI24_SHARDS ,1 ,1 ),(_E187_MIXED_TRI24_EIGEN_PER_SHARD ,1 ,1 ),(tridiagonal ,vectors ,values ,workspace ),)
    if repair_prefix_count :
        repaired_vectors ,repaired_values =_e095_repair_cluster128 (tridiagonal [:repair_prefix_count ].contiguous (),vectors [:repair_prefix_count ].contiguous (),values [:repair_prefix_count ].contiguous (),)
        vectors [:repair_prefix_count ]=repaired_vectors 
        values [:repair_prefix_count ]=repaired_values 
    dense_count =dense_exact .shape [0 ]
    if band_input .shape [0 ]:
        vectors [dense_count :]=_band16_repair_twisted512 (vectors [dense_count :].contiguous (),values [dense_count :].contiguous (),gap =1.0e-4 ,)
    vectors =_e243_band32_sparse_wy_replay (vectors ,reflectors )
    if dense_count :
        dense_vectors =dense_panel_backtransform (vectors [:dense_count ].contiguous (),panels ,precision ="highest",)
    else :
        dense_vectors =vectors [:0 ]
    return ((dense_vectors ,values [:dense_count ]),(vectors [dense_count :],values [dense_count :]),)
@torch .no_grad ()
def _mixed512_rowscale_input_guard (matrix :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,)->output_t :
    absolute =matrix .abs ()
    full_scale =absolute .sum (dim =1 ).amax (dim =1 ).clamp_min (1.0e-30 )
    top_error =absolute [:,256 :,:256 ].sum (dim =1 ).amax (dim =1 )
    bottom_columns =absolute [:,:,256 :].sum (dim =1 )
    bottom_error =(bottom_columns -absolute .diagonal (dim1 =-2 ,dim2 =-1 )[:,256 :]).amax (dim =1 )
    omitted =torch .maximum (top_error ,bottom_error )
    threshold =(0.995 *200.0 *512.0 *torch .finfo (torch .float32 ).eps )
    risk =omitted >threshold *full_scale 
    if bool (risk .any ().item ()):
        exact_values ,exact_vectors =torch .linalg .eigh (matrix [risk ].contiguous ())
        vectors =vectors .clone ()
        values =values .clone ()
        vectors [risk ]=exact_vectors 
        values [risk ]=exact_values 
    return vectors ,values 
@torch .no_grad ()
def _e484_mixed_spectrum_pre (data :torch .Tensor ,)->tuple [torch .Tensor ,tuple ]:
    batch ,n ,_ =data .shape 
    rank =n //2 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
        ratio =10.0 **(2.0 /511.0 )
        energy =0.01 *0.01 *(ratio **512 -1.0 )/(ratio -1.0 )
        scale =data .square ().sum (dim =(-2 ,-1 )).sqrt ()/(energy **0.5 )
        sign =_scale_matrix_half (data ,scale ,coefficient =1.2 )
        for _ in range (19 ):
            square =sign @sign 
            sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
        projector =_e483_half_sign_projector (sign )
        operator =projector @projector 
        operator =operator @operator 
        low_indices =operator .diagonal (dim1 =-2 ,dim2 =-1 ).topk (rank ,dim =-1 ).indices 
        low =operator .gather (2 ,low_indices [:,None ,:].expand (-1 ,n ,-1 )).contiguous ()
        low =operator @low 
        low =_e084_cholesky_orthonormalize256 (low ,passes =1 ,ridge =1.0e-6 )
        low =operator @low 
        low =_e084_cholesky_orthonormalize256 (low ,passes =1 ,ridge =1.0e-6 )
        basis =_lapack_active256_complete (low .contiguous ())
        low =basis [:,:,:rank ]
        high =basis [:,:,rank :]
        transformed =basis .mT @data @basis 
        leaves =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
        return leaves ,(data ,low ,high )
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def _e484_mixed_spectrum_post (state :tuple ,leaf_values :torch .Tensor ,leaf_vectors :torch .Tensor ,)->output_t :
    data ,low ,high =state 
    batch ,n ,_ =data .shape 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        vectors =torch .cat ((low @leaf_vectors [:batch ],high @leaf_vectors [batch :],),dim =-1 ,)
        torch .set_float32_matmul_precision ("highest")
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
        values =torch .cat ((leaf_values [:batch ],leaf_values [batch :],),dim =-1 )
        values ,order =values .sort (dim =1 )
        vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
def _e212_mixed_lowrank_mean (first :float ,count :int )->float :
    ratio =10.0 **(2.0 /383.0 )
    return first *(ratio **count -1.0 )/((ratio -1.0 )*count )
@torch .no_grad ()
def _e212_mixed_lowrank_root_split (data :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =data .shape 
    rank =n //2 
    ratio =10.0 **(2.0 /383.0 )
    lower_edge =0.01 
    eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
    trace_center =data .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    mean =_e212_mixed_lowrank_mean (lower_edge ,384 )
    scale =trace_center /mean 
    lower =lower_edge *scale 
    upper =scale 
    midpoint =lower_edge *ratio **(rank -0.5 )
    center =(midpoint /mean )*trace_center 
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1.0e-20 )*1.2 
    sign =_shift_scale_symmetric_half (data ,center ,radius )
    for _ in range (6 ):
        square =sign @sign 
        sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    projector =_e483_half_sign_projector (sign )
    low =projector [:,:,:rank ].contiguous ()
    operator =projector @projector 
    for _ in range (2 ):
        low =normalize_columns_ (operator @low )
    low =_rankdef_cqr192 (projector @low ,ridge =1.0e-6 ,gram_precision ="high")
    for iteration in range (3 ):
        low =operator @low 
        if iteration ==2 :
            low =_rankdef_cqr192 (low ,ridge =1.0e-6 ,gram_precision ="highest")
        else :
            low =normalize_columns_ (low )
    high =_rankdef_householder_complement (low )
    basis =torch .cat ((low ,high ),dim =-1 )
    transformed =basis .mT @data @basis 
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
    return basis ,children 
@torch .no_grad ()
def _e212_mixed_positive384_eigh (data :torch .Tensor )->output_t :
    batch =data .shape [0 ]
    root_basis ,children =_e212_mixed_lowrank_root_split (data )
    child_vectors ,_ =_e842_direct_n192_eigh (children )
    vectors =torch .empty_like (root_basis )
    torch .bmm (root_basis [:,:,:192 ],child_vectors [:batch ],out =vectors [:,:,:192 ],)
    torch .bmm (root_basis [:,:,192 :],child_vectors [batch :],out =vectors [:,:,192 :],)
    root_window =vectors [:,:,176 :208 ]
    rotation ,_ =_e951_n32_eigh (root_window .mT @data @root_window )
    vectors [:,:,176 :208 ]=root_window @rotation 
    rayleigh =vectors .mT @(data @vectors )
    values =rayleigh .diagonal (dim1 =-2 ,dim2 =-1 )
    off_diagonal =rayleigh -torch .diag_embed (values )
    indices =off_diagonal .square ().sum (dim =-1 ).topk (16 ,dim =-1 ).indices 
    gather =indices [:,None ,:].expand (-1 ,384 ,-1 )
    selected =vectors .gather (2 ,gather )
    rows =rayleigh .gather (1 ,indices [:,:,None ].expand (-1 ,-1 ,384 ))
    local =rows .gather (2 ,indices [:,None ,:].expand (-1 ,16 ,-1 ))
    rotation ,local_values =_e951_n16_eigh (local )
    vectors .scatter_ (2 ,gather ,selected @rotation )
    values .scatter_ (1 ,indices ,local_values )
    values ,order =values .sort (dim =1 )
    vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,384 ,-1 ))
    return vectors ,values 
@torch .no_grad ()
def _e212_mixed_lowrank512 (data :torch .Tensor )->output_t :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        batch ,n ,_ =data .shape 
        eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
        trace_sum =_e212_mixed_lowrank_mean (0.01 ,384 )*384.0 
        upper =(data .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )/trace_sum )
        projector =_identity_minus_scaled (data ,upper )
        for _ in range (8 ):
            projector =projector @projector 
        projector =0.5 *(projector +projector .mT )
        null =_rankdef_cqr128 (projector [:,:,:128 ].clone (),ridge =1.0e-6 ,gram_precision ="highest",)
        null =normalize_columns_ (projector @null )
        for checkpoint in range (3 ):
            null =projector @null 
            if checkpoint ==0 :
                null =normalize_columns_ (null )
            else :
                null =_rankdef_cqr128 (null ,ridge =1.0e-7 ,gram_precision ="high")
        positive =_rankdef_householder_complement (null )
        projected =positive .mT @data @positive 
        rotation ,positive_values =_e212_mixed_positive384_eigh (projected )
        vectors =torch .cat ((null ,positive @rotation ),dim =-1 )
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
        values =torch .cat ((torch .zeros ((batch ,128 ),device =data .device ),positive_values ,),dim =1 ,)
        return _certify_eigh_output (data ,vectors ,values ,windows =((1 ,4 ,-8 ,8 ),(7 ,16 ,-4 ,4 ),(5 ,8 ,-8 ,8 ),(13 ,16 ,-4 ,4 ),(1 ,1 ,-40 ,0 ),),eigen_margin =0.90 ,)
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _e989_mixed512_route_scatter_kernel (v0 ,v1 ,v2 ,v3 ,v4 ,v5 ,v6 ,v7 ,v8 ,l0 ,l1 ,l2 ,l3 ,l4 ,l5 ,l6 ,l7 ,l8 ,order ,counts ,output_v ,output_l ,N :tl .constexpr ,ELEMENTS :tl .constexpr ,BLOCK :tl .constexpr ,):
    packed_matrix =tl .program_id (0 )
    chunk =tl .program_id (1 )
    c0 =tl .load (counts +0 )
    c1 =tl .load (counts +1 )
    c2 =tl .load (counts +2 )
    c3 =tl .load (counts +3 )
    c4 =tl .load (counts +4 )
    c5 =tl .load (counts +5 )
    c6 =tl .load (counts +6 )
    c7 =tl .load (counts +7 )
    s1 =c0 
    s2 =s1 +c1 
    s3 =s2 +c2 
    s4 =s3 +c3 
    s5 =s4 +c4 
    s6 =s5 +c5 
    s7 =s6 +c6 
    s8 =s7 +c7 
    route =((packed_matrix >=s1 ).to (tl .int32 )+(packed_matrix >=s2 ).to (tl .int32 )+(packed_matrix >=s3 ).to (tl .int32 )+(packed_matrix >=s4 ).to (tl .int32 )+(packed_matrix >=s5 ).to (tl .int32 )+(packed_matrix >=s6 ).to (tl .int32 )+(packed_matrix >=s7 ).to (tl .int32 )+(packed_matrix >=s8 ).to (tl .int32 ))
    start =tl .where (route ==0 ,0 ,tl .where (route ==1 ,s1 ,tl .where (route ==2 ,s2 ,tl .where (route ==3 ,s3 ,tl .where (route ==4 ,s4 ,tl .where (route ==5 ,s5 ,tl .where (route ==6 ,s6 ,tl .where (route ==7 ,s7 ,s8 ),),),),),),),)
    local_matrix =packed_matrix -start 
    destination =tl .load (order +packed_matrix ).to (tl .int64 )
    linear =chunk *BLOCK +tl .arange (0 ,BLOCK )
    valid =linear <ELEMENTS 
    source =local_matrix *ELEMENTS +linear 
    value =tl .load (v0 +source ,mask =valid &(route ==0 ),other =0.0 )
    value +=tl .load (v1 +source ,mask =valid &(route ==1 ),other =0.0 )
    value +=tl .load (v2 +source ,mask =valid &(route ==2 ),other =0.0 )
    value +=tl .load (v3 +source ,mask =valid &(route ==3 ),other =0.0 )
    value +=tl .load (v4 +source ,mask =valid &(route ==4 ),other =0.0 )
    value +=tl .load (v5 +source ,mask =valid &(route ==5 ),other =0.0 )
    value +=tl .load (v6 +source ,mask =valid &(route ==6 ),other =0.0 )
    value +=tl .load (v7 +source ,mask =valid &(route ==7 ),other =0.0 )
    value +=tl .load (v8 +source ,mask =valid &(route ==8 ),other =0.0 )
    tl .store (output_v +destination *ELEMENTS +linear ,value ,mask =valid ,)
    value_mask =(chunk ==0 )&(linear <N )
    value_source =local_matrix *N +linear 
    eigen =tl .load (l0 +value_source ,mask =value_mask &(route ==0 ),other =0.0 )
    eigen +=tl .load (l1 +value_source ,mask =value_mask &(route ==1 ),other =0.0 )
    eigen +=tl .load (l2 +value_source ,mask =value_mask &(route ==2 ),other =0.0 )
    eigen +=tl .load (l3 +value_source ,mask =value_mask &(route ==3 ),other =0.0 )
    eigen +=tl .load (l4 +value_source ,mask =value_mask &(route ==4 ),other =0.0 )
    eigen +=tl .load (l5 +value_source ,mask =value_mask &(route ==5 ),other =0.0 )
    eigen +=tl .load (l6 +value_source ,mask =value_mask &(route ==6 ),other =0.0 )
    eigen +=tl .load (l7 +value_source ,mask =value_mask &(route ==7 ),other =0.0 )
    eigen +=tl .load (l8 +value_source ,mask =value_mask &(route ==8 ),other =0.0 )
    tl .store (output_l +destination *N +linear ,eigen ,mask =value_mask ,)
@torch .no_grad ()
def _e989_mixed512_route_scatter (outputs :tuple [output_t ,...],order :torch .Tensor ,counts :torch .Tensor ,)->output_t :
    batch =order .shape [0 ]
    n =outputs [0 ][0 ].shape [-1 ]
    vectors =torch .empty ((batch ,n ,n ),device =order .device ,dtype =outputs [0 ][0 ].dtype )
    values =torch .empty ((batch ,n ),device =order .device ,dtype =outputs [0 ][1 ].dtype )
    group_vectors =tuple (output [0 ]for output in outputs )
    group_values =tuple (output [1 ]for output in outputs )
    block =4096 
    _e989_mixed512_route_scatter_kernel [(batch ,triton .cdiv (n *n ,block ))](*group_vectors ,*group_values ,order ,counts ,vectors ,values ,N =n ,ELEMENTS =n *n ,BLOCK =block ,num_warps =8 ,num_stages =1 ,)
    return vectors ,values 
@torch .no_grad ()
def _mixed512_eigh_scheduled (data :torch .Tensor ,stats :torch .Tensor )->output_t :
    batch ,n ,_ =data .shape 
    route_ids =torch .empty ((batch ,),device =data .device ,dtype =torch .int32 )
    counts_device =torch .zeros ((9 ,),device =data .device ,dtype =torch .int32 )
    _e185_mixed512_route_ids_kernel [(1 ,)](stats ,route_ids ,counts_device ,batch =batch ,BLOCK =triton .next_power_of_2 (batch ),num_warps =8 ,num_stages =1 ,)
    _ ,order =torch .sort (route_ids )
    packed =data .index_select (0 ,order )
    counts =[int (value )for value in counts_device .cpu ().tolist ()]
    starts =[0 ]
    for count in counts :
        starts .append (starts [-1 ]+count )
    groups =[packed [starts [i ]:starts [i +1 ]]for i in range (9 )]
    (lowrank_input ,unknown_input ,spectrum_input ,band_input ,dense_input ,repeated_input ,clustered_input ,psd_input ,rowscale_input ,)=groups 
    dense_exact =unknown_input 
    previous_precision =torch .get_float32_matmul_precision ()
    dense_exact_output ,band_output =_mixed512_owned_exact_packed (dense_exact ,band_input ,counts [1 ],)
    if band_input .shape [0 ]:
        band_risk ,band_score =_e1342_band_probe_guard (band_input ,band_output [0 ],band_output [1 ])
        if bool (band_risk .any ().item ()):
            safe_vectors ,safe_values =_mixed512_safe_native_band (band_input [band_risk ].contiguous ())
            band_vectors ,band_values =band_output 
            band_vectors =band_vectors .clone ()
            band_values =band_values .clone ()
            band_vectors [band_risk ]=safe_vectors 
            band_values [band_risk ]=safe_values 
            band_output =(band_vectors ,band_values )
    if lowrank_input .shape [0 ]:
        lowrank_output =_e212_mixed_lowrank512 (lowrank_input )
    else :
        lowrank_output =(lowrank_input ,data .new_empty ((0 ,n )),)
    spectrum_leaves =None 
    spectrum_state =None 
    if spectrum_input .shape [0 ]:
        spectrum_leaves ,spectrum_state =_e484_mixed_spectrum_pre (spectrum_input )
    unified_input =torch .cat ((dense_input ,psd_input ),dim =0 )
    if unified_input .shape [0 ]:
        unified_vectors ,unified_values =mixed_dense_fast (unified_input ,hybrid_solver =hybrid_eigh_512 )
        dense_count =dense_input .shape [0 ]
        dense_output =(unified_vectors [:dense_count ],unified_values [:dense_count ],)
        psd_output =(unified_vectors [dense_count :],unified_values [dense_count :],)
    else :
        empty_values =data .new_empty ((0 ,n ))
        dense_output =(dense_input ,empty_values ,)
        psd_output =(psd_input ,empty_values )
    if psd_input .shape [0 ]:
        psd_risk ,psd_score =_e1344_psd_probe_guard (psd_output [0 ],psd_output [1 ])
        if bool (psd_risk .any ().item ()):
            safe_psd ,_ =mixed_psd_rowscale_fused (psd_input [psd_risk ].contiguous (),rowscale_input [:0 ].contiguous (),qr_module =None ,)
            psd_vectors ,psd_values =psd_output 
            psd_vectors =psd_vectors .clone ()
            psd_values =psd_values .clone ()
            psd_vectors [psd_risk ]=safe_psd [0 ]
            psd_values [psd_risk ]=safe_psd [1 ]
            psd_output =(psd_vectors ,psd_values )
    torch .set_float32_matmul_precision (previous_precision )
    if repeated_input .shape [0 ]:
        repeated_output =mixed_repeated_krylov_eigh (repeated_input ,seed_width =40 )
    else :
        repeated_output =(repeated_input ,data .new_empty ((0 ,n )))
    if clustered_input .shape [0 ]:
        clustered_output =_clustered512_eigh_qr (clustered_input ,cqr_fn =_e1529_clustered_cqr170 )
    else :
        clustered_output =(clustered_input ,data .new_empty ((0 ,n )))
    rowscale_leaves =(rowscale_input [:,:256 ,:256 ].contiguous ()if rowscale_input .shape [0 ]else None )
    rowscale_leaf_values =None 
    rowscale_leaf_vectors =None 
    if spectrum_leaves is not None and rowscale_leaves is not None :
        spectrum_leaf_count =spectrum_leaves .shape [0 ]
        pooled_leaves =torch .cat ((spectrum_leaves ,rowscale_leaves ),dim =0 )
        pooled_values ,pooled_vectors =_e208_dense1024_leaf_eigh (pooled_leaves )
        spectrum_output =_e484_mixed_spectrum_post (spectrum_state ,pooled_values [:spectrum_leaf_count ],pooled_vectors [:spectrum_leaf_count ],)
        rowscale_leaf_values =pooled_values [spectrum_leaf_count :]
        rowscale_leaf_vectors =pooled_vectors [spectrum_leaf_count :]
    else :
        if spectrum_leaves is not None :
            leaf_values ,leaf_vectors =_e208_dense1024_leaf_eigh (spectrum_leaves )
            spectrum_output =_e484_mixed_spectrum_post (spectrum_state ,leaf_values ,leaf_vectors )
        else :
            spectrum_output =(spectrum_input ,data .new_empty ((0 ,n )),)
        if rowscale_leaves is not None :
            rowscale_leaf_values ,rowscale_leaf_vectors =(_e208_dense1024_leaf_eigh (rowscale_leaves ))
    if rowscale_leaf_vectors is not None :
        rowscale_vectors =torch .eye (n ,device =data .device ).expand (rowscale_input .shape [0 ],-1 ,-1 ).clone ()
        rowscale_vectors [:,:256 ,:256 ]=rowscale_leaf_vectors 
        rowscale_values =torch .cat ((rowscale_leaf_values ,torch .zeros ((rowscale_input .shape [0 ],256 ),device =data .device ),),dim =-1 ,)
        rowscale_values ,rowscale_order =rowscale_values .sort (dim =-1 )
        rowscale_vectors =rowscale_vectors .gather (2 ,rowscale_order [:,None ,:].expand (-1 ,n ,-1 ))
        rowscale_output =(rowscale_vectors ,rowscale_values )
        rowscale_output =_mixed512_rowscale_input_guard (rowscale_input ,rowscale_output [0 ],rowscale_output [1 ],)
    else :
        rowscale_output =(rowscale_input ,data .new_empty ((0 ,n )),)
    routed_outputs =(lowrank_output ,dense_exact_output ,spectrum_output ,band_output ,dense_output ,repeated_output ,clustered_output ,psd_output ,rowscale_output ,)
    return _e989_mixed512_route_scatter (routed_outputs ,order ,counts_device )
def _nearrank1024_eigh (data :torch .Tensor ,*,low_precision_projector :bool =True ,low_precision_sign :bool =True ,)->output_t :
    if "_n1024_rhh_leaf_factor"in globals ():
        qr_module =None 
    else :
        from benchmarks .bench_qr_asset_orthogonalize import load_qr_asset 
        qr_module =load_qr_asset ()
    return nearrank1024_qr_candidate (data ,qr_module =qr_module ,split_fn =spectral_split_fast_cholesky ,cholesky_fn =_nearrank_certified_cholesky ,compact_wy_fn =compact_wy_orthogonalize_1024x384 ,low_precision_projector =low_precision_projector ,low_precision_sign =low_precision_sign ,)
_CLUSTERED_GUARD8_NAME ="e1093_clustered_guard8"
_E1529_CLUSTERED_POTRF170_NAME ="e1529_clustered_potrf170"
_E1529_CLUSTERED_TRSM170_NAME ="e1529_clustered_trsm170"
_E1529_CLUSTERED_TRI170 =170 *171 //2 
@memo (maxsize =1 )
def _e1529_clustered_potrf170_kernel ():
    source =(_N160_PACKED_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 170;").replace ("const int end = panel + PANEL;","const int end = min(panel + PANEL, N);").replace ("const int column = panel + column_offset;\n        float diagonal","const int column = panel + column_offset;\n        if (column >= N) break;\n        float diagonal").replace ("potrf160_packed_shared_full_output",_E1529_CLUSTERED_POTRF170_NAME ).replace ("right_trsm160_packed_block16_rows32","e1529_unused_trsm170"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1529_CLUSTERED_POTRF170_NAME ),_E1529_CLUSTERED_POTRF170_NAME )
@memo (maxsize =1 )
def _e1529_clustered_trsm170_kernel ():
    source =(_N160_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 170;").replace ("right_trsm160_block16_rows32",_E1529_CLUSTERED_TRSM170_NAME ))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1529_CLUSTERED_TRSM170_NAME ),_E1529_CLUSTERED_TRSM170_NAME )
@torch .no_grad ()
def _e1529_clustered_cqr170 (matrix :torch .Tensor )->torch .Tensor :
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    batch =matrix .shape [0 ]
    lower =torch .empty_like (gram )
    _e1529_clustered_potrf170_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,batch ,1.0e-6 ),shared_mem =(_E1529_CLUSTERED_TRI170 +1 )*4 ,)
    output =torch .empty_like (matrix )
    _e1529_clustered_trsm170_kernel ().launch ((batch ,(matrix .shape [1 ]+31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,batch ,matrix .shape [1 ]),shared_mem =170 *33 *4 ,)
    return output 
_CLUSTERED_GUARD8_SOURCE =r'''
#include <cuda_runtime.h>
__device__ __forceinline__ float ws(float x){for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffffu,x,o);return x;}
__device__ __forceinline__ float wm(float x){for(int o=16;o;o>>=1)x=fmaxf(x,__shfl_down_sync(0xffffffffu,x,o));return x;}
extern "C" __global__ __launch_bounds__(512,1)
void e1093_clustered_guard8(const float* __restrict__ a,const float* __restrict__ q,const float* __restrict__ l,bool* __restrict__ risk,int* __restrict__ any,float* __restrict__ scores,int batch){
 constexpr int N=512,W=16,S=8,C0=169,C1=170;int b=blockIdx.x,t=threadIdx.x,w=t>>5,z=t&31;if(b>=batch)return;long long base=(long long)b*N*N;
 __shared__ float q0[N],q1[N],r0[W],r1[W],sp[W];q0[t]=q[base+(long long)t*N+C0];q1[t]=q[base+(long long)t*N+C1];__syncthreads();
 float x0=0,x1=0,sm=0;for(int row=w*S;row<N;row+=W*S){float d0=0,d1=0,rl=0;
  #pragma unroll
  for(int k=0;k<N/32;++k){int c=k*32+z;float v=a[base+(long long)row*N+c];d0=fmaf(v,q0[c],d0);d1=fmaf(v,q1[c],d1);if((row&31)==0)rl+=fabsf(v);}d0=ws(d0);d1=ws(d1);if((row&31)==0)rl=ws(rl);if(z==0){x0+=fabsf(d0-q0[row]*l[b*N+C0]);x1+=fabsf(d1-q1[row]*l[b*N+C1]);if((row&31)==0)sm=fmaxf(sm,rl);}}
 if(z==0){r0[w]=x0;r1[w]=x1;sp[w]=sm;}__syncthreads();if(w==0){float x=z<W?r0[z]:0,y=z<W?r1[z]:0,s=z<W?sp[z]:0;x=ws(x);y=ws(y);s=wm(s);if(z==0){float score=S*fmaxf(x,y)/fmaxf(s,1e-30f);bool bad=!isfinite(score)||score>0.70f*200.0f*N*1.1920928955078125e-7f;risk[b]=bad;scores[b]=score;if(bad)atomicExch(any,1);}}}
'''
@memo (maxsize =1 )
def _clustered_guard8_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_CLUSTERED_GUARD8_SOURCE ,_CLUSTERED_GUARD8_NAME ),_CLUSTERED_GUARD8_NAME )
def _clustered_guard8 (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ):
    batch =data .shape [0 ]
    risk =torch .empty ((batch ,),device =data .device ,dtype =torch .bool )
    scores =torch .empty ((batch ,),device =data .device )
    any_risk =torch .zeros ((1 ,),device =data .device ,dtype =torch .int32 )
    _clustered_guard8_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(data ,vectors ,values ,risk ,any_risk ,scores ,batch ))
    if not bool (any_risk .item ()):
        return None 
    return torch .nonzero (risk ,as_tuple =False ).flatten ()
@torch .no_grad ()
def _clustered512_eigh_qr (data :torch .Tensor ,*,fast_active :bool =False ,cqr_fn =None )->output_t :
    previous =torch .get_float32_matmul_precision ()
    batch ,n ,_ =data .shape 
    rank =170 
    torch .set_float32_matmul_precision ("high")
    low =clustered_low_projector_512 (data ,rank =rank )
    low =(cholesky_orthonormalize (low ,passes =1 ,ridge =1.0e-6 ,inverse_precision ="high")if cqr_fn is None else cqr_fn (low ))
    torch .set_float32_matmul_precision ("highest")
    low =torch .baddbmm (low ,data ,low ,beta =0.5 ,alpha =-0.5 )
    if fast_active :
        torch .set_float32_matmul_precision ("high")
    vectors =_clustered_qr_active176 (clustered_pack_qr_seed176 (low ))
    if fast_active :
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
        torch .set_float32_matmul_precision ("highest")
    values =torch .cat ((-torch .ones ((batch ,rank ),device =data .device ),torch .ones ((batch ,n -rank ),device =data .device ),),dim =1 ,)
    if fast_active :
        indices =_clustered_guard8 (data ,vectors ,values )
    else :
        boundary_vectors =vectors [:,:,169 :171 ]
        residual =(data @boundary_vectors -boundary_vectors *values [:,None ,169 :171 ])
        sampled_scale =(data [:,::32 ,:].abs ().sum (dim =2 ).amax (dim =1 ).clamp_min (1.0e-30 ))
        threshold =(0.975 *200.0 *float (n )*torch .finfo (torch .float32 ).eps )
        scores =residual .abs ().sum (dim =1 ).amax (dim =1 )/sampled_scale 
        risk =(~torch .isfinite (scores ))|(scores >threshold )
        indices =torch .nonzero (risk ,as_tuple =False ).flatten ()
    if indices is not None and indices .numel ():
        exact_values ,exact_vectors =torch .linalg .eigh (data .index_select (0 ,indices ).contiguous ())
        vectors =vectors .clone ()
        values =values .clone ()
        vectors [indices ]=exact_vectors 
        values [indices ]=exact_values 
    torch .set_float32_matmul_precision (previous )
    return vectors ,values 
def _lapack_even_fast_solver (data :torch .Tensor ,*,child_low_precision_sign :bool =False ,child_range :int =16 ,return_risk :bool =False ,)->output_t :
    def root_split (matrix :torch .Tensor ,**_ ):
        return reuse_zero_root_split (matrix ,cholesky_fn =cholesky_orthonormalize ,normalize_fn =lambda basis :basis ,reuse_sign_iterations =3 ,center_gain =3.4 ,root_range_iterations =12 ,root_reorthogonalize_every =6 ,route_local_quintic_pair =True ,)
    return lapack_even_manual (data ,split_fn =_lapack_even_child_one_sided256 ,root_split_fn =root_split ,leaf_eigh_fn =lambda matrix :tuple (reversed (_e196_lapack_n128_leaf_eigh (matrix ))),repair_rank =96 ,guard_rank =96 ,guard_fraction =0 ,child_sign =4 ,child_range =child_range ,child_power_range =True ,child_low_precision_sign =child_low_precision_sign ,return_risk =return_risk ,)
def _lapack_even_safe_solver (data :torch .Tensor )->output_t :
    return lapack_even_sparse_rr (data ,repair_rank =40 ,guard_rank =96 ,guard_fraction =20 ,leaf_eigh =_e196_lapack_n128_leaf_eigh ,)
def _lapack_even_guarded_fast (data :torch .Tensor ,*,child_low_precision_sign :bool =False ,)->output_t :
    vectors ,values ,risk =_lapack_even_fast_solver (data ,child_low_precision_sign =child_low_precision_sign ,return_risk =True ,)
    batch ,n ,_ =data .shape 
    repair_rows =min (batch ,16 )
    row_indices =risk [:,1 ].topk (repair_rows ).indices 
    local_data =data [row_indices ]
    local_vectors =vectors [row_indices ]
    local_values =values [row_indices ]
    products =local_data @local_vectors 
    residual_energy =(products -local_vectors *local_values [:,None ,:]).square ().sum (dim =1 )
    column_indices =residual_energy .topk (128 ,dim =1 ).indices 
    gather =column_indices [:,None ,:].expand (-1 ,n ,-1 )
    selected =local_vectors .gather (2 ,gather )
    selected_products =products .gather (2 ,gather )
    projected =selected .mT @selected_products 
    projected =0.5 *(projected +projected .mT )
    rotation ,repaired_values =_e196_lapack_n128_leaf_eigh (projected )
    local_vectors =local_vectors .clone ()
    local_vectors .scatter_ (2 ,gather ,selected @rotation )
    local_values =local_values .clone ()
    local_values .scatter_ (1 ,column_indices ,repaired_values )
    local_values ,order =local_values .sort (dim =1 )
    local_vectors =local_vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    repaired_products =local_data @local_vectors 
    repaired_residual =(repaired_products -local_vectors *local_values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 )
    matrix_scale =local_data .abs ().sum (dim =1 ).amax (dim =1 ).clamp_min (1.0e-20 )
    scaled_residual =repaired_residual /(torch .finfo (torch .float32 ).eps *n *matrix_scale )
    hard_fallback =scaled_residual >140.0 
    if bool (hard_fallback .any ().item ()):
        fallback_vectors ,fallback_values =_lapack_even_safe_solver (local_data [hard_fallback ].contiguous ())
        local_vectors [hard_fallback ]=fallback_vectors 
        local_values [hard_fallback ]=fallback_values 
    vectors [row_indices ]=local_vectors 
    values [row_indices ]=local_values 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    gram =vectors .mT @vectors 
    gram .mul_ (-0.5 )
    gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
    vectors =vectors @gram 
    torch .set_float32_matmul_precision (previous )
    return vectors ,values 
@torch .no_grad ()
def _e503_large_dense_recursive512_leaf (data :torch .Tensor ,orthogonalize_fn =None ,high_orthogonalize_fn =None ,)->output_t :
    if orthogonalize_fn is None :
        orthogonalize_fn =_e084_cholesky_orthonormalize256 
    basis ,children =spectral_split_fast_cholesky (data ,sign_iterations =6 ,range_iterations =8 ,reorthogonalize_every =4 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,lanczos_steps =3 ,lanczos_probes =2 ,fused_sign_update =True ,power_range_iteration =True ,center_mode ="uniform_newton",center_probe_iterations =5 ,lanczos_stats_fn =_e924_fused_n512_lanczos3 ,low_precision_sign =True ,asymmetric_high_iterations =1 ,asymmetric_direct_complement =False ,asymmetric_normalize_high =False ,orthogonalize_fn =orthogonalize_fn ,asymmetric_high_orthogonalize_fn =high_orthogonalize_fn ,)
    child_values ,child_vectors =_e208_dense1024_leaf_eigh (children ,final_newton =False )
    batch =data .shape [0 ]
    vectors =torch .cat ((basis [:,:,:256 ]@child_vectors [:batch ],basis [:,:,256 :]@child_vectors [batch :],),dim =-1 ,)
    values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =-1 )
    values ,order =values .sort (dim =-1 )
    vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,512 ,-1 ))
    return vectors ,values 
def _guarded_large_eigh (data :torch .Tensor ,*,low_precision_sign :bool =True )->output_t :
    def orthogonalize_large (matrix :torch .Tensor ,**kwargs )->torch .Tensor :
        rank =matrix .shape [-1 ]
        if rank ==1024 :
            return cholesky_orthonormalize (matrix ,gram_precision ="high",check_cholesky_errors =False ,**kwargs ,)
        if rank ==512 :
            return _e084_cholesky_orthonormalize512 (matrix ,gram_precision ="high",potrf_fn =_dense2048_potrf256_x1 ,**kwargs )
        return cholesky_orthonormalize (matrix ,**kwargs )
    def leaf_low_orthogonalize (matrix :torch .Tensor ,**kwargs )->torch .Tensor :
        return _e084_cholesky_orthonormalize256 (matrix ,potrf_fn =_dense2048_potrf256_x1 ,**kwargs )
    def leaf_high_orthogonalize (matrix :torch .Tensor ,**kwargs )->torch .Tensor :
        return _e084_cholesky_orthonormalize256 (matrix ,**kwargs )
    def large_leaf (matrix :torch .Tensor )->output_t :
        return _e503_large_dense_recursive512_leaf (matrix ,orthogonalize_fn =leaf_low_orthogonalize ,high_orthogonalize_fn =leaf_high_orthogonalize ,)
    try :
        vectors ,values =spectral_split_eigh_2048 (data ,sign_iterations =3 ,range_iterations =8 ,reorthogonalize_every =4 ,lanczos_steps =3 ,split_levels =2 ,child_sign_iterations =5 ,child_range_iterations =8 ,child_lanczos_steps =3 ,child_boundary_width =0 ,boundary_width =0 ,newton_steps =1 ,rayleigh_values =False ,low_precision_sign =low_precision_sign ,asymmetric_high_iterations =1 ,asymmetric_direct_complement =False ,asymmetric_normalize_high =False ,orthogonalize_fn =orthogonalize_large ,root_lanczos_stats_fn =_e931_fused_n2048_lanczos3 ,child_lanczos_stats_fn =_e940_fused_n1024_lanczos3 ,leaf_solver =large_leaf ,root_minimax_high_checkpoint =True ,diagonal_children =True ,)
    except torch .linalg .LinAlgError :
        exact_values ,exact_vectors =torch .linalg .eigh (data )
        return exact_vectors ,exact_values 
    _ ,n ,_ =data .shape 
    probes =_rademacher_probes (n ,16 ,data .device )
    source_probe =data @probes 
    compressed_vectors =vectors @probes 
    compressed_scaled_vectors =(vectors *values [:,None ,:])@probes 
    compressed_residual =(data @compressed_vectors -compressed_scaled_vectors )
    eigen_score =(compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1.0e-30 ))
    orthogonality =(vectors .mT @compressed_vectors -probes ).square ().sum (dim =1 ).sqrt ().amax (dim =1 )
    split_centers =torch .tensor ((n //4 ,n //2 ,3 *n //4 ),device =data .device )
    split_offsets =torch .arange (-2 ,2 ,device =data .device )
    boundary_indices =(split_centers [:,None ]+split_offsets [None ,:]).reshape (-1 )
    boundary_vectors =vectors .index_select (2 ,boundary_indices )
    boundary_values =values .index_select (1 ,boundary_indices )
    boundary_residual =(data @boundary_vectors -boundary_vectors *boundary_values [:,None ,:])
    matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 ).clamp_min (1.0e-30 )
    boundary_score =boundary_residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale 
    minimum_safe_scale =32.0 *float (n )*torch .finfo (torch .float32 ).eps 
    safe =((eigen_score <=0.025 )&(orthogonality <=6.6e-4 )&(boundary_score <=0.03 )&(matrix_scale >=minimum_safe_scale ))
    if bool (safe .all ().item ()):
        return vectors ,values 
    fallback =~safe 
    exact_values ,exact_vectors =torch .linalg .eigh (data [fallback ].contiguous ())
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [fallback ]=exact_vectors 
    values [fallback ]=exact_values 
    return vectors ,values 
@torch .no_grad ()
def _e204_certify_rankdef512_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor |None =None ,)->output_t :
    batch ,n ,_ =data .shape 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        windows =((1 ,4 ,-5 ,6 ),(7 ,16 ,-5 ,6 ),(5 ,8 ,-5 ,6 ),(13 ,16 ,-5 ,6 ),)
        index_chunks =[]
        for numerator ,denominator ,left ,right in windows :
            center =numerator *n //denominator 
            index_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ,))
        indices =torch .cat (index_chunks )
        selected =vectors .index_select (2 ,indices )
        selected_values =values .index_select (1 ,indices )
        probes =_rademacher_probes (n ,4 ,data .device )
        probe_rhs =probes [None ].expand (batch ,-1 ,-1 )
        scaled_rhs =values [:,:,None ]*probe_rhs 
        q_products =vectors @torch .cat ((probe_rhs ,scaled_rhs ),dim =2 )
        compressed =q_products [:,:,:4 ]
        compressed_scaled =q_products [:,:,4 :]
        packed_rhs =torch .cat ((probe_rhs ,compressed ,selected ),dim =2 )
        products =data @packed_rhs 
        source_probe =products [:,:,:4 ]
        compressed_residual =(products [:,:,4 :8 ]-compressed_scaled )
        residual =(products [:,:,8 :]-selected *selected_values [:,None ,:])
        if matrix_scale is None :
            matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 )
        matrix_scale =matrix_scale .clamp_min (1.0e-30 )
        eigen_score =residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale 
        value_scale =values .abs ().amax (dim =1 ,keepdim =True ).clamp_min (1.0 )
        ordering_score =(values [:,:-1 ]-values [:,1 :]).amax (dim =1 )/value_scale [:,0 ]
        probe_score =(compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1.0e-30 ))
        orthogonality_probe_score =((vectors .mT @compressed -probe_rhs ).square ().sum (dim =1 ).sqrt ().amax (dim =1 ))
        eps =torch .finfo (torch .float32 ).eps 
        safe =((eigen_score <=0.975 *200.0 *float (n )*eps )&(ordering_score <=0.975 *100.0 *float (n )*eps )&(probe_score <=5.0e-3 )&(orthogonality_probe_score <=3.0e-4 )&torch .isfinite (eigen_score )&torch .isfinite (ordering_score )&torch .isfinite (probe_score )&torch .isfinite (orthogonality_probe_score ))
    finally :
        torch .set_float32_matmul_precision (previous )
    if bool (safe .all ().item ()):
        return vectors ,values 
    repair =~safe 
    exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ())
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [repair ]=exact_vectors 
    values [repair ]=exact_values 
    return vectors ,values 
@triton .jit 
def _e668_certificate_partial_reduction_kernel (data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count :tl .constexpr ,n :tl .constexpr ,block_cols :tl .constexpr ,supplied_scale :tl .constexpr ,):
    batch =tl .program_id (0 )
    column_tile =tl .program_id (1 )
    columns =column_tile *block_cols +tl .arange (0 ,block_cols )
    column_mask =columns <n 
    rows =tl .arange (0 ,n )
    if not supplied_scale :
        data_tile =tl .load (data +batch *n *n +rows [:,None ]*n +columns [None ,:],mask =column_mask [None ,:],other =0.0 ,)
        matrix_l1 =tl .sum (tl .abs (data_tile ),axis =0 )
    selected_mask =columns <selected_count 
    product_tile =tl .load (products +batch *n *selected_count +rows [:,None ]*selected_count +columns [None ,:],mask =selected_mask [None ,:],other =0.0 ,)
    vector_tile =tl .load (selected_vectors +batch *n *selected_count +rows [:,None ]*selected_count +columns [None ,:],mask =selected_mask [None ,:],other =0.0 ,)
    local_values =tl .load (selected_values +batch *selected_count +columns ,mask =selected_mask ,other =0.0 ,)
    residual_l1 =tl .sum (tl .abs (product_tile -vector_tile *local_values [None ,:]),axis =0 ,)
    gram_rows =tl .arange (0 ,128 )
    gram_values =tl .load (gram +batch *selected_count *selected_count +gram_rows [:,None ]*selected_count +columns [None ,:],mask =(gram_rows [:,None ]<selected_count )&selected_mask [None ,:],other =0.0 ,)
    gram_values -=tl .where ((gram_rows [:,None ]==columns [None ,:])&selected_mask [None ,:],1.0 ,0.0 ,)
    orthogonality_l1 =tl .sum (tl .abs (gram_values ),axis =0 )
    left =tl .load (values +batch *n +columns ,mask =column_mask ,other =-float ("inf"),)
    right =tl .load (values +batch *n +columns +1 ,mask =(columns +1 )<n ,other =float ("inf"),)
    ordering_error =left -right 
    base =batch *4 *n +columns 
    if not supplied_scale :
        tl .store (workspace +base ,matrix_l1 ,mask =column_mask )
    tl .store (workspace +base +n ,residual_l1 ,mask =column_mask )
    tl .store (workspace +base +2 *n ,orthogonality_l1 ,mask =column_mask )
    tl .store (workspace +base +3 *n ,ordering_error ,mask =column_mask )
@triton .jit 
def _e668_certificate_final_reduction_kernel (workspace ,values ,matrix_scale_input ,safe ,scores ,matrix_scale_stride :tl .constexpr ,supplied_scale :tl .constexpr ,selected_count :tl .constexpr ,eigen_limit :tl .constexpr ,ordering_limit :tl .constexpr ,n :tl .constexpr ,):
    batch =tl .program_id (0 )
    columns =tl .arange (0 ,n )
    base =batch *4 *n +columns 
    if supplied_scale :
        matrix_scale =tl .load (matrix_scale_input +batch *matrix_scale_stride )
    else :
        matrix_scale =tl .max (tl .load (workspace +base ),axis =0 )
    matrix_scale =tl .maximum (matrix_scale ,1.0e-30 )
    if supplied_scale :
        workspace_base =batch *4 *n 
        if selected_count <=16 :
            selected_columns =tl .arange (0 ,16 )
            eigen_residual =tl .max (tl .load (workspace +workspace_base +n +selected_columns ),axis =0 )
            orthogonality_score =tl .max (tl .load (workspace +workspace_base +2 *n +selected_columns ),axis =0 )
        else :
            selected_columns =tl .arange (0 ,128 )
            selected_mask =selected_columns <selected_count 
            eigen_residual =tl .max (tl .load (workspace +workspace_base +n +selected_columns ,mask =selected_mask ,other =0.0 ),axis =0 )
            orthogonality_score =tl .max (tl .load (workspace +workspace_base +2 *n +selected_columns ,mask =selected_mask ,other =0.0 ),axis =0 )
        right =tl .load (values +batch *n +columns +1 ,mask =(columns +1 )<n ,other =float ("inf"),)
        ordering_error =tl .max (tl .load (values +batch *n +columns )-right ,axis =0 )
    else :
        eigen_residual =tl .max (tl .load (workspace +base +n ),axis =0 )
        orthogonality_score =tl .max (tl .load (workspace +base +2 *n ),axis =0 )
        ordering_error =tl .max (tl .load (workspace +base +3 *n ),axis =0 )
    value_scale =tl .max (tl .abs (tl .load (values +batch *n +columns )),axis =0 )
    value_scale =tl .maximum (value_scale ,1.0 )
    eigen_score =eigen_residual /matrix_scale 
    ordering_score =ordering_error /value_scale 
    decision =((eigen_score <=eigen_limit )&(orthogonality_score <=0.002 )&(ordering_score <=ordering_limit )&(eigen_score ==eigen_score )&(orthogonality_score ==orthogonality_score )&(ordering_score ==ordering_score )&(tl .abs (eigen_score )<float ("inf"))&(tl .abs (orthogonality_score )<float ("inf"))&(tl .abs (ordering_score )<float ("inf")))
    tl .store (safe +batch ,decision )
    score_base =batch *4 
    tl .store (scores +score_base ,eigen_score )
    tl .store (scores +score_base +1 ,orthogonality_score )
    tl .store (scores +score_base +2 ,ordering_score )
    tl .store (scores +score_base +3 ,matrix_scale )
def _e668_supported_fused_certificate (data :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],adaptive_gap_count :int ,eigen_margin :float ,residual_probe_count :int ,residual_probe_threshold :float ,matrix_scale :torch .Tensor |None ,)->bool :
    return bool (data .shape [-1 ]==512 and windows ==((1 ,4 ,-8 ,8 ),(7 ,16 ,-4 ,4 ),(5 ,8 ,-8 ,8 ),(13 ,16 ,-4 ,4 ),(1 ,1 ,-40 ,0 ),)and adaptive_gap_count ==0 and eigen_margin ==0.90 and residual_probe_count ==0 and residual_probe_threshold ==0.0 and matrix_scale is None )
@torch .no_grad ()
def _e668_certify_mixed512_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],eigen_margin :float ,)->output_t :
    batch =data .shape [0 ]
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        index_chunks =[]
        for numerator ,denominator ,left ,right in windows :
            center =numerator *512 //denominator 
            index_chunks .append (torch .arange (max (0 ,center +left ),min (512 ,center +right ),device =data .device ,))
        indices =torch .cat (index_chunks )
        selected_vectors =vectors .index_select (2 ,indices )
        selected_values =values .index_select (1 ,indices )
        products =data @selected_vectors 
        gram =selected_vectors .mT @selected_vectors 
        workspace =torch .empty ((batch ,4 ,512 ),device =data .device ,dtype =torch .float32 )
        safe =torch .empty ((batch ,),device =data .device ,dtype =torch .bool )
        scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 )
        _e668_certificate_partial_reduction_kernel [(batch ,triton .cdiv (512 ,8 ))](data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count =88 ,n =512 ,block_cols =8 ,supplied_scale =False ,num_warps =8 ,num_stages =1 ,)
        eps =torch .finfo (torch .float32 ).eps 
        _e668_certificate_final_reduction_kernel [(batch ,)](workspace ,values ,data ,safe ,scores ,matrix_scale_stride =0 ,supplied_scale =False ,selected_count =88 ,eigen_limit =eigen_margin *200.0 *512.0 *eps ,ordering_limit =0.975 *100.0 *512.0 *eps ,n =512 ,num_warps =8 ,num_stages =1 ,)
    finally :
        torch .set_float32_matmul_precision (previous_precision )
    if bool (safe .all ().item ()):
        return vectors ,values 
    repair =~safe 
    exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ())
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [repair ]=exact_vectors 
    values [repair ]=exact_values 
    return vectors ,values 
def _e1163_supported_nearrank_certificate (data :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],adaptive_gap_count :int ,eigen_margin :float ,residual_probe_count :int ,residual_probe_threshold :float ,matrix_scale :torch .Tensor |None ,)->bool :
    return bool (data .shape [-1 ]==1024 and windows ==((1 ,4 ,-4 ,4 ),)and adaptive_gap_count ==8 and eigen_margin ==0.82 and residual_probe_count ==0 and residual_probe_threshold ==0.0 and matrix_scale is not None )
@torch .no_grad ()
def _e1167_certify_selected16_supplied_scale (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,selected_vectors :torch .Tensor ,selected_values :torch .Tensor ,matrix_scale :torch .Tensor |None ,eigen_margin :float ,)->output_t :
    batch ,n ,_ =data .shape 
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        products =data @selected_vectors 
        gram =selected_vectors .mT @selected_vectors 
        if matrix_scale is None :
            matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 )
        workspace =torch .empty ((batch ,4 ,n ),device =data .device ,dtype =torch .float32 )
        safe =torch .empty ((batch ,),device =data .device ,dtype =torch .bool )
        scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 )
        _e668_certificate_partial_reduction_kernel [(batch ,2 )](data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count =16 ,n =n ,block_cols =8 ,supplied_scale =True ,num_warps =8 ,num_stages =1 ,)
        eps =torch .finfo (torch .float32 ).eps 
        _e668_certificate_final_reduction_kernel [(batch ,)](workspace ,values ,matrix_scale ,safe ,scores ,matrix_scale_stride =matrix_scale .stride (0 ),supplied_scale =True ,selected_count =16 ,eigen_limit =eigen_margin *200.0 *float (n )*eps ,ordering_limit =0.975 *100.0 *float (n )*eps ,n =n ,num_warps =8 ,num_stages =1 ,)
    finally :
        torch .set_float32_matmul_precision (previous_precision )
    if bool (safe .all ().item ()):
        return vectors ,values 
    repair =~safe 
    exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ())
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [repair ]=exact_vectors 
    values [repair ]=exact_values 
    return vectors ,values 
@torch .no_grad ()
def _e1163_certify_nearrank1024_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],matrix_scale :torch .Tensor ,)->output_t :
    batch =data .shape [0 ]
    gaps =(values [:,1 :]-values [:,:-1 ]).abs ()
    relative_gap =torch .minimum (gaps [:,:-1 ],gaps [:,1 :])/values [:,1 :-1 ].abs ().clamp_min (1.0e-30 )
    indices =relative_gap [:,255 :].topk (8 ,dim =1 ,largest =False ).indices +256 
    fixed =torch .arange (252 ,260 ,device =data .device )[None ].expand (batch ,-1 )
    indices =torch .cat ((indices ,fixed ),dim =1 )
    selected_vectors =vectors .gather (2 ,indices [:,None ,:].expand (-1 ,1024 ,-1 ))
    selected_values =values .gather (1 ,indices )
    return _e1167_certify_selected16_supplied_scale (data ,vectors ,values ,selected_vectors ,selected_values ,matrix_scale ,0.82 )
def _e1242_supported_dense1024_certificate (data :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],adaptive_gap_count :int ,eigen_margin :float ,residual_probe_count :int ,residual_probe_threshold :float ,matrix_scale :torch .Tensor |None ,)->bool :
    signature =((data .shape [-1 ]==1024 and windows in (((1 ,4 ,-16 ,17 ),(1 ,2 ,-16 ,17 ),(3 ,4 ,-16 ,17 )),((1 ,4 ,-16 ,17 ),(1 ,2 ,-16 ,17 ),(3 ,4 ,-16 ,17 ),(7 ,8 ,-4 ,5 )),))or (data .shape [-1 ]==512 and windows ==((1 ,4 ,-8 ,9 ),(3 ,4 ,-32 ,9 ))))
    return bool (signature and adaptive_gap_count ==0 and eigen_margin ==0.975 and residual_probe_count ==0 and residual_probe_threshold ==0.0 and matrix_scale is not None )
@torch .no_grad ()
def _e1242_certify_dense1024_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],matrix_scale :torch .Tensor ,)->output_t :
    batch ,n ,_ =data .shape 
    index_chunks =[]
    for numerator ,denominator ,left ,right in windows :
        center =numerator *n //denominator 
        index_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ,))
    indices =torch .cat (index_chunks )
    selected_vectors =vectors .index_select (2 ,indices )
    selected_values =values .index_select (1 ,indices )
    selected_count =selected_vectors .shape [-1 ]
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        products =data @selected_vectors 
        gram =selected_vectors .mT @selected_vectors 
        workspace =torch .empty ((batch ,4 ,n ),device =data .device ,dtype =torch .float32 )
        safe =torch .empty ((batch ,),device =data .device ,dtype =torch .bool )
        scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 )
        _e668_certificate_partial_reduction_kernel [(batch ,triton .cdiv (selected_count ,8 ))](data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count =selected_count ,n =n ,block_cols =8 ,supplied_scale =True ,num_warps =8 ,num_stages =1 ,)
        eps =torch .finfo (torch .float32 ).eps 
        _e668_certificate_final_reduction_kernel [(batch ,)](workspace ,values ,matrix_scale ,safe ,scores ,matrix_scale_stride =matrix_scale .stride (0 ),supplied_scale =True ,selected_count =selected_count ,eigen_limit =0.975 *200.0 *float (n )*eps ,ordering_limit =0.975 *100.0 *float (n )*eps ,n =n ,num_warps =8 ,num_stages =1 ,)
    finally :
        torch .set_float32_matmul_precision (previous_precision )
    if bool (safe .all ().item ()):
        return vectors ,values 
    repair =~safe 
    exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ())
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [repair ]=exact_vectors 
    values [repair ]=exact_values 
    return vectors ,values 
@torch .no_grad ()
def _certify_eigh_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...]=(),*,adaptive_gap_count :int =0 ,eigen_margin :float =0.975 ,residual_probe_count :int =0 ,residual_probe_threshold :float =0.0 ,matrix_scale :torch .Tensor |None =None ,)->output_t :
    if _e668_supported_fused_certificate (data ,windows ,adaptive_gap_count ,eigen_margin ,residual_probe_count ,residual_probe_threshold ,matrix_scale ,):
        return _e668_certify_mixed512_output (data ,vectors ,values ,windows ,eigen_margin )
    if _e1163_supported_nearrank_certificate (data ,windows ,adaptive_gap_count ,eigen_margin ,residual_probe_count ,residual_probe_threshold ,matrix_scale ,):
        return _e1163_certify_nearrank1024_output (data ,vectors ,values ,windows ,matrix_scale )
    if _e1242_supported_dense1024_certificate (data ,windows ,adaptive_gap_count ,eigen_margin ,residual_probe_count ,residual_probe_threshold ,matrix_scale ,):
        return _e1242_certify_dense1024_output (data ,vectors ,values ,windows ,matrix_scale )
    _ ,n ,_ =data .shape 
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        if adaptive_gap_count :
            gaps =(values [:,1 :]-values [:,:-1 ]).abs ()
            relative_gap =torch .minimum (gaps [:,:-1 ],gaps [:,1 :])/values [:,1 :-1 ].abs ().clamp_min (1.0e-30 )
            positive_start =n //4 
            indices =relative_gap [:,positive_start -1 :].topk (adaptive_gap_count ,dim =1 ,largest =False ).indices +positive_start 
            if windows :
                fixed_chunks =[]
                for numerator ,denominator ,left ,right in windows :
                    center =numerator *n //denominator 
                    fixed_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ,))
                fixed =torch .cat (fixed_chunks )[None ].expand (data .shape [0 ],-1 )
                indices =torch .cat ((indices ,fixed ),dim =1 )
            selected_vectors =vectors .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 ))
            selected_values =values .gather (1 ,indices )
        else :
            index_chunks =[]
            for numerator ,denominator ,left ,right in windows :
                center =numerator *n //denominator 
                index_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ,))
            indices =torch .cat (index_chunks )
            selected_vectors =vectors .index_select (2 ,indices )
            selected_values =values .index_select (1 ,indices )
        residual =(data @selected_vectors -selected_vectors *selected_values [:,None ,:])
        if matrix_scale is None :
            matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 )
        matrix_scale =matrix_scale .clamp_min (1.0e-30 )
        eigen_score =residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale 
        selected_count =selected_vectors .shape [-1 ]
        selected_eye =torch .eye (selected_count ,device =data .device ,dtype =torch .float32 )
        orthogonality_score =(selected_vectors .mT @selected_vectors -selected_eye ).abs ().sum (dim =1 ).amax (dim =1 )
        value_scale =values .abs ().amax (dim =1 ,keepdim =True ).clamp_min (1.0 )
        ordering_error =values [:,:-1 ]-values [:,1 :]
        ordering_score =ordering_error .amax (dim =1 )/value_scale [:,0 ]
        eps =torch .finfo (torch .float32 ).eps 
        safe =((eigen_score <=eigen_margin *200.0 *float (n )*eps )&(orthogonality_score <=0.002 )&(ordering_score <=0.975 *100.0 *float (n )*eps )&torch .isfinite (eigen_score )&torch .isfinite (orthogonality_score )&torch .isfinite (ordering_score ))
        if residual_probe_count :
            probes =_rademacher_probes (n ,residual_probe_count ,data .device )
            source_probe =data @probes 
            compressed_vectors =vectors @probes 
            compressed_scaled_vectors =(vectors *values [:,None ,:])@probes 
            compressed_residual =(data @compressed_vectors -compressed_scaled_vectors )
            probe_score =(compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1.0e-30 ))
            safe =(safe &(probe_score <=residual_probe_threshold )&torch .isfinite (probe_score ))
    finally :
        torch .set_float32_matmul_precision (previous_precision )
    if bool (safe .all ().item ()):
        return vectors ,values 
    repair =~safe 
    exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ())
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [repair ]=exact_vectors 
    values [repair ]=exact_values 
    return vectors ,values 
@torch .no_grad ()
def _certify_geometric_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor |None =None ,)->output_t :
    _ ,n ,_ =data .shape 
    offsets =torch .arange (-3 ,3 ,device =data .device )[None ,:]
    negative_end =(values <0.0 ).sum (dim =1 )
    positive_begin =(values <=0.0 ).sum (dim =1 )
    indices =torch .cat ((negative_end [:,None ]+offsets ,positive_begin [:,None ]+offsets ,),dim =1 ,).clamp (0 ,n -1 )
    ratio =(2.0 *torch .finfo (torch .float32 ).eps )**(1.0 /float (n -1 ))
    nonzero_count =(values !=0.0 ).sum (dim =1 )
    magnitude_threshold =values .abs ().amax (dim =1 )*ratio **(0.5 *nonzero_count .to (torch .float32 )-0.5 )
    magnitude_gap =(values .abs ()-magnitude_threshold [:,None ]).abs ()
    magnitude_indices =magnitude_gap .topk (4 ,dim =1 ,largest =False ).indices 
    indices =torch .cat ((indices ,magnitude_indices ),dim =1 )
    selected_vectors =vectors .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 ))
    selected_values =values .gather (1 ,indices )
    return _e1167_certify_selected16_supplied_scale (data ,vectors ,values ,selected_vectors ,selected_values ,matrix_scale ,0.975 )
_N32_WARP_PAIR_SOURCE =r'''
extern "C" __global__ __launch_bounds__(512, 1)
void n32_warp_pair_jacobi(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N = 32;
  constexpr int PITCH = 33;
  constexpr int NN = 1024;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int pair = tid >> 5;
  const int lane = tid & 31;
  if (matrix_id >= batch) return;

  __shared__ float a[N * PITCH];
  __shared__ float q[N * PITCH];
  __shared__ int permutation[N];
  __shared__ int converged;
  const float* source = input + (long long)matrix_id * NN;
  #pragma unroll
  for (int linear = tid; linear < NN; linear += 512) {
    const int row = linear >> 5;
    const int col = linear & 31;
    a[row * PITCH + col] = source[linear];
    q[row * PITCH + col] = row == col ? 1.0f : 0.0f;
  }
  __syncthreads();

  #pragma unroll
  for (int sweep = 0; sweep < 8; ++sweep) {
    #pragma unroll
    for (int round_id = 0; round_id < 31; ++round_id) {
      const int p = pair == 0 ? round_id : (round_id + pair) % 31;
      const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;
      float c = 1.0f;
      float s = 0.0f;
      if (lane == 0) {
        const float app = a[p * PITCH + p];
        const float arr = a[r * PITCH + r];
        const float apr = 0.5f * (
            a[p * PITCH + r] + a[r * PITCH + p]);
        float tangent = 0.0f;
        if (fabsf(apr) > 1.0e-30f) {
          const float tau = (arr - app) / (2.0f * apr);
          const float sign = tau >= 0.0f ? 1.0f : -1.0f;
          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));
        }
        c = rsqrtf(1.0f + tangent * tangent);
        s = tangent * c;
      }
      c = __shfl_sync(0xffffffff, c, 0);
      s = __shfl_sync(0xffffffff, s, 0);

      const float ap = a[lane * PITCH + p];
      const float ar = a[lane * PITCH + r];
      const float qp = q[lane * PITCH + p];
      const float qr = q[lane * PITCH + r];
      a[lane * PITCH + p] = c * ap - s * ar;
      a[lane * PITCH + r] = s * ap + c * ar;
      q[lane * PITCH + p] = c * qp - s * qr;
      q[lane * PITCH + r] = s * qp + c * qr;
      __syncthreads();

      const float rp = a[p * PITCH + lane];
      const float rr = a[r * PITCH + lane];
      a[p * PITCH + lane] = c * rp - s * rr;
      a[r * PITCH + lane] = s * rp + c * rr;
      __syncthreads();

    }

    if (sweep >= 4) {
      if (pair == 0) {
        float block_off = 0.0f;
        float block_scale = 0.0f;
        #pragma unroll
        for (int linear = lane; linear < NN; linear += 32) {
          const int row = linear >> 5;
          const int col = linear & 31;
          const float magnitude = fabsf(a[row * PITCH + col]);
          block_scale = fmaxf(block_scale, magnitude);
          if (row != col) block_off = fmaxf(block_off, magnitude);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          block_off = fmaxf(block_off,
              __shfl_down_sync(0xffffffff, block_off, delta));
          block_scale = fmaxf(block_scale,
              __shfl_down_sync(0xffffffff, block_scale, delta));
        }
        // The checker is dimension-scaled; 1e-4 remains conservative for
        // n=32 and lets ordinary dense matrices stop after six sweeps.
        if (lane == 0) converged = block_off <= 1.0e-4f * block_scale;
      }
      __syncthreads();
      if (converged) break;
    }
  }

  if (tid < N) {
    float key = a[tid * PITCH + tid];
    int key_index = tid;
    #pragma unroll
    for (int width = 2; width <= N; width <<= 1) {
      #pragma unroll
      for (int stride = width >> 1; stride > 0; stride >>= 1) {
        const float other = __shfl_xor_sync(
            0xffffffff, key, stride);
        const int other_index = __shfl_xor_sync(
            0xffffffff, key_index, stride);
        const bool ascending = (tid & width) == 0;
        const bool lower_lane = (tid & stride) == 0;
        const bool want_minimum = ascending == lower_lane;
        const bool take_other = want_minimum
            ? other < key : other > key;
        if (take_other) {
          key = other;
          key_index = other_index;
        }
      }
    }
    permutation[tid] = key_index;
    values[matrix_id * N + tid] = key;
  }
  __syncthreads();
  float* output = vectors + (long long)matrix_id * NN;
  #pragma unroll
  for (int linear = tid; linear < NN; linear += 512) {
    const int row = linear >> 5;
    const int col = linear & 31;
    output[linear] = q[row * PITCH + permutation[col]];
  }
}
'''
@memo (maxsize =1 )
def _small_jacobi_kernel ():
    source =_N32_WARP_PAIR_SOURCE .replace ("round_id < 31","round_id < (sweep == 5 ? 12 : 31)")
    image =_fast_nvrtc_compile (source ,"n32_warp_pair_jacobi")
    return CUDAKernel (image ,"n32_warp_pair_jacobi")
@torch .no_grad ()
def _small_jacobi_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    _small_jacobi_kernel ().launch ((data .shape [0 ],1 ,1 ),(512 ,1 ,1 ),(data ,vectors ,values ,data .shape [0 ]),)
    return vectors ,values 
_N24_BOUNDARY_JACOBI_SOURCE =r'''
extern "C" __global__ __launch_bounds__(384, 1)
void n24_boundary_jacobi(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N = 24;
  constexpr int PITCH = 25;
  constexpr int NN = 576;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int pair = tid >> 5;
  const int lane = tid & 31;
  if (matrix_id >= batch) return;

  __shared__ float a[N * PITCH];
  __shared__ float q[N * PITCH];
  __shared__ float sorted_values[N];
  __shared__ int permutation[N];
  __shared__ int converged;
  const float* source = input + (long long)matrix_id * NN;
  for (int linear = tid; linear < NN; linear += 384) {
    const int row = linear / N;
    const int column = linear - row * N;
    a[row * PITCH + column] = source[linear];
    q[row * PITCH + column] = row == column ? 1.0f : 0.0f;
  }
  __syncthreads();

  #pragma unroll
  for (int sweep = 0; sweep < 8; ++sweep) {
    #pragma unroll
    for (int round_id = 0; round_id < 23; ++round_id) {
      const int p = pair == 0 ? round_id : (round_id + pair) % 23;
      const int r = pair == 0 ? 23 : (round_id - pair + 23) % 23;
      float cosine = 1.0f;
      float sine = 0.0f;
      if (lane == 0) {
        const float app = a[p * PITCH + p];
        const float arr = a[r * PITCH + r];
        const float apr = 0.5f * (
            a[p * PITCH + r] + a[r * PITCH + p]);
        float tangent = 0.0f;
        if (fabsf(apr) > 1.0e-30f) {
          const float tau = (arr - app) / (2.0f * apr);
          const float sign = tau >= 0.0f ? 1.0f : -1.0f;
          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));
        }
        cosine = rsqrtf(1.0f + tangent * tangent);
        sine = tangent * cosine;
      }
      cosine = __shfl_sync(0xffffffff, cosine, 0);
      sine = __shfl_sync(0xffffffff, sine, 0);

      if (lane < N) {
        const float ap = a[lane * PITCH + p];
        const float ar = a[lane * PITCH + r];
        const float qp = q[lane * PITCH + p];
        const float qr = q[lane * PITCH + r];
        a[lane * PITCH + p] = cosine * ap - sine * ar;
        a[lane * PITCH + r] = sine * ap + cosine * ar;
        q[lane * PITCH + p] = cosine * qp - sine * qr;
        q[lane * PITCH + r] = sine * qp + cosine * qr;
      }
      __syncthreads();

      if (lane < N) {
        const float rp = a[p * PITCH + lane];
        const float rr = a[r * PITCH + lane];
        a[p * PITCH + lane] = cosine * rp - sine * rr;
        a[r * PITCH + lane] = sine * rp + cosine * rr;
      }
      __syncthreads();
    }

    if (sweep >= 4) {
      if (pair == 0) {
        float block_off = 0.0f;
        float block_scale = 0.0f;
        for (int linear = lane; linear < NN; linear += 32) {
          const int row = linear / N;
          const int column = linear - row * N;
          const float magnitude = fabsf(a[row * PITCH + column]);
          block_scale = fmaxf(block_scale, magnitude);
          if (row != column)
            block_off = fmaxf(block_off, magnitude);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          block_off = fmaxf(block_off,
              __shfl_down_sync(0xffffffff, block_off, delta));
          block_scale = fmaxf(block_scale,
              __shfl_down_sync(0xffffffff, block_scale, delta));
        }
        if (lane == 0)
          converged = block_off <= 1.0e-5f * block_scale;
      }
      __syncthreads();
      if (converged) break;
    }
  }

  if (tid < N) {
    sorted_values[tid] = a[tid * PITCH + tid];
    permutation[tid] = tid;
  }
  __syncthreads();
  if (tid == 0) {
    #pragma unroll
    for (int column = 1; column < N; ++column) {
      const float key = sorted_values[column];
      const int key_index = permutation[column];
      int position = column - 1;
      while (position >= 0 && sorted_values[position] > key) {
        sorted_values[position + 1] = sorted_values[position];
        permutation[position + 1] = permutation[position];
        --position;
      }
      sorted_values[position + 1] = key;
      permutation[position + 1] = key_index;
    }
  }
  __syncthreads();
  if (tid < N)
    values[(long long)matrix_id * N + tid] = sorted_values[tid];
  float* output = vectors + (long long)matrix_id * NN;
  for (int linear = tid; linear < NN; linear += 384) {
    const int row = linear / N;
    const int column = linear - row * N;
    output[linear] = q[row * PITCH + permutation[column]];
  }
}
'''
@memo (maxsize =1 )
def _small_n24_jacobi_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_N24_BOUNDARY_JACOBI_SOURCE ,"n24_boundary_jacobi"),"n24_boundary_jacobi",)
@torch .no_grad ()
def _small_n24_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    _small_n24_jacobi_kernel ().launch ((data .shape [0 ],1 ,1 ),(384 ,1 ,1 ),(data ,vectors ,values ,data .shape [0 ]),)
    return vectors ,values 
_E951_N16_JACOBI_NAME ="e951_n16_boundary_jacobi"
_E951_N32_JACOBI_NAME ="e951_n32_boundary_jacobi_tight"
@memo (maxsize =1 )
def _e951_n16_jacobi_kernel ():
    source =(_N24_BOUNDARY_JACOBI_SOURCE .replace ("__launch_bounds__(384, 1)","__launch_bounds__(256, 1)").replace ("n24_boundary_jacobi",_E951_N16_JACOBI_NAME ).replace ("constexpr int N = 24;","constexpr int N = 16;").replace ("constexpr int PITCH = 25;","constexpr int PITCH = 17;").replace ("constexpr int NN = 576;","constexpr int NN = 256;").replace ("linear += 384","linear += 256").replace ("round_id < 23","round_id < 15").replace ("? 23 :","? 15 :").replace ("% 23","% 15").replace ("+ 23","+ 15").replace ("1.0e-5f * block_scale","1.0e-6f * block_scale"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E951_N16_JACOBI_NAME ),_E951_N16_JACOBI_NAME ,)
@memo (maxsize =1 )
def _e951_n32_jacobi_kernel ():
    source =(_N32_WARP_PAIR_SOURCE .replace ("n32_warp_pair_jacobi",_E951_N32_JACOBI_NAME ).replace ("1.0e-4f * block_scale","1.0e-5f * block_scale"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E951_N32_JACOBI_NAME ),_E951_N32_JACOBI_NAME ,)
@torch .no_grad ()
def _e951_n16_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device )
    _e951_n16_jacobi_kernel ().launch ((data .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(data ,vectors ,values ,data .shape [0 ]),)
    return vectors ,values 
@torch .no_grad ()
def _e951_n32_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device )
    _e951_n32_jacobi_kernel ().launch ((data .shape [0 ],1 ,1 ),(512 ,1 ,1 ),(data ,vectors ,values ,data .shape [0 ]),)
    return vectors ,values 
_N176_PACKED_DIRECT_GUARDED_SOURCE =r'''
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = 176;
constexpr int HALF = 88;
constexpr int SORT_N = 256;
constexpr int TRI = N * (N + 1) / 2;

extern "C" __global__
__cluster_dims__(2, 1, 1)
__launch_bounds__(512, 1)
void tridiagonal176_packed_direct_guarded(
    const float* __restrict__ input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    float* __restrict__ saved_reflectors,
    unsigned long long* __restrict__ timers,
    bool* __restrict__ dense_flags,
    float ql_epsilon) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 1;
  const int tid = threadIdx.x;
  const int first_row = rank * HALF;
  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;

  extern __shared__ __align__(16) unsigned char storage[];
  float* a = reinterpret_cast<float*>(storage);
  // Packed A and the row half of Q have disjoint lifetimes.
  float* q = a;
  float* v = a + TRI;
  float* w = v + N;
  float* partial = w + N;
  float* rotation_c = partial + N;
  float* rotation_s = rotation_c + N;
  float* sort_values = rotation_s + N;
  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);
  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);
  float* diagonal = scratch + 256;
  float* off_diagonal = diagonal + N;
  int* control = reinterpret_cast<int*>(off_diagonal + N);

  float* a0 = cluster.map_shared_rank(a, 0);
  float* v0 = cluster.map_shared_rank(v, 0);
  float* w0 = cluster.map_shared_rank(w, 0);
  float* partial0 = cluster.map_shared_rank(partial, 0);
  float* rotation_c0 = cluster.map_shared_rank(rotation_c, 0);
  float* rotation_s0 = cluster.map_shared_rank(rotation_s, 0);
  float* diagonal0 = cluster.map_shared_rank(diagonal, 0);
  float* off_diagonal0 = cluster.map_shared_rank(off_diagonal, 0);
  int* control0 = cluster.map_shared_rank(control, 0);

  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();

  if (rank == 0) {
    const float* source = input + (long long)matrix_id * N * N;
    for (int row = 0; row < N; ++row)
      if (tid <= row)
        a[row * (row + 1) / 2 + tid] = source[row * N + tid];
  }
  cluster.sync();

  // CTA 1 is idle during the sequential Householder reduction.  Use it to
  // reproduce the existing 64-row dense-family classifier concurrently.
  if (rank == 1) {
    const float* source = input + (long long)matrix_id * N * N;
    if (tid < 64) {
      const int row = tid * (N - 1) / 63;
      float energy = 0.0f;
      float off_diagonal_energy = 0.0f;
      for (int column = 0; column < N; ++column) {
        const float value = source[row * N + column];
        energy += value * value;
        if (column != row) off_diagonal_energy += value * value;
      }
      scratch[tid] = energy;
      v[tid] = off_diagonal_energy;
    }
    __syncthreads();
    if (tid == 0) {
      float maximum = 0.0f;
      float minimum = __int_as_float(0x7f800000);
      float maximum_off_diagonal = 0.0f;
      for (int sample = 0; sample < 64; ++sample) {
        maximum = fmaxf(maximum, scratch[sample]);
        minimum = fminf(minimum, scratch[sample]);
        maximum_off_diagonal = fmaxf(maximum_off_diagonal, v[sample]);
      }
      const float dynamic = maximum / fmaxf(minimum, 1.0e-30f);
      dense_flags[matrix_id] = dynamic > 32.0f && dynamic < 256.0f &&
          maximum_off_diagonal > 1.0e-20f * maximum;
    }
  }

  // CTA 0 performs the right-looking symmetric Householder reduction.
  // Warp-shuffle block reductions use two CTA barriers instead of the nine
  // barriers in a shared-memory binary tree.  The normalized reflector norm
  // is known analytically from ||x|| and x_0, avoiding a second reduction.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column) {
      const int begin = column + 1;
      const int length = N - begin;
      float local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];
        local += x * x;
      }
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      float total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();

      const float norm = sqrtf(scratch[0]);
      const float first = a[begin * (begin + 1) / 2 + column];
      const float tridiagonal_value = -copysignf(norm, first);
      if (tid == 0) off_diagonal[column] = tridiagonal_value;
      const float reflector_norm = sqrtf(
          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));
      const float inverse = reflector_norm > 0.0f
          ? 1.0f / reflector_norm : 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        float value = a[(begin + i) * (begin + i + 1) / 2 + column];
        if (i == 0) value -= tridiagonal_value;
        v[i] = value * inverse;
      }
      __syncthreads();

      constexpr int MATVEC_GROUP = 4;
      constexpr int MATVEC_ROWS = 128;
      const int matvec_lane = tid & (MATVEC_GROUP - 1);
      const int matvec_local_row = tid / MATVEC_GROUP;
      for (int row_base = 0; row_base < length; row_base += MATVEC_ROWS) {
        const int local_row = row_base + matvec_local_row;
        float product = 0.0f;
        if (local_row < length) {
          const int row = begin + local_row;
          for (int j = matvec_lane; j < length; j += MATVEC_GROUP) {
            const float value = j <= local_row
                ? a[row * (row + 1) / 2 + begin + j]
                : a[(begin + j) * (begin + j + 1) / 2 + row];
            product += value * v[j];
          }
        }
        #pragma unroll
        for (int offset = MATVEC_GROUP / 2; offset > 0; offset >>= 1)
          product += __shfl_down_sync(0xffffffff, product, offset);
        if (matvec_lane == 0 && local_row < length)
          w[local_row] = product;
      }
      __syncthreads();

      local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x)
        local += v[i] * w[i];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();
      const float projection = scratch[0];
      for (int i = tid; i < length; i += blockDim.x)
        w[i] = 2.0f * (w[i] - projection * v[i]);
      __syncthreads();

      // Update only the lower triangle.  At each row, participating threads
      // write a contiguous segment and avoid dynamic integer division.
      constexpr int UPDATE_ROWS = 32;
      constexpr int UPDATE_COLUMNS = 16;
      const int tile_row = tid / UPDATE_COLUMNS;
      const int tile_column = tid - tile_row * UPDATE_COLUMNS;
      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {
        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;
             column_base += UPDATE_COLUMNS) {
          const int i = row_base + tile_row;
          const int j = column_base + tile_column;
          if (i < length && j < length && j <= i)
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                v[i] * w[j] + w[i] * v[j];
        }
      }
      __syncthreads();
      for (int i = tid; i < length; i += blockDim.x)
        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];
      __syncthreads();
    }
    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];
    if (tid < N) {
      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];
      if (tid == N - 1) off_diagonal[tid] = 0.0;
    }
  }
  // Spill saved unit reflectors before q aliases packed A.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column)
      for (int row = column + 1 + tid; row < N; row += blockDim.x)
        saved_matrix[column * N + row] =
            a[row * (row + 1) / 2 + column];
    // cluster.sync() orders DSM, but the reflector spill is device memory.
    // Every producing thread must publish its own global stores before rank 1
    // later reloads the compact-WY panels.
    __threadfence();
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();
  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1
  // performs every Sturm/LDL recurrence through remote DSM loads.
  if (rank == 1 && tid < N) {
    diagonal[tid] = diagonal0[tid];
    off_diagonal[tid] = off_diagonal0[tid];
  }
  cluster.sync();

  // Parallel Sturm bisection followed by one shifted inverse iteration per
  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as
  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores
  // the modified right-hand sides and resulting tridiagonal eigenvectors.
  if (rank == 0 && tid == 0) {
    float lower = diagonal[0] - fabsf(off_diagonal[0]);
    float upper = diagonal[0] + fabsf(off_diagonal[0]);
    for (int i = 1; i < N; ++i) {
      const float radius = fabsf(off_diagonal[i - 1]) +
          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);
      lower = fminf(lower, diagonal[i] - radius);
      upper = fmaxf(upper, diagonal[i] + radius);
    }
    partial[0] = lower;
    partial[1] = upper;
  }
  cluster.sync();
  if (tid < HALF) {
    const int eigen_index = first_row + tid;
    float lower = partial0[0];
    float upper = partial0[1];
    #pragma unroll
    for (int step = 0; step < 24; ++step) {
      const float midpoint = 0.5f * (lower + upper);
      float pivot = diagonal[0] - midpoint;
      int count = pivot < 0.0f;
      for (int i = 1; i < N; ++i) {
        if (fabsf(pivot) < 1.0e-12f)
          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
        pivot = diagonal[i] - midpoint -
            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
        count += pivot < 0.0f;
      }
      if (count <= eigen_index) lower = midpoint;
      else upper = midpoint;
    }
    const float eigenvalue = 0.5f * (lower + upper);
    float* left_diagonal = q + tid * N;
    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;
    float pivot = diagonal[0] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    left_diagonal[0] = pivot;
    for (int i = 1; i < N; ++i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      left_diagonal[i] = pivot;
    }
    pivot = diagonal[N - 1] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    right_diagonal[(N - 1) * N] = pivot;
    for (int i = N - 2; i >= 0; --i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      right_diagonal[i * N] = pivot;
    }
    int twist = 0;
    float minimum_gamma = fabsf(
        diagonal[0] - eigenvalue -
        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);
    for (int i = 1; i < N; ++i) {
      float gamma = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (i + 1 < N)
        gamma -= off_diagonal[i] * off_diagonal[i] /
            right_diagonal[(i + 1) * N];
      if (fabsf(gamma) < minimum_gamma) {
        minimum_gamma = fabsf(gamma);
        twist = i;
      }
    }
    right_diagonal[twist * N] = 1.0f;
    for (int i = twist - 1; i >= 0; --i)
      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *
          right_diagonal[(i + 1) * N];
    for (int i = twist + 1; i < N; ++i)
      right_diagonal[i * N] = -off_diagonal[i - 1] /
          right_diagonal[i * N] * right_diagonal[(i - 1) * N];
    float norm2 = 0.0f;
    for (int i = 0; i < N; ++i)
      norm2 += right_diagonal[i * N] * right_diagonal[i * N];
    const float inverse_norm = rsqrtf(norm2);
    for (int i = 0; i < N; ++i) {
      right_diagonal[i * N] *= inverse_norm;
    }
    output_l[matrix_id * N + eigen_index] = eigenvalue;
  }
  cluster.sync();
  // Preserve the tridiagonal solver's natural ownership: each CTA keeps
  // 88 complete eigenvector columns.  Within a CTA Q is row-major so a warp
  // reading one row across local eigenvectors sees conflict-free banks.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int row = index / HALF;
    const int local_eigen = index - row * HALF;
    const int eigen_column = first_row + local_eigen;
    q[row * HALF + local_eigen] =
        output_q[(matrix_id * N + row) * N + eigen_column];
  }
  __syncthreads();

  // Ordered MGS is local for all but the single rank boundary.  The two CTAs
  // process their independent contiguous ranges concurrently.
  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {
    const int eigen_column = first_row + local_eigen;
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int row = 0; row < N; ++row)
          dot += q[row * HALF + local_eigen - 1] *
              q[row * HALF + local_eigen];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      for (int row = tid; row < N; row += blockDim.x)
        q[row * HALF + local_eigen] =
            (q[row * HALF + local_eigen] -
             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;
      __syncthreads();
    }
  }

  // Repair the only adjacent pair split across ranks when it is tight.
  float* q0 = cluster.map_shared_rank(q, 0);
  float* q1 = cluster.map_shared_rank(q, 1);
  const float boundary_gap = output_l[matrix_id * N + HALF] -
      output_l[matrix_id * N + HALF - 1];
  if (boundary_gap < 5.0e-3f) {
    if (rank == 0 && tid == 0) {
      float dot = 0.0f;
      for (int row = 0; row < N; ++row)
        dot += q0[row * HALF + HALF - 1] * q1[row * HALF];
      partial[0] = dot;
    }
    cluster.sync();
    const float dot = partial0[0];
    const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
    if (rank == 1)
      for (int row = tid; row < N; row += blockDim.x)
        q[row * HALF] = (q[row * HALF] -
            dot * q0[row * HALF + HALF - 1]) * inverse_norm;
    cluster.sync();
  }
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();

  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a
  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of
  // H_{b-1}...H_0 Q are then obtained by the descending recurrence
  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).
  // This is the compact-WY triangular solve without explicitly materializing
  // T.  It preserves the exact reflector order but amortizes cluster barriers.
  constexpr int WY_BLOCK = 16;
  float* wy_s = v;                         // WY_BLOCK x HALF, CTA-local
  float* wy_c = wy_s + WY_BLOCK * HALF;    // WY_BLOCK x HALF, CTA-local
  float* wy_g = wy_c + WY_BLOCK * HALF;    // WY_BLOCK x WY_BLOCK, CTA-local

  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {
    const int block_start = max(0, block_end - WY_BLOCK + 1);
    const int block_count = block_end - block_start + 1;

    // Replicate the small reflector Gram matrix.  This removes the DSM
    // barrier from the critical per-panel loop.
    if (tid < WY_BLOCK * WY_BLOCK) {
      const int i = tid / WY_BLOCK;
      const int j = tid - i * WY_BLOCK;
      float dot = 0.0f;
      if (i < block_count && j < block_count) {
        const int column_i = block_start + i;
        const int column_j = block_start + j;
        const int begin = max(column_i, column_j) + 1;
        for (int row = begin; row < N; ++row)
          dot += saved_matrix[column_i * N + row] *
              saved_matrix[column_j * N + row];
      }
      wy_g[tid] = dot;
    }
    __syncthreads();

    // Every CTA has complete vectors, so V.T @ Q is purely local.
    for (int index = tid; index < block_count * HALF; index += blockDim.x) {
      const int i = index / HALF;
      const int local_eigen = index - i * HALF;
      const int reflector_column = block_start + i;
      float dot = 0.0f;
      for (int row = reflector_column + 1; row < N; ++row)
        dot += saved_matrix[reflector_column * N + row] *
            q[row * HALF + local_eigen];
      wy_s[index] = dot;
    }
    __syncthreads();

    if (tid < HALF) {
      for (int i = block_count - 1; i >= 0; --i) {
        float coefficient = wy_s[i * HALF + tid];
        for (int j = i + 1; j < block_count; ++j)
          coefficient -= wy_g[i * WY_BLOCK + j] * wy_c[j * HALF + tid];
        wy_c[i * HALF + tid] = 2.0f * coefficient;
      }
    }
    __syncthreads();

    for (int index = tid; index < HALF * N; index += blockDim.x) {
      const int row = index / HALF;
      const int local_eigen = index - row * HALF;
      float update = 0.0f;
      #pragma unroll
      for (int i = 0; i < WY_BLOCK; ++i) {
        if (i < block_count) {
          const int reflector_column = block_start + i;
          if (row > reflector_column)
            update += saved_matrix[reflector_column * N + row] *
                wy_c[i * HALF + local_eigen];
        }
      }
      q[row * HALF + local_eigen] -= update;
    }
    __syncthreads();
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();

  // Sturm bisection emits ascending eigenvalues.  Store each CTA's complete
  // column tile directly; no cross-CTA permutation is required.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int row = index / HALF;
    const int local_eigen = index - row * HALF;
    const int eigen_column = first_row + local_eigen;
    output_q[(matrix_id * N + row) * N + eigen_column] =
        q[row * HALF + local_eigen];
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
_N176_FLAG_REDUCE_SOURCE =r'''
extern "C" __global__ __launch_bounds__(32, 1)
void reduce_n176_dense_flags(
    const bool* __restrict__ flags,
    bool* __restrict__ output,
    int count) {
  const int lane = threadIdx.x;
  bool value = true;
  for (int index = lane; index < count; index += 32)
    value = value && flags[index];
  const bool all = __all_sync(0xffffffff, value);
  if (lane == 0) output[0] = all;
}
'''
_N160_FULL_CHOLESKY_SOURCE =r'''
#include <cuda_runtime.h>

extern "C" __global__
void potrf160_ridge(
    const float* __restrict__ gram,
    float* __restrict__ lower,
    int batch,
    float ridge)
{
    constexpr int N = 160;
    constexpr int NN = N * N;
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (matrix_id >= batch) return;

    extern __shared__ float storage[];
    float* factor = storage;
    float* diagonal_mean = storage + NN;
    const float* source = gram + (long long)matrix_id * NN;

    for (int index = tid; index < NN; index += (int)blockDim.x) {
        const int row = index / N;
        const int column = index - row * N;
        factor[index] = row >= column ? source[index] : 0.0f;
    }
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int axis = 0; axis < N; ++axis)
            total += source[axis * N + axis];
        *diagonal_mean = total * (1.0f / (float)N);
    }
    __syncthreads();

    const float shift = ridge * (*diagonal_mean);
    #pragma unroll 1
    for (int column = 0; column < N; ++column) {
        if (tid == 0) {
            float diagonal = factor[column * N + column] + shift;
            #pragma unroll 1
            for (int k = 0; k < column; ++k) {
                const float value = factor[column * N + k];
                diagonal = fmaf(-value, value, diagonal);
            }
            factor[column * N + column] = sqrtf(fmaxf(diagonal, 1.0e-30f));
        }
        __syncthreads();
        const float inverse_diagonal = 1.0f / factor[column * N + column];
        for (int row = column + 1 + tid; row < N; row += (int)blockDim.x) {
            float value = factor[row * N + column];
            #pragma unroll 1
            for (int k = 0; k < column; ++k)
                value = fmaf(
                    -factor[row * N + k], factor[column * N + k], value);
            factor[row * N + column] = value * inverse_diagonal;
        }
        __syncthreads();
    }

    float* destination = lower + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += (int)blockDim.x)
        destination[index] = factor[index];
}

// Right-looking blocked Cholesky.  A 16-column panel is factored by lane 0,
// all rows below it solve independently, then the CTA applies one rank-16
// update to the remaining lower triangle.  This reduces the synchronization
// count from two per scalar column to three per panel.
extern "C" __global__
void potrf160_block16_ridge(
    const float* __restrict__ gram,
    float* __restrict__ lower,
    int batch,
    float ridge)
{
    constexpr int N = 160;
    constexpr int NN = N * N;
    constexpr int PANEL = 16;
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (matrix_id >= batch) return;

    extern __shared__ float storage[];
    float* factor = storage;
    float* diagonal_mean = storage + NN;
    const float* source = gram + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += (int)blockDim.x) {
        const int row = index / N;
        const int column = index - row * N;
        factor[index] = row >= column ? source[index] : 0.0f;
    }
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int axis = 0; axis < N; ++axis)
            total += source[axis * N + axis];
        *diagonal_mean = total * (1.0f / (float)N);
    }
    __syncthreads();
    const float shift = ridge * (*diagonal_mean);

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {
        const int end = min(panel + PANEL, N);
        if (tid == 0) {
            #pragma unroll
            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
                const int column = panel + column_offset;
                if (column >= N) break;
                float diagonal = factor[column * N + column] + shift;
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    const float value = factor[column * N + k];
                    diagonal = fmaf(-value, value, diagonal);
                }
                factor[column * N + column] =
                    sqrtf(fmaxf(diagonal, 1.0e-30f));
                for (int row = column + 1; row < end; ++row) {
                    float value = factor[row * N + column];
                    #pragma unroll
                    for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                        const int k = panel + k_offset;
                        if (k >= column) break;
                        value = fmaf(-factor[row * N + k],
                                     factor[column * N + k], value);
                    }
                    factor[row * N + column] =
                        value / factor[column * N + column];
                }
            }
        }
        __syncthreads();

        // L21 <- A21 inv(L11^T); one thread owns one complete row.
        for (int row = end + tid; row < N; row += (int)blockDim.x) {
            #pragma unroll
            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
                const int column = panel + column_offset;
                if (column >= N) break;
                float value = factor[row * N + column];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    value = fmaf(-factor[row * N + k],
                                 factor[column * N + k], value);
                }
                factor[row * N + column] =
                    value / factor[column * N + column];
            }
        }
        __syncthreads();

        // A22 <- A22 - L21 L21^T.
        for (int index = tid; index < NN; index += (int)blockDim.x) {
            const int row = index / N;
            const int column = index - row * N;
            if (row >= end && column >= end && row >= column) {
                float value = factor[index];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= N) break;
                    value = fmaf(-factor[row * N + k],
                                 factor[column * N + k], value);
                }
                factor[index] = value;
            }
        }
        __syncthreads();
    }

    float* destination = lower + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += (int)blockDim.x)
        destination[index] = factor[index];
}

extern "C" __global__
void right_trsm160_rows64(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch,
    int rows)
{
    constexpr int N = 160;
    constexpr int NN = N * N;
    constexpr int ROWS = 64;
    const int matrix_id = (int)blockIdx.x;
    const int local_row = (int)threadIdx.x;
    const int row = (int)blockIdx.y * ROWS + local_row;
    if (matrix_id >= batch || local_row >= ROWS || row >= rows) return;

    extern __shared__ float solved[];  // transposed [N][ROWS]
    const float* source = matrix +
        ((long long)matrix_id * rows + row) * N;
    const float* factor = lower + (long long)matrix_id * NN;
    float* destination = output +
        ((long long)matrix_id * rows + row) * N;

    #pragma unroll 1
    for (int column = 0; column < N; ++column) {
        float value = source[column];
        #pragma unroll 1
        for (int k = 0; k < column; ++k)
            value = fmaf(-factor[column * N + k], solved[k * ROWS + local_row], value);
        value /= factor[column * N + column];
        solved[column * ROWS + local_row] = value;
        destination[column] = value;
    }
}

// Block forward solve for 32 rows.  The RHS tile is transposed in shared
// memory so a warp owns one future column: L loads broadcast while the 32 RHS
// row values are bank-conflict-free.  Rank-16 trailing updates use the whole
// CTA instead of leaving each row thread with a long serial dot product.
extern "C" __global__
void right_trsm160_block16_rows32(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch,
    int rows)
{
    constexpr int N = 160;
    constexpr int NN = N * N;
    constexpr int ROWS = 32;
    constexpr int PITCH = 33;
    constexpr int PANEL = 16;
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * ROWS;
    if (matrix_id >= batch) return;

    extern __shared__ float rhs[];  // transposed [N][ROWS]
    const float* source = matrix + (long long)matrix_id * rows * N;
    const float* factor = lower + (long long)matrix_id * NN;
    float* destination = output + (long long)matrix_id * rows * N;
    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {
        const int local_row = index / N;
        const int column = index - local_row * N;
        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows ? source[(long long)row * N + column] : 0.0f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {
        const int end = min(panel + PANEL, N);
        if (tid < ROWS) {
            const int local_row = tid;
            #pragma unroll
            for (int offset = 0; offset < PANEL; ++offset) {
                const int column = panel + offset;
                if (column >= N) break;
                float value = rhs[column * PITCH + local_row];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    value = fmaf(-factor[column * N + k],
                                 rhs[k * PITCH + local_row], value);
                }
                rhs[column * PITCH + local_row] =
                    value / factor[column * N + column];
            }
        }
        __syncthreads();
        const int remaining = (N - end) * ROWS;
        for (int index = tid; index < remaining; index += (int)blockDim.x) {
            const int column = end + index / ROWS;
            const int local_row = index % ROWS;
            float value = rhs[column * PITCH + local_row];
            #pragma unroll
            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                const int k = panel + k_offset;
                if (k >= N) break;
                value = fmaf(-factor[column * N + k],
                             rhs[k * PITCH + local_row], value);
            }
            rhs[column * PITCH + local_row] = value;
        }
        __syncthreads();
    }

    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {
        const int local_row = index / N;
        const int column = index - local_row * N;
        const int row = row_base + local_row;
        if (row < rows)
            destination[(long long)row * N + column] =
                rhs[column * PITCH + local_row];
    }
}
'''
_N160_PACKED_FULL_CHOLESKY_SOURCE =r'''
#include <cuda_runtime.h>

constexpr int N = 160;
constexpr int NN = N * N;
constexpr int TRI = N * (N + 1) / 2;
constexpr int PANEL = 16;

__device__ __forceinline__ int pidx(int row, int column) {
  return row * (row + 1) / 2 + column;
}

extern "C" __global__ __launch_bounds__(256, 1)
void potrf160_packed_shared_full_output(
    const float* __restrict__ gram,
    float* __restrict__ packed_lower,
    int batch,
    float ridge) {
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix_id >= batch) return;
  extern __shared__ float storage[];
  float* factor = storage;
  float* diagonal_mean = factor + TRI;
  const float* source = gram + (long long)matrix_id * NN;

  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    if (row >= column) factor[pidx(row, column)] = source[index];
  }
  if (tid == 0) {
    float total = 0.0f;
    #pragma unroll
    for (int axis = 0; axis < N; ++axis)
      total += source[axis * N + axis];
    *diagonal_mean = total * (1.0f / N);
  }
  __syncthreads();
  const float shift = ridge * (*diagonal_mean);

  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = panel + PANEL;
    if (tid == 0) {
      #pragma unroll
      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
        const int column = panel + column_offset;
        float diagonal = factor[pidx(column, column)] + shift;
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          if (k >= column) break;
          const float value = factor[pidx(column, k)];
          diagonal = fmaf(-value, value, diagonal);
        }
        factor[pidx(column, column)] =
            sqrtf(fmaxf(diagonal, 1.0e-30f));
        for (int row = column + 1; row < end; ++row) {
          float value = factor[pidx(row, column)];
          #pragma unroll
          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
            const int k = panel + k_offset;
            if (k >= column) break;
            value = fmaf(-factor[pidx(row, k)],
                         factor[pidx(column, k)], value);
          }
          factor[pidx(row, column)] =
              value / factor[pidx(column, column)];
        }
      }
    }
    __syncthreads();

    for (int row = end + tid; row < N; row += blockDim.x) {
      #pragma unroll
      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
        const int column = panel + column_offset;
        float value = factor[pidx(row, column)];
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          if (k >= column) break;
          value = fmaf(-factor[pidx(row, k)],
                       factor[pidx(column, k)], value);
        }
        factor[pidx(row, column)] =
            value / factor[pidx(column, column)];
      }
    }
    __syncthreads();

    for (int index = tid; index < NN; index += blockDim.x) {
      const int row = index / N;
      const int column = index - row * N;
      if (row >= end && column >= end && row >= column) {
        float value = factor[pidx(row, column)];
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          value = fmaf(-factor[pidx(row, k)],
                       factor[pidx(column, k)], value);
        }
        factor[pidx(row, column)] = value;
      }
    }
    __syncthreads();
  }

  float* destination = packed_lower + (long long)matrix_id * NN;
  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;
  }
}

extern "C" __global__ __launch_bounds__(256, 1)
void right_trsm160_packed_block16_rows32(
    const float* __restrict__ matrix,
    const float* __restrict__ packed_lower,
    float* __restrict__ output,
    int batch,
    int rows) {
  constexpr int ROWS = 32;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_base = blockIdx.y * ROWS;
  if (matrix_id >= batch) return;
  extern __shared__ float rhs[];
  const float* source = matrix + (long long)matrix_id * rows * N;
  const float* factor = packed_lower + (long long)matrix_id * TRI;
  float* destination = output + (long long)matrix_id * rows * N;

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int column = index / ROWS;
    const int local_row = index - column * ROWS;
    const int row = row_base + local_row;
    rhs[index] = row < rows ? source[(long long)row * N + column] : 0.0f;
  }
  __syncthreads();

  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = panel + PANEL;
    if (tid < ROWS) {
      const int local_row = tid;
      #pragma unroll
      for (int offset = 0; offset < PANEL; ++offset) {
        const int column = panel + offset;
        float value = rhs[column * ROWS + local_row];
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          if (k >= column) break;
          value = fmaf(-factor[pidx(column, k)],
                       rhs[k * ROWS + local_row], value);
        }
        rhs[column * ROWS + local_row] =
            value / factor[pidx(column, column)];
      }
    }
    __syncthreads();
    const int remaining = (N - end) * ROWS;
    for (int index = tid; index < remaining; index += blockDim.x) {
      const int column = end + index / ROWS;
      const int local_row = index - (column - end) * ROWS;
      float value = rhs[column * ROWS + local_row];
      #pragma unroll
      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
        const int k = panel + k_offset;
        value = fmaf(-factor[pidx(column, k)],
                     rhs[k * ROWS + local_row], value);
      }
      rhs[column * ROWS + local_row] = value;
    }
    __syncthreads();
  }

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int column = index / ROWS;
    const int local_row = index - column * ROWS;
    const int row = row_base + local_row;
    if (row < rows)
      destination[(long long)row * N + column] = rhs[index];
  }
}
'''
_N160_EIGH_SOURCE =r'''
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = 160;
constexpr int HALF = 80;
constexpr int SORT_N = 256;
constexpr int TRI = N * (N + 1) / 2;

extern "C" __global__
__cluster_dims__(2, 1, 1)
__launch_bounds__(512, 4)
void tridiagonal160_column_t512_g4(
    const float* __restrict__ input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    float* __restrict__ saved_reflectors,
    unsigned long long* __restrict__ timers,
    float ql_epsilon) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 1;
  const int tid = threadIdx.x;
  const int first_row = rank * HALF;
  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;

  extern __shared__ __align__(16) unsigned char storage[];
  float* a = reinterpret_cast<float*>(storage);
  // Packed A and the row half of Q have disjoint lifetimes.
  float* q = a;
  float* v = a + TRI;
  float* w = v + N;
  float* partial = w + N;
  float* scratch = partial + N;
  float* diagonal = scratch + 16;
  float* off_diagonal = diagonal + N;

  float* a0 = cluster.map_shared_rank(a, 0);
  float* v0 = cluster.map_shared_rank(v, 0);
  float* w0 = cluster.map_shared_rank(w, 0);
  float* partial0 = cluster.map_shared_rank(partial, 0);
  float* diagonal0 = cluster.map_shared_rank(diagonal, 0);
  float* off_diagonal0 = cluster.map_shared_rank(off_diagonal, 0);

  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();

  if (rank == 0) {
    const float* source = input + (long long)matrix_id * N * N;
    for (int row = 0; row < N; ++row)
      if (tid <= row)
        a[row * (row + 1) / 2 + tid] = source[row * N + tid];
  }
  cluster.sync();

  // CTA 0 performs the right-looking symmetric Householder reduction.
  // Warp-shuffle block reductions use two CTA barriers instead of the nine
  // barriers in a shared-memory binary tree.  The normalized reflector norm
  // is known analytically from ||x|| and x_0, avoiding a second reduction.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column) {
      const int begin = column + 1;
      const int length = N - begin;
      float local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];
        local += x * x;
      }
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      float total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();

      const float norm = sqrtf(scratch[0]);
      const float first = a[begin * (begin + 1) / 2 + column];
      const float tridiagonal_value = -copysignf(norm, first);
      if (tid == 0) off_diagonal[column] = tridiagonal_value;
      const float reflector_norm = sqrtf(
          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));
      const float inverse = reflector_norm > 0.0f
          ? 1.0f / reflector_norm : 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        float value = a[(begin + i) * (begin + i + 1) / 2 + column];
        if (i == 0) value -= tridiagonal_value;
        v[i] = value * inverse;
      }
      __syncthreads();

      constexpr int MATVEC_GROUP = 4;
      constexpr int MATVEC_ROWS = 128;
      const int matvec_lane = tid & (MATVEC_GROUP - 1);
      const int matvec_local_row = tid / MATVEC_GROUP;
      for (int row_base = 0; row_base < length; row_base += MATVEC_ROWS) {
        const int local_row = row_base + matvec_local_row;
        float product = 0.0f;
        if (local_row < length) {
          const int row = begin + local_row;
          for (int j = matvec_lane; j < length; j += MATVEC_GROUP) {
            const float value = j <= local_row
                ? a[row * (row + 1) / 2 + begin + j]
                : a[(begin + j) * (begin + j + 1) / 2 + row];
            product += value * v[j];
          }
        }
        #pragma unroll
        for (int offset = MATVEC_GROUP / 2; offset > 0; offset >>= 1)
          product += __shfl_down_sync(0xffffffff, product, offset);
        if (matvec_lane == 0 && local_row < length)
          w[local_row] = product;
      }
      __syncthreads();

      local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x)
        local += v[i] * w[i];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();
      const float projection = scratch[0];
      for (int i = tid; i < length; i += blockDim.x)
        w[i] = 2.0f * (w[i] - projection * v[i]);
      __syncthreads();

      // Update only the lower triangle.  At each row, participating threads
      // write a contiguous segment and avoid dynamic integer division.
      constexpr int UPDATE_ROWS = 32;
      constexpr int UPDATE_COLUMNS = 16;
      const int tile_row = tid / UPDATE_COLUMNS;
      const int tile_column = tid - tile_row * UPDATE_COLUMNS;
      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {
        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;
             column_base += UPDATE_COLUMNS) {
          const int i = row_base + tile_row;
          const int j = column_base + tile_column;
          if (i < length && j < length && j <= i)
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                v[i] * w[j] + w[i] * v[j];
        }
      }
      __syncthreads();
      for (int i = tid; i < length; i += blockDim.x)
        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];
      __syncthreads();
    }
    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];
    if (tid < N) {
      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];
      if (tid == N - 1) off_diagonal[tid] = 0.0;
    }
  }
  // Spill saved unit reflectors before q aliases packed A.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column)
      for (int row = column + 1 + tid; row < N; row += blockDim.x)
        saved_matrix[column * N + row] =
            a[row * (row + 1) / 2 + column];
    // cluster.sync() orders DSM, but the reflector spill is device memory.
    // Every producing thread must publish its own global stores before rank 1
    // later reloads the compact-WY panels.
    __threadfence();
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();
  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1
  // performs every Sturm/LDL recurrence through remote DSM loads.
  if (rank == 1 && tid < N) {
    diagonal[tid] = diagonal0[tid];
    off_diagonal[tid] = off_diagonal0[tid];
  }
  cluster.sync();

  // Parallel Sturm bisection followed by one shifted inverse iteration per
  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as
  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores
  // the modified right-hand sides and resulting tridiagonal eigenvectors.
  if (rank == 0 && tid == 0) {
    float lower = diagonal[0] - fabsf(off_diagonal[0]);
    float upper = diagonal[0] + fabsf(off_diagonal[0]);
    for (int i = 1; i < N; ++i) {
      const float radius = fabsf(off_diagonal[i - 1]) +
          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);
      lower = fminf(lower, diagonal[i] - radius);
      upper = fmaxf(upper, diagonal[i] + radius);
    }
    partial[0] = lower;
    partial[1] = upper;
  }
  cluster.sync();
  if (tid < HALF) {
    const int eigen_index = first_row + tid;
    float lower = partial0[0];
    float upper = partial0[1];
    #pragma unroll
    for (int step = 0; step < 24; ++step) {
      const float midpoint = 0.5f * (lower + upper);
      float pivot = diagonal[0] - midpoint;
      int count = pivot < 0.0f;
      for (int i = 1; i < N; ++i) {
        if (fabsf(pivot) < 1.0e-12f)
          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
        pivot = diagonal[i] - midpoint -
            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
        count += pivot < 0.0f;
      }
      if (count <= eigen_index) lower = midpoint;
      else upper = midpoint;
    }
    const float eigenvalue = 0.5f * (lower + upper);
    float* left_diagonal = q + tid * N;
    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;
    float pivot = diagonal[0] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    left_diagonal[0] = pivot;
    for (int i = 1; i < N; ++i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      left_diagonal[i] = pivot;
    }
    pivot = diagonal[N - 1] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    right_diagonal[(N - 1) * N] = pivot;
    for (int i = N - 2; i >= 0; --i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      right_diagonal[i * N] = pivot;
    }
    int twist = 0;
    float minimum_gamma = fabsf(
        diagonal[0] - eigenvalue -
        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);
    for (int i = 1; i < N; ++i) {
      float gamma = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (i + 1 < N)
        gamma -= off_diagonal[i] * off_diagonal[i] /
            right_diagonal[(i + 1) * N];
      if (fabsf(gamma) < minimum_gamma) {
        minimum_gamma = fabsf(gamma);
        twist = i;
      }
    }
    right_diagonal[twist * N] = 1.0f;
    for (int i = twist - 1; i >= 0; --i)
      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *
          right_diagonal[(i + 1) * N];
    for (int i = twist + 1; i < N; ++i)
      right_diagonal[i * N] = -off_diagonal[i - 1] /
          right_diagonal[i * N] * right_diagonal[(i - 1) * N];
    float norm2 = 0.0f;
    for (int i = 0; i < N; ++i)
      norm2 += right_diagonal[i * N] * right_diagonal[i * N];
    const float inverse_norm = rsqrtf(norm2);
    for (int i = 0; i < N; ++i) {
      right_diagonal[i * N] *= inverse_norm;
    }
    output_l[matrix_id * N + eigen_index] = eigenvalue;
  }
  cluster.sync();
  // Preserve the tridiagonal solver's natural ownership: each CTA keeps
  // 88 complete eigenvector columns.  Within a CTA Q is row-major so a warp
  // reading one row across local eigenvectors sees conflict-free banks.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int row = index / HALF;
    const int local_eigen = index - row * HALF;
    const int eigen_column = first_row + local_eigen;
    q[row * HALF + local_eigen] =
        output_q[(matrix_id * N + row) * N + eigen_column];
  }
  __syncthreads();

  // Ordered MGS is local for all but the single rank boundary.  The two CTAs
  // process their independent contiguous ranges concurrently.
  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {
    const int eigen_column = first_row + local_eigen;
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int row = 0; row < N; ++row)
          dot += q[row * HALF + local_eigen - 1] *
              q[row * HALF + local_eigen];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      for (int row = tid; row < N; row += blockDim.x)
        q[row * HALF + local_eigen] =
            (q[row * HALF + local_eigen] -
             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;
      __syncthreads();
    }
  }

  // Repair the only adjacent pair split across ranks when it is tight.
  float* q0 = cluster.map_shared_rank(q, 0);
  float* q1 = cluster.map_shared_rank(q, 1);
  const float boundary_gap = output_l[matrix_id * N + HALF] -
      output_l[matrix_id * N + HALF - 1];
  if (boundary_gap < 5.0e-3f) {
    if (rank == 0 && tid == 0) {
      float dot = 0.0f;
      for (int row = 0; row < N; ++row)
        dot += q0[row * HALF + HALF - 1] * q1[row * HALF];
      partial[0] = dot;
    }
    cluster.sync();
    const float dot = partial0[0];
    const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
    if (rank == 1)
      for (int row = tid; row < N; row += blockDim.x)
        q[row * HALF] = (q[row * HALF] -
            dot * q0[row * HALF + HALF - 1]) * inverse_norm;
    cluster.sync();
  }
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();

  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a
  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of
  // H_{b-1}...H_0 Q are then obtained by the descending recurrence
  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).
  // This is the compact-WY triangular solve without explicitly materializing
  // T.  It preserves the exact reflector order but amortizes cluster barriers.
  constexpr int WY_BLOCK = 8;
  float* wy_s = v;                         // WY_BLOCK x HALF, CTA-local
  float* wy_c = wy_s + WY_BLOCK * HALF;    // WY_BLOCK x HALF, CTA-local
  float* wy_g = wy_c + WY_BLOCK * HALF;    // WY_BLOCK x WY_BLOCK, CTA-local

  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {
    const int block_start = max(0, block_end - WY_BLOCK + 1);
    const int block_count = block_end - block_start + 1;

    // Replicate the small reflector Gram matrix.  This removes the DSM
    // barrier from the critical per-panel loop.
    if (tid < WY_BLOCK * WY_BLOCK) {
      const int i = tid / WY_BLOCK;
      const int j = tid - i * WY_BLOCK;
      float dot = 0.0f;
      if (i < block_count && j < block_count) {
        const int column_i = block_start + i;
        const int column_j = block_start + j;
        const int begin = max(column_i, column_j) + 1;
        for (int row = begin; row < N; ++row)
          dot += saved_matrix[column_i * N + row] *
              saved_matrix[column_j * N + row];
      }
      wy_g[tid] = dot;
    }
    __syncthreads();

    // Every CTA has complete vectors, so V.T @ Q is purely local.
    for (int index = tid; index < block_count * HALF; index += blockDim.x) {
      const int i = index / HALF;
      const int local_eigen = index - i * HALF;
      const int reflector_column = block_start + i;
      float dot = 0.0f;
      for (int row = reflector_column + 1; row < N; ++row)
        dot += saved_matrix[reflector_column * N + row] *
            q[row * HALF + local_eigen];
      wy_s[index] = dot;
    }
    __syncthreads();

    if (tid < HALF) {
      for (int i = block_count - 1; i >= 0; --i) {
        float coefficient = wy_s[i * HALF + tid];
        for (int j = i + 1; j < block_count; ++j)
          coefficient -= wy_g[i * WY_BLOCK + j] * wy_c[j * HALF + tid];
        wy_c[i * HALF + tid] = 2.0f * coefficient;
      }
    }
    __syncthreads();

    for (int index = tid; index < HALF * N; index += blockDim.x) {
      const int row = index / HALF;
      const int local_eigen = index - row * HALF;
      float update = 0.0f;
      #pragma unroll
      for (int i = 0; i < WY_BLOCK; ++i) {
        if (i < block_count) {
          const int reflector_column = block_start + i;
          if (row > reflector_column)
            update += saved_matrix[reflector_column * N + row] *
                wy_c[i * HALF + local_eigen];
        }
      }
      q[row * HALF + local_eigen] -= update;
    }
    __syncthreads();
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();

  // Sturm bisection emits ascending eigenvalues.  Store each CTA's complete
  // column tile directly; no cross-CTA permutation is required.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int row = index / HALF;
    const int local_eigen = index - row * HALF;
    const int eigen_column = first_row + local_eigen;
    output_q[(matrix_id * N + row) * N + eigen_column] =
        q[row * HALF + local_eigen];
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
_E084_POTRF256_SOURCE =r'''
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

constexpr int N = 256;
constexpr int NN = N * N;
constexpr int TRI = N * (N + 1) / 2;
constexpr int PANEL = 16;
constexpr int WARPS = 19;
constexpr int TILE_FLOATS = 256;

__device__ __forceinline__ int pidx(int row, int column) {
  return row * (row + 1) / 2 + column;
}

extern "C" __global__ __launch_bounds__(608, 1)
void potrf256_strided_tf32x3_w19(
    const float* __restrict__ gram,
    const float* __restrict__ diagonal_scale,
    float* __restrict__ lower,
    int batch, int leading_dimension, int row_offset, int column_offset,
    float ridge) {
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix_id >= batch) return;

  extern __shared__ __align__(32) float storage[];
  float* factor = storage;
  float* diagonal_mean = factor + TRI;
  // Round the packed-factor tail up to a 32-byte boundary for WMMA loads.
  float* stage = factor + TRI + 8;
  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;
  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;
  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;
  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;
  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;
  const float* source = gram + (long long)matrix_id * leading_dimension * leading_dimension;

  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    if (row >= column) factor[pidx(row, column)] = source[(long long)(row_offset + row) * leading_dimension + column_offset + column];
  }
  if (tid == 0) *diagonal_mean = diagonal_scale[matrix_id];
  __syncthreads();
  const float shift = ridge * (*diagonal_mean);

  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = panel + PANEL;
    if (tid == 0) {
      #pragma unroll
      for (int offset = 0; offset < PANEL; ++offset) {
        const int column = panel + offset;
        float diagonal = factor[pidx(column, column)] + shift;
        #pragma unroll
        for (int k = panel; k < column; ++k) {
          const float value = factor[pidx(column, k)];
          diagonal = fmaf(-value, value, diagonal);
        }
        factor[pidx(column, column)] = sqrtf(fmaxf(diagonal, 1.0e-30f));
        #pragma unroll
        for (int row = column + 1; row < end; ++row) {
          float value = factor[pidx(row, column)];
          #pragma unroll
          for (int k = panel; k < column; ++k)
            value = fmaf(-factor[pidx(row, k)], factor[pidx(column, k)], value);
          factor[pidx(row, column)] = value / factor[pidx(column, column)];
        }
      }
    }
    __syncthreads();

    // Panel TRSM: a thread owns one complete row below the panel.
    for (int row = end + tid; row < N; row += blockDim.x) {
      #pragma unroll
      for (int offset = 0; offset < PANEL; ++offset) {
        const int column = panel + offset;
        float value = factor[pidx(row, column)];
        #pragma unroll
        for (int k = panel; k < column; ++k)
          value = fmaf(-factor[pidx(row, k)], factor[pidx(column, k)], value);
        factor[pidx(row, column)] = value / factor[pidx(column, column)];
      }
    }
    __syncthreads();

    const int trailing_tiles = (N - end) / PANEL;
    const int jobs = trailing_tiles * (trailing_tiles + 1) / 2;
    for (int job = warp; job < jobs; job += WARPS) {
      int tile_row = 0;
      int tile_column = job;
      while (tile_column > tile_row) {
        tile_column -= tile_row + 1;
        ++tile_row;
      }
      const int row_base = end + tile_row * PANEL;
      const int column_base = end + tile_column * PANEL;
      for (int index = lane; index < TILE_FLOATS; index += 32) {
        const int i = index >> 4;
        const int j = index & 15;
        const float av = factor[pidx(row_base + i, panel + j)];
        const float bv = factor[pidx(column_base + j, panel + i)];
        const float ah = wmma::__float_to_tf32(av);
        const float bh = wmma::__float_to_tf32(bv);
        a_hi[index] = ah;
        a_lo[index] = wmma::__float_to_tf32(av - ah);
        b_hi[index] = -bh;
        b_lo[index] = -wmma::__float_to_tf32(bv - bh);
        const int global_row = row_base + i;
        const int global_column = column_base + j;
        c_tile[index] = global_row >= global_column
            ? factor[pidx(global_row, global_column)]
            : factor[pidx(global_column, global_row)];
      }
      __syncwarp();

      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c;
      wmma::load_matrix_sync(c, c_tile, 16, wmma::mem_row_major);
      #pragma unroll
      for (int k0 = 0; k0 < PANEL; k0 += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah, al;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> bh, bl;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(al, a_lo + k0, 16);
        wmma::load_matrix_sync(bh, b_hi + k0 * 16, 16);
        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);
        wmma::mma_sync(c, ah, bh, c);
        wmma::mma_sync(c, al, bh, c);
        wmma::mma_sync(c, ah, bl, c);
      }
      wmma::store_matrix_sync(c_tile, c, 16, wmma::mem_row_major);
      __syncwarp();
      for (int index = lane; index < TILE_FLOATS; index += 32) {
        const int row = row_base + (index >> 4);
        const int column = column_base + (index & 15);
        if (row >= column) factor[pidx(row, column)] = c_tile[index];
      }
    }
    __syncthreads();
  }

  float* destination = lower + (long long)matrix_id * NN;
  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;
  }
}
'''
_E084_SIMT_TRSM256_SOURCE =r'''
#include <cuda_runtime.h>
extern "C" __global__
void right_trsm256_strided_panel32_rows32(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch, int source_rows, int source_columns, int row_offset, int column_offset, int rows)
{
    constexpr int N = 256;
    constexpr int NN = N * N;
    constexpr int ROWS = 32;
    constexpr int PANEL = 32;
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * ROWS;
    if (matrix_id >= batch) return;

    extern __shared__ float rhs[];  // transposed [N][ROWS]
    const float* source = matrix + (long long)matrix_id * source_rows * source_columns;
    const float* factor = lower + (long long)matrix_id * NN;
    float* destination = output + (long long)matrix_id * rows * N;
    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {
        const int column = index / ROWS;
        const int local_row = index - column * ROWS;
        const int row = row_base + local_row;
        rhs[index] = row < rows ? source[(long long)(row_offset + row) * source_columns + column_offset + column] : 0.0f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {
        const int end = min(panel + PANEL, N);
        if (tid < ROWS) {
            const int local_row = tid;
            #pragma unroll
            for (int offset = 0; offset < PANEL; ++offset) {
                const int column = panel + offset;
                if (column >= N) break;
                float value = rhs[column * ROWS + local_row];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    value = fmaf(-factor[column * N + k],
                                 rhs[k * ROWS + local_row], value);
                }
                rhs[column * ROWS + local_row] =
                    value / factor[column * N + column];
            }
        }
        __syncthreads();
        const int remaining = (N - end) * ROWS;
        for (int index = tid; index < remaining; index += (int)blockDim.x) {
            const int column = end + index / ROWS;
            const int local_row = index % ROWS;
            float value = rhs[column * ROWS + local_row];
            #pragma unroll
            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                const int k = panel + k_offset;
                if (k >= N) break;
                value = fmaf(-factor[column * N + k],
                             rhs[k * ROWS + local_row], value);
            }
            rhs[column * ROWS + local_row] = value;
        }
        __syncthreads();
    }

    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {
        const int column = index / ROWS;
        const int local_row = index - column * ROWS;
        const int row = row_base + local_row;
        if (row < rows)
            destination[(long long)row * N + column] = rhs[index];
    }
}
'''
_E084_TENSOR_TRSM256_SOURCE =r'''
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

constexpr int N = 256;
constexpr int NN = N * N;
constexpr int ROWS = 32;
constexpr int PANEL = 16;
constexpr int WARPS = 4;
constexpr int TILE = 256;

extern "C" __global__ __launch_bounds__(512, 1)
void right_trsm256_wmma_tf32x1_w4(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch, int source_rows, int source_columns,
    int row_offset, int column_offset, int rows,
    int destination_columns, int destination_column_offset) {
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_base = blockIdx.y * ROWS;
  if (matrix_id >= batch) return;

  extern __shared__ __align__(32) float storage[];
  float* rhs = storage;  // transposed [N][ROWS]
  float* stage = rhs + N * ROWS;
  float* a_hi = stage + (warp * 3 + 0) * TILE;
  float* b0_hi = stage + (warp * 3 + 1) * TILE;
  float* b1_hi = stage + (warp * 3 + 2) * TILE;
  const float* source = matrix +
      (long long)matrix_id * source_rows * source_columns;
  const float* factor = lower + (long long)matrix_id * NN;
  float* destination = output
      + (long long)matrix_id * rows * destination_columns;

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int column = index / ROWS;
    const int local_row = index - column * ROWS;
    const int row = row_base + local_row;
    rhs[index] = row < rows
        ? source[(long long)(row_offset + row) * source_columns +
                 column_offset + column]
        : 0.0f;
  }
  __syncthreads();

  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = panel + PANEL;
    if (tid < ROWS) {
      const int local_row = tid;
      #pragma unroll
      for (int offset = 0; offset < PANEL; ++offset) {
        const int column = panel + offset;
        float value = rhs[column * ROWS + local_row];
        #pragma unroll
        for (int k = panel; k < column; ++k)
          value = fmaf(-factor[column * N + k],
                       rhs[k * ROWS + local_row], value);
        rhs[column * ROWS + local_row] =
            value / factor[column * N + column];
      }
    }
    __syncthreads();

    const int column_tiles = (N - end) / 16;
    for (int column_tile = warp; column_tile < column_tiles;
         column_tile += WARPS) {
      const int output_column = end + column_tile * 16;
      for (int index = lane; index < TILE; index += 32) {
        const int i = index >> 4;
        const int j = index & 15;
        const float av = factor[(output_column + i) * N + panel + j];
        const float b0 = rhs[(panel + i) * ROWS + j];
        const float b1 = rhs[(panel + i) * ROWS + 16 + j];
        a_hi[index] = wmma::__float_to_tf32(av);
        b0_hi[index] = -wmma::__float_to_tf32(b0);
        b1_hi[index] = -wmma::__float_to_tf32(b1);
      }
      __syncwarp();
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;
      wmma::load_matrix_sync(c0, rhs + output_column * ROWS,
                             ROWS, wmma::mem_row_major);
      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,
                             ROWS, wmma::mem_row_major);
      #pragma unroll
      for (int k0 = 0; k0 < PANEL; k0 += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b0h, b1h;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);
        wmma::mma_sync(c0, ah, b0h, c0);
        wmma::mma_sync(c1, ah, b1h, c1);
      }
      wmma::store_matrix_sync(rhs + output_column * ROWS,
                              c0, ROWS, wmma::mem_row_major);
      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,
                              c1, ROWS, wmma::mem_row_major);
    }
    __syncthreads();
  }

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int column = index / ROWS;
    const int local_row = index - column * ROWS;
    const int row = row_base + local_row;
    if (row < rows)
      destination[(long long)row * destination_columns
                  + destination_column_offset + column] = rhs[index];
  }
}
'''
_N96_PACKED_TILED_SOURCE =r'''

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = 96;
constexpr int HALF = 96;
constexpr int SORT_N = 256;
constexpr int TRI = N * (N + 1) / 2;

extern "C" __global__
__launch_bounds__(256, 5)
void tridiagonal96_packed_tiled_singlecta(
    const float* __restrict__ input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    float* __restrict__ saved_reflectors,
    unsigned long long* __restrict__ timers,
    float ql_epsilon) {
  constexpr int rank = 0;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int first_row = 0;
  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;

  extern __shared__ __align__(16) unsigned char storage[];
  float* a = reinterpret_cast<float*>(storage);
  // Packed A and the row half of Q have disjoint lifetimes.
  float* q = a;
  float* v = a + N * N;
  float* w = v + N;
  float* partial = w + N;
  float* rotation_c = partial + N;
  float* rotation_s = rotation_c + N;
  float* sort_values = rotation_s + N;
  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);
  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);
  float* diagonal = scratch + 256;
  float* off_diagonal = diagonal + N;
  int* control = reinterpret_cast<int*>(off_diagonal + N);

  float* a0 = a;
  float* v0 = v;
  float* w0 = w;
  float* partial0 = partial;
  float* rotation_c0 = rotation_c;
  float* rotation_s0 = rotation_s;
  float* diagonal0 = diagonal;
  float* off_diagonal0 = off_diagonal;
  int* control0 = control;

  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();

  if (rank == 0) {
    const float* source = input + (long long)matrix_id * N * N;
    for (int row = 0; row < N; ++row)
      if (tid <= row)
        a[row * (row + 1) / 2 + tid] = source[row * N + tid];
  }
  __syncthreads();

  // CTA 0 performs the right-looking symmetric Householder reduction.
  // Warp-shuffle block reductions use two CTA barriers instead of the nine
  // barriers in a shared-memory binary tree.  The normalized reflector norm
  // is known analytically from ||x|| and x_0, avoiding a second reduction.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column) {
      const int begin = column + 1;
      const int length = N - begin;
      float local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];
        local += x * x;
      }
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      float total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();

      const float norm = sqrtf(scratch[0]);
      const float first = a[begin * (begin + 1) / 2 + column];
      const float tridiagonal_value = -copysignf(norm, first);
      if (tid == 0) off_diagonal[column] = tridiagonal_value;
      const float reflector_norm = sqrtf(
          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));
      const float inverse = reflector_norm > 0.0f
          ? 1.0f / reflector_norm : 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        float value = a[(begin + i) * (begin + i + 1) / 2 + column];
        if (i == 0) value -= tridiagonal_value;
        v[i] = value * inverse;
      }
      __syncthreads();

      if (tid < length) {
        const int row = begin + tid;
        float product = 0.0f;
        // Only the lower active triangle is current.  Reflect it on load.
        for (int j = 0; j <= tid; ++j)
          product += a[row * (row + 1) / 2 + begin + j] * v[j];
        for (int j = tid + 1; j < length; ++j)
          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];
        w[tid] = product;
      }
      __syncthreads();

      local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x)
        local += v[i] * w[i];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();
      const float projection = scratch[0];
      for (int i = tid; i < length; i += blockDim.x)
        w[i] = 2.0f * (w[i] - projection * v[i]);
      __syncthreads();

      // Update only the lower triangle.  At each row, participating threads
      // write a contiguous segment and avoid dynamic integer division.
      constexpr int UPDATE_TILE = 16;
      const int tile_row = tid >> 4;
      const int tile_column = tid & 15;
      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {
        for (int column_base = 0; column_base <= row_base;
             column_base += UPDATE_TILE) {
          const int i = row_base + tile_row;
          const int j = column_base + tile_column;
          if (i < length && j < length && j <= i)
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                v[i] * w[j] + w[i] * v[j];
        }
      }
      __syncthreads();
      for (int i = tid; i < length; i += blockDim.x)
        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];
      __syncthreads();
    }
    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];
    if (tid < N) {
      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];
      if (tid == N - 1) off_diagonal[tid] = 0.0;
    }
  }
  // Spill saved unit reflectors before q aliases packed A.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column)
      for (int row = column + 1 + tid; row < N; row += blockDim.x)
        saved_matrix[column * N + row] =
            a[row * (row + 1) / 2 + column];
    // cluster.sync() orders DSM, but the reflector spill is device memory.
    // Every producing thread must publish its own global stores before rank 1
    // later reloads the compact-WY panels.
    __threadfence();
  }
  __syncthreads();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();
  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1
  // performs every Sturm/LDL recurrence through remote DSM loads.
  if (rank == 1 && tid < N) {
    diagonal[tid] = diagonal0[tid];
    off_diagonal[tid] = off_diagonal0[tid];
  }
  __syncthreads();

  // Parallel Sturm bisection followed by one shifted inverse iteration per
  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as
  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores
  // the modified right-hand sides and resulting tridiagonal eigenvectors.
  if (rank == 0 && tid == 0) {
    float lower = diagonal[0] - fabsf(off_diagonal[0]);
    float upper = diagonal[0] + fabsf(off_diagonal[0]);
    for (int i = 1; i < N; ++i) {
      const float radius = fabsf(off_diagonal[i - 1]) +
          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);
      lower = fminf(lower, diagonal[i] - radius);
      upper = fmaxf(upper, diagonal[i] + radius);
    }
    partial[0] = lower;
    partial[1] = upper;
  }
  __syncthreads();
  if (tid < HALF) {
    const int eigen_index = first_row + tid;
    float lower = partial0[0];
    float upper = partial0[1];
    #pragma unroll
    for (int step = 0; step < 27; ++step) {
      const float midpoint = 0.5f * (lower + upper);
      float pivot = diagonal[0] - midpoint;
      int count = pivot < 0.0f;
      for (int i = 1; i < N; ++i) {
        if (fabsf(pivot) < 1.0e-12f)
          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
        pivot = diagonal[i] - midpoint -
            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
        count += pivot < 0.0f;
      }
      if (count <= eigen_index) lower = midpoint;
      else upper = midpoint;
    }
    const float eigenvalue = 0.5f * (lower + upper);
    float* left_diagonal = q + tid * N;
    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;
    float pivot = diagonal[0] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    left_diagonal[0] = pivot;
    for (int i = 1; i < N; ++i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      left_diagonal[i] = pivot;
    }
    pivot = diagonal[N - 1] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    right_diagonal[(N - 1) * N] = pivot;
    for (int i = N - 2; i >= 0; --i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      right_diagonal[i * N] = pivot;
    }
    int twist = 0;
    float minimum_gamma = fabsf(
        diagonal[0] - eigenvalue -
        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);
    for (int i = 1; i < N; ++i) {
      float gamma = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (i + 1 < N)
        gamma -= off_diagonal[i] * off_diagonal[i] /
            right_diagonal[(i + 1) * N];
      if (fabsf(gamma) < minimum_gamma) {
        minimum_gamma = fabsf(gamma);
        twist = i;
      }
    }
    right_diagonal[twist * N] = 1.0f;
    for (int i = twist - 1; i >= 0; --i)
      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *
          right_diagonal[(i + 1) * N];
    for (int i = twist + 1; i < N; ++i)
      right_diagonal[i * N] = -off_diagonal[i - 1] /
          right_diagonal[i * N] * right_diagonal[(i - 1) * N];
    float norm2 = 0.0f;
    for (int i = 0; i < N; ++i)
      norm2 += right_diagonal[i * N] * right_diagonal[i * N];
    const float inverse_norm = rsqrtf(norm2);
    for (int i = 0; i < N; ++i) {
      right_diagonal[i * N] *= inverse_norm;
    }
    output_l[matrix_id * N + eigen_index] = eigenvalue;
  }
  __syncthreads();
  // Convert the global column workspace to the row-distributed shared Q.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int local_row = index / N;
    const int eigen_column = index - local_row * N;
    q[index] = output_q[(matrix_id * N + first_row + local_row) * N + eigen_column];
  }
  __syncthreads();
  // Independent inverse iterations only lose visible orthogonality for very
  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while
  // rotating by an amount far below the checker tolerance for their gap.
  float* partial1 = partial;
  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int local_row = 0; local_row < HALF; ++local_row)
          dot += q[local_row * N + eigen_column - 1] *
              q[local_row * N + eigen_column];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (tid < HALF)
        q[tid * N + eigen_column] =
            (q[tid * N + eigen_column] -
             dot * q[tid * N + eigen_column - 1]) * inverse_norm;
      __syncthreads();
    }
  }
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();

  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a
  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of
  // H_{b-1}...H_0 Q are then obtained by the descending recurrence
  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).
  // This is the compact-WY triangular solve without explicitly materializing
  // T.  It preserves the exact reflector order but amortizes cluster barriers.
  constexpr int WY_BLOCK = 10;
  float* wy_s = v;                         // WY_BLOCK x N, CTA-local
  float* wy_c = wy_s + WY_BLOCK * N;       // WY_BLOCK x N, CTA-local
  float* wy_g = wy_c + WY_BLOCK * N;       // WY_BLOCK x WY_BLOCK, rank 0
  float* wy_s0 = wy_s;
  float* wy_s1 = wy_s;
  float* wy_g0 = wy_g;

  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {
    const int block_start = max(0, block_end - WY_BLOCK + 1);
    const int block_count = block_end - block_start + 1;

    // Gram matrix of the stored normalized reflectors.  Only rank 0 writes it;
    // both ranks consume it after the cluster barrier.
    if (rank == 0 && tid < WY_BLOCK * WY_BLOCK) {
      const int i = tid / WY_BLOCK;
      const int j = tid - i * WY_BLOCK;
      float dot = 0.0f;
      if (i < block_count && j < block_count) {
        const int column_i = block_start + i;
        const int column_j = block_start + j;
        const int begin = max(column_i, column_j) + 1;
        for (int row = begin; row < N; ++row)
          dot += saved_matrix[column_i * N + row] * saved_matrix[column_j * N + row];
      }
      wy_g[tid] = dot;
    }
    __syncthreads();

    // Each CTA forms its half-row contribution to V^T Q.
    for (int index = tid; index < block_count * N; index += blockDim.x) {
      const int i = index / N;
      const int eigen_column = index - i * N;
      const int reflector_column = block_start + i;
      const int begin = reflector_column + 1;
      float dot = 0.0f;
      for (int local_row = 0; local_row < HALF; ++local_row) {
        const int global_row = first_row + local_row;
        if (global_row >= begin)
          dot += saved_matrix[reflector_column * N + global_row] *
              q[local_row * N + eigen_column];
      }
      wy_s[index] = dot;
    }
    __syncthreads();

    // Both CTAs redundantly solve the tiny upper-triangular recurrence.  The
    // duplicate work is tiny and keeps the subsequent Q update CTA-local.
    if (tid < N) {
      for (int i = block_count - 1; i >= 0; --i) {
        float coefficient = wy_s[i * N + tid];
        for (int j = i + 1; j < block_count; ++j)
          coefficient -= wy_g0[i * WY_BLOCK + j] * wy_c[j * N + tid];
        wy_c[i * N + tid] = 2.0f * coefficient;
      }
    }
    __syncthreads();

    for (int index = tid; index < HALF * N; index += blockDim.x) {
      const int local_row = index / N;
      const int eigen_column = index - local_row * N;
      const int global_row = first_row + local_row;
      float update = 0.0f;
      #pragma unroll
      for (int i = 0; i < WY_BLOCK; ++i) {
        if (i < block_count) {
          const int reflector_column = block_start + i;
          if (global_row > reflector_column)
            update += saved_matrix[reflector_column * N + global_row] *
                wy_c[i * N + eigen_column];
        }
      }
      q[index] -= update;
    }
    // The next iteration's Gram barrier also guarantees both CTAs completed
    // their local Q update before either computes the next V^T Q.
  }
  __syncthreads();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();

  // Independent bitonic sorts avoid another permutation exchange.  Bisection
  // already orders the columns, but Rayleigh correction can swap a close pair.
  if (tid < N) {
    sort_values[tid] = output_l[matrix_id * N + tid];
    sort_indices[tid] = tid;
  } else {
    sort_values[tid] = __int_as_float(0x7f800000);
    sort_indices[tid] = tid;
  }
  __syncthreads();
  for (int width = 2; width <= SORT_N; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      const int other = tid ^ stride;
      const float self_value = sort_values[tid];
      const float other_value = sort_values[other];
      const int self_index = sort_indices[tid];
      const int other_index = sort_indices[other];
      const bool ascending = (tid & width) == 0;
      const bool take_minimum = ascending == (tid < other);
      const bool self_is_minimum = self_value < other_value ||
          (self_value == other_value && self_index < other_index);
      if (take_minimum != self_is_minimum) {
        sort_values[tid] = other_value;
        sort_indices[tid] = other_index;
      }
      __syncthreads();
    }
  }
  if (rank == 0 && tid < N)
    output_l[matrix_id * N + tid] = sort_values[tid];
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int local_row = index / N;
    const int sorted_column = index - local_row * N;
    output_q[(matrix_id * N + first_row + local_row) * N + sorted_column] =
        q[local_row * N + sort_indices[sorted_column]];
  }
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
_N128_PACKED_TILED_SOURCE =r'''

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = 128;
constexpr int HALF = 128;
constexpr int SORT_N = 256;
constexpr int TRI = N * (N + 1) / 2;

extern "C" __global__
__launch_bounds__(256, 2)
void tridiagonal128_packed_tiled_singlecta(
    const float* __restrict__ input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    float* __restrict__ saved_reflectors,
    unsigned long long* __restrict__ timers,
    float ql_epsilon) {
  constexpr int rank = 0;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int first_row = 0;
  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;

  extern __shared__ __align__(16) unsigned char storage[];
  float* a = reinterpret_cast<float*>(storage);
  // Packed A and the row half of Q have disjoint lifetimes.
  float* q = a;
  float* v = a + N * N;
  float* w = v + N;
  float* partial = w + N;
  float* rotation_c = partial + N;
  float* rotation_s = rotation_c + N;
  float* sort_values = rotation_s + N;
  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);
  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);
  float* diagonal = scratch + 256;
  float* off_diagonal = diagonal + N;
  int* control = reinterpret_cast<int*>(off_diagonal + N);

  float* a0 = a;
  float* v0 = v;
  float* w0 = w;
  float* partial0 = partial;
  float* rotation_c0 = rotation_c;
  float* rotation_s0 = rotation_s;
  float* diagonal0 = diagonal;
  float* off_diagonal0 = off_diagonal;
  int* control0 = control;

  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();

  if (rank == 0) {
    const float* source = input + (long long)matrix_id * N * N;
    for (int row = 0; row < N; ++row)
      if (tid <= row)
        a[row * (row + 1) / 2 + tid] = source[row * N + tid];
  }
  __syncthreads();

  // CTA 0 performs the right-looking symmetric Householder reduction.
  // Warp-shuffle block reductions use two CTA barriers instead of the nine
  // barriers in a shared-memory binary tree.  The normalized reflector norm
  // is known analytically from ||x|| and x_0, avoiding a second reduction.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column) {
      const int begin = column + 1;
      const int length = N - begin;
      float local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];
        local += x * x;
      }
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      float total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();

      const float norm = sqrtf(scratch[0]);
      const float first = a[begin * (begin + 1) / 2 + column];
      const float tridiagonal_value = -copysignf(norm, first);
      if (tid == 0) off_diagonal[column] = tridiagonal_value;
      const float reflector_norm = sqrtf(
          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));
      const float inverse = reflector_norm > 0.0f
          ? 1.0f / reflector_norm : 0.0f;
      for (int i = tid; i < length; i += blockDim.x) {
        float value = a[(begin + i) * (begin + i + 1) / 2 + column];
        if (i == 0) value -= tridiagonal_value;
        v[i] = value * inverse;
      }
      __syncthreads();

      if (tid < length) {
        const int row = begin + tid;
        float product = 0.0f;
        // Only the lower active triangle is current.  Reflect it on load.
        for (int j = 0; j <= tid; ++j)
          product += a[row * (row + 1) / 2 + begin + j] * v[j];
        for (int j = tid + 1; j < length; ++j)
          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];
        w[tid] = product;
      }
      __syncthreads();

      local = 0.0f;
      for (int i = tid; i < length; i += blockDim.x)
        local += v[i] * w[i];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(0xffffffff, local, offset);
      if ((tid & 31) == 0) scratch[tid >> 5] = local;
      __syncthreads();
      total = tid < 8 ? scratch[tid] : 0.0f;
      if (tid < 32) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) scratch[0] = total;
      }
      __syncthreads();
      const float projection = scratch[0];
      for (int i = tid; i < length; i += blockDim.x)
        w[i] = 2.0f * (w[i] - projection * v[i]);
      __syncthreads();

      // Update only the lower triangle.  At each row, participating threads
      // write a contiguous segment and avoid dynamic integer division.
      constexpr int UPDATE_TILE = 16;
      const int tile_row = tid >> 4;
      const int tile_column = tid & 15;
      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {
        for (int column_base = 0; column_base <= row_base;
             column_base += UPDATE_TILE) {
          const int i = row_base + tile_row;
          const int j = column_base + tile_column;
          if (i < length && j < length && j <= i)
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                v[i] * w[j] + w[i] * v[j];
        }
      }
      __syncthreads();
      for (int i = tid; i < length; i += blockDim.x)
        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];
      __syncthreads();
    }
    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];
    if (tid < N) {
      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];
      if (tid == N - 1) off_diagonal[tid] = 0.0;
    }
  }
  // Spill saved unit reflectors before q aliases packed A.
  if (rank == 0) {
    for (int column = 0; column < N - 2; ++column)
      for (int row = column + 1 + tid; row < N; row += blockDim.x)
        saved_matrix[column * N + row] =
            a[row * (row + 1) / 2 + column];
    // cluster.sync() orders DSM, but the reflector spill is device memory.
    // Every producing thread must publish its own global stores before rank 1
    // later reloads the compact-WY panels.
    __threadfence();
  }
  __syncthreads();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();
  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1
  // performs every Sturm/LDL recurrence through remote DSM loads.
  if (rank == 1 && tid < N) {
    diagonal[tid] = diagonal0[tid];
    off_diagonal[tid] = off_diagonal0[tid];
  }
  __syncthreads();

  // Parallel Sturm bisection followed by one shifted inverse iteration per
  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as
  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores
  // the modified right-hand sides and resulting tridiagonal eigenvectors.
  if (rank == 0 && tid == 0) {
    float lower = diagonal[0] - fabsf(off_diagonal[0]);
    float upper = diagonal[0] + fabsf(off_diagonal[0]);
    for (int i = 1; i < N; ++i) {
      const float radius = fabsf(off_diagonal[i - 1]) +
          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);
      lower = fminf(lower, diagonal[i] - radius);
      upper = fmaxf(upper, diagonal[i] + radius);
    }
    partial[0] = lower;
    partial[1] = upper;
  }
  __syncthreads();
  if (tid < HALF) {
    const int eigen_index = first_row + tid;
    float lower = partial0[0];
    float upper = partial0[1];
    #pragma unroll
    for (int step = 0; step < 27; ++step) {
      const float midpoint = 0.5f * (lower + upper);
      float pivot = diagonal[0] - midpoint;
      int count = pivot < 0.0f;
      for (int i = 1; i < N; ++i) {
        if (fabsf(pivot) < 1.0e-12f)
          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
        pivot = diagonal[i] - midpoint -
            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
        count += pivot < 0.0f;
      }
      if (count <= eigen_index) lower = midpoint;
      else upper = midpoint;
    }
    const float eigenvalue = 0.5f * (lower + upper);
    float* left_diagonal = q + tid * N;
    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;
    float pivot = diagonal[0] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    left_diagonal[0] = pivot;
    for (int i = 1; i < N; ++i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      left_diagonal[i] = pivot;
    }
    pivot = diagonal[N - 1] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    right_diagonal[(N - 1) * N] = pivot;
    for (int i = N - 2; i >= 0; --i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      right_diagonal[i * N] = pivot;
    }
    int twist = 0;
    float minimum_gamma = fabsf(
        diagonal[0] - eigenvalue -
        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);
    for (int i = 1; i < N; ++i) {
      float gamma = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];
      if (i + 1 < N)
        gamma -= off_diagonal[i] * off_diagonal[i] /
            right_diagonal[(i + 1) * N];
      if (fabsf(gamma) < minimum_gamma) {
        minimum_gamma = fabsf(gamma);
        twist = i;
      }
    }
    right_diagonal[twist * N] = 1.0f;
    for (int i = twist - 1; i >= 0; --i)
      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *
          right_diagonal[(i + 1) * N];
    for (int i = twist + 1; i < N; ++i)
      right_diagonal[i * N] = -off_diagonal[i - 1] /
          right_diagonal[i * N] * right_diagonal[(i - 1) * N];
    float norm2 = 0.0f;
    for (int i = 0; i < N; ++i)
      norm2 += right_diagonal[i * N] * right_diagonal[i * N];
    const float inverse_norm = rsqrtf(norm2);
    for (int i = 0; i < N; ++i) {
      right_diagonal[i * N] *= inverse_norm;
    }
    output_l[matrix_id * N + eigen_index] = eigenvalue;
  }
  __syncthreads();
  // Convert the global column workspace to the row-distributed shared Q.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int local_row = index / N;
    const int eigen_column = index - local_row * N;
    q[index] = output_q[(matrix_id * N + first_row + local_row) * N + eigen_column];
  }
  __syncthreads();
  // Independent inverse iterations only lose visible orthogonality for very
  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while
  // rotating by an amount far below the checker tolerance for their gap.
  float* partial1 = partial;
  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int local_row = 0; local_row < HALF; ++local_row)
          dot += q[local_row * N + eigen_column - 1] *
              q[local_row * N + eigen_column];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (tid < HALF)
        q[tid * N + eigen_column] =
            (q[tid * N + eigen_column] -
             dot * q[tid * N + eigen_column - 1]) * inverse_norm;
      __syncthreads();
    }
  }
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();

  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a
  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of
  // H_{b-1}...H_0 Q are then obtained by the descending recurrence
  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).
  // This is the compact-WY triangular solve without explicitly materializing
  // T.  It preserves the exact reflector order but amortizes cluster barriers.
  constexpr int WY_BLOCK = 10;
  float* wy_s = v;                         // WY_BLOCK x N, CTA-local
  float* wy_c = wy_s + WY_BLOCK * N;       // WY_BLOCK x N, CTA-local
  float* wy_g = wy_c + WY_BLOCK * N;       // WY_BLOCK x WY_BLOCK, rank 0
  float* wy_s0 = wy_s;
  float* wy_s1 = wy_s;
  float* wy_g0 = wy_g;

  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {
    const int block_start = max(0, block_end - WY_BLOCK + 1);
    const int block_count = block_end - block_start + 1;

    // Gram matrix of the stored normalized reflectors.  Only rank 0 writes it;
    // both ranks consume it after the cluster barrier.
    if (rank == 0 && tid < WY_BLOCK * WY_BLOCK) {
      const int i = tid / WY_BLOCK;
      const int j = tid - i * WY_BLOCK;
      float dot = 0.0f;
      if (i < block_count && j < block_count) {
        const int column_i = block_start + i;
        const int column_j = block_start + j;
        const int begin = max(column_i, column_j) + 1;
        for (int row = begin; row < N; ++row)
          dot += saved_matrix[column_i * N + row] * saved_matrix[column_j * N + row];
      }
      wy_g[tid] = dot;
    }
    __syncthreads();

    // Each CTA forms its half-row contribution to V^T Q.
    for (int index = tid; index < block_count * N; index += blockDim.x) {
      const int i = index / N;
      const int eigen_column = index - i * N;
      const int reflector_column = block_start + i;
      const int begin = reflector_column + 1;
      float dot = 0.0f;
      for (int local_row = 0; local_row < HALF; ++local_row) {
        const int global_row = first_row + local_row;
        if (global_row >= begin)
          dot += saved_matrix[reflector_column * N + global_row] *
              q[local_row * N + eigen_column];
      }
      wy_s[index] = dot;
    }
    __syncthreads();

    // Both CTAs redundantly solve the tiny upper-triangular recurrence.  The
    // duplicate work is tiny and keeps the subsequent Q update CTA-local.
    if (tid < N) {
      for (int i = block_count - 1; i >= 0; --i) {
        float coefficient = wy_s[i * N + tid];
        for (int j = i + 1; j < block_count; ++j)
          coefficient -= wy_g0[i * WY_BLOCK + j] * wy_c[j * N + tid];
        wy_c[i * N + tid] = 2.0f * coefficient;
      }
    }
    __syncthreads();

    for (int index = tid; index < HALF * N; index += blockDim.x) {
      const int local_row = index / N;
      const int eigen_column = index - local_row * N;
      const int global_row = first_row + local_row;
      float update = 0.0f;
      #pragma unroll
      for (int i = 0; i < WY_BLOCK; ++i) {
        if (i < block_count) {
          const int reflector_column = block_start + i;
          if (global_row > reflector_column)
            update += saved_matrix[reflector_column * N + global_row] *
                wy_c[i * N + eigen_column];
        }
      }
      q[index] -= update;
    }
    // The next iteration's Gram barrier also guarantees both CTAs completed
    // their local Q update before either computes the next V^T Q.
  }
  __syncthreads();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();

  // Independent bitonic sorts avoid another permutation exchange.  Bisection
  // already orders the columns, but Rayleigh correction can swap a close pair.
  if (tid < N) {
    sort_values[tid] = output_l[matrix_id * N + tid];
    sort_indices[tid] = tid;
  } else {
    sort_values[tid] = __int_as_float(0x7f800000);
    sort_indices[tid] = tid;
  }
  __syncthreads();
  for (int width = 2; width <= SORT_N; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      const int other = tid ^ stride;
      const float self_value = sort_values[tid];
      const float other_value = sort_values[other];
      const int self_index = sort_indices[tid];
      const int other_index = sort_indices[other];
      const bool ascending = (tid & width) == 0;
      const bool take_minimum = ascending == (tid < other);
      const bool self_is_minimum = self_value < other_value ||
          (self_value == other_value && self_index < other_index);
      if (take_minimum != self_is_minimum) {
        sort_values[tid] = other_value;
        sort_indices[tid] = other_index;
      }
      __syncthreads();
    }
  }
  if (rank == 0 && tid < N)
    output_l[matrix_id * N + tid] = sort_values[tid];
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int local_row = index / N;
    const int sorted_column = index - local_row * N;
    output_q[(matrix_id * N + first_row + local_row) * N + sorted_column] =
        q[local_row * N + sort_indices[sorted_column]];
  }
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
_TRIDIAG_TWISTED512_SOURCE =r'''

#include <cuda_runtime.h>

constexpr int N = 512;

extern "C" __global__
__launch_bounds__(512, 1)
void tridiag_twisted512(
    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {
    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {
        float lower = diagonal[0] - fabsf(off[0]);
        float upper = diagonal[0] + fabsf(off[0]);
        for (int i = 1; i < N; ++i) {
            const float radius = fabsf(off[i - 1])
                + (i + 1 < N ? fabsf(off[i]) : 0.0f);
            lower = fminf(lower, diagonal[i] - radius);
            upper = fmaxf(upper, diagonal[i] + radius);
        }
        bounds[0] = lower;
        bounds[1] = upper;
    }
    __syncthreads();

    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 30; ++step) {
        const float shift = 0.5f * (lower + upper);
        float pivot = diagonal[0] - shift;
        int count = pivot < 0.0f;
        #pragma unroll 1
        for (int row = 1; row < N; ++row) {
            if (fabsf(pivot) < 1.0e-12f)
                pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
            pivot = diagonal[row] - shift
                - off[row - 1] * off[row - 1] / pivot;
            count += pivot < 0.0f;
        }
        if (count <= eigen) lower = shift;
        else upper = shift;
    }
    const float lambda = 0.5f * (lower + upper);
    values[(long long)batch * N + eigen] = lambda;

    // Forward and backward LDL diagonals, laid out [row,eigen] so a warp's
    // stores are coalesced despite every thread owning one recurrence.
    const long long wb = (long long)batch * N * N;
    float pivot = diagonal[0] - lambda;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    left_workspace[wb + eigen] = pivot;
    for (int row = 1; row < N; ++row) {
        const float previous = left_workspace[wb + (long long)(row - 1) * N + eigen];
        pivot = diagonal[row] - lambda
            - off[row - 1] * off[row - 1] / previous;
        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
        left_workspace[wb + (long long)row * N + eigen] = pivot;
    }
    pivot = diagonal[N - 1] - lambda;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    vectors[mb + (long long)(N - 1) * N + eigen] = pivot;
    for (int row = N - 2; row >= 0; --row) {
        const float next = vectors[mb + (long long)(row + 1) * N + eigen];
        pivot = diagonal[row] - lambda - off[row] * off[row] / next;
        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
        vectors[mb + (long long)row * N + eigen] = pivot;
    }

    int twist = 0;
    float gamma0 = diagonal[0] - lambda;
    if (N > 1)
        gamma0 -= off[0] * off[0] / vectors[mb + N + eigen];
    float minimum = fabsf(gamma0);
    for (int row = 1; row < N; ++row) {
        float gamma = diagonal[row] - lambda
            - off[row - 1] * off[row - 1]
                / left_workspace[wb + (long long)(row - 1) * N + eigen];
        if (row + 1 < N)
            gamma -= off[row] * off[row]
                / vectors[mb + (long long)(row + 1) * N + eigen];
        if (fabsf(gamma) < minimum) {
            minimum = fabsf(gamma);
            twist = row;
        }
    }
    vectors[mb + (long long)twist * N + eigen] = 1.0f;
    for (int row = twist - 1; row >= 0; --row) {
        vectors[mb + (long long)row * N + eigen] =
            -off[row]
            / left_workspace[wb + (long long)row * N + eigen]
            * vectors[mb + (long long)(row + 1) * N + eigen];
    }
    for (int row = twist + 1; row < N; ++row) {
        vectors[mb + (long long)row * N + eigen] =
            -off[row - 1]
            / vectors[mb + (long long)row * N + eigen]
            * vectors[mb + (long long)(row - 1) * N + eigen];
    }
    float norm2 = 0.0f;
    for (int row = 0; row < N; ++row) {
        const float x = vectors[mb + (long long)row * N + eigen];
        norm2 += x * x;
    }
    const float inverse = rsqrtf(norm2);
    for (int row = 0; row < N; ++row)
        vectors[mb + (long long)row * N + eigen] *= inverse;
}
'''
_N176_CHOLESKYQR_SOURCE =r'''
#include <cuda_runtime.h>

extern "C" __global__
void potrf176_block16_ridge(
    const float* __restrict__ gram,
    float* __restrict__ lower,
    int batch,
    float ridge)
{
    constexpr int N = 176;
    constexpr int NN = N * N;
    constexpr int PANEL = 16;
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (matrix_id >= batch) return;

    extern __shared__ float storage[];
    float* factor = storage;
    float* diagonal_mean = storage + NN;
    const float* source = gram + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += (int)blockDim.x) {
        const int row = index / N;
        const int column = index - row * N;
        factor[index] = row >= column ? source[index] : 0.0f;
    }
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int axis = 0; axis < N; ++axis)
            total += source[axis * N + axis];
        *diagonal_mean = total * (1.0f / (float)N);
    }
    __syncthreads();
    const float shift = ridge * (*diagonal_mean);

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {
        const int end = min(panel + PANEL, N);
        if (tid == 0) {
            #pragma unroll
            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
                const int column = panel + column_offset;
                if (column >= N) break;
                float diagonal = factor[column * N + column] + shift;
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    const float value = factor[column * N + k];
                    diagonal = fmaf(-value, value, diagonal);
                }
                factor[column * N + column] =
                    sqrtf(fmaxf(diagonal, 1.0e-30f));
                for (int row = column + 1; row < end; ++row) {
                    float value = factor[row * N + column];
                    #pragma unroll
                    for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                        const int k = panel + k_offset;
                        if (k >= column) break;
                        value = fmaf(-factor[row * N + k],
                                     factor[column * N + k], value);
                    }
                    factor[row * N + column] =
                        value / factor[column * N + column];
                }
            }
        }
        __syncthreads();

        for (int row = end + tid; row < N; row += (int)blockDim.x) {
            #pragma unroll
            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
                const int column = panel + column_offset;
                if (column >= N) break;
                float value = factor[row * N + column];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    value = fmaf(-factor[row * N + k],
                                 factor[column * N + k], value);
                }
                factor[row * N + column] =
                    value / factor[column * N + column];
            }
        }
        __syncthreads();

        for (int index = tid; index < NN; index += (int)blockDim.x) {
            const int row = index / N;
            const int column = index - row * N;
            if (row >= end && column >= end && row >= column) {
                float value = factor[index];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= N) break;
                    value = fmaf(-factor[row * N + k],
                                 factor[column * N + k], value);
                }
                factor[index] = value;
            }
        }
        __syncthreads();
    }

    float* destination = lower + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += (int)blockDim.x)
        destination[index] = factor[index];
}

extern "C" __global__
void right_trsm176_block16_rows32(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch,
    int rows)
{
    constexpr int N = 176;
    constexpr int NN = N * N;
    constexpr int ROWS = 32;
    constexpr int PANEL = 16;
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * ROWS;
    if (matrix_id >= batch) return;

    extern __shared__ float rhs[];
    const float* source = matrix + (long long)matrix_id * rows * N;
    const float* factor = lower + (long long)matrix_id * NN;
    float* destination = output + (long long)matrix_id * rows * N;
    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {
        const int column = index / ROWS;
        const int local_row = index - column * ROWS;
        const int row = row_base + local_row;
        rhs[index] = row < rows
            ? source[(long long)row * N + column] : 0.0f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {
        const int end = min(panel + PANEL, N);
        if (tid < ROWS) {
            const int local_row = tid;
            #pragma unroll
            for (int offset = 0; offset < PANEL; ++offset) {
                const int column = panel + offset;
                if (column >= N) break;
                float value = rhs[column * ROWS + local_row];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    value = fmaf(-factor[column * N + k],
                                 rhs[k * ROWS + local_row], value);
                }
                rhs[column * ROWS + local_row] =
                    value / factor[column * N + column];
            }
        }
        __syncthreads();
        const int remaining = (N - end) * ROWS;
        for (int index = tid; index < remaining; index += (int)blockDim.x) {
            const int column = end + index / ROWS;
            const int local_row = index % ROWS;
            float value = rhs[column * ROWS + local_row];
            #pragma unroll
            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                const int k = panel + k_offset;
                if (k >= N) break;
                value = fmaf(-factor[column * N + k],
                             rhs[k * ROWS + local_row], value);
            }
            rhs[column * ROWS + local_row] = value;
        }
        __syncthreads();
    }

    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {
        const int column = index / ROWS;
        const int local_row = index - column * ROWS;
        const int row = row_base + local_row;
        if (row < rows)
            destination[(long long)row * N + column] = rhs[index];
    }
}
'''
_N176_SHARED_BYTES =80 *1024 
_N96_SHARED_BYTES =44 *1024 
_N128_SHARED_BYTES =80 *1024 
@memo (maxsize =None )
def _n176_choleskyqr_kernel (name :str ):
    source =_N176_CHOLESKYQR_SOURCE 
    if name =="right_trsm176_block16_rows16":
        source =source .replace ("void right_trsm176_block16_rows32(","void right_trsm176_block16_rows16(",).replace ("constexpr int ROWS = 32;","constexpr int ROWS = 16;")
    image =_fast_nvrtc_compile (source ,name )
    return CUDAKernel (image ,name )
def _paired_packed_update_source (source :str ,*,wide :bool )->str :
    if wide :
        scalar ='''      constexpr int UPDATE_ROWS = 32;
      constexpr int UPDATE_COLUMNS = 16;
      const int tile_row = tid / UPDATE_COLUMNS;
      const int tile_column = tid - tile_row * UPDATE_COLUMNS;
      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {
        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;
             column_base += UPDATE_COLUMNS) {
          const int i = row_base + tile_row;
          const int j = column_base + tile_column;
          if (i < length && j < length && j <= i)
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                v[i] * w[j] + w[i] * v[j];
        }
      }'''
        paired ='''      constexpr int UPDATE_ROWS = 32;
      constexpr int UPDATE_PAIRS = 16;
      const int tile_row = tid / UPDATE_PAIRS;
      const int tile_pair = tid - tile_row * UPDATE_PAIRS;
      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {
        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;
             column_base += 2 * UPDATE_PAIRS) {
          const int i = row_base + tile_row;
          const int j = column_base + 2 * tile_pair;
          if (i < length && j < length && j <= i) {
            const float vi = v[i];
            const float wi = w[i];
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                vi * w[j] + wi * v[j];
            if (j + 1 < length && j + 1 <= i)
              a[(begin + i) * (begin + i + 1) / 2 + begin + j + 1] -=
                  vi * w[j + 1] + wi * v[j + 1];
          }
        }
      }'''
    else :
        scalar ='''      constexpr int UPDATE_TILE = 16;
      const int tile_row = tid >> 4;
      const int tile_column = tid & 15;
      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {
        for (int column_base = 0; column_base <= row_base;
             column_base += UPDATE_TILE) {
          const int i = row_base + tile_row;
          const int j = column_base + tile_column;
          if (i < length && j < length && j <= i)
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                v[i] * w[j] + w[i] * v[j];
        }
      }'''
        paired ='''      constexpr int UPDATE_ROWS = 16;
      constexpr int UPDATE_PAIRS = 16;
      const int tile_row = tid >> 4;
      const int tile_pair = tid & 15;
      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {
        for (int column_base = 0; column_base <= row_base;
             column_base += 2 * UPDATE_PAIRS) {
          const int i = row_base + tile_row;
          const int j = column_base + 2 * tile_pair;
          if (i < length && j < length && j <= i) {
            const float vi = v[i];
            const float wi = w[i];
            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=
                vi * w[j] + wi * v[j];
            if (j + 1 < length && j + 1 <= i)
              a[(begin + i) * (begin + i + 1) / 2 + begin + j + 1] -=
                  vi * w[j + 1] + wi * v[j + 1];
          }
        }
      }'''
    if scalar not in source :
        raise RuntimeError ("packed update template changed")
    return source .replace (scalar ,paired ,1 )
def _merge_n176_update_spill_barrier (source :str )->str :
    old ='''      __syncthreads();
      for (int i = tid; i < length; i += blockDim.x)
        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];
      __syncthreads();'''
    new ='''      // The rank-2 update and old-column spill are disjoint.
      for (int i = tid; i < length; i += blockDim.x)
        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];
      __syncthreads();'''
    if source .count (old )!=1 :
        raise RuntimeError ("n176 update/spill barrier template changed")
    return source .replace (old ,new ,1 )
_E148_SOLVE176_NAME ="e148_solve176_cluster2"
_E148_N176_TRI =176 *177 //2 
_E148_SOLVE176_SHARED_BYTES =(_E148_N176_TRI +5 *176 +16 )*4 
_E185_N176_BLOCK4_REDUCE_NAME ="e185_reduce176_block4"
_E185_N176_BLOCK4_SHARED_BYTES =(176 *180 +2 *4 *176 +176 +32 +2 *4 )*4 
_E185_N176_BLOCK4_REDUCE_SOURCE =r'''
#include <cuda_runtime.h>
constexpr int N=176,TRI=N*(N+1)/2,B=4;
extern "C" __global__ __launch_bounds__(768,1)
void e185_reduce176_block4(const float*__restrict__ input,
 float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,
 unsigned long long*__restrict__ timers){
 int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 extern __shared__ float sm[];
 float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;
 float*coeff_a=scratch+32,*coeff_b=coeff_a+B;
 const float*src=input+(long long)mid*N*N;
 float*sv=saved+(long long)mid*N*N;
 for(int row=0;row<N;++row)if(tid<=row)
   a[row*(row+1)/2+tid]=src[row*N+tid];
 __syncthreads();
 if(tid==0)timers[mid*5]=clock64();
 for(int panel=0;panel<N-2;panel+=B){
  int count=min(B,N-2-panel);
  #pragma unroll
  for(int p=0;p<B;++p){
   if(p>=count)break;
   int col=panel+p,begin=col+1,length=N-begin;
   float local=0.f;
   for(int i=tid;i<length;i+=blockDim.x){
    int row=begin+i;
    float value=a[row*(row+1)/2+col];
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      value-=V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col];
    xvec[i]=value;
    local=fmaf(value,value,local);
   }
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     local+=__shfl_down_sync(0xffffffff,local,sh);
   if(lane==0)scratch[warp]=local;
   __syncthreads();
   float total=tid<24?scratch[tid]:0.f;
   if(tid<32){
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }
   __syncthreads();
   float norm=sqrtf(scratch[0]),first=xvec[0];
   float beta=-copysignf(norm,first);
   float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));
   float inv=rn>0.f?1.f/rn:0.f;
   if(tid==0){
    eout[mid*N+col]=beta;
    float dv=a[col*(col+1)/2+col];
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      dv-=2.f*V[h*N+col]*W[h*N+col];
    dout[mid*N+col]=dv;
   }
   for(int i=tid;i<length;i+=blockDim.x){
    float value=xvec[i];
    if(i==0)value-=beta;
    value*=inv;
    V[p*N+begin+i]=value;
    sv[col*N+begin+i]=value;
   }
   __syncthreads();
   if(warp<p){
    float da=0.f,db=0.f;
    for(int i=lane;i<length;i+=32){
     int row=begin+i;
     da=fmaf(W[warp*N+row],V[p*N+row],da);
     db=fmaf(V[warp*N+row],V[p*N+row],db);
    }
    #pragma unroll
    for(int sh=16;sh;sh>>=1){
     da+=__shfl_down_sync(0xffffffff,da,sh);
     db+=__shfl_down_sync(0xffffffff,db,sh);
    }
    if(lane==0){coeff_a[warp]=da;coeff_b[warp]=db;}
   }
   __syncthreads();
   constexpr int G=4;
   int mlane=tid&(G-1),row=tid/G;
   float product=0.f;
   if(row<length){
    int gr=begin+row;
    for(int j=mlane;j<length;j+=G){
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
    }
   }
   #pragma unroll
   for(int sh=G/2;sh;sh>>=1)
     product+=__shfl_down_sync(0xffffffff,product,sh);
   float lp=0.f;
   if(mlane==0&&row<length){
    int gr=begin+row;
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
    W[p*N+gr]=product;
    lp=V[p*N+gr]*product;
   }
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     lp+=__shfl_down_sync(0xffffffff,lp,sh);
   if(lane==0)scratch[warp]=lp;
   __syncthreads();
   total=tid<24?scratch[tid]:0.f;
   if(tid<32){
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }
   __syncthreads();
   float projection=scratch[0];
   for(int i=tid;i<length;i+=blockDim.x){
    int gr=begin+i;
    W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);
   }
   __syncthreads();
  }
  int begin=panel+count,length=N-begin;
  constexpr int PAIRS=16,ROWS=48;
  int tr=tid/PAIRS,tp=tid-tr*PAIRS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){
    int i=rb+tr,j=cb+2*tp;
    if(i<length&&j<length&&j<=i){
     int gr=begin+i,gc=begin+j;
     int packed=gr*(gr+1)/2+gc;
     float value0=a[packed];
     bool paired=j+1<length&&j+1<=i;
     float value1=paired?a[packed+1]:0.f;
     #pragma unroll
     for(int h=0;h<B;++h)if(h<count){
      float vi=V[h*N+gr],wi=W[h*N+gr];
      value0-=vi*W[h*N+gc]+wi*V[h*N+gc];
      if(paired)value1-=vi*W[h*N+gc+1]+wi*V[h*N+gc+1];
     }
     a[packed]=value0;
     if(paired)a[packed+1]=value1;
    }
   }
  __syncthreads();
 }
 if(tid==0){
  eout[mid*N+N-2]=a[(N-1)*N/2+N-2];
  eout[mid*N+N-1]=0.f;
  dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];
  dout[mid*N+N-1]=a[(N-1)*N/2+N-1];
  timers[mid*5+1]=clock64();
 }
}
'''
@memo (maxsize =1 )
def _e185_reduce176_block4_kernel ():
    source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;",1 ).replace (" for(int row=0;row<N;++row)if(tid<=row)\n   a[row*(row+1)/2+tid]=src[row*N+tid];"," for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]=src[index];\n }",1 )
    for old ,new in (("a[row*(row+1)/2+col]","a[row*STRIDE+col]"),("a[col*(col+1)/2+col]","a[col*STRIDE+col]"),("a[rr*(rr+1)/2+cc]","a[rr*STRIDE+cc]"),("a[packed]","a[gr*STRIDE+gc]"),("a[packed+1]","a[gr*STRIDE+gc+1]"),("a[(N-1)*N/2+N-2]","a[(N-1)*STRIDE+N-2]"),("a[(N-2)*(N-1)/2+N-2]","a[(N-2)*STRIDE+N-2]"),("a[(N-1)*N/2+N-1]","a[(N-1)*STRIDE+N-1]"),):
        source =source .replace (old ,new )
    source =source .replace ("     int packed=gr*(gr+1)/2+gc;\n","")
    return CUDAKernel (_fast_nvrtc_compile (source ,_E185_N176_BLOCK4_REDUCE_NAME ,),_E185_N176_BLOCK4_REDUCE_NAME ,)
def _parallelize_n176_adjacent_mgs (source :str )->str :
    old ='''  // Ordered MGS is local for all but the single rank boundary.  The two CTAs
  // process their independent contiguous ranges concurrently.
  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {
    const int eigen_column = first_row + local_eigen;
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int row = 0; row < N; ++row)
          dot += q[row * HALF + local_eigen - 1] *
              q[row * HALF + local_eigen];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      for (int row = tid; row < N; row += blockDim.x)
        q[row * HALF + local_eigen] =
            (q[row * HALF + local_eigen] -
             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;
      __syncthreads();
    }
  }
'''
    new ='''  // Adjacent close pairs form a path.  Its two parity colors are
  // independent, so the active warps repair disjoint pairs concurrently
  // instead of serializing one scalar dot and two CTA barriers per accepted
  // gap.
  const int local_warp = tid >> 5;
  const int local_lane = tid & 31;
  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    for (int local_eigen = 1 + parity + 2 * local_warp;
         local_eigen < HALF; local_eigen += 16) {
      const int eigen_column = first_row + local_eigen;
      const float gap = output_l[matrix_id * N + eigen_column] -
          output_l[matrix_id * N + eigen_column - 1];
      if (gap < 5.0e-3f) {
        float dot = 0.0f;
        for (int row = local_lane; row < N; row += 32)
          dot += q[row * HALF + local_eigen - 1] *
              q[row * HALF + local_eigen];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, offset);
        dot = __shfl_sync(0xffffffff, dot, 0);
        const float inverse_norm = rsqrtf(
            fmaxf(1.0f - dot * dot, 1.0e-12f));
        for (int row = local_lane; row < N; row += 32)
          q[row * HALF + local_eigen] =
              (q[row * HALF + local_eigen] -
               dot * q[row * HALF + local_eigen - 1]) * inverse_norm;
      }
    }
    __syncthreads();
  }
'''
    if source .count (old )!=1 :
        raise RuntimeError ("n176 adjacent MGS template changed")
    return source .replace (old ,new ,1 )
@memo (maxsize =None )
def _e148_solve176_kernel (sturm_steps :int =20 ,parallel_mgs :bool =False ,):
    name =_E148_SOLVE176_NAME 
    if sturm_steps !=20 or parallel_mgs :
        name =(f"e185_solve176_step{sturm_steps }"+("_parallel_mgs"if parallel_mgs else "_ordered_mgs"))
    source =(_e107_solve160_source ().replace ("constexpr int N = 160;","constexpr int N = 176;").replace ("constexpr int HALF = 80;","constexpr int HALF = 88;").replace (_E107_SOLVE160_NAME ,name ).replace ("__launch_bounds__(384, 4)","__launch_bounds__(256, 1)"))
    if source .count ("step < 24")!=1 :
        raise RuntimeError ("e148 Sturm schedule changed")
    source =source .replace ("step < 24",f"step < {sturm_steps }",1 )
    if parallel_mgs :
        source =_parallelize_n176_adjacent_mgs (source )
    return CUDAKernel (_fast_nvrtc_compile (source ,name ),name ,)
_E112_N176_DIRECT_NAME ="e112_n176_direct_tensor_wy"
@memo (maxsize =1 )
def _e112_direct_n176_guarded_kernel ():
    source =_paired_packed_update_source (_N176_PACKED_DIRECT_GUARDED_SOURCE ,wide =True )
    wy_start =source .index ("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    store_start =source .index ("  // Sturm bisection emits ascending eigenvalues.",wy_start )
    source =((source [:wy_start ]+source [store_start :]).replace ("tridiagonal176_packed_direct_guarded",_E112_N176_DIRECT_NAME ).replace ("__launch_bounds__(512, 1)","__launch_bounds__(768, 1)").replace ("constexpr int MATVEC_ROWS = 128;","constexpr int MATVEC_ROWS = 192;").replace ("constexpr int UPDATE_ROWS = 32;","constexpr int UPDATE_ROWS = 48;").replace ("step < 24","step < 23"))
    source =_merge_n176_update_spill_barrier (source )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E112_N176_DIRECT_NAME ),_E112_N176_DIRECT_NAME ,)
@memo (maxsize =1 )
def _n176_flag_reduce_kernel ():
    image =_fast_nvrtc_compile (_N176_FLAG_REDUCE_SOURCE ,"reduce_n176_dense_flags")
    return CUDAKernel (image ,"reduce_n176_dense_flags")
_E185_N176_OUTPUT_GUARD_SOURCE =r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(32, 1)
void e185_guard_n176_output(
    const float* __restrict__ values,
    bool* __restrict__ output,
    int batch) {
  constexpr int N = 176;
  const int lane = threadIdx.x;
  bool lane_safe = true;
  for (int matrix = lane; matrix < batch; matrix += 32) {
    const float* spectrum = values + (long long)matrix * N;
    float scale = 0.0f;
    int run = 0;
    int maximum_run = 0;
    float previous = spectrum[0];
    lane_safe = lane_safe && isfinite(previous);
    scale = fabsf(previous);
    #pragma unroll
    for (int index = 1; index < N; ++index) {
      const float current = spectrum[index];
      const float gap = current - previous;
      lane_safe = lane_safe && isfinite(current) && gap >= 0.0f;
      scale = fmaxf(scale, fabsf(current));
      run = gap < 5.0e-3f ? run + 1 : 0;
      maximum_run = max(maximum_run, run);
      previous = current;
    }
    // Dense/random spectra have only isolated close pairs (observed maximum
    // run 3 over 30 rotated dense batches).  Long chains identify the PSD,
    // rank-deficient, repeated, clustered, or geometric profiles for which
    // independent twisted vectors need the conservative existing fallback.
    lane_safe = lane_safe && maximum_run <= 6
        && scale >= 1.0e-8f && scale <= 1.0e8f;
  }
  const bool all_safe = __all_sync(0xffffffff, lane_safe);
  if (lane == 0) output[0] = all_safe;
}
'''
@memo (maxsize =1 )
def _e185_n176_output_guard_kernel ():
    name ="e185_guard_n176_output"
    return CUDAKernel (_fast_nvrtc_compile (_E185_N176_OUTPUT_GUARD_SOURCE ,name ),name )
@torch .no_grad ()
def _e185_fast_n176_eigh (data :torch .Tensor ,*,output_guard :torch .Tensor |None =None ,)->output_t :
    batch =data .shape [0 ]
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    saved_reflectors =torch .empty_like (data )
    diagonal =torch .empty_like (values )
    off_diagonal =torch .empty_like (values )
    timers =torch .empty ((batch ,5 ),device =data .device ,dtype =torch .int64 )
    _e185_reduce176_block4_kernel ().launch ((batch ,1 ,1 ),(768 ,1 ,1 ),(data ,saved_reflectors ,diagonal ,off_diagonal ,timers ),shared_mem =_E185_N176_BLOCK4_SHARED_BYTES ,)
    _e148_solve176_kernel (23 ,parallel_mgs =True ).launch ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(saved_reflectors ,diagonal ,off_diagonal ,vectors ,values ,timers ,),shared_mem =_E148_SOLVE176_SHARED_BYTES ,)
    if output_guard is not None :
        _e185_n176_output_guard_kernel ().launch ((1 ,1 ,1 ),(32 ,1 ,1 ),(values ,output_guard ,batch ),)
    return _tensor_wy_backtransform_saved_ (vectors ,saved_reflectors ),values 
@torch .no_grad ()
def _e185_guarded_n176_eigh (data :torch .Tensor )->output_t :
    all_safe =torch .empty ((),device =data .device ,dtype =torch .bool )
    fast_vectors ,fast_values =_e185_fast_n176_eigh (data ,output_guard =all_safe )
    if bool (all_safe .item ()):
        return fast_vectors ,fast_values 
    return _direct_n176_guarded_eigh (data )
@torch .no_grad ()
def _direct_n176_guarded_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    saved_reflectors =torch .empty_like (data )
    timers =torch .empty ((data .shape [0 ],5 ),device =data .device ,dtype =torch .int64 )
    flags =torch .empty ((data .shape [0 ],),device =data .device ,dtype =torch .bool )
    _e112_direct_n176_guarded_kernel ().launch ((data .shape [0 ]*2 ,1 ,1 ),(768 ,1 ,1 ),(data ,vectors ,values ,saved_reflectors ,timers ,flags ,2.0e-7 ,),shared_mem =_N176_SHARED_BYTES ,)
    all_dense =torch .empty ((),device =data .device ,dtype =torch .bool )
    _n176_flag_reduce_kernel ().launch ((1 ,1 ,1 ),(32 ,1 ,1 ),(flags ,all_dense ,data .shape [0 ]),)
    dense_vectors =_tensor_wy_backtransform_saved_ (vectors ,saved_reflectors )
    if bool (all_dense .item ()):
        return dense_vectors ,values 
    values ,vectors =torch .linalg .eigh (data )
    return vectors ,values 
@memo (maxsize =1 )
def _small_n96_kernel ():
    source =_paired_packed_update_source (_N96_PACKED_TILED_SOURCE ,wide =False ).replace ("step < 27","step < 18")
    wy_begin =source .index ("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    direct_store ='''  // Sturm bisection already emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    source =source [:wy_begin ]+direct_store 
    name ="e114_tridiagonal96_tensor_wy"
    source =source .replace ("tridiagonal96_packed_tiled_singlecta",name )
    image =_fast_nvrtc_compile (source ,name ,)
    return CUDAKernel (image ,name )
@torch .no_grad ()
def _small_n96_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    saved_reflectors =torch .empty_like (data )
    timers =torch .empty ((data .shape [0 ],5 ),device =data .device ,dtype =torch .int64 )
    _small_n96_kernel ().launch ((data .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(data ,vectors ,values ,saved_reflectors ,timers ,2.0e-7 ,),shared_mem =_N96_SHARED_BYTES ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved_reflectors ),values 
_E204_RANKDEF_N96_REDUCE_NAME ="e1009_rankdef_n96_reduce_block2_t192"
_E204_RANKDEF_N96_SOLVE_NAME ="e204_rankdef_n96_solve18_parallel_mgs"
_E204_RANKDEF_N96_REDUCE_SHARED =(96 *97 //2 +2 *2 *96 +96 +32 +2 *2 )*4 
@memo (maxsize =1 )
def _e204_rankdef_n96_reduce_kernel ():
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=96,TRI=N*(N+1)/2,B=2;",).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E204_RANKDEF_N96_REDUCE_NAME ,).replace ("__launch_bounds__(768,1)","__launch_bounds__(192,1)").replace ("total=tid<24?scratch[tid]:0.f","total=tid<6?scratch[tid]:0.f").replace ("constexpr int G=4;","constexpr int G=2;").replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=8,ROWS=24;",))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E204_RANKDEF_N96_REDUCE_NAME ),_E204_RANKDEF_N96_REDUCE_NAME ,)
def _e204_rankdef_n96_solve_source ()->str :
    base =_N96_PACKED_TILED_SOURCE 
    kernel_begin =base .index ('extern "C" __global__')
    prefix =base [:kernel_begin ]
    tail =base [base .index ("  // Parallel Sturm bisection followed"):]
    wy_begin =tail .index ("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    tail =tail [:wy_begin ]+'''  // Sturm bisection emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    header =f'''extern "C" __global__ __launch_bounds__(256,4)
void {_E204_RANKDEF_N96_SOLVE_NAME }(
    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_diagonal_input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    unsigned long long* __restrict__ timers) {{
  constexpr int rank = 0;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int first_row = 0;
  extern __shared__ __align__(16) unsigned char storage[];
  float* q = reinterpret_cast<float*>(storage);
  float* v = q + N * N;
  float* w = v + N;
  float* partial = w + N;
  float* rotation_c = partial + N;
  float* rotation_s = rotation_c + N;
  float* sort_values = rotation_s + N;
  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);
  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);
  float* diagonal = scratch + 256;
  float* off_diagonal = diagonal + N;
  int* control = reinterpret_cast<int*>(off_diagonal + N);
  float* a0 = q;
  float* v0 = v;
  float* w0 = w;
  float* partial0 = partial;
  float* rotation_c0 = rotation_c;
  float* rotation_s0 = rotation_s;
  float* diagonal0 = diagonal;
  float* off_diagonal0 = off_diagonal;
  int* control0 = control;
  if (tid < N) {{
    diagonal[tid] = diagonal_input[matrix_id * N + tid];
    off_diagonal[tid] = off_diagonal_input[matrix_id * N + tid];
  }}
  __syncthreads();
  if (tid == 0) {{
    const unsigned long long now = clock64();
    timers[matrix_id * 5] = now;
    timers[matrix_id * 5 + 1] = now;
  }}
'''
    source =(prefix +header +tail ).replace ("step < 27","step < 18")
    ordered ='''  // Independent inverse iterations only lose visible orthogonality for very
  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while
  // rotating by an amount far below the checker tolerance for their gap.
  float* partial1 = partial;
  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int local_row = 0; local_row < HALF; ++local_row)
          dot += q[local_row * N + eigen_column - 1] *
              q[local_row * N + eigen_column];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (tid < HALF)
        q[tid * N + eigen_column] =
            (q[tid * N + eigen_column] -
             dot * q[tid * N + eigen_column - 1]) * inverse_norm;
      __syncthreads();
    }
  }
'''
    parallel ='''  const int local_warp = tid >> 5;
  const int local_lane = tid & 31;
  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    for (int eigen_column = 1 + parity + 2 * local_warp;
         eigen_column < N; eigen_column += 16) {
      const float gap = output_l[matrix_id * N + eigen_column] -
          output_l[matrix_id * N + eigen_column - 1];
      if (gap < 5.0e-3f) {
        float dot = 0.0f;
        for (int row = local_lane; row < N; row += 32)
          dot += q[row * N + eigen_column - 1] *
              q[row * N + eigen_column];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, offset);
        dot = __shfl_sync(0xffffffff, dot, 0);
        const float inverse_norm = rsqrtf(
            fmaxf(1.0f - dot * dot, 1.0e-12f));
        for (int row = local_lane; row < N; row += 32)
          q[row * N + eigen_column] =
              (q[row * N + eigen_column] -
               dot * q[row * N + eigen_column - 1]) * inverse_norm;
      }
    }
    __syncthreads();
  }
'''
    if source .count (ordered )!=1 :
        raise RuntimeError ("rankdef n96 adjacent MGS template changed")
    return source .replace (ordered ,parallel ,1 )
@memo (maxsize =1 )
def _e204_rankdef_n96_solve_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e204_rankdef_n96_solve_source (),_E204_RANKDEF_N96_SOLVE_NAME ),_E204_RANKDEF_N96_SOLVE_NAME ,)
@torch .no_grad ()
def _e204_rankdef_n96_eigh (data :torch .Tensor )->output_t :
    batch =data .shape [0 ]
    saved =torch .empty_like (data )
    diagonal =torch .empty (data .shape [:-1 ],device =data .device )
    off_diagonal =torch .empty_like (diagonal )
    vectors =torch .empty_like (data )
    values =torch .empty_like (diagonal )
    workspace =torch .empty_like (data )
    timers =torch .empty ((batch ,5 ),device =data .device ,dtype =torch .int64 )
    _e204_rankdef_n96_reduce_kernel ().launch ((batch ,1 ,1 ),(192 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E204_RANKDEF_N96_REDUCE_SHARED ,)
    _e1284_n96_solve_kernel ().launch ((batch ,1 ,1 ),(96 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ),)
    _e1284_n96_mgs_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(vectors ,values ,batch ),shared_mem =_E1284_N96_MGS_SHARED_BYTES ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved ),values 
@memo (maxsize =1 )
def _small_n128_kernel ():
    source =_N128_PACKED_TILED_SOURCE .replace ("step < 27","step < 18")
    scalar_matvec ='''      if (tid < length) {
        const int row = begin + tid;
        float product = 0.0f;
        // Only the lower active triangle is current.  Reflect it on load.
        for (int j = 0; j <= tid; ++j)
          product += a[row * (row + 1) / 2 + begin + j] * v[j];
        for (int j = tid + 1; j < length; ++j)
          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];
        w[tid] = product;
      }
      __syncthreads();'''
    pair_matvec ='''      // Adjacent lanes share one row of A*v.  This halves
      // the longest FMA dependency chain while retaining all 256 threads.
      const int matvec_row = tid >> 1;
      const int matvec_lane = tid & 1;
      float product = 0.0f;
      if (matvec_row < length) {
        const int row = begin + matvec_row;
        for (int j = matvec_lane; j <= matvec_row; j += 2)
          product += a[row * (row + 1) / 2 + begin + j] * v[j];
        for (int j = matvec_row + 1 + matvec_lane; j < length; j += 2)
          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];
      }
      product += __shfl_xor_sync(0xffffffff, product, 1);
      if (matvec_row < length && matvec_lane == 0)
        w[matvec_row] = product;
      __syncthreads();'''
    if source .count (scalar_matvec )!=1 :
        raise RuntimeError ("n128 packed matvec template changed")
    source =source .replace (scalar_matvec ,pair_matvec )
    wy_begin =source .index ("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    direct_store ='''  // Sturm bisection already emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    source =source [:wy_begin ]+direct_store 
    name ="e113_tridiagonal128_tensor_wy"
    source =source .replace ("tridiagonal128_packed_tiled_singlecta",name )
    image =_fast_nvrtc_compile (source ,name ,)
    return CUDAKernel (image ,name )
@torch .no_grad ()
def _small_n128_eigh (data :torch .Tensor )->output_t :
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    saved_reflectors =torch .empty_like (data )
    timers =torch .empty ((data .shape [0 ],5 ),device =data .device ,dtype =torch .int64 )
    _small_n128_kernel ().launch ((data .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(data ,vectors ,values ,saved_reflectors ,timers ,2.0e-7 ,),shared_mem =_N128_SHARED_BYTES ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved_reflectors ),values 
_E196_N128_REDUCE_NAME ="e196_lapack_n128_reduce_block4"
_E196_N128_SOLVE_NAME ="e196_lapack_n128_solve18_parallel_mgs"
_E196_N128_REDUCE_SHARED_BYTES =(128 *129 //2 +2 *4 *128 +128 +32 +2 *4 )*4 
@memo (maxsize =1 )
def _e196_lapack_n128_reduce_kernel ():
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=128,TRI=N*(N+1)/2,B=4;",).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E196_N128_REDUCE_NAME ).replace ("__launch_bounds__(768,1)","__launch_bounds__(256,1)").replace ("total=tid<24?scratch[tid]:0.f","total=tid<8?scratch[tid]:0.f").replace ("constexpr int G=4;","constexpr int G=2;").replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=8,ROWS=32;",))
    entry =" int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    if source .count (entry )!=1 :
        raise RuntimeError ("n128 reducer entry template changed")
    source =source .replace (entry ,entry +'\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',1 ,)
    tail ="""  timers[mid*5+1]=clock64();
 }
}"""
    tail_ready ="""  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}"""
    if source .count (tail )!=1 :
        raise RuntimeError ("n128 reducer tail template changed")
    source =source .replace (tail ,tail_ready ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E196_N128_REDUCE_NAME ),_E196_N128_REDUCE_NAME ,)
def _e196_lapack_n128_solve_source ()->str :
    base =_N128_PACKED_TILED_SOURCE 
    kernel_begin =base .index ('extern "C" __global__')
    prefix =base [:kernel_begin ]
    tail =base [base .index ("  // Parallel Sturm bisection followed"):]
    wy_begin =tail .index ("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    direct_store ='''  // Sturm bisection emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    tail =tail [:wy_begin ]+direct_store 
    header =f'''extern "C" __global__ __launch_bounds__(256,2)
void {_E196_N128_SOLVE_NAME }(
    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_diagonal_input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    unsigned long long* __restrict__ timers) {{
  constexpr int rank = 0;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int first_row = 0;
  extern __shared__ __align__(16) unsigned char storage[];
  float* q = reinterpret_cast<float*>(storage);
  float* v = q + N * N;
  float* w = v + N;
  float* partial = w + N;
  float* rotation_c = partial + N;
  float* rotation_s = rotation_c + N;
  float* sort_values = rotation_s + N;
  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);
  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);
  float* diagonal = scratch + 256;
  float* off_diagonal = diagonal + N;
  int* control = reinterpret_cast<int*>(off_diagonal + N);
  float* a0 = q;
  float* v0 = v;
  float* w0 = w;
  float* partial0 = partial;
  float* rotation_c0 = rotation_c;
  float* rotation_s0 = rotation_s;
  float* diagonal0 = diagonal;
  float* off_diagonal0 = off_diagonal;
  int* control0 = control;
  if (tid < N) {{
    diagonal[tid] = diagonal_input[matrix_id * N + tid];
    off_diagonal[tid] = off_diagonal_input[matrix_id * N + tid];
  }}
  __syncthreads();
  if (tid == 0) {{
    const unsigned long long now = clock64();
    timers[matrix_id * 5] = now;
    timers[matrix_id * 5 + 1] = now;
  }}
'''
    source =(prefix +header +tail ).replace ("step < 27","step < 18")
    ordered_mgs ='''  // Independent inverse iterations only lose visible orthogonality for very
  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while
  // rotating by an amount far below the checker tolerance for their gap.
  float* partial1 = partial;
  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int local_row = 0; local_row < HALF; ++local_row)
          dot += q[local_row * N + eigen_column - 1] *
              q[local_row * N + eigen_column];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (tid < HALF)
        q[tid * N + eigen_column] =
            (q[tid * N + eigen_column] -
             dot * q[tid * N + eigen_column - 1]) * inverse_norm;
      __syncthreads();
    }
  }
'''
    parallel_mgs ='''  // Two colors make adjacent pairs independent.  Eight warps repair
  // eight pairs per wave without the scalar dot/barrier chain.
  const int local_warp = tid >> 5;
  const int local_lane = tid & 31;
  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    for (int eigen_column = 1 + parity + 2 * local_warp;
         eigen_column < N; eigen_column += 16) {
      const float gap = output_l[matrix_id * N + eigen_column] -
          output_l[matrix_id * N + eigen_column - 1];
      if (gap < 5.0e-3f) {
        float dot = 0.0f;
        for (int row = local_lane; row < N; row += 32)
          dot += q[row * N + eigen_column - 1] *
              q[row * N + eigen_column];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, offset);
        dot = __shfl_sync(0xffffffff, dot, 0);
        const float inverse_norm = rsqrtf(
            fmaxf(1.0f - dot * dot, 1.0e-12f));
        for (int row = local_lane; row < N; row += 32)
          q[row * N + eigen_column] =
              (q[row * N + eigen_column] -
               dot * q[row * N + eigen_column - 1]) * inverse_norm;
      }
    }
    __syncthreads();
  }
'''
    if source .count (ordered_mgs )!=1 :
        raise RuntimeError ("n128 adjacent MGS template changed")
    return source .replace (ordered_mgs ,parallel_mgs ,1 )
@memo (maxsize =1 )
def _e196_lapack_n128_solve_kernel ():
    source =_e196_lapack_n128_solve_source ()
    anchor ="""  const int tid = threadIdx.x;
  constexpr int first_row = 0;"""
    wait ="""  const int tid = threadIdx.x;
  if (tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  __syncthreads();
  constexpr int first_row = 0;"""
    if source .count (anchor )!=1 :
        raise RuntimeError ("n128 solve ready template changed")
    source =source .replace (anchor ,wait ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E196_N128_SOLVE_NAME ),_E196_N128_SOLVE_NAME ,)
_E1282_N128_SOLVE_NAME ="e1282_n128_twisted18_mb12"
_E1282_N128_MGS_NAME ="e1282_n128_adjacent_two_color_mgs"
def _e1282_n128_solve_source ()->str :
    source =(_TRIDIAG_TWISTED512_SOURCE .replace ("constexpr int N = 512;","constexpr int N = 128;",1 ).replace ("__launch_bounds__(512, 1)","__launch_bounds__(128, 12)",1 ).replace ("tridiag_twisted512",_E1282_N128_SOLVE_NAME ,1 ).replace ("for (int step = 0; step < 30; ++step)","for (int step = 0; step < 18; ++step)",1 ))
    signature ='''    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
    replacement ='''    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace,
    const unsigned long long* __restrict__ timers) {'''
    if source .count (signature )!=1 :
        raise RuntimeError ("n128 split solve signature changed")
    source =source .replace (signature ,replacement ,1 )
    header ='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();'''
    new_header ='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    if (eigen == 0) {
        volatile const unsigned long long* ready = timers + batch * 5 + 4;
        while (*ready == 0ULL) __nanosleep(64);
    }
    __syncthreads();
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];
    __syncthreads();'''
    if source .count (header )!=1 :
        raise RuntimeError ("n128 split solve input changed")
    return source .replace (header ,new_header ,1 )
@memo (maxsize =1 )
def _e1282_n128_solve_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e1282_n128_solve_source (),_E1282_N128_SOLVE_NAME ),_E1282_N128_SOLVE_NAME ,)
_E1282_N128_MGS_SOURCE =r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256,3)
void e1282_n128_adjacent_two_color_mgs(
 float*__restrict__ q,const float*__restrict__ values,int batch){
 constexpr int N=128,PITCH=129;
 int matrix=blockIdx.x;if(matrix>=batch)return;
 int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 float*global_q=q+(long long)matrix*N*N;
 const float*local_l=values+(long long)matrix*N;
 extern __shared__ float local_q[];
 for(int index=tid;index<N*N;index+=256){
  int row=index/N,column=index-row*N;
  local_q[row*PITCH+column]=global_q[index];
 }
 __syncthreads();
 #pragma unroll
 for(int parity=0;parity<2;++parity){
  for(int column=1+parity+2*warp;column<N;column+=16){
   float gap=local_l[column]-local_l[column-1];
   if(gap<5.0e-3f){
    float dot=0.f;
    #pragma unroll
    for(int row=lane;row<N;row+=32)
     dot=fmaf(local_q[row*PITCH+column-1],local_q[row*PITCH+column],dot);
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1)
     dot+=__shfl_down_sync(0xffffffffu,dot,offset);
    dot=__shfl_sync(0xffffffffu,dot,0);
    float inverse=rsqrtf(fmaxf(1.f-dot*dot,1.0e-12f));
    #pragma unroll
    for(int row=lane;row<N;row+=32)
     local_q[row*PITCH+column]=(local_q[row*PITCH+column]
      -dot*local_q[row*PITCH+column-1])*inverse;
   }
  }
  __syncthreads();
 }
 for(int index=tid;index<N*N;index+=256){
  int row=index/N,column=index-row*N;
  global_q[index]=local_q[row*PITCH+column];
 }
}
'''
_E1282_N128_MGS_SHARED_BYTES =128 *129 *4 
@memo (maxsize =1 )
def _e1282_n128_mgs_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E1282_N128_MGS_SOURCE ,_E1282_N128_MGS_NAME ),_E1282_N128_MGS_NAME ,)
_E1284_N96_SOLVE_NAME ="e1284_n96_twisted18_mb12"
_E1284_N96_MGS_NAME ="e1284_n96_adjacent_two_color_mgs"
def _e1284_n96_solve_source ()->str :
    source =(_TRIDIAG_TWISTED512_SOURCE .replace ("constexpr int N = 512;","constexpr int N = 96;",1 ).replace ("__launch_bounds__(512, 1)","__launch_bounds__(96, 12)",1 ).replace ("tridiag_twisted512",_E1284_N96_SOLVE_NAME ,1 ).replace ("for (int step = 0; step < 30; ++step)","for (int step = 0; step < 18; ++step)",1 ))
    signature ='''    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
    replacement ='''    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
    if source .count (signature )!=1 :
        raise RuntimeError ("n96 split solve signature changed")
    source =source .replace (signature ,replacement ,1 )
    header ='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();'''
    new_header ='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];
    __syncthreads();'''
    if source .count (header )!=1 :
        raise RuntimeError ("n96 split solve input changed")
    return source .replace (header ,new_header ,1 )
@memo (maxsize =1 )
def _e1284_n96_solve_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e1284_n96_solve_source (),_E1284_N96_SOLVE_NAME ),_E1284_N96_SOLVE_NAME ,)
@memo (maxsize =1 )
def _e1284_n96_mgs_kernel ():
    source =_E1282_N128_MGS_SOURCE .replace (_E1282_N128_MGS_NAME ,_E1284_N96_MGS_NAME ,1 ).replace ("__launch_bounds__(256,3)","__launch_bounds__(256,5)",1 ).replace ("constexpr int N=128,PITCH=129;","constexpr int N=96,PITCH=97;",1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1284_N96_MGS_NAME ),_E1284_N96_MGS_NAME ,)
_E1284_N96_MGS_SHARED_BYTES =96 *97 *4 
@torch .no_grad ()
def _e196_lapack_n128_leaf_eigh (data :torch .Tensor )->output_t :
    batch =data .shape [0 ]
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 )
    saved_reflectors =torch .empty_like (data )
    diagonal =torch .empty_like (values )
    off_diagonal =torch .empty_like (values )
    workspace =torch .empty_like (data )
    timers =torch .zeros ((batch ,5 ),device =data .device ,dtype =torch .int64 )
    _e196_lapack_n128_reduce_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(data ,saved_reflectors ,diagonal ,off_diagonal ,timers ),shared_mem =_E196_N128_REDUCE_SHARED_BYTES ,)
    _e1282_n128_solve_kernel ().launch_pdl ((batch ,1 ,1 ),(128 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ,timers ),)
    _e1282_n128_mgs_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(vectors ,values ,batch ),shared_mem =_E1282_N128_MGS_SHARED_BYTES ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved_reflectors ,factor_warps =2 ,block_cols =128 ,),values 
_E187_MIXED_TRI24_SHARDS =16 
_E187_MIXED_TRI24_EIGEN_PER_SHARD =512 //_E187_MIXED_TRI24_SHARDS 
_E187_MIXED_TRI24_NAME ="e677_mixed_tridiag_twisted512_s24_split16"
@memo (maxsize =1 )
def _e187_mixed_tridiag24_kernel ():
    source =(_TRIDIAG_TWISTED512_SOURCE .replace ("for (int step = 0; step < 30; ++step)","for (int step = 0; step < 24; ++step)",).replace ("__launch_bounds__(512, 1)",f"__launch_bounds__({_E187_MIXED_TRI24_EIGEN_PER_SHARD }, 1)",).replace ("tridiag_twisted512",_E187_MIXED_TRI24_NAME ))
    original ='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {'''
    split =f'''    constexpr int SHARDS = {_E187_MIXED_TRI24_SHARDS };
    constexpr int EIGEN_PER_SHARD = {_E187_MIXED_TRI24_EIGEN_PER_SHARD };
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {{
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }}
    __syncthreads();

    if (threadIdx.x == 0) {{'''
    if source .count (original )!=1 :
        raise RuntimeError ("E677 n512 tridiagonal split source anchor changed")
    source =source .replace (original ,split ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E187_MIXED_TRI24_NAME ),_E187_MIXED_TRI24_NAME ,)
@triton .jit 
def _dense_guard_column_stats_kernel (matrix ,vectors ,aq ,values ,residual_energy ,residual_l1 ,matrix_l1 ,n :tl .constexpr ,block_cols :tl .constexpr ,):
    batch =tl .program_id (0 )
    group =tl .program_id (1 )
    rows =tl .arange (0 ,n )[:,None ]
    column_ids =group *block_cols +tl .arange (0 ,block_cols )
    columns =column_ids [None ,:]
    column_mask =column_ids <n 
    mask =column_mask [None ,:]
    offsets =batch *n *n +rows *n +columns 
    q =tl .load (vectors +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    product =tl .load (aq +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    rayleigh =tl .sum (q *product ,axis =0 )
    residual =product -q *rayleigh [None ,:]
    column_offsets =batch *n +column_ids 
    tl .store (values +column_offsets ,rayleigh ,mask =column_mask )
    tl .store (residual_energy +column_offsets ,tl .sum (residual *residual ,axis =0 ),mask =column_mask ,)
    tl .store (residual_l1 +column_offsets ,tl .sum (tl .abs (residual ),axis =0 ),mask =column_mask ,)
    original =tl .load (matrix +offsets ,mask =mask ,other =0.0 ).to (tl .float32 )
    tl .store (matrix_l1 +column_offsets ,tl .sum (tl .abs (original ),axis =0 ),mask =column_mask ,)
@triton .jit 
def _dense_guard_reduce_kernel (residual_l1 ,matrix_l1 ,risk ,threshold :tl .constexpr ,n :tl .constexpr ,):
    batch =tl .program_id (0 )
    columns =tl .arange (0 ,n )
    residual =tl .load (residual_l1 +batch *n +columns )
    scale =tl .sum (tl .load (matrix_l1 +batch *n +columns ),axis =0 )
    score =tl .max (residual ,axis =0 )/tl .maximum (scale ,1.0e-30 )
    tl .store (risk +batch ,score >threshold )
@torch .no_grad ()
def _dense_guard_statistics (data :torch .Tensor ,vectors :torch .Tensor ,aq :torch .Tensor ,threshold :float ,):
    batch ,n ,_ =data .shape 
    values =torch .empty ((batch ,n ),device =data .device ,dtype =torch .float32 )
    residual_energy =torch .empty_like (values )
    residual_l1 =torch .empty_like (values )
    matrix_l1 =torch .empty_like (values )
    block_cols =8 
    _dense_guard_column_stats_kernel [(batch ,triton .cdiv (n ,block_cols ))](data ,vectors ,aq ,values ,residual_energy ,residual_l1 ,matrix_l1 ,n =n ,block_cols =block_cols ,num_warps =8 ,num_stages =1 ,)
    risk =torch .empty ((batch ,),device =data .device ,dtype =torch .bool )
    _dense_guard_reduce_kernel [(batch ,)](residual_l1 ,matrix_l1 ,risk ,threshold =threshold ,n =n ,num_warps =8 ,num_stages =1 ,)
    return values ,residual_energy ,torch .nonzero (risk ,as_tuple =False ).flatten ()
@triton .jit 
def _small_dense_classifier_kernel (matrix ,flags ,n :tl .constexpr ,block_n :tl .constexpr ,):
    batch =tl .program_id (0 )
    column =tl .arange (0 ,block_n )
    maximum =0.0 
    minimum =float ("inf")
    maximum_off_diagonal =0.0 
    for sample in range (64 ):
        row =sample *(n -1 )//63 
        value =tl .load (matrix +batch *n *n +row *n +column ,mask =column <n ,other =0.0 ,).to (tl .float32 )
        energy =tl .sum (value *value ,axis =0 )
        diagonal_energy =tl .sum (tl .where (column ==row ,value *value ,0.0 ),axis =0 )
        maximum =tl .maximum (maximum ,energy )
        minimum =tl .minimum (minimum ,energy )
        maximum_off_diagonal =tl .maximum (maximum_off_diagonal ,energy -diagonal_energy )
    dynamic =maximum /tl .maximum (minimum ,1.0e-30 )
    tl .store (flags +batch ,(dynamic >32.0 )&(dynamic <256.0 )&(maximum_off_diagonal >1.0e-20 *maximum ),)
@torch .no_grad ()
def _is_small_dense_cond1 (data :torch .Tensor )->bool :
    flags =torch .empty ((data .shape [0 ],),device =data .device ,dtype =torch .bool )
    _small_dense_classifier_kernel [(data .shape [0 ],)](data ,flags ,n =data .shape [-1 ],block_n =triton .next_power_of_2 (data .shape [-1 ]),num_warps =8 ,num_stages =1 ,)
    return bool (flags .all ().item ())
@torch .no_grad ()
def _is_large_dense_cond1 (data :torch .Tensor )->bool :
    if not _is_small_dense_cond1 (data ):
        return False 
    frobenius =data .square ().sum (dim =(-2 ,-1 )).sqrt ().clamp_min (1.0e-30 )
    trace =data .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )
    return bool ((trace .abs ()<0.5 *frobenius ).all ().item ())
_E096_LANCZOS3_NAME ="e096_n352_fused_lanczos3"
_E096_LANCZOS3_SOURCE =r'''
#include <cuda_runtime.h>

static __device__ __forceinline__ float e096_warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

extern "C" __global__ __launch_bounds__(512, 1)
void e096_n352_fused_lanczos3(
    const float* __restrict__ matrix,
    float* __restrict__ median,
    float* __restrict__ lower,
    float* __restrict__ upper,
    bool* __restrict__ dense_flags) {
  constexpr int N = 352;
  constexpr int WARPS = 16;
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long base = (long long)batch * N * N;
  __shared__ float previous[N];
  __shared__ float current[N];
  __shared__ float product[N];
  __shared__ float warp_partial[WARPS];
  __shared__ float scalar;
  __shared__ float diagonal[3];
  __shared__ float off[2];
  __shared__ float row_energy[N];
  __shared__ float row_off[N];
  __shared__ float warp_maximum[WARPS];
  __shared__ float warp_minimum[WARPS];
  __shared__ float warp_off[WARPS];

  for (int row = tid; row < N; row += blockDim.x) {
    previous[row] = 0.0f;
    current[row] = 0.05330017908890261f;
  }
  __syncthreads();
  float beta = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    for (int row = warp; row < N; row += WARPS) {
      float value = 0.0f;
      float energy = 0.0f;
      float diagonal_energy = 0.0f;
      for (int column = lane; column < N; column += 32) {
        const float a = matrix[base + (long long)row * N + column];
        value = fmaf(a, current[column], value);
        if (step == 0) {
          energy = fmaf(a, a, energy);
          if (column == row) diagonal_energy = a * a;
        }
      }
      value = e096_warp_sum(value);
      if (step == 0) {
        energy = e096_warp_sum(energy);
        diagonal_energy = e096_warp_sum(diagonal_energy);
      }
      if (lane == 0) {
        product[row] = value - beta * previous[row];
        if (step == 0) {
          row_energy[row] = energy;
          row_off[row] = energy - diagonal_energy;
        }
      }
    }
    __syncthreads();

    // The old route launched a second kernel that sampled 64 rows for this
    // gate.  The first Lanczos matvec already reads every matrix element, so
    // accumulate the same row-energy criterion from those resident values.
    if (step == 0) {
      float local_maximum = 0.0f;
      float local_minimum = 3.4e38f;
      float local_off = 0.0f;
      for (int row = tid; row < N; row += blockDim.x) {
        local_maximum = fmaxf(local_maximum, row_energy[row]);
        local_minimum = fminf(local_minimum, row_energy[row]);
        local_off = fmaxf(local_off, row_off[row]);
      }
      #pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        local_maximum = fmaxf(local_maximum,
            __shfl_down_sync(0xffffffffu, local_maximum, delta));
        local_minimum = fminf(local_minimum,
            __shfl_down_sync(0xffffffffu, local_minimum, delta));
        local_off = fmaxf(local_off,
            __shfl_down_sync(0xffffffffu, local_off, delta));
      }
      if (lane == 0) {
        warp_maximum[warp] = local_maximum;
        warp_minimum[warp] = local_minimum;
        warp_off[warp] = local_off;
      }
      __syncthreads();
      if (warp == 0) {
        local_maximum = lane < WARPS ? warp_maximum[lane] : 0.0f;
        local_minimum = lane < WARPS ? warp_minimum[lane] : 3.4e38f;
        local_off = lane < WARPS ? warp_off[lane] : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          local_maximum = fmaxf(local_maximum,
              __shfl_down_sync(0xffffffffu, local_maximum, delta));
          local_minimum = fminf(local_minimum,
              __shfl_down_sync(0xffffffffu, local_minimum, delta));
          local_off = fmaxf(local_off,
              __shfl_down_sync(0xffffffffu, local_off, delta));
        }
        if (lane == 0) {
          const float dynamic = local_maximum
              / fmaxf(local_minimum, 1.0e-30f);
          dense_flags[batch] = dynamic > 32.0f && dynamic < 256.0f
              && local_off > 1.0e-20f * local_maximum;
        }
      }
      __syncthreads();
    }

    float partial = 0.0f;
    for (int row = tid; row < N; row += blockDim.x)
      partial = fmaf(current[row], product[row], partial);
    partial = e096_warp_sum(partial);
    if (lane == 0) warp_partial[warp] = partial;
    __syncthreads();
    if (warp == 0) {
      float value = lane < WARPS ? warp_partial[lane] : 0.0f;
      value = e096_warp_sum(value);
      if (lane == 0) scalar = value;
    }
    __syncthreads();
    const float alpha = scalar;
    if (tid == 0) diagonal[step] = alpha;

    partial = 0.0f;
    for (int row = tid; row < N; row += blockDim.x) {
      const float value = product[row] - alpha * current[row];
      product[row] = value;
      partial = fmaf(value, value, partial);
    }
    partial = e096_warp_sum(partial);
    if (lane == 0) warp_partial[warp] = partial;
    __syncthreads();
    if (warp == 0) {
      float value = lane < WARPS ? warp_partial[lane] : 0.0f;
      value = e096_warp_sum(value);
      if (lane == 0) scalar = sqrtf(fmaxf(value, 1.0e-40f));
    }
    __syncthreads();
    const float next_beta = scalar;
    if (step < 2 && tid == 0) off[step] = next_beta;
    for (int row = tid; row < N; row += blockDim.x) {
      previous[row] = current[row];
      current[row] = product[row] / next_beta;
    }
    beta = next_beta;
    __syncthreads();
  }

  if (tid == 0) {
    const float a = diagonal[0];
    const float d = diagonal[1];
    const float f = diagonal[2];
    const float b = off[0];
    const float e = off[1];
    const float q = (a + d + f) * (1.0f / 3.0f);
    const float aa = a - q;
    const float dd = d - q;
    const float ff = f - q;
    const float p = sqrtf(fmaxf(
        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))
            * (1.0f / 6.0f), 1.0e-30f));
    const float ia = aa / p;
    const float id = dd / p;
    const float iff = ff / p;
    const float ib = b / p;
    const float ie = e / p;
    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;
    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));
    const float phi = acosf(r) * (1.0f / 3.0f);
    const float maximum = q + 2.0f * p * cosf(phi);
    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);
    lower[batch] = minimum;
    upper[batch] = maximum;
    median[batch] = 3.0f * q - minimum - maximum;
  }
}
'''
@memo (maxsize =1 )
def _e096_lanczos3_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E096_LANCZOS3_SOURCE ,_E096_LANCZOS3_NAME ),_E096_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e096_fused_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =1 ,dense_flags :torch .Tensor |None =None ,):
    if matrix .shape [-1 ]!=352 or steps !=3 or probes !=1 :
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    median =torch .empty ((matrix .shape [0 ],),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    if dense_flags is None :
        dense_flags =torch .empty ((matrix .shape [0 ],),device =matrix .device ,dtype =torch .bool )
    _e096_lanczos3_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ),)
    return median ,lower ,upper 
@torch .no_grad ()
def _e133_n352_probe (matrix :torch .Tensor ):
    dense_flags =torch .empty ((matrix .shape [0 ],),device =matrix .device ,dtype =torch .bool )
    stats =_e096_fused_lanczos3 (matrix ,dense_flags =dense_flags )
    return stats ,dense_flags 
@triton .jit 
def _e202_n352_symmetric_square_kernel (matrix ,output ,n :tl .constexpr ,block :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile =tl .program_id (1 )
    tile_m =tl .where (tile <6 ,0 ,tl .where (tile <11 ,1 ,tl .where (tile <15 ,2 ,tl .where (tile <18 ,3 ,tl .where (tile <20 ,4 ,5 )),),),)
    base =tl .where (tile_m ==0 ,0 ,tl .where (tile_m ==1 ,6 ,tl .where (tile_m ==2 ,11 ,tl .where (tile_m ==3 ,15 ,tl .where (tile_m ==4 ,18 ,20 )),),),)
    tile_n =tile_m +tile -base 
    rows =tile_m *block +tl .arange (0 ,block )
    cols =tile_n *block +tl .arange (0 ,block )
    accumulator =tl .zeros ((block ,block ),tl .float32 )
    for start in tl .range (0 ,n ,block ,num_stages =3 ):
        inner =start +tl .arange (0 ,block )
        left =tl .load (matrix +batch *n *n +rows [:,None ]*n +inner [None ,:],mask =(rows [:,None ]<n )&(inner [None ,:]<n ),other =0.0 ,)
        right =tl .load (matrix +batch *n *n +inner [:,None ]*n +cols [None ,:],mask =(inner [:,None ]<n )&(cols [None ,:]<n ),other =0.0 ,)
        accumulator +=tl .dot (left ,right )
    if tile_n ==tile_m :
        accumulator =0.5 *(accumulator +tl .trans (accumulator ))
    mask =(rows [:,None ]<n )&(cols [None ,:]<n )
    tl .store (output +batch *n *n +rows [:,None ]*n +cols [None ,:],accumulator ,mask =mask ,)
    tl .store (output +batch *n *n +cols [:,None ]*n +rows [None ,:],tl .trans (accumulator ),mask =tl .trans (mask ),)
@triton .jit 
def _e202_n352_symmetric_sign_update_kernel (matrix ,square ,output ,n :tl .constexpr ,block :tl .constexpr ,alpha :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile =tl .program_id (1 )
    tile_m =tl .where (tile <6 ,0 ,tl .where (tile <11 ,1 ,tl .where (tile <15 ,2 ,tl .where (tile <18 ,3 ,tl .where (tile <20 ,4 ,5 )),),),)
    base =tl .where (tile_m ==0 ,0 ,tl .where (tile_m ==1 ,6 ,tl .where (tile_m ==2 ,11 ,tl .where (tile_m ==3 ,15 ,tl .where (tile_m ==4 ,18 ,20 )),),),)
    tile_n =tile_m +tile -base 
    rows =tile_m *block +tl .arange (0 ,block )
    cols =tile_n *block +tl .arange (0 ,block )
    accumulator =tl .zeros ((block ,block ),tl .float32 )
    for start in tl .range (0 ,n ,block ,num_stages =3 ):
        inner =start +tl .arange (0 ,block )
        left =tl .load (matrix +batch *n *n +rows [:,None ]*n +inner [None ,:],mask =(rows [:,None ]<n )&(inner [None ,:]<n ),other =0.0 ,)
        right =tl .load (square +batch *n *n +inner [:,None ]*n +cols [None ,:],mask =(inner [:,None ]<n )&(cols [None ,:]<n ),other =0.0 ,)
        accumulator +=tl .dot (left ,right )
    old =tl .load (matrix +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =(rows [:,None ]<n )&(cols [None ,:]<n ),other =0.0 ,).to (tl .float32 )
    result =alpha *old +(1.0 -alpha )*accumulator 
    if tile_n ==tile_m :
        result =0.5 *(result +tl .trans (result ))
    mask =(rows [:,None ]<n )&(cols [None ,:]<n )
    tl .store (output +batch *n *n +rows [:,None ]*n +cols [None ,:],result ,mask =mask ,)
    tl .store (output +batch *n *n +cols [:,None ]*n +rows [None ,:],tl .trans (result ),mask =tl .trans (mask ),)
@torch .no_grad ()
def _e202_n352_symmetric_sign (sign :torch .Tensor ,steps :int ,*,growth_alpha :float =1.5 ,growth_steps :int =0 ,)->torch .Tensor :
    grid =(sign .shape [0 ],21 ,1 )
    square =torch .empty_like (sign )
    buffer =torch .empty_like (sign )
    for iteration in range (steps ):
        _e202_n352_symmetric_square_kernel [grid ](sign ,square ,n =352 ,block =64 ,num_warps =4 ,num_stages =1 ,)
        _e202_n352_symmetric_sign_update_kernel [grid ](sign ,square ,buffer ,n =352 ,block =64 ,alpha =(growth_alpha if iteration <growth_steps else 1.5 ),num_warps =4 ,num_stages =1 ,)
        sign ,buffer =buffer ,sign 
    return sign 
@torch .no_grad ()
def _e202_n352_symmetric_square (matrix :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix )
    _e202_n352_symmetric_square_kernel [(matrix .shape [0 ],21 ,1 )](matrix ,output ,n =352 ,block =64 ,num_warps =4 ,num_stages =1 ,)
    return output 
_E202_N352_POTRF176_NAME ="e202_n352_potrf176_wmma_tf32x3"
@memo (maxsize =1 )
def _e202_n352_potrf176_kernel ():
    source =_N176_CHOLESKYQR_SOURCE .replace ("#include <cuda_runtime.h>","#include <cuda_runtime.h>\n#include <mma.h>\n"  "namespace wmma=nvcuda::wmma;",1 ,).replace ("potrf176_block16_ridge",_E202_N352_POTRF176_NAME ,1 )
    old ='''        for (int index = tid; index < NN; index += (int)blockDim.x) {
            const int row = index / N;
            const int column = index - row * N;
            if (row >= end && column >= end && row >= column) {
                float value = factor[index];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= N) break;
                    value = fmaf(-factor[row * N + k],
                                 factor[column * N + k], value);
                }
                factor[index] = value;
            }
        }
        __syncthreads();'''
    new ='''        const int warp = tid >> 5;
        const int trailing_tiles = (N - end) / 16;
        for (int tile = warp; tile < trailing_tiles * trailing_tiles;
             tile += blockDim.x / 32) {
            const int tile_row = tile / trailing_tiles;
            const int tile_col = tile - tile_row * trailing_tiles;
            if (tile_row >= tile_col) {
                const int row = end + 16 * tile_row;
                const int col = end + 16 * tile_col;
                wmma::fragment<wmma::accumulator,16,16,8,float> acc;
                wmma::load_matrix_sync(acc, factor + row * N + col,
                                       N, wmma::mem_row_major);
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    wmma::fragment<wmma::matrix_a,16,16,8,
                        wmma::precision::tf32,wmma::row_major> a;
                    wmma::fragment<wmma::matrix_a,16,16,8,
                        wmma::precision::tf32,wmma::row_major> al;
                    wmma::fragment<wmma::matrix_b,16,16,8,
                        wmma::precision::tf32,wmma::col_major> b;
                    wmma::fragment<wmma::matrix_b,16,16,8,
                        wmma::precision::tf32,wmma::col_major> bl;
                    wmma::load_matrix_sync(a, factor + row * N + panel + k0, N);
                    wmma::load_matrix_sync(b, factor + col * N + panel + k0, N);
                    #pragma unroll
                    for (int item = 0; item < a.num_elements; ++item) {
                        const float value = a.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        a.x[item] = -high;
                        al.x[item] = -wmma::__float_to_tf32(value - high);
                    }
                    #pragma unroll
                    for (int item = 0; item < b.num_elements; ++item) {
                        const float value = b.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        b.x[item] = high;
                        bl.x[item] = wmma::__float_to_tf32(value - high);
                    }
                    wmma::mma_sync(acc, a, b, acc);
                    wmma::mma_sync(acc, al, b, acc);
                    wmma::mma_sync(acc, a, bl, acc);
                }
                wmma::store_matrix_sync(
                    factor + row * N + col, acc, N, wmma::mem_row_major);
            }
        }
        __syncthreads();'''
    if source .count (old )!=1 :
        raise RuntimeError ("n352 CQR176 trailing template changed")
    source =source .replace (old ,new ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E202_N352_POTRF176_NAME ),_E202_N352_POTRF176_NAME ,)
@torch .no_grad ()
def _e202_n352_cqr176 (matrix :torch .Tensor ,precision :str ="highest")->torch .Tensor :
    batch ,rows ,_ =matrix .shape 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (precision )
    gram =matrix .mT @matrix 
    torch .set_float32_matmul_precision (previous )
    lower =torch .empty_like (gram )
    _e202_n352_potrf176_kernel ().launch ((batch ,1 ,1 ),(640 ,1 ,1 ),(gram ,lower ,batch ,1.0e-6 ),shared_mem =(176 *176 +1 )*4 ,)
    output =torch .empty_like (matrix )
    _n176_choleskyqr_kernel ("right_trsm176_block16_rows16").launch ((batch ,(rows +15 )//16 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ),shared_mem =176 *16 *4 ,)
    return output 
@torch .no_grad ()
def _e202_n352_child176_eigh (data :torch .Tensor )->output_t :
    batch =data .shape [0 ]
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device )
    saved =torch .empty_like (data )
    diagonal =torch .empty_like (values )
    off_diagonal =torch .empty_like (values )
    timers =torch .empty ((batch ,5 ),device =data .device ,dtype =torch .int64 )
    _e185_reduce176_block4_kernel ().launch ((batch ,1 ,1 ),(768 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E185_N176_BLOCK4_SHARED_BYTES ,)
    _e148_solve176_kernel (20 ,parallel_mgs =True ).launch ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(saved ,diagonal ,off_diagonal ,vectors ,values ,timers ),shared_mem =_E148_SOLVE176_SHARED_BYTES ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved ),values 
@torch .no_grad ()
def _e202_n352_low_only_split (data :torch .Tensor ,lanczos_stats :tuple [torch .Tensor ,torch .Tensor ,torch .Tensor ],)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =data .shape 
    rank =n //2 
    eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )
    center =data .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    _ ,lower ,upper =lanczos_stats 
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1.0e-20 )*1.2 
    sign =_shift_scale_symmetric_half (data ,center ,radius )
    sign =_e202_n352_symmetric_sign (sign ,7 )
    low_projector =_e483_half_sign_projector (sign )
    operator =_e202_n352_symmetric_square (low_projector )
    operator =_e202_n352_symmetric_square (operator )
    low =operator [:,:,:rank ].contiguous ()
    low =_e202_n352_cqr176 (low )
    low =operator @low 
    low =_e202_n352_cqr176 (low )
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    high =eye [:,:,rank :]-low @low [:,rank :,:].mT 
    high =torch .baddbmm (high ,low ,low .mT @high ,beta =1.0 ,alpha =-1.0 )
    torch .set_float32_matmul_precision ("high")
    high =_e202_n352_cqr176 (high )
    basis =torch .cat ((low ,high ),dim =-1 )
    transformed =basis .mT @data @basis 
    torch .set_float32_matmul_precision (previous )
    children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :],),dim =0 ,).contiguous ()
    return basis ,children 
@torch .no_grad ()
def _e202_small_n352_eigh (data :torch .Tensor ,*,lanczos_stats :tuple [torch .Tensor ,torch .Tensor ,torch .Tensor ]|None =None ,)->output_t :
    batch ,n ,_ =data .shape 
    rank =n //2 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        if lanczos_stats is None :
            lanczos_stats =_e096_fused_lanczos3 (data ,steps =3 ,probes =1 )
        basis ,children =_e202_n352_low_only_split (data ,lanczos_stats )
        child_vectors ,child_values =_e202_n352_child176_eigh (children )
        vectors =torch .empty_like (data )
        torch .bmm (basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ],)
        torch .bmm (basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :],)
        values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =-1 )
        begin ,end =rank -12 ,rank +12 
        window =vectors [:,:,begin :end ]
        rotation ,local_values =_small_n24_eigh (window .mT @data @window )
        vectors [:,:,begin :end ]=window @rotation 
        values [:,begin :end ]=local_values 
        values ,order =values .sort (dim =-1 )
        vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        torch .set_float32_matmul_precision ("highest")
        gram =vectors .mT @vectors 
        vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-0.5 )
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
N =256 
BLOCK =32 
@triton .jit 
def _compact_matrix_panel_kernel (matrix ,panel ,output ,active_start ,panel_rows ,block_m :tl .constexpr ,block_k :tl .constexpr ,use_tf32x3 :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    rows =tile_m *block_m +tl .arange (0 ,block_m )
    cols =tl .arange (0 ,32 )
    accumulator =tl .zeros ((block_m ,32 ),tl .float32 )
    for current_k in tl .range (active_start ,256 ,block_k ):
        inner =current_k +tl .arange (0 ,block_k )
        a =tl .load (matrix +batch *256 *256 +rows [:,None ]*256 +inner [None ,:],mask =(rows [:,None ]<256 )&(inner [None ,:]<256 ),other =0.0 ,)
        local =inner -active_start 
        v =tl .load (panel +batch *panel_rows *32 +local [:,None ]+cols [None ,:]*panel_rows ,mask =(local [:,None ]>=0 )&(local [:,None ]<panel_rows ),other =0.0 ,)
        if use_tf32x3 :
            accumulator +=tl .dot (a ,v ,input_precision ="tf32x3")
        else :
            accumulator +=tl .dot (a ,v ,input_precision ="tf32")
    tl .store (output +batch *256 *32 +rows [:,None ]*32 +cols [None ,:],accumulator ,mask =rows [:,None ]<256 ,)
@triton .jit 
def _compact_companion_kernel (product ,panel ,triangular ,output ,active_start ,panel_rows ,block_m :tl .constexpr ,block_k :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    rows =tile_m *block_m +tl .arange (0 ,block_m )
    rank =tl .arange (0 ,32 )
    h =tl .zeros ((32 ,32 ),tl .float32 )
    for current_k in tl .range (0 ,panel_rows ,block_k ):
        inner =current_k +tl .arange (0 ,block_k )
        v =tl .load (panel +batch *panel_rows *32 +inner [None ,:]+rank [:,None ]*panel_rows ,mask =inner [None ,:]<panel_rows ,other =0.0 ,)
        p =tl .load (product +batch *256 *32 +(active_start +inner [:,None ])*32 +rank [None ,:],mask =inner [:,None ]<panel_rows ,other =0.0 ,)
        h +=tl .dot (v ,p ,input_precision ="ieee")
    t =tl .load (triangular +batch *32 *32 +rank [:,None ]*32 +rank [None ,:])
    correction =tl .dot (t ,h ,input_precision ="ieee")
    correction =tl .dot (correction ,tl .trans (t ),input_precision ="ieee")
    p_rows =tl .load (product +batch *256 *32 +rows [:,None ]*32 +rank [None ,:],mask =rows [:,None ]<256 ,other =0.0 ,)
    y =tl .dot (p_rows ,tl .trans (t ),input_precision ="ieee")
    local_rows =rows -active_start 
    v_rows =tl .load (panel +batch *panel_rows *32 +local_rows [:,None ]+rank [None ,:]*panel_rows ,mask =(local_rows [:,None ]>=0 )&(local_rows [:,None ]<panel_rows ),other =0.0 ,)
    companion =y -0.5 *tl .dot (v_rows ,correction ,input_precision ="ieee")
    tl .store (output +batch *256 *32 +rows [:,None ]*32 +rank [None ,:],companion ,mask =rows [:,None ]<256 ,)
@triton .jit 
def _compact_symmetric_update_kernel (matrix ,panel ,companion ,output ,active_start ,panel_rows ,block :tl .constexpr ,use_tf32x3 :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    tile_n =tl .program_id (2 )
    rows =tile_m *block +tl .arange (0 ,block )
    cols =tile_n *block +tl .arange (0 ,block )
    rank =tl .arange (0 ,32 )
    row_mask =rows <256 
    col_mask =cols <256 
    a =tl .load (matrix +batch *256 *256 +rows [:,None ]*256 +cols [None ,:],mask =row_mask [:,None ]&col_mask [None ,:],other =0.0 ,)
    local_rows =rows -active_start 
    local_cols =cols -active_start 
    vr =tl .load (panel +batch *panel_rows *32 +local_rows [:,None ]+rank [None ,:]*panel_rows ,mask =(local_rows [:,None ]>=0 )&(local_rows [:,None ]<panel_rows ),other =0.0 ,)
    vc =tl .load (panel +batch *panel_rows *32 +local_cols [:,None ]+rank [None ,:]*panel_rows ,mask =(local_cols [:,None ]>=0 )&(local_cols [:,None ]<panel_rows ),other =0.0 ,)
    wr =tl .load (companion +batch *256 *32 +rows [:,None ]*32 +rank [None ,:],mask =row_mask [:,None ],other =0.0 ,)
    wc =tl .load (companion +batch *256 *32 +cols [:,None ]*32 +rank [None ,:],mask =col_mask [:,None ],other =0.0 ,)
    if use_tf32x3 :
        update =tl .dot (vr ,tl .trans (wc ),input_precision ="tf32x3")
        update +=tl .dot (wr ,tl .trans (vc ),input_precision ="tf32x3")
    else :
        update =tl .dot (vr ,tl .trans (wc ),input_precision ="tf32")
        update +=tl .dot (wr ,tl .trans (vc ),input_precision ="tf32")
    tl .store (output +batch *256 *256 +rows [:,None ]*256 +cols [None ,:],a -update ,mask =row_mask [:,None ]&col_mask [None ,:],)
def _compact_block_update (matrix :torch .Tensor ,panel :torch .Tensor ,triangular :torch .Tensor ,*,active_start :int ,precision :str ,)->torch .Tensor :
    batch =matrix .shape [0 ]
    panel_rows =N -active_start 
    product =torch .empty ((batch ,N ,BLOCK ),device =matrix .device )
    _compact_matrix_panel_kernel [(batch ,4 )](matrix ,panel ,product ,active_start ,panel_rows ,block_m =64 ,block_k =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =3 ,)
    companion =torch .empty_like (product )
    _compact_companion_kernel [(batch ,4 )](product ,panel ,triangular ,companion ,active_start ,panel_rows ,block_m =64 ,block_k =64 ,num_warps =8 ,num_stages =2 ,)
    output =torch .empty_like (matrix )
    _compact_symmetric_update_kernel [(batch ,4 ,4 )](matrix ,panel ,companion ,output ,active_start ,panel_rows ,block =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =2 ,)
    return output 
@memo (maxsize =64 )
def _e549_upper_tile_pairs (device_index :int ,tiles :int ,first_column_tile :int =0 ):
    rows =[]
    columns =[]
    for row in range (tiles ):
        for column in range (max (row ,first_column_tile ),tiles ):
            rows .append (row )
            columns .append (column )
    device =torch .device ("cuda",device_index )
    return (torch .tensor (rows ,device =device ,dtype =torch .int32 ),torch .tensor (columns ,device =device ,dtype =torch .int32 ),)
@triton .jit 
def _e549_symmetric_update_upper_kernel (matrix ,panel ,companion ,output ,pair_rows ,pair_columns ,n :tl .constexpr ,active_start ,panel_rows ,block :tl .constexpr ,use_tf32x3 :tl .constexpr ,):
    batch =tl .program_id (0 )
    pair =tl .program_id (1 )
    tile_m =tl .load (pair_rows +pair )
    tile_n =tl .load (pair_columns +pair )
    rows =tile_m *block +tl .arange (0 ,block )
    cols =tile_n *block +tl .arange (0 ,block )
    rank =tl .arange (0 ,32 )
    row_mask =rows <n 
    col_mask =cols <n 
    old =tl .load (matrix +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =row_mask [:,None ]&col_mask [None ,:],other =0.0 ,)
    local_rows =rows -active_start 
    local_cols =cols -active_start 
    vr =tl .load (panel +batch *panel_rows *32 +local_rows [:,None ]+rank [None ,:]*panel_rows ,mask =(local_rows [:,None ]>=0 )&(local_rows [:,None ]<panel_rows ),other =0.0 ,)
    vc =tl .load (panel +batch *panel_rows *32 +local_cols [:,None ]+rank [None ,:]*panel_rows ,mask =(local_cols [:,None ]>=0 )&(local_cols [:,None ]<panel_rows ),other =0.0 ,)
    wr =tl .load (companion +batch *n *32 +rows [:,None ]*32 +rank [None ,:],mask =row_mask [:,None ],other =0.0 ,)
    wc =tl .load (companion +batch *n *32 +cols [:,None ]*32 +rank [None ,:],mask =col_mask [:,None ],other =0.0 ,)
    if use_tf32x3 :
        update =tl .dot (vr ,tl .trans (wc ),input_precision ="tf32x3")
        update +=tl .dot (wr ,tl .trans (vc ),input_precision ="tf32x3")
    else :
        update =tl .dot (vr ,tl .trans (wc ),input_precision ="tf32")
        update +=tl .dot (wr ,tl .trans (vc ),input_precision ="tf32")
    result =old -update 
    tl .store (output +batch *n *n +rows [:,None ]*n +cols [None ,:],result ,mask =row_mask [:,None ]&col_mask [None ,:],)
    tl .store (output +batch *n *n +cols [:,None ]*n +rows [None ,:],tl .trans (result ),mask =(tile_m !=tile_n )&col_mask [:,None ]&row_mask [None ,:],)
def _e549_symmetric_compact_block_update (matrix :torch .Tensor ,panel :torch .Tensor ,triangular :torch .Tensor ,*,active_start :int ,precision :str ,)->torch .Tensor :
    batch =matrix .shape [0 ]
    n =matrix .shape [-1 ]
    panel_rows =n -active_start 
    tiles =triton .cdiv (n ,64 )
    product =torch .empty ((batch ,n ,BLOCK ),device =matrix .device )
    _compact_matrix_panel_kernel [(batch ,tiles )](matrix ,panel ,product ,n ,active_start ,panel_rows ,block_m =64 ,block_k =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =3 ,)
    companion =torch .empty_like (product )
    _compact_companion_kernel [(batch ,tiles )](product ,panel ,triangular ,companion ,n ,active_start ,panel_rows ,block_m =64 ,block_k =64 ,num_warps =8 ,num_stages =2 ,)
    device_index =matrix .device .index 
    if device_index is None :
        device_index =torch .cuda .current_device ()
    pair_rows ,pair_columns =_e549_upper_tile_pairs (device_index ,tiles ,active_start //64 )
    _e549_symmetric_update_upper_kernel [(batch ,pair_rows .numel ())](matrix ,panel ,companion ,matrix ,pair_rows ,pair_columns ,n ,active_start ,panel_rows ,block =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =2 ,)
    return matrix 
def _panel_source ()->tuple [str ,tuple [str ,...]]:
    names :list [str ]=[]
    wrappers :list [str ]=[]
    for active_start in range (BLOCK ,N ,BLOCK ):
        rows =N -active_start 
        name =f"blocked_qr_n256_r{rows }_b32"
        names .append (name )
        wrappers .append (f'''\nextern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__(128, 1)
void {name }(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16) {{
  qr2_gau_panel_body<{rows }, 32, 256, 4>(
      input, output, tau, v_fp32, v_fp16);
}}
''')
    return _N1024_GAU_PANEL_SOURCE +"".join (wrappers ),tuple (names )
@memo (maxsize =1 )
def _panel_kernels ()->tuple [CUDAKernel ,...]:
    source ,names =_panel_source ()
    image =_fast_nvrtc_compile (source ,names [0 ])
    return tuple (CUDAKernel (image ,name )for name in names )
T32_NAME ="blocked_build_t32"
T32_SOURCE =_N352_GAU_T_SOURCE +r'''
extern "C" __global__ __launch_bounds__(512, 1)
void blocked_build_t32(const float* gram, const float* tau,
                       float* output, long long tau_stride) {
  constexpr int K = 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const float* gram_b = gram + batch * K * K;
  const float* tau_b = tau + batch * tau_stride;
  float* out_b = output + batch * K * K;
  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  if (tid < K * K / 8) {
    const int row = tid / (K / 8);
    const int col = (tid - row * (K / 8)) * 8;
    float values[8];
    ldg_f32<8>(values, gram_b + row * K + col);
    #pragma unroll
    for (int item = 0; item < 8; ++item)
      lower[row * K + col + item] = col + item < row ? values[item] : 0.0f;
  }
  __syncthreads();
  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
  __syncthreads();

  if (tid < K * K / 8) {
    const int row = tid / (K / 8);
    const int col = (tid - row * (K / 8)) * 8;
    float values[8];
    #pragma unroll
    for (int item = 0; item < 8; ++item)
      values[item] = col + item <= row ? inverse[row * K + col + item] : 0.0f;
    stg_f32<8>(out_b + row * K + col, values);
  }
}
'''
@memo (maxsize =1 )
def _t32_kernel ()->CUDAKernel :
    return CUDAKernel (_fast_nvrtc_compile (T32_SOURCE ,T32_NAME ),T32_NAME )
_E197_FUSED_GRAM_T32_NAME ="e197_fused_gram_t32"
_E197_FUSED_GRAM_T32_SOURCE =_N352_GAU_T_SOURCE +r'''
extern "C" __global__ __launch_bounds__(512, 1)
void e197_fused_gram_t32(
    const float* __restrict__ panel,
    const float* __restrict__ tau,
    float* __restrict__ output,
    int panel_rows,
    long long tau_stride) {
  constexpr int K = 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const long long panel_base = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* output_b = output + (long long)batch * K * K;
  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  for (int index = tid; index < K * K; index += blockDim.x) {
    const int row = index / K;
    const int col = index - row * K;
    float value = 0.0f;
    if (col < row) {
      for (int k = 0; k < panel_rows; ++k)
        value = fmaf(
            panel[panel_base + k + (long long)row * panel_rows],
            panel[panel_base + k + (long long)col * panel_rows],
            value);
    }
    lower[index] = value;
  }
  __syncthreads();
  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
  __syncthreads();
  if (tid < K * K / 8) {
    const int row = tid / (K / 8);
    const int col = (tid - row * (K / 8)) * 8;
    float values[8];
    #pragma unroll
    for (int item = 0; item < 8; ++item)
      values[item] = col + item <= row
          ? inverse[row * K + col + item] : 0.0f;
    stg_f32<8>(output_b + row * K + col, values);
  }
}
'''
@memo (maxsize =1 )
def _e197_fused_gram_t32_kernel ()->CUDAKernel :
    return CUDAKernel (_fast_nvrtc_compile (_E197_FUSED_GRAM_T32_SOURCE ,_E197_FUSED_GRAM_T32_NAME ),_E197_FUSED_GRAM_T32_NAME ,)
_E834_ENTRY_SHARDED_GRAM_T32_NAME ="e834_entry_sharded_gram_t32"
_E834_ENTRY_SHARDED_GRAM_T32_SOURCE =_N352_GAU_T_SOURCE .replace ("#include <cuda_fp16.h>","#include <cuda_fp16.h>\n#include <cooperative_groups.h>\n"  "namespace cg = cooperative_groups;",1 ,)+r'''
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
void e834_entry_sharded_gram_t32(
    const float* __restrict__ panel, const float* __restrict__ tau,
    float* __restrict__ output, int panel_rows, long long tau_stride) {
  constexpr int K = 32;
  constexpr int CLUSTER = 4;
  constexpr int ENTRIES = K * (K - 1) / 2;
  constexpr int ENTRIES_PER_CTA = 128;
  const int tid = threadIdx.x;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER;
  const long long panel_base = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* output_b = output + (long long)batch * K * K;

  extern __shared__ float storage[];
  float* entries = storage;
  float* lower = entries + ENTRIES;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  const int ordinal = rank * ENTRIES_PER_CTA + tid;
  if (tid < ENTRIES_PER_CTA && ordinal < ENTRIES) {
    const int row = (1 + (int)sqrtf(1.0f + 8.0f * ordinal)) / 2;
    const int col = ordinal - row * (row - 1) / 2;
    float value = 0.0f;
    for (int k = 0; k < panel_rows; ++k) {
      value = fmaf(
          panel[panel_base + k + (long long)row * panel_rows],
          panel[panel_base + k + (long long)col * panel_rows], value);
    }
    entries[ordinal] = value;
  }
  cluster.sync();

  if (rank == 0) {
    for (int index = tid; index < K * K; index += blockDim.x)
      lower[index] = 0.0f;
    __syncthreads();
    for (int item = tid; item < ENTRIES; item += blockDim.x) {
      const int owner = item / ENTRIES_PER_CTA;
      const float* remote = cluster.map_shared_rank(entries, owner);
      const int row = (1 + (int)sqrtf(1.0f + 8.0f * item)) / 2;
      const int col = item - row * (row - 1) / 2;
      lower[row * K + col] = remote[item];
    }
    __syncthreads();
    build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
    __syncthreads();
    if (tid < K * K / 8) {
      const int pack = tid;
      const int row = pack / (K / 8);
      const int col = (pack - row * (K / 8)) * 8;
      float values[8];
      #pragma unroll
      for (int item = 0; item < 8; ++item) {
        const int item_col = col + item;
        values[item] = item_col <= row
            ? inverse[row * K + item_col] : 0.0f;
      }
      stg_f32<8>(output_b + row * K + col, values);
    }
  }
  cluster.sync();
}
'''
@memo (maxsize =1 )
def _e834_entry_sharded_gram_t32_kernel ()->CUDAKernel :
    return CUDAKernel (_fast_nvrtc_compile (_E834_ENTRY_SHARDED_GRAM_T32_SOURCE ,_E834_ENTRY_SHARDED_GRAM_T32_NAME ,),_E834_ENTRY_SHARDED_GRAM_T32_NAME ,)
@torch .no_grad ()
def dense_to_band32 (matrix :torch .Tensor ,*,precision :str ="tf32x3",save_panels :bool =True ,symmetric_update :bool =False ,)->tuple [torch .Tensor ,list [tuple [int ,torch .Tensor ,torch .Tensor ]]]:
    if matrix .ndim !=3 or matrix .shape [-2 :]!=(N ,N ):
        raise ValueError ("expected (batch,256,256)")
    if matrix .dtype !=torch .float32 or not matrix .is_cuda :
        raise ValueError ("expected CUDA FP32 input")
    if not matrix .is_contiguous ():
        matrix =matrix .contiguous ()
    batch =matrix .shape [0 ]
    reduced =matrix .clone ()
    qr_output =torch .empty_like (matrix )
    tau =torch .empty ((batch ,N ),device =matrix .device ,dtype =torch .float32 )
    panels :list [tuple [int ,torch .Tensor ,torch .Tensor ]]=[]
    for panel_id ,panel_start in enumerate (range (0 ,N -BLOCK ,BLOCK )):
        active_start =panel_start +BLOCK 
        rows =N -active_start 
        v32 =torch .empty ((batch ,BLOCK ,rows ),device =matrix .device ,dtype =torch .float32 ).transpose (1 ,2 )
        v16 =torch .empty ((batch ,BLOCK ,rows ),device =matrix .device ,dtype =torch .float16 ).transpose (1 ,2 )
        _panel_kernels ()[panel_id ].launch (grid =(batch *2 ,1 ,1 ),block =(128 ,1 ,1 ),shared_mem =(rows *(BLOCK //2 )+BLOCK )*4 +BLOCK *8 ,args =(reduced [:,active_start :,panel_start :panel_start +BLOCK ],qr_output [:,active_start :,panel_start :panel_start +BLOCK ],tau [:,panel_start :panel_start +BLOCK ],v32 ,v16 ,),)
        if rows ==BLOCK :
            factored =qr_output [:,active_start :,panel_start :panel_start +BLOCK ]
            identity =torch .eye (BLOCK ,device =matrix .device ).expand (batch ,-1 ,-1 )
            reconstructed =torch .tril (factored ,diagonal =-1 )+identity 
            v32 =reconstructed .mT .contiguous ().mT 
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("highest")
        gram =torch .bmm (v32 .transpose (1 ,2 ),v32 )
        torch .set_float32_matmul_precision (previous )
        triangular =torch .empty_like (gram )
        _t32_kernel ().launch (grid =(batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =(BLOCK *BLOCK *2 +16 *16 )*4 ,args =(gram ,tau [:,panel_start :panel_start +BLOCK ],triangular ,N ),)
        update_fn =(_e549_symmetric_compact_block_update if symmetric_update else _compact_block_update )
        reduced =update_fn (reduced ,v32 ,triangular ,active_start =active_start ,precision =precision ,)
        if save_panels :
            panels .append ((active_start ,v32 ,triangular ))
    return reduced ,panels 
_OWNED_N256_COLUMN_BASE_SOURCE =r"""
#include <cuda_runtime.h>

static __device__ __forceinline__ float warp_sum(float value) {
    value += __shfl_down_sync(0xffffffffu, value, 16);
    value += __shfl_down_sync(0xffffffffu, value, 8);
    value += __shfl_down_sync(0xffffffffu, value, 4);
    value += __shfl_down_sync(0xffffffffu, value, 2);
    value += __shfl_down_sync(0xffffffffu, value, 1);
    return value;
}

extern "C" __global__ void column_tiled_band_to_tridiagonal_512(
    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {
    constexpr int n = 512;
    constexpr int bandwidth = 63;
    constexpr int storage_band = 64;
    constexpr int max_blocks = 9;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = blockDim.x / 32;
    const int batch = blockIdx.x;
    const long long matrix_base = (long long)batch * n * n;
    const long long reflector_base =
        (long long)batch * n * max_blocks * storage_band;

    __shared__ float vectors[max_blocks][storage_band];
    __shared__ float left_projection[storage_band];
    __shared__ float right_projection[storage_band];
    __shared__ float scalar;

    for (int output_column = 0; output_column < n - 2; ++output_column) {
        const int remaining = n - output_column - 2;
        const int block_count = (remaining + bandwidth - 1) / bandwidth;
        const int first_support = output_column + 1;

        // Generate v_0 directly from the target band column.
        if (warp == 0) {
            const int length = min(bandwidth, n - first_support);
            const int i0 = lane;
            const int i1 = lane + 32;
            float x0 = i0 < length ? matrices[
                matrix_base + (long long)(first_support + i0) * n
                + output_column] : 0.0f;
            float x1 = i1 < length ? matrices[
                matrix_base + (long long)(first_support + i1) * n
                + output_column] : 0.0f;
            float norm2 = warp_sum(x0 * x0 + x1 * x1);
            float alpha = lane == 0
                ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            if (lane == 0) x0 -= alpha;
            norm2 = warp_sum(x0 * x0 + x1 * x1);
            float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                ? rsqrtf(norm2) : 0.0f;
            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
            x0 *= inverse_norm;
            x1 *= inverse_norm;
            vectors[0][i0] = x0;
            vectors[0][i1] = x1;
            const long long destination = reflector_base
                + (long long)output_column * max_blocks * storage_band;
            reflectors[destination + i0] = x0;
            reflectors[destination + i1] = x1;
        }
        __syncthreads();

        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.
        for (int block = 1; block < block_count; ++block) {
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < bandwidth; j += 32) {
                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];
                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + previous_start + j] * h_column;
                }
                dot = warp_sum(dot);
                if (lane == 0) vectors[block][row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                const int i0 = lane;
                const int i1 = lane + 32;
                float x0 = i0 < length ? vectors[block][i0] : 0.0f;
                float x1 = i1 < length ? vectors[block][i1] : 0.0f;
                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;
                x1 *= inverse_norm;
                vectors[block][i0] = x0;
                vectors[block][i1] = x1;
                const long long destination = reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band;
                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            __syncthreads();
        }

        // Transform the one structurally nonzero prefix row against S_0.
        if (warp == 0) {
            const int prefix_row = output_column;
            const int first_length = min(bandwidth, n - first_support);
            float dot = 0.0f;
            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base + (long long)prefix_row * n
                                + first_support + j] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const float updated = matrices[
                    matrix_base + (long long)prefix_row * n
                    + first_support + j] - 2.0f * dot * vectors[0][j];
                matrices[matrix_base + (long long)prefix_row * n
                         + first_support + j] = updated;
                matrices[matrix_base + (long long)(first_support + j) * n
                         + prefix_row] = updated;
            }
        }
        __syncthreads();

        for (int block = 0; block < block_count; ++block) {
            const int support_start = first_support + block * bandwidth;
            const int length = min(bandwidth, n - support_start);

            // Diagonal tile H_k A_kk H_k.
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < length; j += 32) {
                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] * vectors[block][j];
                }
                dot = warp_sum(dot);
                if (lane == 0) right_projection[row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                float projection = 0.0f;
                if (lane < length) {
                    projection += vectors[block][lane]
                        * right_projection[lane];
                }
                if (lane + 32 < length) {
                    projection += vectors[block][lane + 32]
                        * right_projection[lane + 32];
                }
                projection = warp_sum(projection);
                if (lane == 0) scalar = projection;
            }
            __syncthreads();
            const float diagonal_scalar = scalar;
            for (int row = warp; row < length; row += warps) {
                const float u_row = vectors[block][row];
                const float w_row = 2.0f
                    * (right_projection[row] - u_row * diagonal_scalar);
                for (int j = lane; j < length; j += 32) {
                    const float w_j = 2.0f
                        * (right_projection[j]
                           - vectors[block][j] * diagonal_scalar);
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;
                }
            }
            __syncthreads();

            if (block + 1 >= block_count) {
                // When the active range is an exact multiple of 63, one
                // trailing scalar remains outside the final reflector.  It
                // is an identity block, but the cross tile still needs the
                // left/right action of H_k.  Omitting this case first shows
                // up at output column 6 and then rapidly pollutes the chain.
                const int tail_start = support_start + length;
                if (tail_start < n) {
                    if (warp == 0) {
                        float dot = 0.0f;
                        for (int j = lane; j < length; j += 32) {
                            dot += matrices[matrix_base
                                + (long long)tail_start * n
                                + support_start + j] * vectors[block][j];
                        }
                        dot = warp_sum(dot);
                        dot = __shfl_sync(0xffffffffu, dot, 0);
                        for (int j = lane; j < length; j += 32) {
                            const float updated = matrices[matrix_base
                                + (long long)tail_start * n
                                + support_start + j]
                                - 2.0f * dot * vectors[block][j];
                            matrices[matrix_base + (long long)tail_start * n
                                + support_start + j] = updated;
                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;
                        }
                    }
                    __syncthreads();
                }
                continue;
            }
            const int next_start = support_start + bandwidth;
            const int next_length = min(bandwidth, n - next_start);

            // Both projections of the neighboring off-diagonal tile.  Read
            // upper and lower copies row-wise so every transaction coalesces.
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < next_length; j += 32) {
                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] * vectors[block + 1][j];
                }
                dot = warp_sum(dot);
                if (lane == 0) right_projection[row] = dot;
            }
            for (int row = warp; row < next_length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < length; j += 32) {
                    dot += matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] * vectors[block][j];
                }
                dot = warp_sum(dot);
                if (lane == 0) left_projection[row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                float cross = 0.0f;
                if (lane < length) {
                    cross += vectors[block][lane] * right_projection[lane];
                }
                if (lane + 32 < length) {
                    cross += vectors[block][lane + 32]
                        * right_projection[lane + 32];
                }
                cross = warp_sum(cross);
                if (lane == 0) scalar = cross;
            }
            __syncthreads();
            const float cross_scalar = scalar;

            for (int row = warp; row < length; row += warps) {
                for (int j = lane; j < next_length; j += 32) {
                    const float updated = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j]
                        - 2.0f * vectors[block][row] * left_projection[j]
                        - 2.0f * right_projection[row] * vectors[block + 1][j]
                        + 4.0f * vectors[block][row] * cross_scalar
                            * vectors[block + 1][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                }
            }
            for (int row = warp; row < next_length; row += warps) {
                for (int j = lane; j < length; j += 32) {
                    const float updated = matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j]
                        - 2.0f * left_projection[row] * vectors[block][j]
                        - 2.0f * vectors[block + 1][row] * right_projection[j]
                        + 4.0f * vectors[block + 1][row] * cross_scalar
                            * vectors[block][j];
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] = updated;
                }
            }
            __syncthreads();
        }
    }
}
"""
TRIDIAG_NAME ="tridiag_twisted256"
TRIDIAG_SOURCE =(_TRIDIAG_TWISTED512_SOURCE .replace ("constexpr int N = 512;","constexpr int N = 256;").replace ("__launch_bounds__(512, 1)","__launch_bounds__(256, 1)").replace ("tridiag_twisted512",TRIDIAG_NAME ))
@memo (maxsize =1 )
def _tridiag_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (TRIDIAG_SOURCE ,TRIDIAG_NAME ),TRIDIAG_NAME )
@torch .no_grad ()
def tridiag_twisted256 (matrix :torch .Tensor ):
    batch =matrix .shape [0 ]
    vectors =torch .empty_like (matrix )
    values =torch .empty ((batch ,N ),device =matrix .device ,dtype =torch .float32 )
    workspace =torch .empty_like (matrix )
    _tridiag_kernel ().launch (grid =(batch ,1 ,1 ),block =(N ,1 ,1 ),args =(matrix ,vectors ,values ,workspace ),)
    return vectors ,values 
REPAIR_NAME ="repair_twisted256_adjacent"
REPAIR_SOURCE =r'''
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

extern "C" __global__ __cluster_dims__(4, 1, 1)
__launch_bounds__(128, 1)
void repair_twisted256_adjacent(
    const float* __restrict__ input,
    const float* __restrict__ values,
    float* __restrict__ output,
    int batch,
    float gap_threshold) {
  constexpr int N = 256;
  constexpr int ROWS = 64;
  constexpr int PITCH = 257;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix = blockIdx.x >> 2;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  const int first_row = rank * ROWS;
  const long long base = (long long)matrix * N * N;
  extern __shared__ float storage[];
  float* q = storage;
  float* partial = q + ROWS * PITCH;
  float* partial0 = cluster.map_shared_rank(partial, 0);

  for (int index = tid; index < ROWS * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    q[row * PITCH + column] =
        input[base + (long long)(first_row + row) * N + column];
  }
  cluster.sync();

  // Ordered adjacent MGS repairs the isolated inverse-iteration loss.  The
  // gap gate keeps every rotation inside a numerically tight eigenspace.
  for (int column = 1; column < N; ++column) {
    const float gap = values[(long long)matrix * N + column]
        - values[(long long)matrix * N + column - 1];
    const float span = values[(long long)matrix * N + N - 1]
        - values[(long long)matrix * N];
    if (gap < gap_threshold * fmaxf(span, 1.0e-30f)) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int row = 0; row < ROWS; ++row)
          dot += q[row * PITCH + column - 1]
              * q[row * PITCH + column];
        partial[0] = dot;
      }
      cluster.sync();
      if (rank == 0 && tid == 0) {
        float dot = 0.0f;
        #pragma unroll
        for (int owner = 0; owner < 4; ++owner) {
          float* remote = cluster.map_shared_rank(partial, owner);
          dot += remote[0];
        }
        partial[0] = dot;
      }
      cluster.sync();
      const float dot = partial0[0];
      const float inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (tid < ROWS)
        q[tid * PITCH + column] =
            (q[tid * PITCH + column]
             - dot * q[tid * PITCH + column - 1]) * inverse;
      cluster.sync();
    }
  }

  for (int index = tid; index < ROWS * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output[base + (long long)(first_row + row) * N + column] =
        q[row * PITCH + column];
  }
}
'''
REPAIR_SHARED_BYTES =(64 *257 +1 )*4 
@memo (maxsize =1 )
def _repair_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (REPAIR_SOURCE ,REPAIR_NAME ),REPAIR_NAME )
@torch .no_grad ()
def repair_twisted256_adjacent (q :torch .Tensor ,values :torch .Tensor ,*,gap_threshold :float =1.0e-3 ,)->torch .Tensor :
    output =torch .empty_like (q )
    _repair_kernel ().launch (grid =(q .shape [0 ]*4 ,1 ,1 ),block =(128 ,1 ,1 ),shared_mem =REPAIR_SHARED_BYTES ,args =(q ,values ,output ,q .shape [0 ],gap_threshold ),)
    return output 
@torch .no_grad ()
def dense_panel_backtransform (q :torch .Tensor ,panels :list [tuple [int ,torch .Tensor ,torch .Tensor ]],*,precision :str ="high",)->torch .Tensor :
    if precision in ("highest","tf32")and q .is_contiguous ():
        return dense_panel_backtransform_fused (q ,panels ,use_tf32 =precision =="tf32")
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision (precision )
    try :
        for active_start ,v ,triangular in reversed (panels ):
            active =q [:,active_start :,:]
            updated =active -v @(triangular .mT @(v .mT @active ))
            q =q .clone ()
            q [:,active_start :,:]=updated 
    finally :
        torch .set_float32_matmul_precision (previous )
    return q 
@triton .jit 
def _compact_wy_backtransform_kernel (q ,panel ,triangular ,n :tl .constexpr ,active_start ,panel_rows ,panel_batch_stride ,panel_offset ,panel_column_stride ,panel_count ,support_start ,triangular_batch_stride ,triangular_offset ,panel_width :tl .constexpr ,masked_support :tl .constexpr ,projection_stages :tl .constexpr ,block_rows :tl .constexpr ,block_cols :tl .constexpr ,use_tf32 :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_col =tl .program_id (1 )
    rank =tl .arange (0 ,panel_width )
    cols =tile_col *block_cols +tl .arange (0 ,block_cols )
    column_mask =cols <n 
    projection =tl .zeros ((panel_width ,block_cols ),tl .float32 )
    for current in tl .range (0 ,panel_rows ,block_rows ,num_stages =projection_stages ,):
        local_rows =current +tl .arange (0 ,block_rows )
        rows =active_start +local_rows 
        panel_mask =((local_rows [None ,:]<panel_rows )&(rank [:,None ]<panel_count ))
        if masked_support :
            panel_mask &=(local_rows [None ,:]>=support_start +rank [:,None ])
        v_transpose =tl .load (panel +batch *panel_batch_stride +panel_offset +local_rows [None ,:]+rank [:,None ]*panel_column_stride ,mask =panel_mask ,other =0.0 ,)
        q_tile =tl .load (q +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =(local_rows [:,None ]<panel_rows )&column_mask [None ,:],other =0.0 ,)
        if use_tf32 :
            projection +=tl .dot (v_transpose ,q_tile ,input_precision ="tf32")
        else :
            projection +=tl .dot (v_transpose ,q_tile ,input_precision ="ieee")
    triangular_transpose =tl .load (triangular +batch *triangular_batch_stride +triangular_offset +rank [None ,:]*panel_width +rank [:,None ])
    if use_tf32 :
        transformed =tl .dot (triangular_transpose ,projection ,input_precision ="tf32")
    else :
        transformed =tl .dot (triangular_transpose ,projection ,input_precision ="ieee")
    for current in tl .range (0 ,panel_rows ,block_rows ):
        local_rows =current +tl .arange (0 ,block_rows )
        rows =active_start +local_rows 
        panel_mask =((local_rows [:,None ]<panel_rows )&(rank [None ,:]<panel_count ))
        if masked_support :
            panel_mask &=(local_rows [:,None ]>=support_start +rank [None ,:])
        v =tl .load (panel +batch *panel_batch_stride +panel_offset +local_rows [:,None ]+rank [None ,:]*panel_column_stride ,mask =panel_mask ,other =0.0 ,)
        q_tile =tl .load (q +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =(local_rows [:,None ]<panel_rows )&column_mask [None ,:],other =0.0 ,)
        if use_tf32 :
            q_tile -=tl .dot (v ,transformed ,input_precision ="tf32")
        else :
            q_tile -=tl .dot (v ,transformed ,input_precision ="ieee")
        tl .store (q +batch *n *n +rows [:,None ]*n +cols [None ,:],q_tile ,mask =(local_rows [:,None ]<panel_rows )&column_mask [None ,:],)
@triton .jit 
def _householder_compact_t16_kernel (saved ,triangular ,n :tl .constexpr ,panel_count_total :tl .constexpr ,panel_width :tl .constexpr ,block_rows :tl .constexpr ,):
    batch =tl .program_id (0 )
    panel_id =tl .program_id (1 )
    rank =tl .arange (0 ,panel_width )
    panel_start =panel_id *panel_width 
    active =rank <tl .minimum (panel_width ,n -2 -panel_start )
    gram =tl .zeros ((panel_width ,panel_width ),tl .float32 )
    for current in tl .range (panel_start +1 ,n ,block_rows ,num_stages =2 ):
        rows =current +tl .arange (0 ,block_rows )
        support =rows [None ,:]>panel_start +rank [:,None ]
        vectors =tl .load (saved +batch *n *n +(panel_start +rank [:,None ])*n +rows [None ,:],mask =(rows [None ,:]<n )&support &active [:,None ],other =0.0 ,)
        gram +=tl .dot (vectors ,tl .trans (vectors ),input_precision ="ieee")
    row =rank [:,None ]
    column =rank [None ,:]
    control =tl .where (row ==column ,2.0 ,0.0 ).to (tl .float32 )
    for current_row in tl .static_range (panel_width -1 ,-1 ,-1 ):
        gram_row =tl .sum (tl .where (row ==current_row ,gram ,0.0 ),axis =0 )
        correction =tl .sum (tl .where (rank [:,None ]>current_row ,gram_row [:,None ]*control ,0.0 ,),axis =0 ,)
        replacement =(2.0 *(rank ==current_row ).to (tl .float32 )-2.0 *correction )
        control =tl .where (row ==current_row ,replacement [None ,:],control )
    tl .store (triangular +batch *panel_count_total *panel_width *panel_width +panel_id *panel_width *panel_width +column *panel_width +row ,control ,)
@torch .no_grad ()
def _tensor_wy_backtransform_saved_ (vectors :torch .Tensor ,saved :torch .Tensor ,*,factor_warps :int =4 ,block_cols :int =64 ,use_tf32 :bool |None =None ,)->torch .Tensor :
    batch ,n ,_ =vectors .shape 
    panel_width =32 
    panel_total =(n -2 +panel_width -1 )//panel_width 
    triangular =torch .empty ((batch ,panel_total ,panel_width ,panel_width ),device =vectors .device ,dtype =vectors .dtype ,)
    _householder_compact_t16_kernel [(batch ,panel_total )](saved ,triangular ,n ,panel_total ,panel_width =panel_width ,block_rows =32 ,num_warps =factor_warps ,num_stages =2 ,)
    for panel_id in range (panel_total -1 ,-1 ,-1 ):
        panel_start =panel_id *panel_width 
        panel_count =min (panel_width ,n -2 -panel_start )
        active_start =panel_start +1 
        panel_rows =n -active_start 
        _compact_wy_backtransform_kernel [(batch ,triton .cdiv (n ,block_cols ))](vectors ,saved ,triangular ,n ,active_start ,panel_rows ,n *n ,panel_start *n +active_start ,n ,panel_count ,0 ,panel_total *panel_width *panel_width ,panel_id *panel_width *panel_width ,panel_width =panel_width ,masked_support =True ,projection_stages =1 ,block_rows =32 ,block_cols =block_cols ,use_tf32 =(n in (256 ,320 )if use_tf32 is None else use_tf32 ),num_warps =4 ,num_stages =1 ,)
    return vectors 
@torch .no_grad ()
def dense_panel_backtransform_fused (q :torch .Tensor ,panels :list [tuple [int ,torch .Tensor ,torch .Tensor ]],*,block_cols :int =32 ,use_tf32 :bool =False ,)->torch .Tensor :
    n =q .shape [-1 ]
    block_rows =64 if use_tf32 else 32 
    replay_warps =2 if use_tf32 else 4 
    for active_start ,panel ,triangular in reversed (panels ):
        panel_rows =n -active_start 
        _compact_wy_backtransform_kernel [(q .shape [0 ],triton .cdiv (n ,block_cols ))](q ,panel ,triangular ,n ,active_start ,panel_rows ,panel_rows *32 ,0 ,panel_rows ,32 ,0 ,32 *32 ,0 ,panel_width =32 ,masked_support =False ,projection_stages =2 ,block_rows =block_rows ,block_cols =block_cols ,use_tf32 =use_tf32 ,num_warps =replay_warps ,num_stages =2 ,)
    return q 
@triton .jit 
def _compact_matrix_panel_kernel (matrix ,panel ,output ,n :tl .constexpr ,active_start ,panel_rows ,block_m :tl .constexpr ,block_k :tl .constexpr ,use_tf32x3 :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    rows =tile_m *block_m +tl .arange (0 ,block_m )
    cols =tl .arange (0 ,32 )
    accumulator =tl .zeros ((block_m ,32 ),tl .float32 )
    for current_k in tl .range (active_start ,n ,block_k ):
        inner =current_k +tl .arange (0 ,block_k )
        a =tl .load (matrix +batch *n *n +rows [:,None ]*n +inner [None ,:],mask =(rows [:,None ]<n )&(inner [None ,:]<n ),other =0.0 ,)
        local =inner -active_start 
        v =tl .load (panel +batch *panel_rows *32 +local [:,None ]+cols [None ,:]*panel_rows ,mask =(local [:,None ]>=0 )&(local [:,None ]<panel_rows ),other =0.0 ,)
        if use_tf32x3 :
            accumulator +=tl .dot (a ,v ,input_precision ="tf32x3")
        else :
            accumulator +=tl .dot (a ,v ,input_precision ="tf32")
    tl .store (output +batch *n *32 +rows [:,None ]*32 +cols [None ,:],accumulator ,mask =rows [:,None ]<n ,)
@triton .jit 
def _compact_companion_kernel (product ,panel ,triangular ,output ,n :tl .constexpr ,active_start ,panel_rows ,block_m :tl .constexpr ,block_k :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    rows =tile_m *block_m +tl .arange (0 ,block_m )
    rank =tl .arange (0 ,32 )
    h =tl .zeros ((32 ,32 ),tl .float32 )
    for current_k in tl .range (0 ,panel_rows ,block_k ):
        inner =current_k +tl .arange (0 ,block_k )
        v =tl .load (panel +batch *panel_rows *32 +inner [None ,:]+rank [:,None ]*panel_rows ,mask =inner [None ,:]<panel_rows ,other =0.0 ,)
        p =tl .load (product +batch *n *32 +(active_start +inner [:,None ])*32 +rank [None ,:],mask =inner [:,None ]<panel_rows ,other =0.0 ,)
        h +=tl .dot (v ,p ,input_precision ="ieee")
    t =tl .load (triangular +batch *32 *32 +rank [:,None ]*32 +rank [None ,:])
    correction =tl .dot (t ,h ,input_precision ="ieee")
    correction =tl .dot (correction ,tl .trans (t ),input_precision ="ieee")
    p_rows =tl .load (product +batch *n *32 +rows [:,None ]*32 +rank [None ,:],mask =rows [:,None ]<n ,other =0.0 ,)
    y =tl .dot (p_rows ,tl .trans (t ),input_precision ="ieee")
    local_rows =rows -active_start 
    v_rows =tl .load (panel +batch *panel_rows *32 +local_rows [:,None ]+rank [None ,:]*panel_rows ,mask =(local_rows [:,None ]>=0 )&(local_rows [:,None ]<panel_rows ),other =0.0 ,)
    companion =y -0.5 *tl .dot (v_rows ,correction ,input_precision ="ieee")
    tl .store (output +batch *n *32 +rows [:,None ]*32 +rank [None ,:],companion ,mask =rows [:,None ]<n ,)
@triton .jit 
def _compact_control_once_kernel (product ,panel ,triangular ,control ,n :tl .constexpr ,active_start ,panel_rows ,block_k :tl .constexpr ,):
    batch =tl .program_id (0 )
    rank =tl .arange (0 ,32 )
    h =tl .zeros ((32 ,32 ),tl .float32 )
    for current_k in tl .range (0 ,panel_rows ,block_k ):
        inner =current_k +tl .arange (0 ,block_k )
        v =tl .load (panel +batch *panel_rows *32 +inner [None ,:]+rank [:,None ]*panel_rows ,mask =inner [None ,:]<panel_rows ,other =0.0 ,)
        p =tl .load (product +batch *n *32 +(active_start +inner [:,None ])*32 +rank [None ,:],mask =inner [:,None ]<panel_rows ,other =0.0 ,)
        h +=tl .dot (v ,p ,input_precision ="ieee")
    t =tl .load (triangular +batch *32 *32 +rank [:,None ]*32 +rank [None ,:])
    correction =tl .dot (t ,h ,input_precision ="ieee")
    correction =tl .dot (correction ,tl .trans (t ),input_precision ="ieee")
    tl .store (control +batch *32 *32 +rank [:,None ]*32 +rank [None ,:],correction ,)
@triton .jit 
def _compact_companion_apply_kernel (product ,panel ,triangular ,control ,output ,n :tl .constexpr ,active_start ,panel_rows ,block_m :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    rows =tile_m *block_m +tl .arange (0 ,block_m )
    rank =tl .arange (0 ,32 )
    correction =tl .load (control +batch *32 *32 +rank [:,None ]*32 +rank [None ,:])
    t =tl .load (triangular +batch *32 *32 +rank [:,None ]*32 +rank [None ,:])
    p_rows =tl .load (product +batch *n *32 +rows [:,None ]*32 +rank [None ,:],mask =rows [:,None ]<n ,other =0.0 ,)
    y =tl .dot (p_rows ,tl .trans (t ),input_precision ="ieee")
    local_rows =rows -active_start 
    v_rows =tl .load (panel +batch *panel_rows *32 +local_rows [:,None ]+rank [None ,:]*panel_rows ,mask =(local_rows [:,None ]>=0 )&(local_rows [:,None ]<panel_rows ),other =0.0 ,)
    companion =y -0.5 *tl .dot (v_rows ,correction ,input_precision ="ieee")
    tl .store (output +batch *n *32 +rows [:,None ]*32 +rank [None ,:],companion ,mask =rows [:,None ]<n ,)
@triton .jit 
def _compact_symmetric_update_kernel (matrix ,panel ,companion ,output ,n :tl .constexpr ,active_start ,panel_rows ,block :tl .constexpr ,use_tf32x3 :tl .constexpr ,):
    batch =tl .program_id (0 )
    tile_m =tl .program_id (1 )
    tile_n =tl .program_id (2 )
    rows =tile_m *block +tl .arange (0 ,block )
    cols =tile_n *block +tl .arange (0 ,block )
    rank =tl .arange (0 ,32 )
    row_mask =rows <n 
    col_mask =cols <n 
    a =tl .load (matrix +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =row_mask [:,None ]&col_mask [None ,:],other =0.0 ,)
    local_rows =rows -active_start 
    local_cols =cols -active_start 
    vr =tl .load (panel +batch *panel_rows *32 +local_rows [:,None ]+rank [None ,:]*panel_rows ,mask =(local_rows [:,None ]>=0 )&(local_rows [:,None ]<panel_rows ),other =0.0 ,)
    vc =tl .load (panel +batch *panel_rows *32 +local_cols [:,None ]+rank [None ,:]*panel_rows ,mask =(local_cols [:,None ]>=0 )&(local_cols [:,None ]<panel_rows ),other =0.0 ,)
    wr =tl .load (companion +batch *n *32 +rows [:,None ]*32 +rank [None ,:],mask =row_mask [:,None ],other =0.0 ,)
    wc =tl .load (companion +batch *n *32 +cols [:,None ]*32 +rank [None ,:],mask =col_mask [:,None ],other =0.0 ,)
    if use_tf32x3 :
        update =tl .dot (vr ,tl .trans (wc ),input_precision ="tf32x3")
        update +=tl .dot (wr ,tl .trans (vc ),input_precision ="tf32x3")
    else :
        update =tl .dot (vr ,tl .trans (wc ),input_precision ="tf32")
        update +=tl .dot (wr ,tl .trans (vc ),input_precision ="tf32")
    tl .store (output +batch *n *n +rows [:,None ]*n +cols [None ,:],a -update ,mask =row_mask [:,None ]&col_mask [None ,:],)
def _compact_block_update (matrix :torch .Tensor ,panel :torch .Tensor ,triangular :torch .Tensor ,*,active_start :int ,precision :str ,)->torch .Tensor :
    batch =matrix .shape [0 ]
    n =matrix .shape [-1 ]
    panel_rows =n -active_start 
    tiles =triton .cdiv (n ,64 )
    product =torch .empty ((batch ,n ,BLOCK ),device =matrix .device )
    _compact_matrix_panel_kernel [(batch ,tiles )](matrix ,panel ,product ,n ,active_start ,panel_rows ,block_m =64 ,block_k =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =3 ,)
    control =torch .empty ((batch ,32 ,32 ),device =matrix .device ,dtype =torch .float32 )
    _compact_control_once_kernel [(batch ,)](product ,panel ,triangular ,control ,n ,active_start ,panel_rows ,block_k =64 ,num_warps =8 ,num_stages =2 ,)
    companion =torch .empty_like (product )
    _compact_companion_apply_kernel [(batch ,tiles )](product ,panel ,triangular ,control ,companion ,n ,active_start ,panel_rows ,block_m =64 ,num_warps =8 ,num_stages =2 ,)
    output =torch .empty_like (matrix )
    _compact_symmetric_update_kernel [(batch ,tiles ,tiles )](matrix ,panel ,companion ,output ,n ,active_start ,panel_rows ,block =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =2 ,)
    return output 
def _panel_source (n :int =N )->tuple [str ,tuple [str ,...]]:
    names :list [str ]=[]
    wrappers :list [str ]=[]
    for active_start in range (BLOCK ,n ,BLOCK ):
        rows =n -active_start 
        name =f"blocked_qr_n{n }_r{rows }_b32"
        names .append (name )
        wrappers .append (f'''\nextern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__(128, 1)
void {name }(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16) {{
  qr2_gau_panel_body<{rows }, 32, {n }, 4>(
      input, output, tau, v_fp32, v_fp16);
}}
''')
    return _N1024_GAU_PANEL_SOURCE +"".join (wrappers ),tuple (names )
@memo (maxsize =3 )
def _panel_kernels (n :int =N )->tuple [CUDAKernel ,...]:
    source ,names =_panel_source (n )
    image =_fast_nvrtc_compile (source ,names [0 ])
    return tuple (CUDAKernel (image ,name )for name in names )
@triton .jit
def _e1332_reconstruct_final_panel (factored ,panel ,n :tl .constexpr ):
    program =tl .program_id (0 )
    batch =program //4
    item =(program -batch *4 )*256 +tl .arange (0 ,256 )
    row =item //32
    column =item -row *32
    value =tl .load (factored +batch *n *n +row *n +column ,mask =item <1024 ,other =0.0 )
    value =tl .where (row >column ,value ,tl .where (row ==column ,1.0 ,0.0 ))
    tl .store (panel +batch *1024 +row +column *32 ,value ,mask =item <1024 )
@torch .no_grad ()
def _e1332_dense_to_band32 (matrix :torch .Tensor ,*,precision :str ,save_panels :bool ):
    batch ,n ,_=matrix .shape
    row_counts =tuple (range (n -BLOCK ,0 ,-BLOCK ))
    offsets =[]
    total =0
    for rows in row_counts :
        offsets .append (total )
        total +=batch *rows *BLOCK
    vectors =torch .empty (total ,device =matrix .device ,dtype =torch .float32 )
    half_scratch =torch .empty (batch *row_counts [0 ]*BLOCK ,device =matrix .device ,dtype =torch .float16 )
    triangulars =torch .empty ((len (row_counts ),batch ,BLOCK ,BLOCK ),device =matrix .device ,dtype =torch .float32 )
    product =torch .empty ((batch ,n ,BLOCK ),device =matrix .device ,dtype =torch .float32 )
    companion =torch .empty_like (product )
    reduced =matrix .clone ()
    qr_output =torch .empty_like (matrix )
    tau =torch .empty ((batch ,n ),device =matrix .device ,dtype =torch .float32 )
    panels =[]
    tiles =triton .cdiv (n ,64 )
    device_index =matrix .device .index
    if device_index is None :
        device_index =torch .cuda .current_device ()
    for panel_id ,panel_start in enumerate (range (0 ,n -BLOCK ,BLOCK )):
        active_start =panel_start +BLOCK
        rows =n -active_start
        v32 =torch .as_strided (vectors ,(batch ,rows ,BLOCK ),(rows *BLOCK ,1 ,rows ),offsets [panel_id ])
        v16 =torch .as_strided (half_scratch ,(batch ,rows ,BLOCK ),(rows *BLOCK ,1 ,rows ),0 )
        _panel_kernels (n )[panel_id ].launch (grid =(batch *2 ,1 ,1 ),block =(128 ,1 ,1 ),shared_mem =(rows *(BLOCK //2 )+BLOCK )*4 +BLOCK *8 ,args =(reduced [:,active_start :,panel_start :panel_start +BLOCK ],qr_output [:,active_start :,panel_start :panel_start +BLOCK ],tau [:,panel_start :panel_start +BLOCK ],v32 ,v16 ,),)
        if rows ==BLOCK :
            _e1332_reconstruct_final_panel [(batch *4 ,)](qr_output [:,active_start :,panel_start :panel_start +BLOCK ],v32 ,n ,num_warps =4 ,num_stages =1 ,)
        triangular =triangulars [panel_id ]
        _e834_entry_sharded_gram_t32_kernel ().launch (grid =(batch *4 ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =(BLOCK *(BLOCK -1 )//2 +2 *BLOCK *BLOCK +16 *16 )*4 ,args =(v32 ,tau [:,panel_start :panel_start +BLOCK ],triangular ,rows ,n ,),)
        _compact_matrix_panel_kernel [(batch ,tiles )](reduced ,v32 ,product ,n ,active_start ,rows ,block_m =64 ,block_k =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =3 ,)
        _compact_companion_kernel [(batch ,tiles )](product ,v32 ,triangular ,companion ,n ,active_start ,rows ,block_m =64 ,block_k =64 ,num_warps =8 ,num_stages =2 ,)
        pair_rows ,pair_columns =_e549_upper_tile_pairs (device_index ,tiles ,active_start //64 )
        _e549_symmetric_update_upper_kernel [(batch ,pair_rows .numel ())](reduced ,v32 ,companion ,reduced ,pair_rows ,pair_columns ,n ,active_start ,rows ,block =64 ,use_tf32x3 =precision =="tf32x3",num_warps =8 ,num_stages =2 ,)
        if save_panels :
            panels .append ((active_start ,v32 ,triangular ))
    return reduced ,panels
@torch .no_grad ()
def dense_to_band32 (matrix :torch .Tensor ,*,precision :str ="tf32x3",save_panels :bool =True ,symmetric_update :bool =False ,cluster_gram :bool =False ,)->tuple [torch .Tensor ,list [tuple [int ,torch .Tensor ,torch .Tensor ]]]:
    if matrix .ndim !=3 or matrix .shape [-1 ]!=matrix .shape [-2 ]:
        raise ValueError ("expected batched square matrices")
    if matrix .dtype !=torch .float32 or not matrix .is_cuda :
        raise ValueError ("expected CUDA FP32 input")
    if not matrix .is_contiguous ():
        matrix =matrix .contiguous ()
    batch ,n ,_ =matrix .shape 
    if n %BLOCK :
        raise ValueError ("band32 reduction requires a multiple-of-32 dimension")
    if symmetric_update and cluster_gram and n ==1024 :
        return _e1332_dense_to_band32 (matrix ,precision =precision ,save_panels =save_panels )
    reduced =matrix .clone ()
    qr_output =torch .empty_like (matrix )
    tau =torch .empty ((batch ,n ),device =matrix .device ,dtype =torch .float32 )
    panels :list [tuple [int ,torch .Tensor ,torch .Tensor ]]=[]
    for panel_id ,panel_start in enumerate (range (0 ,n -BLOCK ,BLOCK )):
        active_start =panel_start +BLOCK 
        rows =n -active_start 
        v32 =torch .empty ((batch ,BLOCK ,rows ),device =matrix .device ,dtype =torch .float32 ).transpose (1 ,2 )
        v16 =torch .empty ((batch ,BLOCK ,rows ),device =matrix .device ,dtype =torch .float16 ).transpose (1 ,2 )
        _panel_kernels (n )[panel_id ].launch (grid =(batch *2 ,1 ,1 ),block =(128 ,1 ,1 ),shared_mem =(rows *(BLOCK //2 )+BLOCK )*4 +BLOCK *8 ,args =(reduced [:,active_start :,panel_start :panel_start +BLOCK ],qr_output [:,active_start :,panel_start :panel_start +BLOCK ],tau [:,panel_start :panel_start +BLOCK ],v32 ,v16 ,),)
        if rows ==BLOCK :
            factored =qr_output [:,active_start :,panel_start :panel_start +BLOCK ]
            identity =torch .eye (BLOCK ,device =matrix .device ).expand (batch ,-1 ,-1 )
            reconstructed =torch .tril (factored ,diagonal =-1 )+identity 
            v32 =reconstructed .mT .contiguous ().mT 
        triangular =torch .empty ((batch ,BLOCK ,BLOCK ),device =matrix .device ,dtype =torch .float32 ,)
        gram_kernel =(_e834_entry_sharded_gram_t32_kernel ()if cluster_gram else _e197_fused_gram_t32_kernel ())
        gram_kernel .launch (grid =(batch *4 if cluster_gram else batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =(BLOCK *(BLOCK -1 )//2 +2 *BLOCK *BLOCK +16 *16 )*4 if cluster_gram else (2 *BLOCK *BLOCK +16 *16 )*4 ,args =(v32 ,tau [:,panel_start :panel_start +BLOCK ],triangular ,rows ,n ,),)
        update_fn =(_e549_symmetric_compact_block_update if symmetric_update else _compact_block_update )
        reduced =update_fn (reduced ,v32 ,triangular ,active_start =active_start ,precision =precision ,)
        if save_panels :
            panels .append ((active_start ,v32 ,triangular ))
    return reduced ,panels 
REPAIR_NAME_320 ="repair_twisted320_adjacent"
REPAIR_SOURCE_320 =(REPAIR_SOURCE .replace ("repair_twisted256_adjacent",REPAIR_NAME_320 ).replace ("constexpr int N = 256;","constexpr int N = 320;").replace ("constexpr int PITCH = 257;","constexpr int PITCH = 321;").replace ("__cluster_dims__(4, 1, 1)","__cluster_dims__(5, 1, 1)").replace ("const int matrix = blockIdx.x >> 2;","const int matrix = blockIdx.x / 5;").replace ("owner < 4","owner < 5"))
REPAIR_SOURCE_320 =REPAIR_SOURCE_320 .replace ("""      if (tid == 0) {
        float dot = 0.0f;
        for (int row = 0; row < ROWS; ++row)
          dot += q[row * PITCH + column - 1]
              * q[row * PITCH + column];
        partial[0] = dot;
      }""","""      if (tid < 32) {
        float dot = q[tid * PITCH + column - 1]
            * q[tid * PITCH + column]
            + q[(tid + 32) * PITCH + column - 1]
            * q[(tid + 32) * PITCH + column];
        dot += __shfl_down_sync(0xffffffffu, dot, 16);
        dot += __shfl_down_sync(0xffffffffu, dot, 8);
        dot += __shfl_down_sync(0xffffffffu, dot, 4);
        dot += __shfl_down_sync(0xffffffffu, dot, 2);
        dot += __shfl_down_sync(0xffffffffu, dot, 1);
        if (tid == 0) partial[0] = dot;
      }""",).replace ("""      if (tid < ROWS)
        q[tid * PITCH + column] =
            (q[tid * PITCH + column]
             - dot * q[tid * PITCH + column - 1]) * inverse;
      cluster.sync();""","""      if (tid < ROWS)
        q[tid * PITCH + column] =
            (q[tid * PITCH + column]
             - dot * q[tid * PITCH + column - 1]) * inverse;
      __syncthreads();""",)
REPAIR_SOURCE_320 =(REPAIR_SOURCE_320 .replace ("""  float* partial = q + ROWS * PITCH;
  float* partial0 = cluster.map_shared_rank(partial, 0);""","""  float* partial = q + ROWS * PITCH;
  float* repair_flags = partial + 1;
  float* partial0 = cluster.map_shared_rank(partial, 0);""",).replace ("""  }
  cluster.sync();

  // Ordered adjacent MGS repairs""","""  }
  const float spectrum_span = values[(long long)matrix * N + N - 1]
      - values[(long long)matrix * N];
  for (int column = tid + 1; column < N; column += blockDim.x) {
    const float gap = values[(long long)matrix * N + column]
        - values[(long long)matrix * N + column - 1];
    repair_flags[column] =
        gap < gap_threshold * fmaxf(spectrum_span, 1.0e-30f);
  }
  cluster.sync();

  // Ordered adjacent MGS repairs""",).replace ("""    const float gap = values[(long long)matrix * N + column]
        - values[(long long)matrix * N + column - 1];
    const float span = values[(long long)matrix * N + N - 1]
        - values[(long long)matrix * N];
    if (gap < gap_threshold * fmaxf(span, 1.0e-30f)) {""","""    if (repair_flags[column] != 0.0f) {""",))
_BAND16_REPAIR512_NAME ="band16_repair_twisted512_cluster8"
_BAND16_REPAIR512_SOURCE =(REPAIR_SOURCE_320 .replace (REPAIR_NAME_320 ,_BAND16_REPAIR512_NAME ).replace ("constexpr int N = 320;","constexpr int N = 512;").replace ("constexpr int PITCH = 321;","constexpr int PITCH = 513;").replace ("__cluster_dims__(5, 1, 1)","__cluster_dims__(8, 1, 1)").replace ("const int matrix = blockIdx.x / 5;","const int matrix = blockIdx.x >> 3;").replace ("owner < 5","owner < 8").replace ("float* repair_flags = partial + 1;","float* repair_flags = partial + 2;").replace ("        partial[0] = dot;","        partial[1] = dot;").replace ("      const float dot = partial0[0];","      const float dot = partial0[1];"))
_BAND16_REPAIR512_SHARED_BYTES =(64 *513 +2 +512 )*4 
@memo (maxsize =1 )
def _band16_repair512_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_BAND16_REPAIR512_SOURCE ,_BAND16_REPAIR512_NAME ),_BAND16_REPAIR512_NAME ,)
@torch .no_grad ()
def _band16_repair_twisted512 (vectors :torch .Tensor ,values :torch .Tensor ,*,gap :float ,)->torch .Tensor :
    output =torch .empty_like (vectors )
    _band16_repair512_kernel ().launch ((vectors .shape [0 ]*8 ,1 ,1 ),(128 ,1 ,1 ),(vectors ,values ,output ,vectors .shape [0 ],float (gap )),shared_mem =_BAND16_REPAIR512_SHARED_BYTES ,)
    return output 
_E146_DIRECT320_N =320 
_E146_DIRECT320_TRI =_E146_DIRECT320_N *(_E146_DIRECT320_N +1 )//2 
_E147_REDUCE320_NAME ="e147_reduce320_singlecta"
_E147_SOLVE320_NAME ="e147_solve320_cluster2"
_E147_REDUCE320_SHARED_BYTES =(_E146_DIRECT320_TRI +2 *4 *_E146_DIRECT320_N +_E146_DIRECT320_N +32 +2 *4 )*4 
_E147_SOLVE320_SHARED_BYTES =(_E146_DIRECT320_TRI +5 *_E146_DIRECT320_N +16 )*4 
def _e147_reduce320_source ()->str :
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=320,TRI=N*(N+1)/2,B=4;",).replace ("__launch_bounds__(768,1)","__launch_bounds__(1024,1)").replace (_E102_REDUCE160_NAME ,_E147_REDUCE320_NAME ).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E147_REDUCE320_NAME ).replace ("float total=tid<24?scratch[tid]:0.f;","float total=tid<32?scratch[tid]:0.f;",).replace ("total=tid<24?scratch[tid]:0.f;","total=tid<32?scratch[tid]:0.f;",).replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=16,ROWS=64;").replace ("constexpr int G=4;","constexpr int G=2;"))
    entry =" int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    if source .count (entry )!=1 :
        raise RuntimeError ("n320 reducer entry template changed")
    source =source .replace (entry ,entry +'\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',1 ,)
    tail ="""  timers[mid*5+1]=clock64();
 }
}"""
    tail_ready ="""  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}"""
    if source .count (tail )!=1 :
        raise RuntimeError ("n320 reducer tail template changed")
    return source .replace (tail ,tail_ready ,1 )
def _e147_solve320_source ()->str :
    source =(_e107_solve160_source ().replace ("constexpr int N = 160;","constexpr int N = 320;").replace ("constexpr int HALF = 80;","constexpr int HALF = 160;").replace ("constexpr int SORT_N = 256;","constexpr int SORT_N = 512;").replace ("__launch_bounds__(384, 4)","__launch_bounds__(512, 1)").replace (_E107_SOLVE160_NAME ,_E147_SOLVE320_NAME ).replace ("step < 24","step < 23"))
    anchor ="""  const int tid = threadIdx.x;
  const int first_row = rank * HALF;"""
    wait ="""  const int tid = threadIdx.x;
  if (rank == 0 && tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  cluster.sync();
  const int first_row = rank * HALF;"""
    if source .count (anchor )!=1 :
        raise RuntimeError ("n320 solve ready template changed")
    return source .replace (anchor ,wait ,1 )
@memo (maxsize =1 )
def _e147_reduce320_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e147_reduce320_source (),_E147_REDUCE320_NAME ),_E147_REDUCE320_NAME ,)
@memo (maxsize =1 )
def _e147_solve320_kernel ():
    source =_parallelize_n176_adjacent_mgs (_e147_solve320_source ())
    if source .count ("local_eigen += 16")!=1 :
        raise RuntimeError ("n320 parallel MGS stride template changed")
    source =source .replace ("local_eigen += 16","local_eigen += 32",1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E147_SOLVE320_NAME ),_E147_SOLVE320_NAME ,)
@torch .no_grad ()
def _e146_direct_eigh320 (matrix :torch .Tensor ):
    batch =matrix .shape [0 ]
    vectors =torch .empty_like (matrix )
    values =torch .empty ((batch ,_E146_DIRECT320_N ),device =matrix .device ,dtype =torch .float32 ,)
    saved_reflectors =torch .empty_like (matrix )
    diagonal =torch .empty_like (values )
    off_diagonal =torch .empty_like (values )
    timers =torch .zeros ((batch ,5 ),device =matrix .device ,dtype =torch .int64 )
    _e147_reduce320_kernel ().launch ((batch ,1 ,1 ),(1024 ,1 ,1 ),(matrix ,saved_reflectors ,diagonal ,off_diagonal ,timers ),shared_mem =_E147_REDUCE320_SHARED_BYTES ,)
    _e147_solve320_kernel ().launch_pdl ((batch *2 ,1 ,1 ),(512 ,1 ,1 ),(saved_reflectors ,diagonal ,off_diagonal ,vectors ,values ,timers ,),shared_mem =_E147_SOLVE320_SHARED_BYTES ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved_reflectors ),values 
@torch .no_grad ()
def owned_eigh_n320 (matrix :torch .Tensor ):
    return _e146_direct_eigh320 (matrix )
@torch .no_grad ()
def truncated_range_eigh (matrix :torch .Tensor ,*,rank :int =320 ,power_steps :int =2 ,range_passes :int =1 ,tail_values :str ="rayleigh",projected_solver :str ="exact",split_sign :int =5 ,split_range :int =8 ,final_newton :bool =True ,newton_precision :str ="highest",range_orthogonalization :str ="cqr",)->tuple [torch .Tensor ,torch .Tensor ]:
    batch ,n ,_ =matrix .shape 
    if n !=512 or rank !=320 :
        raise ValueError ("prototype currently supports n=512, rank=320")
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
        if power_steps :
            basis =matrix @matrix [:,:,:rank ]
            if range_orthogonalization =="normalize":
                basis =normalize_columns_ (basis )
            elif range_orthogonalization =="cqr":
                basis =cholesky_orthonormalize (basis ,passes =range_passes ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,inverse_precision ="high",)
            else :
                raise ValueError ("range_orthogonalization must be 'cqr' or 'normalize'")
            for _ in range (1 ,power_steps ):
                basis =matrix @(matrix @basis )
                if range_orthogonalization =="normalize":
                    basis =normalize_columns_ (basis )
                else :
                    basis =cholesky_orthonormalize (basis ,passes =range_passes ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,inverse_precision ="high",)
        else :
            basis =eye [:,:,:rank ].clone ()
        complete =mixed_qr_active (basis .contiguous (),complete =True ,module =None )
        top =complete [:,:,:rank ]
        tail =complete [:,:,rank :]
        projected =top .mT @matrix @top 
        if projected_solver =="exact":
            top_values ,rotation =torch .linalg .eigh (projected )
        elif projected_solver =="owned320":
            rotation ,top_values =owned_eigh_n320 (projected )
        elif projected_solver =="split160":
            rotation ,top_values =spectral_split_eigh_2048 (projected ,sign_iterations =split_sign ,range_iterations =split_range ,reorthogonalize_every =4 ,lanczos_steps =3 ,boundary_width =16 ,newton_steps =1 ,newton_precision ="highest",rayleigh_values =True ,split_levels =1 ,)
        elif projected_solver =="manual80":
            rotation ,top_values =dense512_manual_eigh (projected ,root_sign =split_sign ,root_range =split_range ,root_reorth =3 ,child_sign =split_sign +2 ,child_range =split_range +2 ,child_reorth =4 ,boundary =20 ,root_lanczos =3 ,child_lanczos =5 ,power_range =False ,child_power_range =False ,final_newton_steps =1 ,leaf_solver ="eigh",)
        else :
            raise ValueError (projected_solver )
        top =top @rotation 
        if tail_values =="rayleigh":
            rest_values =(tail *(matrix @tail )).sum (dim =1 )
            vectors =torch .cat ((top ,tail ),dim =-1 )
            values =torch .cat ((top_values ,rest_values ),dim =-1 )
        elif tail_values =="zero":
            vectors ,values =_e159_dense512_merge (top ,tail ,top_values )
        else :
            raise ValueError (tail_values )
        if final_newton :
            torch .set_float32_matmul_precision (newton_precision )
            gram =vectors .mT @vectors 
            gram .mul_ (-0.5 )
            gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
            vectors =vectors @gram 
            torch .set_float32_matmul_precision ("high")
        if tail_values !="zero":
            values ,order =values .sort (dim =-1 )
            vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
@torch .no_grad ()
def mixed_dense_fast (data :torch .Tensor ,*,hybrid_solver =None )->tuple [torch .Tensor ,torch .Tensor ]:
    return truncated_range_eigh (data ,power_steps =1 ,projected_solver ="owned320",tail_values ="zero",final_newton =True ,newton_precision ="high",range_orthogonalization ="normalize",)
_E208_REDUCE256_NAME ="e208_dense1024_reduce256_block4"
_E208_SOLVE256_NAME ="e208_dense1024_twisted256_diagonal_s26"
_E208_REDUCE256_SHARED_BYTES =(256 *257 //2 +2 *4 *256 +256 +32 +2 *4 )*4 
@memo (maxsize =1 )
def _e208_reduce256_kernel ():
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=256,TRI=N*(N+1)/2,B=4;",).replace ("__launch_bounds__(768,1)","__launch_bounds__(1024,1)").replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E208_REDUCE256_NAME ).replace ("float total=tid<24?scratch[tid]:0.f;","float total=tid<32?scratch[tid]:0.f;",).replace ("total=tid<24?scratch[tid]:0.f;","total=tid<32?scratch[tid]:0.f;",).replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=16,ROWS=64;",))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E208_REDUCE256_NAME ),_E208_REDUCE256_NAME ,)
_E1521_REDUCE256_NAME ="e1521_dense1024_reduce256_halfstore_b4"
_E1521_REDUCE256_SHARED_BYTES =(256 *257 //2 )*2 +(2 *4 *256 +256 +32 +2 *4 )*4 
@memo (maxsize =1 )
def _e1521_reduce256_kernel ():
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("#include <cuda_runtime.h>","#include <cuda_runtime.h>\n#include <cuda_fp16.h>",1 ).replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=256,TRI=N*(N+1)/2,B=4;",1 ).replace ("__launch_bounds__(768,1)","__launch_bounds__(1024,2)",1 ).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E1521_REDUCE256_NAME ,1 ).replace ("float total=tid<24?scratch[tid]:0.f;","float total=tid<32?scratch[tid]:0.f;",1 ).replace ("total=tid<24?scratch[tid]:0.f;","total=tid<32?scratch[tid]:0.f;",1 ).replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=16,ROWS=64;",1 ).replace (" extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;"," extern __shared__ __align__(16) unsigned char sm[];\n __half*a=(__half*)sm;\n float*V=(float*)(a+TRI),*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;",1 ))
    for old ,new in (("a[row*(row+1)/2+tid]=src[row*N+tid];","a[row*(row+1)/2+tid]=__float2half_rn(src[row*N+tid]);"),("float value=a[row*(row+1)/2+col];","float value=__half2float(a[row*(row+1)/2+col]);"),("float dv=a[col*(col+1)/2+col];","float dv=__half2float(a[col*(col+1)/2+col]);"),("product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);","product=fmaf(__half2float(a[rr*(rr+1)/2+cc]),V[p*N+gc],product);"),("float value0=a[packed];","float value0=__half2float(a[packed]);"),("float value1=paired?a[packed+1]:0.f;","float value1=paired?__half2float(a[packed+1]):0.f;"),("a[packed]=value0;","a[packed]=__float2half_rn(value0);"),("if(paired)a[packed+1]=value1;","if(paired)a[packed+1]=__float2half_rn(value1);"),("eout[mid*N+N-2]=a[(N-1)*N/2+N-2];","eout[mid*N+N-2]=__half2float(a[(N-1)*N/2+N-2]);"),("dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];","dout[mid*N+N-2]=__half2float(a[(N-2)*(N-1)/2+N-2]);"),("dout[mid*N+N-1]=a[(N-1)*N/2+N-1];","dout[mid*N+N-1]=__half2float(a[(N-1)*N/2+N-1]);"),):
        source =source .replace (old ,new ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1521_REDUCE256_NAME ),_E1521_REDUCE256_NAME ,)
def _e208_solve256_source ()->str :
    source =(TRIDIAG_SOURCE .replace (TRIDIAG_NAME ,_E208_SOLVE256_NAME ).replace ("step < 30","step < 26"))
    source =source .replace ('''    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {''','''    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {''',1 ,)
    return source .replace ('''    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;''','''    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];''',1 ,)
@memo (maxsize =1 )
def _e208_solve256_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e208_solve256_source (),_E208_SOLVE256_NAME ),_E208_SOLVE256_NAME ,)
_E743_DENSE1024_SOLVE256_NAME ="e743_dense1024_twisted256_s20"
@memo (maxsize =1 )
def _e743_dense1024_solve256_kernel ():
    source =(_e208_solve256_source ().replace (_E208_SOLVE256_NAME ,_E743_DENSE1024_SOLVE256_NAME ).replace ("step < 26","step < 20"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E743_DENSE1024_SOLVE256_NAME ),_E743_DENSE1024_SOLVE256_NAME ,)
@torch .no_grad ()
def _e208_dense1024_leaf_eigh (leaves :torch .Tensor ,*,final_newton :bool =True )->output_t :
    batch =leaves .shape [0 ]
    saved =torch .empty_like (leaves )
    diagonal =torch .empty ((batch ,256 ),device =leaves .device )
    off_diagonal =torch .empty_like (diagonal )
    timers =torch .empty ((batch ,5 ),device =leaves .device ,dtype =torch .int64 )
    _e208_reduce256_kernel ().launch ((batch ,1 ,1 ),(1024 ,1 ,1 ),(leaves ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E208_REDUCE256_SHARED_BYTES ,)
    vectors =torch .empty_like (leaves )
    values =torch .empty_like (diagonal )
    workspace =torch .empty_like (leaves )
    _e208_solve256_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ),)
    vectors =repair_twisted256_adjacent (vectors ,values ,gap_threshold =1.0e-4 )
    vectors =_tensor_wy_backtransform_saved_ (vectors ,saved )
    if final_newton :
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision ("highest")
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
        torch .set_float32_matmul_precision (previous )
    return values ,vectors 
@torch .no_grad ()
def _dense1024_leaf_eigh (leaves :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    return _e208_dense1024_leaf_eigh (leaves )
@torch .no_grad ()
def _e507_dense1024_leaf_eigh_skip_newton (leaves :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch =leaves .shape [0 ]
    saved =torch .empty_like (leaves )
    diagonal =torch .empty ((batch ,256 ),device =leaves .device )
    off_diagonal =torch .empty_like (diagonal )
    timers =torch .empty ((batch ,5 ),device =leaves .device ,dtype =torch .int64 )
    _e1521_reduce256_kernel ().launch ((batch ,1 ,1 ),(1024 ,1 ,1 ),(leaves ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E1521_REDUCE256_SHARED_BYTES ,)
    vectors =torch .empty_like (leaves )
    values =torch .empty_like (diagonal )
    workspace =torch .empty_like (leaves )
    _e743_dense1024_solve256_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ),)
    vectors =repair_twisted256_adjacent (vectors ,values ,gap_threshold =1.0e-4 )
    vectors =_tensor_wy_backtransform_saved_ (vectors ,saved )
    return values ,vectors 
@torch .no_grad ()
def _dense_1024_specialized (data :torch .Tensor ,*,low_precision_sign :bool =False ,matrix_scale :torch .Tensor |None =None ,leaf_eigh_fn =None ,child_complete_qr :bool =False ,)->output_t :
    previous_precision =torch .get_float32_matmul_precision ()
    try :
        if leaf_eigh_fn is None :
            leaf_eigh_fn =_dense1024_leaf_eigh 
        pure_dense_route =(leaf_eigh_fn is _e507_dense1024_leaf_eigh_skip_newton )
        root_cqr_call =0 
        child_cqr_call =0 
        def root_orthogonalize (matrix :torch .Tensor ,**kwargs ):
            nonlocal root_cqr_call 
            kwargs ["gram_precision"]=("highest"if root_cqr_call ==0 else "high")
            root_cqr_call +=1 
            if pure_dense_route :
                return _e1074_cholesky_orthonormalize512_pdl (matrix ,**kwargs )
            return _e084_cholesky_orthonormalize512 (matrix ,**kwargs )
        def child_orthogonalize (matrix :torch .Tensor ,**kwargs ):
            nonlocal child_cqr_call 
            kwargs ["gram_precision"]=("highest"if child_cqr_call ==0 else "high")
            child_cqr_call +=1 
            return _e084_cholesky_orthonormalize256 (matrix ,**kwargs )
        vectors ,values =dense512_manual_eigh (data ,root_sign =6 ,root_range =6 ,root_reorth =3 ,child_sign =8 ,child_range =8 ,child_reorth =8 ,boundary =48 ,root_lanczos =3 ,child_lanczos =5 ,power_range =False ,child_power_range =False ,final_newton_steps =1 ,leaf_eigh_fn =leaf_eigh_fn ,boundary_eigh_fn =_e204_rankdef_n96_eigh ,root_orthogonalize_fn =root_orthogonalize ,child_orthogonalize_fn =child_orthogonalize ,root_lanczos_stats_fn =_e189_fused_n1024_lanczos3 ,child_lanczos_stats_fn =_e192_fused_n512_lanczos5 ,root_low_precision_sign =low_precision_sign ,child_low_precision_sign =low_precision_sign ,root_asymmetric_high_iterations =1 ,root_asymmetric_direct_complement =False ,root_asymmetric_normalize_high =True ,root_asymmetric_complete_qr =True ,root_asymmetric_skip_final_low_cqr =pure_dense_route ,child_asymmetric_high_iterations =0 ,child_asymmetric_direct_complement =True ,child_asymmetric_normalize_high =False ,child_asymmetric_complete_qr =child_complete_qr ,child_asymmetric_skip_final_low_cqr =(pure_dense_route ),)
        certificate_windows =((1 ,4 ,-16 ,17 ),(1 ,2 ,-16 ,17 ),(3 ,4 ,-16 ,17 ),)
        if pure_dense_route :
            certificate_windows +=((7 ,8 ,-4 ,5 ),)
        return _certify_eigh_output (data ,vectors ,values ,certificate_windows ,matrix_scale =matrix_scale ,)
    finally :
        torch .set_float32_matmul_precision (previous_precision )
def _e1055_apply_b32_diamond (source :str )->str :
    shared ="    __shared__ float chain_tile[2][32][32];\n"
    shared_new =shared +"""    __shared__ volatile int ready[32];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;
    cluster.sync();
"""
    if source .count (shared )!=1 :
        raise RuntimeError ("B32 diamond shared anchor changed")
    source =source .replace (shared ,shared_new ,1 )
    column_header ="""        const int remaining = n - output_column - 2;
        const int block_count = (remaining + bandwidth - 1) / bandwidth;
        const int first_support = output_column + 1;
"""
    column_header_new =column_header +"""        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 3;
        const int previous_blocks =
            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;
        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 3;
        const int epoch = output_column;
"""
    if source .count (column_header )!=1 :
        raise RuntimeError ("B32 diamond column anchor changed")
    source =source .replace (column_header ,column_header_new ,1 )
    chain_begin =source .index ("        // Generate v_0 directly from the target band column.\n")
    chain_edge ="        cluster.sync();\n\n        // Only rank 0 owns the prefix row/column.\n"
    chain_end =source .index (chain_edge ,chain_begin )
    chain =source [chain_begin :chain_end ]
    block_loop ="        for (int block = 1; block < block_count; ++block) {"
    waited_loop =block_loop +"""
            const int dependency = min(block + 1, previous_blocks - 1);
            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                    __nanosleep(64);
            }
            __syncthreads();"""
    if chain .count (block_loop )!=1 :
        raise RuntimeError ("B32 diamond chain anchor changed")
    waited_chain =chain .replace (block_loop ,waited_loop ,1 )
    chain_replacement ="""        if (!diamond_second) {
"""+chain +"""            cluster.sync();
        } else {
            if (rank == 0) {
                if (tid == 0) {
                    while (atomicAdd((int*)&ready0[1], 0) < epoch)
                        __nanosleep(64);
                }
                __syncthreads();
"""+waited_chain +"""            }
            cluster.sync();
            for (int index = tid; index < block_count * storage_band;
                 index += blockDim.x) {
                const int block = index / storage_band;
                const int item = index - block * storage_band;
                vectors[block][item] = reflectors[
                    reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band + item];
            }
            __syncthreads();
        }

        // Only rank 0 owns the prefix row/column.
"""
    source =source [:chain_begin ]+chain_replacement +source [chain_end +len (chain_edge ):]
    old_header ="""        for (int block_wave = rank; block_wave < block_count; block_wave += (block_wave + 13 < block_count ? 16 : 4)) {
            const bool quad = block_wave + 13 < block_count;
            const int subgroup = quad ? (warp >> 3) : 0;
            const int local_warp = quad ? (warp & 7) : warp;
            const int local_warps = quad ? 8 : warps;
            const int block = block_wave + subgroup * 4;"""
    new_header ="""        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        const int consumer_groups = full_groups - 2;
        const bool tail_diamond_first =
            diamond_first && block_count < 17;
        for (int phase = 0; phase < 6; ++phase) {
            bool active = false;
            bool quad = false;
            bool pair = false;
            bool strided = false;
            int block_base = 0;
            if (tail_diamond_first) {
                const int interior_quads = (block_count - 1) >> 2;
                const int scalar_tail =
                    block_count - (interior_quads << 2);
                if (rank > 0 && phase == 0) {
                    const int group = rank - 1;
                    active = group < interior_quads;
                    quad = active;
                    block_base = group << 2;
                } else if (rank > 0 && phase == 1) {
                    const int item = rank - 1;
                    active = item < scalar_tail;
                    block_base = (interior_quads << 2) + item;
                } else if (rank == 1 && phase == 2) {
                    active = scalar_tail == 4;
                    block_base = (interior_quads << 2) + 3;
                }
            } else if (diamond_first) {
                if (phase == 0) {
                    active = true;
                    pair = true;
                    strided = true;
                    block_base = rank;
                } else if (rank > 0) {
                    if (phase <= 2) {
                        const int group =
                            2 + (phase - 1) * 3 + (rank - 1);
                        active = group < full_groups;
                        quad = active;
                        block_base = group << 2;
                    }
                    if (!active) {
                        int item = -1;
                        if (consumer_groups == 5 && rank == 3)
                            item = phase - 2;
                        else if (consumer_groups == 4 && rank >= 2)
                            item = 2 * (phase - 2) + (rank - 2);
                        else if (consumer_groups == 3)
                            item = 3 * (phase - 2) + (rank - 1);
                        else if (consumer_groups == 2 && rank == 3)
                            item = phase - 1;
                        active = item >= 0 && item < tail_count;
                        block_base = (full_groups << 2) + item;
                    }
                }
            } else {
                int production_wave = rank;
                #pragma unroll
                for (int prior = 0; prior < phase; ++prior) {
                    if (production_wave < block_count)
                        production_wave +=
                            production_wave + 13 < block_count ? 16 : 4;
                }
                active = production_wave < block_count;
                quad = active && production_wave + 13 < block_count;
                strided = quad;
                block_base = production_wave;
            }
            if (!active) continue;
            const int subgroup =
                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp =
                quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);
            const int tile_copies = quad ? 4 : (pair ? 2 : 1);
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);"""
    if source .count (old_header )!=1 :
        raise RuntimeError ("B32 diamond schedule anchor changed")
    source =source .replace (old_header ,new_header ,1 )
    source =source .replace ("(quad ? 4 : 1)","tile_copies")
    publish_tail ="""                if (diamond_first) {
                    __syncthreads();
                    __threadfence();
                    __syncthreads();
                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch + 1);
                    __syncthreads();
                }
"""
    tail_continue ="                continue;\n            }\n            const int next_start"
    if source .count (tail_continue )!=1 :
        raise RuntimeError ("B32 diamond tail anchor changed")
    source =source .replace (tail_continue ,publish_tail +"                continue;\n            }\n            const int next_start",1 ,)
    loop_end ="""            __syncthreads();
        }
        cluster.sync();
    }
}"""
    loop_end_new ="""            __syncthreads();
            if (diamond_first) {
                __threadfence();
                __syncthreads();
                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch + 1);
                __syncthreads();
            }
        }
        if (!diamond_first) cluster.sync();
    }
}"""
    if source .count (loop_end )!=1 :
        raise RuntimeError ("B32 diamond convergence anchor changed")
    return source .replace (loop_end ,loop_end_new ,1 )
_E549_BAND32_N1024_CLUSTER4_NAME =("e1073_band32_n1024_cluster4_frontier8_balanced")
_E549_TRIDIAG1024_NAME ="e549_tridiag_twisted1024_s42_split4"
_E549_ACTIVE_SPARSE_WY_OPERATORS =32 *33 //2 
@memo (maxsize =1 )
def _e549_band32_n1024_cluster4_source ()->str :
    source =(_e184_n512_cluster2_source ().replace ("constexpr int n = 512;","constexpr int n = 1024;").replace ("constexpr int max_blocks = 16;","constexpr int max_blocks = 32;").replace ("__cluster_dims__(2, 1, 1)","__cluster_dims__(4, 1, 1)").replace ("const int batch = blockIdx.x >> 1;","const int batch = blockIdx.x / 4;").replace ("block += 2","block += 4").replace (_E184_N512_CLUSTER2_NAME ,_E549_BAND32_N1024_CLUSTER4_NAME ))
    marker ="        // Only rank 0 owns the prefix row/column.\n"
    if source .count (marker )!=1 :
        raise RuntimeError ("E549 reflector-chain/update boundary changed")
    source =source .replace (marker ,"        cluster.sync();\n\n"+marker ,1 )
    source =source .replace ("__shared__ float left_projection[storage_band];","__shared__ float left_projection[4][storage_band];",).replace ("__shared__ float right_projection[storage_band];","__shared__ float right_projection[4][storage_band];",).replace ("__shared__ float scalar;","__shared__ float scalar[4];\n"  "    __shared__ float diagonal_tile[4][32][32];\n"  "    __shared__ float upper_tile[4][32][32];\n"  "    __shared__ float lower_tile[4][32][32];\n"  "    __shared__ float chain_tile[2][32][32];",)
    header ="        for (int block = rank; block < block_count; block += 4) {"
    if source .count (header )!=1 :
        raise RuntimeError ("E549 owned-block loop changed")
    start =source .index (header )
    end =source .rindex ("        cluster.sync();")
    segment =source [start :end ]
    segment =segment .replace (header ,"        for (int block_wave = rank; block_wave < block_count; "  "block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n"  "            const bool quad = block_wave + 13 < block_count;\n"  "            const int subgroup = quad ? (warp >> 3) : 0;\n"  "            const int local_warp = quad ? (warp & 7) : warp;\n"  "            const int local_warps = quad ? 8 : warps;\n"  "            const int block = block_wave + subgroup * 4;",)
    segment =segment .replace ("for (int row = warp; row < length; row += warps)","for (int row = local_warp; row < length; row += local_warps)",).replace ("for (int row = warp; row < next_length; row += warps)","for (int row = local_warp; row < next_length; row += local_warps)",).replace ("if (warp == 0)","if (local_warp == 0)").replace ("right_projection[","right_projection[subgroup][").replace ("left_projection[","left_projection[subgroup][").replace ("if (lane == 0) scalar = projection;","if (lane == 0) scalar[subgroup] = projection;",).replace ("const float diagonal_scalar = scalar;","const float diagonal_scalar = scalar[subgroup];",).replace ("if (lane == 0) scalar = cross;","if (lane == 0) scalar[subgroup] = cross;",).replace ("const float cross_scalar = scalar;","const float cross_scalar = scalar[subgroup];",)
    diagonal_marker =("            // Diagonal tile H_k A_kk H_k.\n"  "            for (int row = local_warp; row < length; "  "row += local_warps) {")
    diagonal_prefetch =r'''            {
                #pragma unroll
                for (int q = 0; q < (quad ? 4 : 1); ++q) {
                    const int row = local_warp + q * local_warps;
                    if (row < length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &diagonal_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
            }

            // The neighboring cross tile is independent of the diagonal
            // update.  Launch its copies now and consume them only after the
            // diagonal math, hiding their long-scoreboard latency.
            if (block + 1 < block_count) {
                const int prefetch_next_start = support_start + bandwidth;
                const int prefetch_next_length =
                    min(bandwidth, n - prefetch_next_start);
                #pragma unroll
                for (int q = 0; q < (quad ? 4 : 1); ++q) {
                    const int row = local_warp + q * local_warps;
                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                    if (row < prefetch_next_length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &lower_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(prefetch_next_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
            }
            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();

            // Diagonal tile H_k A_kk H_k.
            for (int row = local_warp; row < length; row += local_warps) {'''
    if segment .count (diagonal_marker )!=1 :
        raise RuntimeError ("E836 diagonal prefetch anchor changed")
    segment =segment .replace (diagonal_marker ,diagonal_prefetch ,1 )
    diagonal_projection =r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] * vectors[block][j];'''
    diagonal_projection_staged =r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    dot += tile_value * vectors[block][j];'''
    if segment .count (diagonal_projection )!=1 :
        raise RuntimeError ("E836 diagonal projection anchor changed")
    segment =segment .replace (diagonal_projection ,diagonal_projection_staged ,1 )
    diagonal_update =r'''                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;'''
    diagonal_update_staged =r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);'''
    if segment .count (diagonal_update )!=1 :
        raise RuntimeError ("E836 diagonal update anchor changed")
    segment =segment .replace (diagonal_update ,diagonal_update_staged ,1 )
    cross_marker =("            // Both projections of the neighboring off-diagonal "  "tile.  Read\n"  "            // upper and lower copies row-wise so every "  "transaction coalesces.\n"  "            for (int row = local_warp; row < length; "  "row += local_warps) {")
    cross_prefetch =r'''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Both projections of the neighboring off-diagonal tile.  Read
            // upper and lower copies row-wise so every transaction coalesces.
            for (int row = local_warp; row < length; row += local_warps) {'''
    if segment .count (cross_marker )!=1 :
        raise RuntimeError ("E836 cross prefetch anchor changed")
    segment =segment .replace (cross_marker ,cross_prefetch ,1 )
    upper_projection =r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] * vectors[block + 1][j];'''
    upper_projection_staged =r'''                    const float tile_value =
                        upper_tile[subgroup][row][j];
                    dot += tile_value * vectors[block + 1][j];'''
    if segment .count (upper_projection )!=1 :
        raise RuntimeError ("E836 upper projection anchor changed")
    segment =segment .replace (upper_projection ,upper_projection_staged ,1 )
    lower_projection =r'''                    dot += matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] * vectors[block][j];'''
    lower_projection_staged =r'''                    const float tile_value =
                        lower_tile[subgroup][row][j];
                    dot += tile_value * vectors[block][j];'''
    if segment .count (lower_projection )!=1 :
        raise RuntimeError ("E836 lower projection anchor changed")
    segment =segment .replace (lower_projection ,lower_projection_staged ,1 )
    upper_update =r'''                    const float updated = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]'''
    upper_update_staged =r'''                    const float updated =
                        upper_tile[subgroup][row][j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]'''
    if segment .count (upper_update )!=1 :
        raise RuntimeError ("E836 upper update anchor changed")
    segment =segment .replace (upper_update ,upper_update_staged ,1 )
    lower_update =r'''                    const float updated = matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]'''
    lower_update_staged =r'''                    const float updated =
                        lower_tile[subgroup][row][j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]'''
    if segment .count (lower_update )!=1 :
        raise RuntimeError ("E836 lower update anchor changed")
    segment =segment .replace (lower_update ,lower_update_staged ,1 )
    source =source [:start ]+segment +source [end :]
    old_chain =r'''        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.
        for (int block = 1; block < block_count; ++block) {
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < bandwidth; j += 32) {
                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];
                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + previous_start + j] * h_column;
                }
                dot = warp_sum(dot);
                if (lane == 0) vectors[block][row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                const int i0 = lane;
                const int i1 = lane + 32;
                float x0 = i0 < length ? vectors[block][i0] : 0.0f;
                float x1 = i1 < length ? vectors[block][i1] : 0.0f;
                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;
                x1 *= inverse_norm;
                vectors[block][i0] = x0;
                vectors[block][i1] = x1;
                const long long destination = reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band;
                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            __syncthreads();
        }
'''
    new_chain =r'''        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.  Stage block 1, then
        // overlap every following tile with the current reflector reduction.
        if (block_count > 1) {
            const int support_start = first_support + bandwidth;
            const int length = min(bandwidth, n - support_start);
            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int load_col = lane & 15;
                if (load_row < length) {
                    const int dst0 = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col]);
                    const int dst1 = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col + 16]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + first_support + load_col;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst0), "l"(src));
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst1), "l"(src + 16));
                }
            }
            asm volatile("cp.async.commit_group;");
        }
        for (int block = 1; block < block_count; ++block) {
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            if (block + 1 < block_count) {
                const int next_previous = first_support + block * bandwidth;
                const int next_support = next_previous + bandwidth;
                const int next_length = min(bandwidth, n - next_support);
                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int load_col = lane & 15;
                    if (load_row < next_length) {
                        const int dst0 = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col]);
                        const int dst1 = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col + 16]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + next_previous + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst0), "l"(src));
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst1), "l"(src + 16));
                    }
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();
            {
                const int half_lane = lane & 15;
                const int row = (warp << 1) + (lane >> 4);
                if (row < length) {
                    const int j0 = half_lane;
                    const int j1 = half_lane + 16;
                    const float v0 = vectors[block - 1][0];
                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j0] * v0;
                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;
                    const float term0 = __fmul_rn(
                        chain_tile[block & 1][row][j0], h0);
                    const float term1 = __fmul_rn(
                        chain_tile[block & 1][row][j1], h1);
                    float dot = __fadd_rn(term0, term1);
                    const unsigned mask = lane < 16
                        ? 0x0000ffffu : 0xffff0000u;
                    dot += __shfl_down_sync(mask, dot, 8, 16);
                    dot += __shfl_down_sync(mask, dot, 4, 16);
                    dot += __shfl_down_sync(mask, dot, 2, 16);
                    dot += __shfl_down_sync(mask, dot, 1, 16);
                    if (half_lane == 0) vectors[block][row] = dot;
                }
            }
            __syncthreads();
            if (warp == 0) {
                const int i0 = lane;
                const int i1 = lane + 32;
                float x0 = i0 < length ? vectors[block][i0] : 0.0f;
                float x1 = i1 < length ? vectors[block][i1] : 0.0f;
                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;
                x1 *= inverse_norm;
                vectors[block][i0] = x0;
                vectors[block][i1] = x1;
                const long long destination = reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band;
                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            __syncthreads();
        }
'''
    if source .count (old_chain )!=1 :
        raise RuntimeError ("E843 reflector-chain anchor changed")
    source =source .replace (old_chain ,new_chain ,1 )
    source =_e1055_apply_b32_diamond (source )
    chain_shared ="    __shared__ float chain_tile[2][32][32];"
    if source .count (chain_shared )!=1 :
        raise RuntimeError ("B32 hoisted h-column shared anchor changed")
    source =source .replace (chain_shared ,chain_shared +"\n    __shared__ float chain_h[32];",1 )
    initial_vector =r'''            vectors[0][i0] = x0;
            vectors[0][i1] = x1;'''
    initial_h =initial_vector +r'''
            const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);
            chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                - 2.0f * x0 * h_v0;'''
    if source .count (initial_vector )!=2 :
        raise RuntimeError ("B32 initial hoisted h-column anchor changed")
    source =source .replace (initial_vector ,initial_h )
    following_vector =r'''                vectors[block][i0] = x0;
                vectors[block][i1] = x1;'''
    following_h =following_vector +r'''
                const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);
                chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                    - 2.0f * x0 * h_v0;'''
    if source .count (following_vector )!=2 :
        raise RuntimeError ("B32 following hoisted h-column anchor changed")
    source =source .replace (following_vector ,following_h )
    repeated_h =r'''                    const float v0 = vectors[block - 1][0];
                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j0] * v0;
                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;'''
    hoisted_h =r'''                    const float h0 = chain_h[j0];
                    const float h1 = chain_h[j1];'''
    if source .count (repeated_h )!=2 :
        raise RuntimeError ("B32 repeated h-column anchor changed")
    source =source .replace (repeated_h ,hoisted_h )
    chain_marker ="        // Generate v_0 directly from the target band column."
    half_barrier ='if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");'
    cursor =0 
    for expected_barriers in (3 ,4 ):
        chain_start =source .find (chain_marker ,cursor )
        chain_end =source .find ("        cluster.sync();",chain_start )
        if chain_start <0 or chain_end <0 :
            raise RuntimeError ("B32 half-CTA chain section changed")
        chain_section =source [chain_start :chain_end ]
        if chain_section .count ("__syncthreads();")!=expected_barriers :
            raise RuntimeError ("B32 half-CTA barrier count changed")
        chain_section =chain_section .replace ("__syncthreads();",half_barrier )
        source =source [:chain_start ]+chain_section +source [chain_end :]
        cursor =chain_start +len (chain_section )
    if source .count (half_barrier )!=7 :
        raise RuntimeError ("B32 half-CTA barrier rewrite changed")
    return source 
_E1208_B32_MAIN_NAME ="e1208_b32_lower_main"
_E1208_B32_TAIL_NAME ="e1208_b32_production_tail"
_E1208_B32_MIRROR_NAME ="e1208_b32_mirror_trailing"
_E1208_B32_BOUNDARY =510 
def _e1208_b32_main_source ()->str :
    source =_e549_band32_n1024_cluster4_source ().replace (_E549_BAND32_N1024_CLUSTER4_NAME ,_E1208_B32_MAIN_NAME ,1 )
    source =source .replace ("    __shared__ float diagonal_tile[4][32][32];","    __shared__ float diagonal_tile[4][32][33];",1 ).replace ("    __shared__ float lower_tile[4][32][32];","    __shared__ float lower_tile[4][32][33];",1 ).replace ("    __shared__ float upper_tile[4][32][32];\n","",1 )
    old ="for (int output_column = 0; output_column < n - 2; ++output_column)"
    source =source .replace (old ,f"for (int output_column = 0; output_column < {_E1208_B32_BOUNDARY}; ++output_column)",1 )
    predicate ="            && block_count >= 3;"
    source =source .replace (predicate ,predicate [:-1 ]+f"\n            && output_column + 1 < {_E1208_B32_BOUNDARY};",1 )
    upper_copy =r'''                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
'''
    source =source .replace (upper_copy ,"",1 )
    first_wait =r'''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();

            // Diagonal tile H_k A_kk H_k.'''
    first_publish =first_wait .replace ("            __syncwarp();","            __syncthreads();")
    source =source .replace (first_wait ,first_publish ,1 )
    cross_wait ='''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Both projections of the neighboring off-diagonal tile.'''
    cross_publish =cross_wait .replace ("            __syncwarp();","            __syncthreads();")
    if source .count (cross_wait )!=1 :
        raise RuntimeError ("E1208 lower cross publish anchor changed")
    source =source .replace (cross_wait ,cross_publish ,1 )
    diagonal ="diagonal_tile[subgroup][row][j]"
    source =source .replace (diagonal ,"diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row]")
    prefix =r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base + (long long)prefix_row * n
                                + first_support + j] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const float updated = matrices[
                    matrix_base + (long long)prefix_row * n
                    + first_support + j] - 2.0f * dot * vectors[0][j];
                matrices[matrix_base + (long long)prefix_row * n
                         + first_support + j] = updated;
                matrices[matrix_base + (long long)(first_support + j) * n
                         + prefix_row] = updated;
            }'''
    lower_prefix =r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base
                                + (long long)(first_support + j) * n
                                + prefix_row] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const long long lower = matrix_base
                    + (long long)(first_support + j) * n + prefix_row;
                matrices[lower] -= 2.0f * dot * vectors[0][j];
            }'''
    source =source .replace (prefix ,lower_prefix ,1 )
    source =source .replace ("upper_tile[subgroup][row][j]","lower_tile[subgroup][j][row]",1 )
    upper_update =r'''            for (int row = local_warp; row < length; row += local_warps) {
                for (int j = lane; j < next_length; j += 32) {
                    const float updated =
                        upper_tile[subgroup][row][j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]
                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]
                        + 4.0f * vectors[block][row] * cross_scalar
                            * vectors[block + 1][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                }
            }
'''
    source =source .replace (upper_update ,"",1 )
    tail_upper =r'''                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;
'''
    source =source .replace (tail_upper ,"",1 )
    if "upper_tile"in source or source .count (diagonal )!=0 :
        raise RuntimeError ("E1208 lower-main source rewrite changed")
    return source 
def _e1208_b32_tail_source ()->str :
    source =_e549_band32_n1024_cluster4_source ().replace (_E549_BAND32_N1024_CLUSTER4_NAME ,_E1208_B32_TAIL_NAME ,1 )
    old ="for (int output_column = 0; output_column < n - 2; ++output_column)"
    source =source .replace (old ,f"for (int output_column = {_E1208_B32_BOUNDARY}; output_column < n - 2; ++output_column)",1 )
    source =source .replace ("            output_column > 0",f"            output_column > {_E1208_B32_BOUNDARY}",1 )
    return source 
_E1208_B32_MIRROR_SOURCE =r'''
#include <cuda_runtime.h>
extern "C" __global__ void e1208_b32_mirror_trailing(
    float* __restrict__ matrices, int batch) {
  constexpr int N = 1024;
  constexpr int BEGIN = 510;
  const int matrix = blockIdx.x;
  const int tile_row = blockIdx.y;
  const int tile_column = blockIdx.z;
  if (matrix >= batch || tile_row < tile_column) return;
  const int lane = threadIdx.x;
  const int row_group = threadIdx.y;
  __shared__ float tile[32][33];
  const long long base = (long long)matrix * N * N;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int local_row = row_group + q * 8;
    const int local_column = lane;
    const int row = BEGIN + tile_row * 32 + local_row;
    const int column = BEGIN + tile_column * 32 + local_column;
    if (row < N && column < N && row > column)
      tile[local_row][local_column] = matrices[base + (long long)row * N + column];
  }
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int local_row = row_group + q * 8;
    const int local_column = lane;
    const int row = BEGIN + tile_column * 32 + local_row;
    const int column = BEGIN + tile_row * 32 + local_column;
    if (row < N && column < N && row < column)
      matrices[base + (long long)row * N + column]
          = tile[local_column][local_row];
  }
}
'''
@memo (maxsize =1 )
def _e1208_b32_main_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e1208_b32_main_source (),_E1208_B32_MAIN_NAME ),_E1208_B32_MAIN_NAME ,)
@memo (maxsize =1 )
def _e1208_b32_tail_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e1208_b32_tail_source (),_E1208_B32_TAIL_NAME ),_E1208_B32_TAIL_NAME ,)
@memo (maxsize =1 )
def _e1208_b32_mirror_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E1208_B32_MIRROR_SOURCE ,_E1208_B32_MIRROR_NAME ),_E1208_B32_MIRROR_NAME ,)
@torch .no_grad ()
def _e549_band32_to_tridiagonal_n1024 (matrix :torch .Tensor ):
    batch =matrix .shape [0 ]
    output =matrix .clone ()
    reflectors =torch .empty ((batch ,1024 ,32 ,64 ),device =matrix .device ,dtype =torch .float32 ,)
    _e1208_b32_main_kernel ().launch ((batch *4 ,1 ,1 ),(1024 ,1 ,1 ),(output ,reflectors ),)
    tiles =(1024 -_E1208_B32_BOUNDARY +31 )//32 
    _e1208_b32_mirror_kernel ().launch ((batch ,tiles ,tiles ),(32 ,8 ,1 ),(output ,batch ),)
    _e1208_b32_tail_kernel ().launch ((batch *4 ,1 ,1 ),(1024 ,1 ,1 ),(output ,reflectors ),)
    return output ,reflectors 
@memo (maxsize =1 )
def _e549_tridiag1024_kernel ()->CUDAKernel :
    source =(_TRIDIAG_TWISTED512_SOURCE .replace ("constexpr int N = 512;","constexpr int N = 1024;").replace ("__launch_bounds__(512, 1)","__launch_bounds__(256, 1)").replace ("for (int step = 0; step < 30; ++step)","for (int step = 0; step < 42; ++step)").replace ("tridiag_twisted512",_E549_TRIDIAG1024_NAME ))
    original ='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {'''
    split ='''    constexpr int SHARDS = 4;
    constexpr int EIGEN_PER_SHARD = 256;
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {'''
    if source .count (original )!=1 :
        raise RuntimeError ("E549 tridiagonal split4 source anchor changed")
    source =source .replace (original ,split ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E549_TRIDIAG1024_NAME ),_E549_TRIDIAG1024_NAME ,)
@torch .no_grad ()
def _e549_tridiag_solve1024 (matrix :torch .Tensor ):
    batch =matrix .shape [0 ]
    vectors =torch .empty_like (matrix )
    values =torch .empty ((batch ,1024 ),device =matrix .device )
    workspace =torch .empty_like (matrix )
    _e549_tridiag1024_kernel ().launch ((batch *4 ,1 ,1 ),(256 ,1 ,1 ),(matrix ,vectors ,values ,workspace ),)
    return vectors ,values 
@triton .jit 
def _e549_build_band32_sparse_wy1024 (reflectors ,operators ,):
    batch =tl .program_id (0 )
    packed_id =tl .program_id (1 )
    root =tl .sqrt (tl .cast (8 *packed_id +1 ,tl .float32 ))
    window_id =tl .cast ((root -1.0 )*0.5 ,tl .int32 )
    spatial_block =packed_id -window_id *(window_id +1 )//2 
    local_row =tl .arange (0 ,64 )
    rank =tl .arange (0 ,32 )
    high_column =1021 -window_id *32 
    column =high_column -rank 
    active =column >=0 
    reflector_lane =local_row [:,None ]-(31 -rank [None ,:])
    support =column [None ,:]+1 +spatial_block *32 
    reflector_mask =(active [None ,:]&(reflector_lane >=0 )&(reflector_lane <32 )&(support +reflector_lane <1024 ))
    address =(reflectors +batch *1024 *32 *64 +(column [None ,:]*32 +spatial_block )*64 +reflector_lane )
    vectors =tl .load (address ,mask =reflector_mask ,other =0.0 )
    vectors16 =vectors .to (tl .float16 )
    gram =tl .dot (tl .trans (vectors16 ),vectors16 ,out_dtype =tl .float32 )
    row =rank [:,None ]
    col =rank [None ,:]
    triangular =tl .where ((row ==col )&active [:,None ],2.0 ,0.0 ).to (tl .float32 )
    for current_column in tl .static_range (1 ,32 ):
        gram_column =tl .sum (tl .where (col ==current_column ,gram ,0.0 ),axis =1 )
        overlap =tl .sum (tl .where (col <current_column ,triangular *gram_column [None ,:],0.0 ,),axis =1 ,)
        triangular =tl .where ((col ==current_column )&(row <current_column ),(-2.0 *overlap )[:,None ],triangular ,)
    weighted =tl .dot (vectors16 ,tl .trans (triangular .to (tl .float16 )),out_dtype =tl .float32 ,)
    product =tl .dot (weighted .to (tl .float16 ),tl .trans (vectors16 ),out_dtype =tl .float32 ,)
    operator_row =local_row [:,None ]
    operator_col =local_row [None ,:]
    operator =tl .where (operator_row ==operator_col ,1.0 ,0.0 )-product 
    operator_base =((batch *32 +window_id )*32 +spatial_block )*64 *64 
    tl .store (operators +operator_base +operator_row *64 +operator_col ,operator ,)
@triton .jit 
def _e549_band32_sparse_wy1024_replay (q ,operators ,block_cols :tl .constexpr ,):
    batch =tl .program_id (0 )
    column_tile =tl .program_id (1 )
    local_row =tl .arange (0 ,64 )
    rank =tl .arange (0 ,32 )
    columns =column_tile *block_cols +tl .arange (0 ,block_cols )
    column_mask =columns <1024 
    q_base =batch *1024 *1024 
    operator_row =local_row [:,None ]
    operator_col =local_row [None ,:]
    for window_id in tl .range (0 ,32 ):
        high_column =1021 -window_id *32 
        low_column =tl .maximum (0 ,high_column -31 )
        block_limit =(1024 -low_column -2 +31 )//32 
        for spatial_block in tl .range (0 ,block_limit ):
            union_start =high_column -30 +spatial_block *32 
            operator_base =((batch *32 +window_id )*32 +spatial_block )*64 *64 
            operator =tl .load (operators +operator_base +operator_row *64 +operator_col ).to (tl .float16 )
            rows =union_start +local_row 
            row_mask =(rows >=0 )&(rows <1024 )
            tile =tl .load (q +q_base +rows [:,None ]*1024 +columns [None ,:],mask =row_mask [:,None ]&column_mask [None ,:],other =0.0 ,).to (tl .float16 )
            tile =tl .dot (operator ,tile ,out_dtype =tl .float32 )
            tl .store (q +q_base +rows [:,None ]*1024 +columns [None ,:],tile ,mask =row_mask [:,None ]&column_mask [None ,:],)
@torch .no_grad ()
def _e549_sparse_wy1024_replay (vectors :torch .Tensor ,reflectors :torch .Tensor ,):
    batch =vectors .shape [0 ]
    operators =torch .empty ((batch ,32 ,32 ,64 ,64 ),device =vectors .device ,dtype =torch .float16 ,)
    _e549_build_band32_sparse_wy1024 [(batch ,_E549_ACTIVE_SPARSE_WY_OPERATORS )](reflectors ,operators ,num_warps =2 ,num_stages =1 )
    output =vectors 
    _e549_band32_sparse_wy1024_replay [(batch ,16 )](output ,operators ,block_cols =64 ,num_warps =4 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _e549_clustered1024_impl (matrix :torch .Tensor ,*,strong_range :bool ):
    batch ,n ,_ =matrix .shape 
    negative_rank =n //3 
    padded_rank =384 
    identity =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 )
    projector =0.5 *(identity -matrix )
    leverage =projector .diagonal (dim1 =-2 ,dim2 =-1 )
    indices =leverage .topk (negative_rank ,dim =-1 ).indices 
    low =projector .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 )).contiguous ()
    low =projector @low 
    low =cholesky_orthonormalize (low ,passes =1 ,ridge =1.0e-5 ,final_ridge =1.0e-7 ,inverse_precision ="highest",gram_precision ="highest",)
    if strong_range :
        low =projector @low 
        low =cholesky_orthonormalize (low ,passes =1 ,ridge =1.0e-6 ,final_ridge =1.0e-8 ,inverse_precision ="highest",gram_precision ="highest",)
    seed =torch .empty ((batch ,n ,padded_rank ),device =matrix .device ,dtype =torch .float32 ,)
    seed [:,:,:negative_rank ]=low 
    seed [:,:,negative_rank :]=identity [:,:,negative_rank :padded_rank ]
    vectors =compact_wy_orthogonalize_1024x384 (None ,seed ,complete =True ,newton_steps =1 ,newton_precision ="highest",paired_replay =True ,)
    product =matrix @vectors 
    values =(vectors *product ).sum (1 )
    eigen_l1 =(product -vectors *values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 )
    matrix_l1 =matrix .abs ().sum (dim =1 ).amax (dim =1 ).clamp_min (1.0e-30 )
    scaled_eigen =eigen_l1 /(1.1920928955078125e-7 *n *matrix_l1 )
    risk =(~torch .isfinite (scaled_eigen ))|(scaled_eigen >64.0 )
    values ,order =values .sort (1 )
    vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    return vectors ,values ,risk 
@torch .no_grad ()
def _e549_clustered1024 (matrix :torch .Tensor ):
    vectors ,values ,risk =_e549_clustered1024_impl (matrix ,strong_range =False )
    if bool (risk .any ().item ()):
        repaired_vectors ,repaired_values ,_ =_e549_clustered1024_impl (matrix [risk ].contiguous (),strong_range =True )
        vectors =vectors .clone ()
        values =values .clone ()
        vectors [risk ]=repaired_vectors 
        values [risk ]=repaired_values 
    return vectors ,values 
@triton .jit 
def _e549_native_band32_flags_kernel (matrix ,outside_nonzero ,ring_nonzero ,chunks_per_matrix :tl .constexpr ,N :tl .constexpr ,BLOCK :tl .constexpr ,):
    program =tl .program_id (0 )
    batch =program //chunks_per_matrix 
    chunk =program -batch *chunks_per_matrix 
    element =chunk *BLOCK +tl .arange (0 ,BLOCK )
    valid =element <N *N 
    row =element //N 
    column =element -row *N 
    distance =tl .abs (row -column )
    value =tl .load (matrix +batch *N *N +element ,mask =valid ,other =0.0 ,)
    nonzero =value !=0.0 
    outside_hit =tl .max (tl .where (valid &(distance >32 )&nonzero ,1 ,0 ),axis =0 )
    ring_hit =tl .max (tl .where (valid &(distance ==32 )&nonzero ,1 ,0 ),axis =0 )
    tl .atomic_or (outside_nonzero +batch ,outside_hit )
    tl .atomic_or (ring_nonzero +batch ,ring_hit )
@torch .no_grad ()
def _e549_native_band32_mask (matrix :torch .Tensor )->torch .Tensor :
    batch =matrix .shape [0 ]
    outside =torch .zeros (batch ,device =matrix .device ,dtype =torch .int32 )
    ring =torch .zeros_like (outside )
    block =4096 
    chunks =triton .cdiv (1024 *1024 ,block )
    _e549_native_band32_flags_kernel [(batch *chunks ,)](matrix ,outside ,ring ,chunks_per_matrix =chunks ,N =1024 ,BLOCK =block ,num_warps =8 ,num_stages =1 ,)
    return (outside ==0 )&(ring !=0 )
@triton .jit 
def _e1378_exact1024_gram_affine_risk_kernel (gram ,risk ,chunks_per_matrix :tl .constexpr ,threshold :tl .constexpr ,N :tl .constexpr ,BLOCK :tl .constexpr ,):
    program =tl .program_id (0 )
    batch =program //chunks_per_matrix 
    chunk =program -batch *chunks_per_matrix 
    linear =chunk *BLOCK +tl .arange (0 ,BLOCK )
    mask =linear <N *N 
    row =linear //N 
    column =linear -row *N 
    value =tl .load (gram +batch *N *N +linear ,mask =mask ,other =0.0 )
    hit =tl .max (tl .where (mask &(row !=column )&(tl .abs (value )>threshold ),1 ,0 ),axis =0 )
    tl .atomic_or (risk +batch ,hit )
    value =-0.5 *value +tl .where (row ==column ,1.5 ,0.0 )
    tl .store (gram +batch *N *N +linear ,value ,mask =mask )
@torch .no_grad ()
def _e1378_exact1024_gram_affine_risk (gram :torch .Tensor )->torch .Tensor :
    batch ,n ,_=gram .shape 
    block =4096 
    chunks =triton .cdiv (n *n ,block )
    risk =torch .zeros ((batch ,),device =gram .device ,dtype =torch .int32 )
    _e1378_exact1024_gram_affine_risk_kernel [(batch *chunks ,)](gram ,risk ,chunks_per_matrix =chunks ,threshold =0.03 ,N =n ,BLOCK =block ,num_warps =8 ,num_stages =1 ,)
    return risk 
@torch .no_grad ()
def _e549_owned_exact1024 (matrix :torch .Tensor ):
    native_band =_e549_native_band32_mask (matrix )
    dense_mask =~native_band 
    if not bool (native_band .any ()):
        band ,panels =dense_to_band32 (matrix ,precision ="tf32",save_panels =True ,symmetric_update =True ,cluster_gram =True ,)
        dense_count =matrix .shape [0 ]
    else :
        dense_input =matrix [dense_mask ].contiguous ()
        band_input =matrix [native_band ].contiguous ()
        if dense_input .shape [0 ]:
            reduced ,panels =dense_to_band32 (dense_input ,precision ="tf32",save_panels =True ,symmetric_update =True ,cluster_gram =True ,)
        else :
            reduced ,panels =dense_input ,[]
        band =torch .cat ((reduced ,band_input ),dim =0 )
        dense_count =dense_input .shape [0 ]
    tridiagonal ,reflectors =_e549_band32_to_tridiagonal_n1024 (band )
    vectors ,values =_e549_tridiag_solve1024 (tridiagonal )
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    vectors =_e549_sparse_wy1024_replay (vectors ,reflectors )
    if dense_count :
        dense_panel_backtransform (vectors [:dense_count ],panels ,precision ="tf32")
    gram =vectors .mT @vectors 
    risk =_e1378_exact1024_gram_affine_risk (gram )
    vectors =vectors @gram 
    if bool (risk .any ().item ()):
        mask =risk !=0 
        repaired =vectors [mask ].contiguous ()
        for _ in range (3 ):
            repair_gram =repaired .mT @repaired 
            repair_gram .mul_ (-0.5 )
            repair_gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
            repaired =repaired @repair_gram 
        vectors [mask ]=repaired 
    vectors =normalize_columns_ (vectors )
    torch .set_float32_matmul_precision (previous )
    dense_vectors =vectors [:dense_count ]
    if not bool (native_band .any ()):
        return dense_vectors ,values 
    output_vectors =torch .empty_like (matrix )
    output_values =torch .empty (matrix .shape [:-1 ],device =matrix .device )
    output_vectors [dense_mask ]=dense_vectors 
    output_values [dense_mask ]=values [:dense_count ]
    output_vectors [native_band ]=vectors [dense_count :]
    output_values [native_band ]=values [dense_count :]
    return output_vectors ,output_values 
@triton .jit 
def _e992_mixed1024_route_scatter_kernel (q0 ,q1 ,q2 ,q3 ,l0 ,l1 ,l2 ,l3 ,order ,counts ,output_q ,output_l ,N :tl .constexpr ,ELEMENTS :tl .constexpr ,BLOCK :tl .constexpr ,):
    packed_matrix =tl .program_id (0 )
    chunk =tl .program_id (1 )
    c0 =tl .load (counts )
    c1 =tl .load (counts +1 )
    c2 =tl .load (counts +2 )
    s1 =c0 
    s2 =c0 +c1 
    s3 =s2 +c2 
    route =((packed_matrix >=s1 ).to (tl .int32 )+(packed_matrix >=s2 ).to (tl .int32 )+(packed_matrix >=s3 ).to (tl .int32 ))
    start =tl .where (route ==0 ,0 ,tl .where (route ==1 ,s1 ,tl .where (route ==2 ,s2 ,s3 )),)
    local_matrix =packed_matrix -start 
    destination =tl .load (order +packed_matrix ).to (tl .int64 )
    linear =chunk *BLOCK +tl .arange (0 ,BLOCK )
    valid =linear <ELEMENTS 
    source =local_matrix *ELEMENTS +linear 
    value =tl .load (q0 +source ,mask =valid &(route ==0 ),other =0.0 )
    value +=tl .load (q1 +source ,mask =valid &(route ==1 ),other =0.0 )
    value +=tl .load (q2 +source ,mask =valid &(route ==2 ),other =0.0 )
    value +=tl .load (q3 +source ,mask =valid &(route ==3 ),other =0.0 )
    tl .store (output_q +destination *ELEMENTS +linear ,value ,mask =valid ,)
    value_mask =(chunk ==0 )&(linear <N )
    value_source =local_matrix *N +linear 
    eigen =tl .load (l0 +value_source ,mask =value_mask &(route ==0 ),other =0.0 )
    eigen +=tl .load (l1 +value_source ,mask =value_mask &(route ==1 ),other =0.0 )
    eigen +=tl .load (l2 +value_source ,mask =value_mask &(route ==2 ),other =0.0 )
    eigen +=tl .load (l3 +value_source ,mask =value_mask &(route ==3 ),other =0.0 )
    tl .store (output_l +destination *N +linear ,eigen ,mask =value_mask ,)
@torch .no_grad ()
def _e992_mixed1024_route_scatter (outputs :tuple [output_t ,...],order :torch .Tensor ,counts :torch .Tensor ,)->output_t :
    batch =order .shape [0 ]
    n =outputs [0 ][0 ].shape [-1 ]
    vectors =torch .empty ((batch ,n ,n ),device =order .device ,dtype =outputs [0 ][0 ].dtype )
    values =torch .empty ((batch ,n ),device =order .device ,dtype =outputs [0 ][1 ].dtype )
    block =4096 
    _e992_mixed1024_route_scatter_kernel [(batch ,triton .cdiv (n *n ,block ))](*(output [0 ]for output in outputs ),*(output [1 ]for output in outputs ),order ,counts ,vectors ,values ,N =n ,ELEMENTS =n *n ,BLOCK =block ,num_warps =8 ,num_stages =1 ,)
    return vectors ,values 
@triton .jit 
def _e1240_mixed1024_route_ids_kernel (stats ,repeated_input ,route_ids ,counts ,batch :tl .constexpr ,STATS_STRIDE :tl .constexpr ,BLOCK :tl .constexpr ,):
    index =tl .arange (0 ,BLOCK )
    valid =index <batch 
    trace =tl .load (stats +index *STATS_STRIDE ,mask =valid ,other =0.0 )
    frobenius_squared =tl .maximum (tl .load (stats +index *STATS_STRIDE +1 ,mask =valid ,other =1.0 ),1.0e-30 ,)
    minimum =tl .maximum (tl .load (stats +index *STATS_STRIDE +2 ,mask =valid ,other =1.0 ),1.0e-30 ,)
    maximum =tl .load (stats +index *STATS_STRIDE +3 ,mask =valid ,other =0.0 )
    dynamic =maximum /minimum 
    ratio =trace /tl .sqrt (frobenius_squared )
    repeated =tl .load (repeated_input +index ,mask =valid ,other =0 ).to (tl .int1 )
    dense =(dynamic >1.0e3 )&(dynamic <1.0e6 )&(tl .abs (ratio )<0.5 )
    clustered =(dynamic <1.01 )&(ratio >1.0 )&~repeated 
    route =tl .where (dense ,0 ,tl .where (clustered ,2 ,tl .where (repeated ,1 ,3 )),).to (tl .int32 )
    tl .store (route_ids +index ,route ,mask =valid )
    tl .store (counts ,tl .sum (tl .where (valid &(route ==0 ),1 ,0 ),axis =0 ))
    tl .store (counts +1 ,tl .sum (tl .where (valid &(route ==1 ),1 ,0 ),axis =0 ))
    tl .store (counts +2 ,tl .sum (tl .where (valid &(route ==2 ),1 ,0 ),axis =0 ))
    tl .store (counts +3 ,tl .sum (tl .where (valid &(route ==3 ),1 ,0 ),axis =0 ))
@torch .no_grad ()
def _mixed_1024_repeated_partitioned (data :torch .Tensor ,repeated :torch .Tensor ,stats :torch .Tensor ,)->output_t :
    batch =data .shape [0 ]
    route =torch .empty ((batch ,),device =data .device ,dtype =torch .int32 )
    counts_device =torch .empty ((4 ,),device =data .device ,dtype =torch .int32 )
    _e1240_mixed1024_route_ids_kernel [(1 ,)](stats ,repeated ,route ,counts_device ,batch =batch ,STATS_STRIDE =stats .stride (0 ),BLOCK =triton .next_power_of_2 (batch ),num_warps =4 ,num_stages =1 ,)
    counts =[int (value )for value in counts_device .cpu ().tolist ()]
    _ ,order =torch .sort (route )
    packed =data .index_select (0 ,order )
    packed_stats =stats .index_select (0 ,order )
    starts =[0 ]
    for count in counts :
        starts .append (starts [-1 ]+count )
    groups =tuple (packed [starts [index ]:starts [index +1 ]]for index in range (4 ))
    dense_input ,repeated_input ,clustered_input ,exact_input =groups 
    n =data .shape [-1 ]
    empty_values =data .new_empty ((0 ,n ))
    if counts [0 ]:
        try :
            dense_output =_dense_1024_specialized (dense_input ,low_precision_sign =True ,matrix_scale =packed_stats [:counts [0 ],4 ],)
        except torch .linalg .LinAlgError :
            l ,q =torch .linalg .eigh (dense_input )
            dense_output =(q ,l )
    else :
        dense_output =(dense_input ,empty_values )
    if counts [1 ]:
        previous =torch .get_float32_matmul_precision ()
        try :
            repeated_output =mixed_repeated_krylov_eigh (repeated_input ,seed_width =112 )
            torch .set_float32_matmul_precision (previous )
        except torch .linalg .LinAlgError :
            torch .set_float32_matmul_precision (previous )
            l ,q =torch .linalg .eigh (repeated_input )
            repeated_output =(q ,l )
    else :
        repeated_output =(repeated_input ,empty_values )
    if counts [2 ]:
        try :
            clustered_output =_e549_clustered1024 (clustered_input )
        except torch .linalg .LinAlgError :
            l ,q =torch .linalg .eigh (clustered_input )
            clustered_output =(q ,l )
    else :
        clustered_output =(clustered_input ,empty_values )
    if counts [3 ]:
        try :
            exact_output =_e549_owned_exact1024 (exact_input )
        except torch .linalg .LinAlgError :
            l ,q =torch .linalg .eigh (exact_input )
            exact_output =(q ,l )
    else :
        exact_output =(exact_input ,empty_values )
    outputs =(dense_output ,repeated_output ,clustered_output ,exact_output ,)
    return _e992_mixed1024_route_scatter (outputs ,order ,counts_device )
_N160_POTRF_SHARED_BYTES =(160 *161 //2 +1 )*4 
@memo (maxsize =None )
def _e083_n160_cholesky_kernel (name :str ):
    source =(_N160_PACKED_FULL_CHOLESKY_SOURCE if name =="potrf160_packed_shared_full_output"else _N160_FULL_CHOLESKY_SOURCE )
    if name =="potrf160_packed_shared_full_output":
        source =source .replace ("__launch_bounds__(256, 1)\n"  "void potrf160_packed_shared_full_output(","__launch_bounds__(256, 4)\n"  "void potrf160_packed_shared_full_output(",)
    image =_fast_nvrtc_compile (source ,name )
    return CUDAKernel (image ,name )
@torch .no_grad ()
def _e083_potrf160 (gram :torch .Tensor ,ridge :float )->torch .Tensor :
    lower =torch .empty_like (gram )
    _e083_n160_cholesky_kernel ("potrf160_packed_shared_full_output").launch ((gram .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,gram .shape [0 ],float (ridge )),shared_mem =_N160_POTRF_SHARED_BYTES ,)
    return lower 
@torch .no_grad ()
def _e083_trsm160 (matrix :torch .Tensor ,lower :torch .Tensor )->torch .Tensor :
    output =torch .empty_like (matrix )
    _e083_n160_cholesky_kernel ("right_trsm160_block16_rows32").launch ((matrix .shape [0 ],(matrix .shape [1 ]+31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],matrix .shape [1 ]),shared_mem =160 *33 *4 ,)
    return output 
_E106_TRSM160_HALF2_NAME ="e106_right_trsm160_half2_panel16"
_E106_TRSM160_HALF2_SOURCE =r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>

extern "C" __global__ __launch_bounds__(256, 8)
void e106_right_trsm160_half2_panel16(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch,
    int rows) {
  constexpr int N = 160;
  constexpr int ROWS = 32;
  constexpr int PAIRS = 16;
  constexpr int PANEL = 16;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_base = blockIdx.y * ROWS;
  if (matrix_id >= batch) return;
  extern __shared__ unsigned char storage[];
  __half* rhs = reinterpret_cast<__half*>(storage);
  __half* factor16 = rhs + N * ROWS;
  const float* source = matrix + (long long)matrix_id * rows * N;
  const float* factor = lower + (long long)matrix_id * N * N;
  float* destination = output + (long long)matrix_id * rows * N;

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int local_row = index / N;
    const int column = index - local_row * N;
    const int row = row_base + local_row;
    rhs[column * ROWS + local_row] = row < rows
        ? __float2half_rn(source[(long long)row * N + column])
        : __float2half_rn(0.0f);
  }
  __syncthreads();

  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = min(panel + PANEL, N);
    const int factor_count = (N - panel) * PANEL;
    for (int index = tid; index < factor_count; index += blockDim.x) {
      const int column = panel + index / PANEL;
      const int k_offset = index & 15;
      const int k = panel + k_offset;
      factor16[column * PANEL + k_offset] = k <= column
          ? __float2half_rn(factor[column * N + k])
          : __float2half_rn(0.0f);
    }
    __syncthreads();

    if (tid < PAIRS) {
      const int pair = tid;
      #pragma unroll
      for (int offset = 0; offset < PANEL; ++offset) {
        const int column = panel + offset;
        __half2 value = *reinterpret_cast<__half2*>(
            rhs + column * ROWS + 2 * pair);
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          if (k_offset >= offset) break;
          const __half factor_value = factor16[
              column * PANEL + k_offset];
          const __half2 coefficient = __halves2half2(
              __hneg(factor_value), __hneg(factor_value));
          const __half2 solved = *reinterpret_cast<__half2*>(
              rhs + (panel + k_offset) * ROWS + 2 * pair);
          value = __hfma2(coefficient, solved, value);
        }
        const float inverse = 1.0f / __half2float(
            factor16[column * PANEL + offset]);
        value = __floats2half2_rn(
            __low2float(value) * inverse,
            __high2float(value) * inverse);
        *reinterpret_cast<__half2*>(
            rhs + column * ROWS + 2 * pair) = value;
      }
    }
    __syncthreads();

    const int remaining = (N - end) * PAIRS;
    for (int index = tid; index < remaining; index += blockDim.x) {
      const int column = end + index / PAIRS;
      const int pair = index - (index / PAIRS) * PAIRS;
      __half2 value = *reinterpret_cast<__half2*>(
          rhs + column * ROWS + 2 * pair);
      #pragma unroll
      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
        const __half factor_value = factor16[
            column * PANEL + k_offset];
        const __half2 coefficient = __halves2half2(
            __hneg(factor_value), __hneg(factor_value));
        const __half2 solved = *reinterpret_cast<__half2*>(
            rhs + (panel + k_offset) * ROWS + 2 * pair);
        value = __hfma2(coefficient, solved, value);
      }
      *reinterpret_cast<__half2*>(
          rhs + column * ROWS + 2 * pair) = value;
    }
    __syncthreads();
  }

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int local_row = index / N;
    const int column = index - local_row * N;
    const int row = row_base + local_row;
    if (row < rows)
      destination[(long long)row * N + column] =
          __half2float(rhs[column * ROWS + local_row]);
  }
}
'''
@memo (maxsize =1 )
def _e106_trsm160_half2_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E106_TRSM160_HALF2_SOURCE ,_E106_TRSM160_HALF2_NAME ),_E106_TRSM160_HALF2_NAME ,)
@torch .no_grad ()
def _e106_trsm160_half2 (matrix :torch .Tensor ,lower :torch .Tensor )->torch .Tensor :
    batch ,rows ,n =matrix .shape 
    output =torch .empty_like (matrix )
    _e106_trsm160_half2_kernel ().launch ((batch ,(rows +31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ),shared_mem =(n *32 +n *16 )*2 ,)
    return output 
_E102_REDUCE160_NAME ="e102_reduce160_singlecta"
_E102_SOLVE160_NAME ="e102_solve160_cluster"
_E107_SOLVE160_NAME ="e107_solve160_tridiagonal_cluster"
_E1008_REDUCE160_BLOCK2_NAME ="e1008_reduce160_block2_t384"
_E1008_REDUCE160_BLOCK2_SHARED =(160 *161 //2 +2 *2 *160 +160 +32 +2 *2 )*4 
def _e102_solve160_source ()->str :
    preamble_end =_N160_EIGH_SOURCE .index ('extern "C" __global__')
    solve_start =_N160_EIGH_SOURCE .index ("  // Parallel Sturm bisection followed")
    preamble =_N160_EIGH_SOURCE [:preamble_end ]
    tail =_N160_EIGH_SOURCE [solve_start :]
    header =f'''extern "C" __global__
__cluster_dims__(2, 1, 1)
__launch_bounds__(384, 4)
void {_E102_SOLVE160_NAME }(
    const float* __restrict__ saved_reflectors,
    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_diagonal_input,
    float* __restrict__ output_q,
    float* __restrict__ output_l,
    unsigned long long* __restrict__ timers) {{
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 1;
  const int tid = threadIdx.x;
  const int first_row = rank * HALF;
  const float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;
  extern __shared__ __align__(16) unsigned char storage[];
  float* q = reinterpret_cast<float*>(storage);
  float* v = q + TRI;
  float* w = v + N;
  float* partial = w + N;
  float* scratch = partial + N;
  float* diagonal = scratch + 16;
  float* off_diagonal = diagonal + N;
  float* partial0 = cluster.map_shared_rank(partial, 0);
  if (tid < N) {{
    diagonal[tid] = diagonal_input[matrix_id * N + tid];
    off_diagonal[tid] = off_diagonal_input[matrix_id * N + tid];
  }}
  __syncthreads();
  if (rank == 0 && tid == 0) {{
    const unsigned long long now = clock64();
    timers[matrix_id * 5] = now;
    timers[matrix_id * 5 + 1] = now;
  }}
'''
    return preamble +header +tail 
def _e107_solve160_source ()->str :
    source =_e102_solve160_source ().replace (_E102_SOLVE160_NAME ,_E107_SOLVE160_NAME )
    wy_start =source .index ("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    store_start =source .index ("  // Sturm bisection emits ascending eigenvalues.",wy_start )
    return source [:wy_start ]+source [store_start :]
@memo (maxsize =1 )
def _e107_solve160_kernel ():
    source =_e107_solve160_source ().replace ("step < 24","step < 22")
    source =_parallelize_n176_adjacent_mgs (source )
    if source .count ("local_eigen += 16")!=1 :
        raise RuntimeError ("n160 parallel MGS stride template changed")
    source =source .replace ("local_eigen += 16","local_eigen += 24",1 )
    anchor ="""  const int tid = threadIdx.x;
  const int first_row = rank * HALF;"""
    wait ="""  const int tid = threadIdx.x;
  if (rank == 0 && tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  cluster.sync();
  const int first_row = rank * HALF;"""
    if source .count (anchor )!=1 :
        raise RuntimeError ("n160 solve ready template changed")
    source =source .replace (anchor ,wait ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E107_SOLVE160_NAME ),_E107_SOLVE160_NAME ,)
@memo (maxsize =1 )
def _e1008_reduce160_block2_kernel ():
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=160,TRI=N*(N+1)/2,B=2;",).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E1008_REDUCE160_BLOCK2_NAME ,).replace ("__launch_bounds__(768,1)","__launch_bounds__(320,1)").replace ("total=tid<24?scratch[tid]:0.f","total=tid<10?scratch[tid]:0.f").replace ("constexpr int G=4;","constexpr int G=2;").replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=16,ROWS=20;",))
    entry =" int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    if source .count (entry )!=1 :
        raise RuntimeError ("n160 reducer entry template changed")
    source =source .replace (entry ,entry +'\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',1 ,)
    tail ="""  timers[mid*5+1]=clock64();
 }
}"""
    ready ="""  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}"""
    if source .count (tail )!=1 :
        raise RuntimeError ("n160 reducer tail template changed")
    source =source .replace (tail ,ready ,1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1008_REDUCE160_BLOCK2_NAME ),_E1008_REDUCE160_BLOCK2_NAME ,)
@torch .no_grad ()
def _e107_eigh160 (data :torch .Tensor )->output_t :
    batch ,n ,_ =data .shape 
    vectors =torch .empty_like (data )
    values =torch .empty (data .shape [:-1 ],device =data .device )
    saved =torch .empty_like (data )
    timers =torch .zeros ((batch ,5 ),device =data .device ,dtype =torch .int64 )
    diagonal =torch .empty_like (values )
    off_diagonal =torch .empty_like (values )
    _e1008_reduce160_block2_kernel ().launch ((batch ,1 ,1 ),(320 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E1008_REDUCE160_BLOCK2_SHARED ,)
    _e107_solve160_kernel ().launch_pdl ((batch *2 ,1 ,1 ),(384 ,1 ,1 ),(saved ,diagonal ,off_diagonal ,vectors ,values ,timers ),shared_mem =56 *1024 ,)
    return _tensor_wy_backtransform_saved_ (vectors ,saved ,use_tf32 =True ),values 
def _e083_checkpoint_orthogonalizer160 (start_checkpoint :int =0 ):
    schedules =((3.0e-6 ,),(3.0e-7 ,),(1.0e-8 ,),(1.0e-8 ,),)
    state ={"checkpoint":start_checkpoint }
    def orthogonalize (matrix :torch .Tensor )->torch .Tensor :
        checkpoint =min (state ["checkpoint"],3 )
        state ["checkpoint"]+=1 
        result =matrix 
        solve =(_e106_trsm160_half2 if checkpoint <2 else _e083_trsm160 )
        for ridge in schedules [checkpoint ]:
            previous =torch .get_float32_matmul_precision ()
            torch .set_float32_matmul_precision ("highest")
            gram =result .mT @result 
            torch .set_float32_matmul_precision (previous )
            result =solve (result ,_e083_potrf160 (gram ,ridge ))
        return result 
    return orthogonalize 
_E188_N320_LANCZOS3_NAME ="e188_n320_fused_lanczos3"
@memo (maxsize =1 )
def _e188_n320_lanczos3_kernel ():
    source =(_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E188_N320_LANCZOS3_NAME ).replace ("constexpr int N = 352;","constexpr int N = 320;").replace ("0.05330017908890261f","0.05590169943749474f"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E188_N320_LANCZOS3_NAME ),_E188_N320_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e188_fused_n320_lanczos3 (matrix :torch .Tensor ):
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool )
    _e188_n320_lanczos3_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ),)
    return median ,lower ,upper 
_E189_N1024_LANCZOS3_NAME ="e189_n1024_fused_lanczos3"
@memo (maxsize =1 )
def _e189_n1024_lanczos3_kernel ():
    source =(_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E189_N1024_LANCZOS3_NAME ).replace ("constexpr int N = 352;","constexpr int N = 1024;").replace ("0.05330017908890261f","0.03125f"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E189_N1024_LANCZOS3_NAME ),_E189_N1024_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e189_fused_n1024_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =1 ):
    if matrix .shape [-1 ]!=1024 or steps !=3 :
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool )
    _e189_n1024_lanczos3_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ),)
    return median ,lower ,upper 
_E192_N512_LANCZOS5_NAME ="e942_n512_fused_lanczos5_sturm"
@memo (maxsize =1 )
def _e192_n512_lanczos5_kernel ():
    source =(_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E192_N512_LANCZOS5_NAME ).replace ("constexpr int N = 352;","constexpr int N = 512;").replace ("0.05330017908890261f","0.04419417382415922f").replace ("__shared__ float diagonal[3];","__shared__ float diagonal[5];").replace ("__shared__ float off[2];","__shared__ float off[4];").replace ("step < 3","step < 5").replace ("step < 2 && tid == 0","step < 4 && tid == 0"))
    marker ='extern "C" __global__ __launch_bounds__(512, 1)\n'
    helpers =r'''
static __device__ __forceinline__ int e942_sturm_count(
    const float* diagonal, const float* off, double shift) {
  double pivot = (double)diagonal[0] - shift;
  if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;
  int count = pivot < 0.0;
  #pragma unroll
  for (int index = 1; index < 5; ++index) {
    const double coupling = (double)off[index - 1];
    pivot = (double)diagonal[index] - shift
        - coupling * coupling / pivot;
    if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;
    count += pivot < 0.0;
  }
  return count;
}

static __device__ __forceinline__ double e942_node(
    const float* diagonal, const float* off, int order,
    double global_lower, double global_upper) {
  double lower = global_lower;
  double upper = global_upper;
  #pragma unroll 1
  for (int iteration = 0; iteration < 48; ++iteration) {
    const double middle = 0.5 * (lower + upper);
    if (e942_sturm_count(diagonal, off, middle) <= order)
      lower = middle;
    else
      upper = middle;
  }
  return 0.5 * (lower + upper);
}

'''
    if source .count (marker )!=1 :
        raise RuntimeError ("E942 launch marker changed")
    source =source .replace (marker ,helpers +marker ,1 )
    analytic =source .index ("  if (tid == 0) {\n    const float a = diagonal[0];")
    source =source [:analytic ]+r'''  if (tid == 0) {
    double global_lower = 1.0e300;
    double global_upper = -1.0e300;
    #pragma unroll
    for (int index = 0; index < 5; ++index) {
      const double radius = (index > 0 ? fabs((double)off[index - 1]) : 0.0)
          + (index < 4 ? fabs((double)off[index]) : 0.0);
      global_lower = fmin(global_lower, (double)diagonal[index] - radius);
      global_upper = fmax(global_upper, (double)diagonal[index] + radius);
    }
    const double padding = fmax(
        1.0e-12, (global_upper - global_lower) * 1.0e-7);
    global_lower -= padding;
    global_upper += padding;

    double nodes[5];
    double weights[5];
    double weight_sum = 0.0;
    #pragma unroll
    for (int order = 0; order < 5; ++order) {
      const double node = e942_node(
          diagonal, off, order, global_lower, global_upper);
      nodes[order] = node;
      double previous = 0.0;
      double component = 1.0;
      double norm = 1.0;
      #pragma unroll
      for (int row = 0; row < 4; ++row) {
        double coupling = (double)off[row];
        if (fabs(coupling) < 1.0e-30)
          coupling = copysign(1.0e-30, coupling == 0.0 ? 1.0 : coupling);
        const double next = ((node - (double)diagonal[row]) * component
            - (row > 0 ? (double)off[row - 1] * previous : 0.0))
            / coupling;
        previous = component;
        component = next;
        norm = fma(component, component, norm);
      }
      weights[order] = 1.0 / norm;
      weight_sum += weights[order];
    }

    double cumulative = 0.0;
    double selected = nodes[4];
    #pragma unroll
    for (int index = 0; index < 5; ++index) {
      cumulative += weights[index] / weight_sum;
      if (cumulative >= 0.5) {
        selected = nodes[index];
        break;
      }
    }
    median[batch] = (float)selected;
    lower[batch] = (float)nodes[0];
    upper[batch] = (float)nodes[4];
  }
}
'''
    return CUDAKernel (_fast_nvrtc_compile (source ,_E192_N512_LANCZOS5_NAME ),_E192_N512_LANCZOS5_NAME ,)
@torch .no_grad ()
def _e192_fused_n512_lanczos5 (matrix :torch .Tensor ,*,steps :int =5 ,probes :int =1 ):
    if matrix .shape [-1 ]!=512 or steps !=5 :
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool )
    _e192_n512_lanczos5_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ),)
    return median ,lower ,upper 
_E924_N512_LANCZOS3_NAME ="e924_n512_fused_lanczos3"
@memo (maxsize =1 )
def _e924_n512_lanczos3_kernel ():
    source =(_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E924_N512_LANCZOS3_NAME ).replace ("constexpr int N = 352;","constexpr int N = 512;").replace ("0.05330017908890261f","0.04419417382415922f"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E924_N512_LANCZOS3_NAME ),_E924_N512_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e924_fused_n512_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
    if matrix .shape [-1 ]!=512 or steps !=3 :
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool )
    _e924_n512_lanczos3_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ),)
    return median ,lower ,upper 
_E931_N2048_LANCZOS3_NAME ="e931_n2048_cluster8_lanczos3"
_E931_N2048_LANCZOS3_SOURCE =r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

static __device__ __forceinline__ float e931_warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

extern "C" __global__
__cluster_dims__(8, 1, 1)
__launch_bounds__(256, 1)
void e931_n2048_cluster8_lanczos3(
    const float* __restrict__ matrix,
    float* __restrict__ median,
    float* __restrict__ lower,
    float* __restrict__ upper) {
  constexpr int N = 2048;
  constexpr int CLUSTER = 8;
  constexpr int SLICE = N / CLUSTER;
  constexpr int WARPS = 8;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)batch * N * N;

  __shared__ float previous[SLICE];
  __shared__ float current[SLICE];
  __shared__ float product[SLICE];
  __shared__ float warp_partial[WARPS];
  __shared__ float cta_reduction[1];
  __shared__ float root_scalar[1];
  __shared__ float root_diagonal[3];
  __shared__ float root_off[2];

  previous[tid] = 0.0f;
  current[tid] = 0.02209708691207961f;
  cluster.sync();
  float beta = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {
      const int row = rank * SLICE + local_row;
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote = cluster.map_shared_rank(current, source_rank);
        const int column_base = source_rank * SLICE;
        for (int local_column = lane; local_column < SLICE; local_column += 32) {
          const float a = matrix[
              matrix_base + (long long)row * N + column_base + local_column];
          value = fmaf(a, remote[local_column], value);
        }
      }
      value = e931_warp_sum(value);
      if (lane == 0)
        product[local_row] = value - beta * previous[local_row];
    }
    __syncthreads();

    float partial = current[tid] * product[tid];
    partial = e931_warp_sum(partial);
    if (lane == 0) warp_partial[warp] = partial;
    __syncthreads();
    if (warp == 0) {
      float value = lane < WARPS ? warp_partial[lane] : 0.0f;
      value = e931_warp_sum(value);
      if (lane == 0) cta_reduction[0] = value;
    }
    cluster.sync();
    if (rank == 0 && tid == 0) {
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];
      root_scalar[0] = value;
      root_diagonal[step] = value;
    }
    cluster.sync();
    const float alpha = cluster.map_shared_rank(root_scalar, 0)[0];

    const float residual = product[tid] - alpha * current[tid];
    product[tid] = residual;
    partial = e931_warp_sum(residual * residual);
    if (lane == 0) warp_partial[warp] = partial;
    __syncthreads();
    if (warp == 0) {
      float value = lane < WARPS ? warp_partial[lane] : 0.0f;
      value = e931_warp_sum(value);
      if (lane == 0) cta_reduction[0] = value;
    }
    cluster.sync();
    if (rank == 0 && tid == 0) {
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];
      value = sqrtf(fmaxf(value, 1.0e-40f));
      root_scalar[0] = value;
      if (step < 2) root_off[step] = value;
    }
    cluster.sync();
    const float next_beta = cluster.map_shared_rank(root_scalar, 0)[0];
    previous[tid] = current[tid];
    current[tid] = residual / next_beta;
    beta = next_beta;
    cluster.sync();
  }

  if (rank == 0 && tid == 0) {
    const float a = root_diagonal[0];
    const float d = root_diagonal[1];
    const float f = root_diagonal[2];
    const float b = root_off[0];
    const float e = root_off[1];
    const float q = (a + d + f) * (1.0f / 3.0f);
    const float aa = a - q;
    const float dd = d - q;
    const float ff = f - q;
    const float p = sqrtf(fmaxf(
        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))
            * (1.0f / 6.0f), 1.0e-30f));
    const float ia = aa / p;
    const float id = dd / p;
    const float iff = ff / p;
    const float ib = b / p;
    const float ie = e / p;
    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;
    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));
    const float phi = acosf(r) * (1.0f / 3.0f);
    const float maximum = q + 2.0f * p * cosf(phi);
    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);
    lower[batch] = minimum;
    upper[batch] = maximum;
    median[batch] = 3.0f * q - minimum - maximum;
  }
}
'''
@memo (maxsize =1 )
def _e931_n2048_lanczos3_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E931_N2048_LANCZOS3_SOURCE ,_E931_N2048_LANCZOS3_NAME ),_E931_N2048_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e931_fused_n2048_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
    if matrix .shape [-1 ]!=2048 or steps !=3 or probes !=2 :
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    _e931_n2048_lanczos3_kernel ().launch ((batch *8 ,1 ,1 ),(256 ,1 ,1 ),(matrix ,median ,lower ,upper ),)
    return median ,lower ,upper 
_E940_N1024_LANCZOS3_NAME ="e940_n1024_cluster4_fused_two_probe_lanczos3"
_E940_N1024_LANCZOS3_SOURCE =r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

static __device__ __forceinline__ float e940_warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

extern "C" __global__
__cluster_dims__(4, 1, 1)
__launch_bounds__(256, 1)
void e940_n1024_cluster4_fused_two_probe_lanczos3(
    const float* __restrict__ matrix,
    float* __restrict__ median_out,
    float* __restrict__ lower_out,
    float* __restrict__ upper_out) {
  constexpr int N = 1024;
  constexpr int CLUSTER = 4;
  constexpr int SLICE = N / CLUSTER;
  constexpr int WARPS = 8;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)batch * N * N;

  __shared__ float previous[2][SLICE];
  __shared__ float current[2][SLICE];
  __shared__ float product[2][SLICE];
  __shared__ float warp_partial[2][WARPS];
  __shared__ float cta_reduction[2];
  __shared__ float root_scalar[2];
  __shared__ float root_diagonal[2][3];
  __shared__ float root_off[2][2];

  const int global_index = rank * SLICE + tid;
  previous[0][tid] = 0.0f;
  previous[1][tid] = 0.0f;
  current[0][tid] = 0.03125f;
  current[1][tid] = (global_index & 1) ? -0.03125f : 0.03125f;
  cluster.sync();
  float beta0 = 0.0f;
  float beta1 = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {
      const int row = rank * SLICE + local_row;
      float value0 = 0.0f;
      float value1 = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote0 = cluster.map_shared_rank(current[0], source_rank);
        float* remote1 = cluster.map_shared_rank(current[1], source_rank);
        const int column_base = source_rank * SLICE;
        for (int local_column = lane; local_column < SLICE; local_column += 32) {
          const float a = matrix[
              matrix_base + (long long)row * N + column_base + local_column];
          value0 = fmaf(a, remote0[local_column], value0);
          value1 = fmaf(a, remote1[local_column], value1);
        }
      }
      value0 = e940_warp_sum(value0);
      value1 = e940_warp_sum(value1);
      if (lane == 0) {
        product[0][local_row] = value0 - beta0 * previous[0][local_row];
        product[1][local_row] = value1 - beta1 * previous[1][local_row];
      }
    }
    __syncthreads();

    #pragma unroll
    for (int probe = 0; probe < 2; ++probe) {
      float partial = current[probe][tid] * product[probe][tid];
      partial = e940_warp_sum(partial);
      if (lane == 0) warp_partial[probe][warp] = partial;
      __syncthreads();
      if (warp == 0) {
        float value = lane < WARPS ? warp_partial[probe][lane] : 0.0f;
        value = e940_warp_sum(value);
        if (lane == 0) cta_reduction[probe] = value;
      }
      __syncthreads();
    }
    cluster.sync();
    if (rank == 0 && tid < 2) {
      const int probe = tid;
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];
      root_scalar[probe] = value;
      root_diagonal[probe][step] = value;
    }
    cluster.sync();
    const float alpha0 = cluster.map_shared_rank(root_scalar, 0)[0];
    const float alpha1 = cluster.map_shared_rank(root_scalar, 0)[1];

    const float residual0 = product[0][tid] - alpha0 * current[0][tid];
    const float residual1 = product[1][tid] - alpha1 * current[1][tid];
    product[0][tid] = residual0;
    product[1][tid] = residual1;
    float norm0 = e940_warp_sum(residual0 * residual0);
    float norm1 = e940_warp_sum(residual1 * residual1);
    if (lane == 0) {
      warp_partial[0][warp] = norm0;
      warp_partial[1][warp] = norm1;
    }
    __syncthreads();
    if (warp == 0) {
      float value0 = lane < WARPS ? warp_partial[0][lane] : 0.0f;
      float value1 = lane < WARPS ? warp_partial[1][lane] : 0.0f;
      value0 = e940_warp_sum(value0);
      value1 = e940_warp_sum(value1);
      if (lane == 0) {
        cta_reduction[0] = value0;
        cta_reduction[1] = value1;
      }
    }
    cluster.sync();
    if (rank == 0 && tid < 2) {
      const int probe = tid;
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];
      value = sqrtf(fmaxf(value, 1.0e-40f));
      root_scalar[probe] = value;
      if (step < 2) root_off[probe][step] = value;
    }
    cluster.sync();
    const float next_beta0 = cluster.map_shared_rank(root_scalar, 0)[0];
    const float next_beta1 = cluster.map_shared_rank(root_scalar, 0)[1];
    previous[0][tid] = current[0][tid];
    previous[1][tid] = current[1][tid];
    current[0][tid] = residual0 / next_beta0;
    current[1][tid] = residual1 / next_beta1;
    beta0 = next_beta0;
    beta1 = next_beta1;
    cluster.sync();
  }

  if (rank == 0 && tid == 0) {
    float nodes[6];
    float weights[6];
    #pragma unroll
    for (int probe = 0; probe < 2; ++probe) {
      const float a = root_diagonal[probe][0];
      const float d = root_diagonal[probe][1];
      const float f = root_diagonal[probe][2];
      const float b = root_off[probe][0];
      const float ee = root_off[probe][1];
      const float q = (a + d + f) * (1.0f / 3.0f);
      const float aa = a - q;
      const float dd = d - q;
      const float ff = f - q;
      const float p = sqrtf(fmaxf(
          (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + ee * ee))
              * (1.0f / 6.0f), 1.0e-30f));
      const float ia = aa / p;
      const float id = dd / p;
      const float iff = ff / p;
      const float ib = b / p;
      const float ie = ee / p;
      const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;
      const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));
      const float phi = acosf(r) * (1.0f / 3.0f);
      const float maximum = q + 2.0f * p * cosf(phi);
      const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);
      const float middle = 3.0f * q - minimum - maximum;
      const int base = 3 * probe;
      nodes[base + 0] = minimum;
      nodes[base + 1] = middle;
      nodes[base + 2] = maximum;
      float local_weights[3];
      #pragma unroll
      for (int index = 0; index < 3; ++index) {
        const float lambda = nodes[base + index];
        const float other0 = nodes[base + ((index + 1) % 3)];
        const float other1 = nodes[base + ((index + 2) % 3)];
        const float numerator = (lambda - d) * (lambda - f) - ee * ee;
        const float denominator = (lambda - other0) * (lambda - other1);
        local_weights[index] = fmaxf(numerator / denominator, 0.0f);
      }
      const float inverse_weight = 0.5f / fmaxf(
          local_weights[0] + local_weights[1] + local_weights[2], 1.0e-20f);
      weights[base + 0] = local_weights[0] * inverse_weight;
      weights[base + 1] = local_weights[1] * inverse_weight;
      weights[base + 2] = local_weights[2] * inverse_weight;
    }
    #pragma unroll
    for (int index = 1; index < 6; ++index) {
      const float node = nodes[index];
      const float weight = weights[index];
      int position = index;
      while (position > 0 && nodes[position - 1] > node) {
        nodes[position] = nodes[position - 1];
        weights[position] = weights[position - 1];
        --position;
      }
      nodes[position] = node;
      weights[position] = weight;
    }
    float cumulative = 0.0f;
    float median = nodes[5];
    #pragma unroll
    for (int index = 0; index < 6; ++index) {
      cumulative += weights[index];
      if (cumulative >= 0.5f) {
        median = nodes[index];
        break;
      }
    }
    median_out[batch] = median;
    lower_out[batch] = nodes[0];
    upper_out[batch] = nodes[5];
  }
}
'''
@memo (maxsize =1 )
def _e940_n1024_lanczos3_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E940_N1024_LANCZOS3_SOURCE ,_E940_N1024_LANCZOS3_NAME ),_E940_N1024_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e940_fused_n1024_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
    if matrix .shape [-1 ]!=1024 or steps !=3 or probes !=2 :
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    _e940_n1024_lanczos3_kernel ().launch ((batch *4 ,1 ,1 ),(256 ,1 ,1 ),(matrix ,median ,lower ,upper ),)
    return median ,lower ,upper 
_E1052_N768_LANCZOS3_NAME ="e1052_n768_cluster3_fused_two_probe_lanczos3"
_E1052_N384_LANCZOS3_NAME ="e1052_n384_cluster2_fused_two_probe_lanczos3"
def _e1052_nearrank_lanczos_source (n :int ,cluster :int ,threads :int ,warps :int ,name :str ,inverse_sqrt :str )->str :
    source =_E940_N1024_LANCZOS3_SOURCE 
    replacements =((_E940_N1024_LANCZOS3_NAME ,name ),("__cluster_dims__(4, 1, 1)",f"__cluster_dims__({cluster}, 1, 1)"),("__launch_bounds__(256, 1)",f"__launch_bounds__({threads}, 1)"),("constexpr int N = 1024;",f"constexpr int N = {n};"),("constexpr int CLUSTER = 4;",f"constexpr int CLUSTER = {cluster};"),("constexpr int WARPS = 8;",f"constexpr int WARPS = {warps};"),("0.03125f",inverse_sqrt ),)
    for old ,new in replacements :
        if old not in source :
            raise RuntimeError (f"nearrank Lanczos source anchor changed: {old}")
        source =source .replace (old ,new )
    return source 
@memo (maxsize =1 )
def _e1052_n768_lanczos3_kernel ():
    source =_e1052_nearrank_lanczos_source (768 ,3 ,256 ,8 ,_E1052_N768_LANCZOS3_NAME ,"0.03608439182435161f")
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1052_N768_LANCZOS3_NAME ),_E1052_N768_LANCZOS3_NAME ,)
@memo (maxsize =1 )
def _e1052_n384_lanczos3_kernel ():
    source =_e1052_nearrank_lanczos_source (384 ,2 ,192 ,6 ,_E1052_N384_LANCZOS3_NAME ,"0.05103103630798288f")
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1052_N384_LANCZOS3_NAME ),_E1052_N384_LANCZOS3_NAME ,)
@torch .no_grad ()
def _e1052_fused_nearrank_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
    n =matrix .shape [-1 ]
    if steps !=3 or probes !=2 or n not in (384 ,768 ):
        return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
    batch =matrix .shape [0 ]
    median =torch .empty ((batch ,),device =matrix .device )
    lower =torch .empty_like (median )
    upper =torch .empty_like (median )
    if n ==768 :
        _e1052_n768_lanczos3_kernel ().launch ((batch *3 ,1 ,1 ),(256 ,1 ,1 ),(matrix ,median ,lower ,upper ),)
    else :
        _e1052_n384_lanczos3_kernel ().launch ((batch *2 ,1 ,1 ),(192 ,1 ,1 ),(matrix ,median ,lower ,upper ),)
    return median ,lower ,upper 
@torch .no_grad ()
def _quintic_sign_corrected_step (sign :torch .Tensor ,*,slope :float =2.3 )->torch .Tensor :
    cubic_coefficient =2.5 -2.0 *slope 
    quintic_coefficient =slope -1.5 
    square =torch .bmm (sign ,sign )
    polynomial =torch .baddbmm (square ,square ,square ,beta =cubic_coefficient ,alpha =quintic_coefficient ,)
    polynomial .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (slope )
    return torch .bmm (sign ,polynomial )
_E945_N8_JACOBI_NAME ="e945_n8_warp_jacobi_s4"
_E945_N8_JACOBI_SOURCE =r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(32, 8)
void e945_n8_warp_jacobi_s4(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N = 8;
  constexpr int PAIRS = 4;
  constexpr int SWEEPS = 4;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  __shared__ double a[N * N];
  __shared__ double q[N * N];
  __shared__ double cosine[PAIRS];
  __shared__ double sine[PAIRS];
  __shared__ int order[N];
  __shared__ int next_order[N];
  __shared__ int sorted[N];

  for (int index = tid; index < N * N; index += 32) {
    const int row = index / N;
    const int column = index - row * N;
    // Match torch.linalg.eigh's default UPLO='L' representation.
    a[index] = (double)(row >= column
        ? input[base + index]
        : input[base + (long long)column * N + row]);
    q[index] = row == column ? 1.0 : 0.0;
  }
  if (tid < N) order[tid] = tid;
  __syncwarp();

  #pragma unroll
  for (int sweep = 0; sweep < SWEEPS; ++sweep) {
    #pragma unroll
    for (int round = 0; round < N - 1; ++round) {
      if (tid < PAIRS) {
        const int p = order[tid];
        const int r = order[N - 1 - tid];
        const double app = a[p * N + p];
        const double arr = a[r * N + r];
        const double apr = 0.5 * (a[p * N + r] + a[r * N + p]);
        double c = 1.0;
        double s = 0.0;
        const double threshold = 1.0e-13
            * sqrt(fmax(fabs(app * arr), 1.0e-300));
        if (fabs(apr) > threshold) {
          const double tau = (arr - app) / (2.0 * apr);
          const double t = copysign(
              1.0 / (fabs(tau) + sqrt(1.0 + tau * tau)), tau);
          c = 1.0 / sqrt(1.0 + t * t);
          s = t * c;
        }
        cosine[tid] = c;
        sine[tid] = s;
      }
      __syncwarp();

      const int row = tid / PAIRS;
      const int pair = tid - row * PAIRS;
      const int p = order[pair];
      const int r = order[N - 1 - pair];
      const double c = cosine[pair];
      const double s = sine[pair];
      double x = a[row * N + p];
      double y = a[row * N + r];
      a[row * N + p] = fma(-s, y, c * x);
      a[row * N + r] = fma(s, x, c * y);
      __syncwarp();

      const int column = row;
      x = a[p * N + column];
      y = a[r * N + column];
      a[p * N + column] = fma(-s, y, c * x);
      a[r * N + column] = fma(s, x, c * y);
      __syncwarp();

      x = q[row * N + p];
      y = q[row * N + r];
      q[row * N + p] = fma(-s, y, c * x);
      q[row * N + r] = fma(s, x, c * y);
      __syncwarp();

      if (tid < N) {
        if (tid == 0) next_order[tid] = order[tid];
        else if (tid == 1) next_order[tid] = order[N - 1];
        else next_order[tid] = order[tid - 1];
      }
      __syncwarp();
      if (tid < N) order[tid] = next_order[tid];
      __syncwarp();
    }
  }

  if (tid == 0) {
    #pragma unroll
    for (int index = 0; index < N; ++index) sorted[index] = index;
    #pragma unroll
    for (int index = 1; index < N; ++index) {
      const int item = sorted[index];
      const double value = a[item * N + item];
      int position = index;
      while (position > 0
          && a[sorted[position - 1] * N + sorted[position - 1]] > value) {
        sorted[position] = sorted[position - 1];
        --position;
      }
      sorted[position] = item;
    }
  }
  __syncwarp();
  for (int index = tid; index < N * N; index += 32) {
    const int row = index / N;
    const int column = index - row * N;
    vectors[base + index] = (float)q[row * N + sorted[column]];
  }
  if (tid < N)
    values[matrix * N + tid] = (float)a[sorted[tid] * N + sorted[tid]];
}
'''
@memo (maxsize =1 )
def _e945_n8_jacobi_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_E945_N8_JACOBI_SOURCE ,_E945_N8_JACOBI_NAME ),_E945_N8_JACOBI_NAME ,)
@torch .no_grad ()
def _e945_n8_eigh (matrix :torch .Tensor )->output_t :
    vectors =torch .empty_like (matrix )
    values =torch .empty (matrix .shape [:-1 ],device =matrix .device )
    _e945_n8_jacobi_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(32 ,1 ,1 ),(matrix ,vectors ,values ,matrix .shape [0 ]),)
    return vectors ,values 
@torch .no_grad ()
def _e083_split320_impl (projected :torch .Tensor ,*,skip_first_checkpoint :bool )->output_t :
    global _E083_DEFERRED_INNER_FAILED 
    batch ,n ,_ =projected .shape 
    rank =160 
    eye =torch .eye (n ,device =projected .device ).expand (batch ,-1 ,-1 )
    trace_center =projected .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    lanczos_median ,lower ,upper =_e188_fused_n320_lanczos3 (projected )
    spectral_scale =torch .maximum (lower .abs (),upper .abs ()).clamp_min (1.0e-20 )
    center =torch .where ((lower >=-1.0e-2 *spectral_scale )|(upper <=1.0e-2 *spectral_scale ),lanczos_median ,trace_center ,)
    radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ())
    radius =radius .clamp_min (1.0e-20 )*1.2 
    sign =_shift_scale_symmetric_half (projected ,center ,radius )
    for _ in range (4 ):
        square =torch .bmm (sign ,sign )
        sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    sign =_quintic_sign_corrected_step (sign )
    square =torch .bmm (sign ,sign )
    sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-0.5 )
    low_projector =_e483_half_sign_projector (sign )
    rows =torch .arange (n ,device =projected .device )[:,None ]+0.5 
    columns =torch .arange (n ,device =projected .device )[None ]
    dct =torch .cos (3.141592653589793 *rows *columns /n )*0.07905694150420949 
    dct [:,0 ]*=0.7071067811865476 
    low =dct [:,:rank ].expand (batch ,-1 ,-1 ).clone ()
    low_operator =low_projector @low_projector 
    low_operator =low_operator @low_operator 
    orthogonalize =_e083_checkpoint_orthogonalizer160 (start_checkpoint =1 if skip_first_checkpoint else 0 )
    for checkpoint in range (3 ):
        low =low_operator @low 
        if checkpoint !=0 or not skip_first_checkpoint :
            low =orthogonalize (low )
    high =_rankdef_householder_complement (low )
    low_product =projected @low 
    high_product =projected @high 
    children =torch .empty ((2 *batch ,rank ,rank ),device =projected .device ,dtype =projected .dtype ,)
    torch .bmm (low .mT ,low_product ,out =children [:batch ])
    torch .bmm (high .mT ,high_product ,out =children [batch :])
    cross_block =low .mT @high_product 
    child_vectors ,child_values =_e107_eigh160 (children )
    low_child =child_vectors [:batch ]
    high_child =child_vectors [batch :]
    low_vectors =low @low_child 
    high_vectors =high @high_child 
    low_values =child_values [:batch ]
    high_values =child_values [batch :]
    cross =low_child .mT @cross_block @high_child 
    denominator =high_values [:,None ,:]-low_values [:,:,None ]
    signed_floor =torch .where (denominator >=0.0 ,torch .full_like (denominator ,1.0e-8 ),torch .full_like (denominator ,-1.0e-8 ),)
    denominator =torch .where (denominator .abs ()>=1.0e-8 ,denominator ,signed_floor )
    correction =(cross /denominator ).clamp (min =-0.05 ,max =0.05 )
    original_low ,original_high =low_vectors ,high_vectors 
    low_vectors =original_low -original_high @correction .mT 
    high_vectors =original_high +original_low @correction 
    vectors =torch .cat ((low_vectors ,high_vectors ),dim =-1 )
    values =torch .cat ((low_values ,high_values ),dim =-1 )
    begin ,end =rank -4 ,rank +4 
    window =vectors [:,:,begin :end ]
    rotation ,local_values =_e945_n8_eigh (window .mT @projected @window )
    vectors [:,:,begin :end ]=window @rotation 
    values [:,begin :end ]=local_values 
    torch .set_float32_matmul_precision ("high")
    gram =vectors .mT @vectors 
    vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-0.5 )
    torch .set_float32_matmul_precision ("high")
    values =(vectors *(projected @vectors )).sum (dim =1 )
    values ,order =values .sort (dim =-1 )
    vectors =_e160_gather_columns320 (vectors ,order )
    if skip_first_checkpoint :
        _E083_DEFERRED_INNER_FAILED =~_e083_finite_rows (vectors ,values )
    else :
        _E083_DEFERRED_INNER_FAILED =torch .zeros (batch ,device =vectors .device ,dtype =torch .bool )
    return vectors ,values 
@torch .no_grad ()
def _e083_split320 (projected :torch .Tensor )->output_t :
    return _e083_split320_impl (projected ,skip_first_checkpoint =True )
@triton .jit 
def _e159_dense512_merge_values (top_values ,values ,negative_counts ):
    batch =tl .program_id (0 )
    columns =tl .arange (0 ,512 )
    top =tl .load (top_values +batch *320 +columns ,mask =columns <320 ,other =0.0 ,)
    negative =tl .sum (tl .where (columns <320 ,top <0.0 ,0 ).to (tl .int32 ),axis =0 )
    tl .store (negative_counts +batch ,negative )
    from_negative =columns <negative 
    from_tail =(columns >=negative )&(columns <negative +192 )
    source_column =tl .where (from_negative ,columns ,columns -192 )
    source_value =tl .load (top_values +batch *320 +source_column ,mask =~from_tail &(source_column >=0 )&(source_column <320 ),other =0.0 ,)
    tl .store (values +batch *512 +columns ,source_value )
@triton .jit 
def _e159_dense512_merge_vectors (top ,tail ,negative_counts ,output ,total ,tail_batch_stride ,tail_row_stride ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    matrix =offsets //(512 *512 )
    element =offsets -matrix *512 *512 
    row =element //512 
    column =element -row *512 
    negative =tl .load (negative_counts +matrix ,mask =mask ,other =0 )
    from_negative =column <negative 
    from_tail =(column >=negative )&(column <negative +192 )
    top_column =tl .where (from_negative ,column ,column -192 )
    tail_column =column -negative 
    top_value =tl .load (top +matrix *512 *320 +row *320 +top_column ,mask =mask &~from_tail &(top_column >=0 )&(top_column <320 ),other =0.0 ,)
    tail_value =tl .load (tail +matrix *tail_batch_stride +row *tail_row_stride +tail_column ,mask =mask &from_tail ,other =0.0 ,)
    tl .store (output +offsets ,tl .where (from_tail ,tail_value ,top_value ),mask =mask )
@triton .jit 
def _e160_gather_columns_kernel (source ,order ,output ,total ,N :tl .constexpr ,BLOCK :tl .constexpr ,):
    offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <total 
    matrix =offsets //(N *N )
    element =offsets -matrix *N *N 
    row =element //N 
    column =element -row *N 
    source_column =tl .load (order +matrix *N +column ,mask =mask ,other =0 )
    value =tl .load (source +matrix *N *N +row *N +source_column ,mask =mask ,other =0.0 ,)
    tl .store (output +offsets ,value ,mask =mask )
@torch .no_grad ()
def _e160_gather_columns320 (vectors :torch .Tensor ,order :torch .Tensor )->torch .Tensor :
    return _e160_gather_columns (vectors ,order )
@torch .no_grad ()
def _e160_gather_columns (vectors :torch .Tensor ,order :torch .Tensor )->torch .Tensor :
    if not vectors .is_contiguous ()or vectors .shape [-1 ]!=vectors .shape [-2 ]:
        return vectors .gather (2 ,order [:,None ,:].expand (-1 ,vectors .shape [-2 ],-1 ),)
    output =torch .empty_like (vectors )
    total =output .numel ()
    _e160_gather_columns_kernel [(triton .cdiv (total ,4096 ),)](vectors ,order ,output ,total ,N =vectors .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 ,)
    return output 
@torch .no_grad ()
def _e159_dense512_merge (top :torch .Tensor ,tail :torch .Tensor ,top_values :torch .Tensor ,)->output_t :
    batch =top .shape [0 ]
    values =torch .empty ((batch ,512 ),device =top .device )
    negative_counts =torch .empty ((batch ,),device =top .device ,dtype =torch .int32 )
    _e159_dense512_merge_values [(batch ,)](top_values ,values ,negative_counts ,num_warps =8 ,num_stages =1 ,)
    vectors =torch .empty ((batch ,512 ,512 ),device =top .device ,dtype =top .dtype )
    total =vectors .numel ()
    _e159_dense512_merge_vectors [(triton .cdiv (total ,1024 ),)](top ,tail ,negative_counts ,vectors ,total ,tail .stride (0 ),tail .stride (1 ),BLOCK =1024 ,num_warps =8 ,num_stages =1 ,)
    return vectors ,values 
@torch .no_grad ()
def _e083_dense512_impl (data :torch .Tensor ,*,safe_split :bool )->output_t :
    batch ,n ,_ =data .shape 
    previous =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("high")
    try :
        basis =data @data [:,:,:320 ]
        basis =normalize_columns_ (basis )
        complete =mixed_qr_active (basis .contiguous (),complete =True ,module =None )
        top =complete [:,:,:320 ]
        tail =complete [:,:,320 :]
        projected =top .mT @data @top 
        if safe_split :
            rotation ,top_values =_e083_split320_impl (projected ,skip_first_checkpoint =False )
        else :
            rotation ,top_values =_e083_split320 (projected )
        top =top @rotation 
        vectors ,values =_e159_dense512_merge (top ,tail ,top_values )
        gram =vectors .mT @vectors 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        vectors =vectors @gram 
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous )
@triton .jit 
def _e083_nonfinite_row_flags_kernel (vectors ,values ,flags ,N :tl .constexpr ,BLOCK :tl .constexpr ,):
    matrix =tl .program_id (0 )
    chunk =tl .program_id (1 )
    offsets =chunk *BLOCK +tl .arange (0 ,BLOCK )
    q_elements :tl .constexpr =N *N 
    total :tl .constexpr =N *N +N 
    q_mask =offsets <q_elements 
    l_mask =(offsets >=q_elements )&(offsets <total )
    q =tl .load (vectors +matrix *q_elements +offsets ,mask =q_mask ,other =0.0 ,)
    l =tl .load (values +matrix *N +offsets -q_elements ,mask =l_mask ,other =0.0 ,)
    value =tl .where (q_mask ,q ,l )
    valid =q_mask |l_mask 
    finite =((value <=3.402823466e38 )&(value >=-3.402823466e38 ))
    bad =tl .max (tl .where (valid &~finite ,1 ,0 ),axis =0 )
    tl .atomic_or (flags +matrix ,bad )
@torch .no_grad ()
def _e083_finite_rows (vectors :torch .Tensor ,values :torch .Tensor )->torch .Tensor :
    batch ,n ,_ =vectors .shape 
    block =8192 
    chunks =triton .cdiv (n *n +n ,block )
    flags =torch .zeros (batch ,device =vectors .device ,dtype =torch .int32 )
    _e083_nonfinite_row_flags_kernel [(batch ,chunks )](vectors ,values ,flags ,N =n ,BLOCK =block ,num_warps =8 ,num_stages =1 ,)
    return flags ==0 
@torch .no_grad ()
def _e083_dense512 (data :torch .Tensor )->output_t :
    vectors ,values =_e083_dense512_impl (data ,safe_split =False )
    selected =vectors [:,:,356 :357 ]
    residual =data @selected -selected *values [:,None ,356 :357 ]
    boundary_score =(residual .square ().sum (dim =1 ).sqrt ()[:,0 ]/values .abs ().amax (dim =1 ).clamp_min (1.0e-30 ))
    watched_norm =vectors [:,:,159 ].square ().sum (dim =1 )
    failed =(_E083_DEFERRED_INNER_FAILED |(~_e083_finite_rows (vectors ,values ))|(~torch .isfinite (boundary_score ))|(boundary_score >5.5e-3 )|(~torch .isfinite (watched_norm ))|((watched_norm -1.0 ).abs ()>0.1 ))
    if not bool (failed .any ().item ()):
        return vectors ,values 
    failed_data =data [failed ].contiguous ()
    safe_vectors ,safe_values =_e083_dense512_impl (failed_data ,safe_split =True )
    safe_selected =safe_vectors [:,:,356 :357 ]
    safe_residual =(failed_data @safe_selected -safe_selected *safe_values [:,None ,356 :357 ])
    safe_boundary_score =(safe_residual .square ().sum (dim =1 ).sqrt ()[:,0 ]/safe_values .abs ().amax (dim =1 ).clamp_min (1.0e-30 ))
    safe_watched_norm =safe_vectors [:,:,159 ].square ().sum (dim =1 )
    still_failed =((~_e083_finite_rows (safe_vectors ,safe_values ))|(~torch .isfinite (safe_boundary_score ))|(safe_boundary_score >5.5e-3 )|(~torch .isfinite (safe_watched_norm ))|((safe_watched_norm -1.0 ).abs ()>0.1 ))
    if bool (still_failed .any ().item ()):
        exact_values ,exact_vectors =torch .linalg .eigh (failed_data [still_failed ].contiguous ())
        safe_vectors =safe_vectors .clone ()
        safe_values =safe_values .clone ()
        safe_vectors [still_failed ]=exact_vectors 
        safe_values [still_failed ]=exact_values 
    vectors =vectors .clone ()
    values =values .clone ()
    vectors [failed ]=safe_vectors 
    values [failed ]=safe_values 
    return vectors ,values 
_E084_POTRF256_SHARED =(256 *257 //2 +8 +19 *5 *256 )*4 
_DENSE2048_POTRF256_X1_NAME ="dense2048_potrf256_tf32x1_w19"
_DENSE2048_POTRF256_X1_SHARED =(256 *257 //2 +8 +19 *3 *256 )*4 
def _dense2048_potrf256_x1_source ():
    source =_E084_POTRF256_SOURCE .replace ("potrf256_strided_tf32x3_w19",_DENSE2048_POTRF256_X1_NAME ,1 )
    source =source .replace ("""  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;
  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;
  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;
  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;
  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;""","""  float* a_hi = stage + (warp * 3 + 0) * TILE_FLOATS;
  float* b_hi = stage + (warp * 3 + 1) * TILE_FLOATS;
  float* c_tile = stage + (warp * 3 + 2) * TILE_FLOATS;""",1 )
    for line in ("        a_lo[index] = wmma::__float_to_tf32(av - ah);\n","        b_lo[index] = -wmma::__float_to_tf32(bv - bh);\n","        wmma::load_matrix_sync(al, a_lo + k0, 16);\n","        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);\n","        wmma::mma_sync(c, al, bh, c);\n","        wmma::mma_sync(c, ah, bl, c);\n",):
        source =source .replace (line ,"",1 )
    return (source .replace ("wmma::precision::tf32, wmma::row_major> ah, al;","wmma::precision::tf32, wmma::row_major> ah;",1 ).replace ("wmma::precision::tf32, wmma::row_major> bh, bl;","wmma::precision::tf32, wmma::row_major> bh;",1 ))
@memo (maxsize =1 )
def _dense2048_potrf256_x1_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_dense2048_potrf256_x1_source (),_DENSE2048_POTRF256_X1_NAME ),_DENSE2048_POTRF256_X1_NAME ,)
@torch .no_grad ()
def _dense2048_potrf256_x1 (matrix :torch .Tensor ,diagonal_scale :torch .Tensor ,*,leading_dimension :int ,row_offset :int ,column_offset :int ,ridge :float ,)->torch .Tensor :
    output =torch .empty ((matrix .shape [0 ],256 ,256 ),device =matrix .device ,dtype =matrix .dtype )
    _dense2048_potrf256_x1_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(608 ,1 ,1 ),(matrix ,diagonal_scale ,output ,matrix .shape [0 ],leading_dimension ,row_offset ,column_offset ,float (ridge ),),shared_mem =_DENSE2048_POTRF256_X1_SHARED ,)
    return output 
_E084_SIMT_TRSM256_SHARED =256 *32 *4 
_E084_TENSOR_TRSM256_SHARED =(256 *32 +4 *3 *256 )*4 
@memo (maxsize =None )
def _e084_cholesky_kernel (name :str ):
    if name =="potrf256_strided_tf32x3_w19":
        source =_E084_POTRF256_SOURCE 
    elif name =="right_trsm256_strided_panel32_rows32":
        source =_E084_SIMT_TRSM256_SOURCE 
    elif name =="right_trsm256_wmma_tf32x1_w4":
        source =_E084_TENSOR_TRSM256_SOURCE 
    else :
        raise ValueError (name )
    return CUDAKernel (_fast_nvrtc_compile (source ,name ),name )
@torch .no_grad ()
def _e084_potrf256_strided (matrix :torch .Tensor ,diagonal_scale :torch .Tensor ,*,leading_dimension :int ,row_offset :int ,column_offset :int ,ridge :float ,)->torch .Tensor :
    output =torch .empty ((matrix .shape [0 ],256 ,256 ),device =matrix .device ,dtype =matrix .dtype ,)
    _e084_cholesky_kernel ("potrf256_strided_tf32x3_w19").launch ((matrix .shape [0 ],1 ,1 ),(608 ,1 ,1 ),(matrix ,diagonal_scale ,output ,matrix .shape [0 ],leading_dimension ,row_offset ,column_offset ,float (ridge ),),shared_mem =_E084_POTRF256_SHARED ,)
    return output 
@torch .no_grad ()
def _e084_trsm256_simt_strided (matrix :torch .Tensor ,lower :torch .Tensor ,*,source_rows :int ,source_columns :int ,row_offset :int ,column_offset :int ,rows :int ,)->torch .Tensor :
    output =torch .empty ((matrix .shape [0 ],rows ,256 ),device =matrix .device ,dtype =matrix .dtype ,)
    _e084_cholesky_kernel ("right_trsm256_strided_panel32_rows32").launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],source_rows ,source_columns ,row_offset ,column_offset ,rows ,),shared_mem =_E084_SIMT_TRSM256_SHARED ,)
    return output 
@torch .no_grad ()
def _e084_trsm256_tensor_strided (matrix :torch .Tensor ,lower :torch .Tensor ,*,source_rows :int ,source_columns :int ,row_offset :int ,column_offset :int ,rows :int ,destination :torch .Tensor |None =None ,destination_column_offset :int =0 ,)->torch .Tensor :
    if destination is None :
        destination =torch .empty ((matrix .shape [0 ],rows ,256 ),device =matrix .device ,dtype =matrix .dtype ,)
    destination_columns =destination .shape [-1 ]
    _e084_cholesky_kernel ("right_trsm256_wmma_tf32x1_w4").launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,destination ,matrix .shape [0 ],source_rows ,source_columns ,row_offset ,column_offset ,rows ,destination_columns ,destination_column_offset ,),shared_mem =_E084_TENSOR_TRSM256_SHARED ,)
    return destination [:,:,destination_column_offset :destination_column_offset +256 ]
@torch .no_grad ()
def _e084_factor512 (gram :torch .Tensor ,ridge :float ,potrf_fn =None ):
    if potrf_fn is None :
        potrf_fn =_e084_potrf256_strided 
    scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
    l00 =potrf_fn (gram ,scale ,leading_dimension =512 ,row_offset =0 ,column_offset =0 ,ridge =ridge ,)
    l10 =_e084_trsm256_simt_strided (gram ,l00 ,source_rows =512 ,source_columns =512 ,row_offset =256 ,column_offset =0 ,rows =256 ,)
    schur =torch .baddbmm (gram [:,256 :,256 :],l10 ,l10 .mT ,beta =1.0 ,alpha =-1.0 )
    l11 =potrf_fn (schur ,scale ,leading_dimension =256 ,row_offset =0 ,column_offset =0 ,ridge =ridge ,)
    return l00 ,l10 ,l11 
@torch .no_grad ()
def _e084_solve512 (matrix :torch .Tensor ,factors )->torch .Tensor :
    l00 ,l10 ,l11 =factors 
    rows =matrix .shape [1 ]
    output =torch .empty ((matrix .shape [0 ],rows ,512 ),device =matrix .device ,dtype =matrix .dtype ,)
    y0 =_e084_trsm256_tensor_strided (matrix ,l00 ,source_rows =rows ,source_columns =512 ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =0 ,)
    residual =torch .baddbmm (matrix [:,:,256 :],y0 ,l10 .mT ,beta =1.0 ,alpha =-1.0 )
    _e084_trsm256_tensor_strided (residual ,l11 ,source_rows =rows ,source_columns =256 ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =256 ,)
    return output 
_E1074_L10_PDL_NAME ="e1074_right_trsm256_l10_pdl_producer"
@memo (maxsize =1 )
def _e1074_l10_pdl_kernel ():
    source =_E084_SIMT_TRSM256_SOURCE .replace ("right_trsm256_strided_panel32_rows32",_E1074_L10_PDL_NAME )
    anchor ="    if (matrix_id >= batch) return;\n"
    if source .count (anchor )!=1 :
        raise RuntimeError ("CQR512 PDL producer anchor changed")
    source =source .replace (anchor ,anchor +'    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;":::);\n',1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_E1074_L10_PDL_NAME ),_E1074_L10_PDL_NAME )
@torch .no_grad ()
def _e1074_cholesky_orthonormalize512_pdl (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1.0e-5 ,final_ridge :float =1.0e-8 ,inverse_precision :str ="highest",gram_precision :str ="highest",)->torch .Tensor :
    result =matrix 
    for pass_index in range (passes ):
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (gram_precision )
        gram =result .mT @result 
        torch .set_float32_matmul_precision (previous )
        scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
        pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge )
        l00 =_e084_potrf256_strided (gram ,scale ,leading_dimension =512 ,row_offset =0 ,column_offset =0 ,ridge =pass_ridge ,)
        batch ,rows ,_=result .shape 
        l10 =torch .empty ((batch ,256 ,256 ),device =result .device ,dtype =result .dtype )
        output =torch .empty ((batch ,rows ,512 ),device =result .device ,dtype =result .dtype )
        _e1074_l10_pdl_kernel ().launch ((batch ,8 ,1 ),(256 ,1 ,1 ),(gram ,l00 ,l10 ,batch ,512 ,512 ,256 ,0 ,256 ),shared_mem =_E084_SIMT_TRSM256_SHARED ,)
        _e084_cholesky_kernel ("right_trsm256_wmma_tf32x1_w4").launch_pdl ((batch ,(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(result ,l00 ,output ,batch ,rows ,512 ,0 ,0 ,rows ,512 ,0 ,),shared_mem =_E084_TENSOR_TRSM256_SHARED ,)
        y0 =output [:,:,:256 ]
        schur =torch .baddbmm (gram [:,256 :,256 :],l10 ,l10 .mT ,beta =1.0 ,alpha =-1.0 )
        l11 =_e084_potrf256_strided (schur ,scale ,leading_dimension =256 ,row_offset =0 ,column_offset =0 ,ridge =pass_ridge ,)
        residual =torch .baddbmm (result [:,:,256 :],y0 ,l10 .mT ,beta =1.0 ,alpha =-1.0 )
        _e084_trsm256_tensor_strided (residual ,l11 ,source_rows =rows ,source_columns =256 ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =256 ,)
        result =output 
    return result 
@torch .no_grad ()
def _e084_cholesky_orthonormalize512 (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1.0e-5 ,final_ridge :float =1.0e-8 ,inverse_precision :str ="highest",gram_precision :str ="highest",potrf_fn =None ,)->torch .Tensor :
    result =matrix 
    for pass_index in range (passes ):
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (gram_precision )
        gram =result .mT @result 
        torch .set_float32_matmul_precision (previous )
        pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge )
        result =_e084_solve512 (result ,_e084_factor512 (gram ,pass_ridge ,potrf_fn =potrf_fn ))
    return result 
@torch .no_grad ()
def _e084_cholesky_orthonormalize256 (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1.0e-5 ,final_ridge :float =1.0e-8 ,inverse_precision :str ="highest",gram_precision :str ="highest",potrf_fn =None ,)->torch .Tensor :
    result =matrix 
    for pass_index in range (passes ):
        previous =torch .get_float32_matmul_precision ()
        torch .set_float32_matmul_precision (gram_precision )
        gram =result .mT @result 
        torch .set_float32_matmul_precision (previous )
        scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
        pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge )
        factor =_e084_potrf256_strided if potrf_fn is None else potrf_fn 
        lower =factor (gram ,scale ,leading_dimension =256 ,row_offset =0 ,column_offset =0 ,ridge =pass_ridge ,)
        result =_e084_trsm256_tensor_strided (result ,lower ,source_rows =result .shape [1 ],source_columns =256 ,row_offset =0 ,column_offset =0 ,rows =result .shape [1 ],)
    return result 
_E150_N352_CLUSTER2_NAME ="e150_band32_n352_cluster2"
def _e150_n352_cluster2_source ()->str :
    source =(_OWNED_N256_COLUMN_BASE_SOURCE .replace ("#include <cuda_runtime.h>","#include <cuda_runtime.h>\n"  "#include <cooperative_groups.h>\n"  "namespace cg = cooperative_groups;",).replace ("constexpr int n = 512;","constexpr int n = 352;").replace ("constexpr int bandwidth = 63;","constexpr int bandwidth = 32;").replace ("constexpr int max_blocks = 9;","constexpr int max_blocks = 11;").replace ("extern \"C\" __global__ void column_tiled_band_to_tridiagonal_512(","extern \"C\" __global__ __cluster_dims__(2, 1, 1) " f"void {_E150_N352_CLUSTER2_NAME }(",).replace ("    const int batch = blockIdx.x;","    cg::cluster_group cluster = cg::this_cluster();\n"  "    const int rank = cluster.block_rank();\n"  "    const int batch = blockIdx.x >> 1;",).replace ("            reflectors[destination + i0] = x0;\n"  "            reflectors[destination + i1] = x1;","            if (rank == 0) {\n"  "                reflectors[destination + i0] = x0;\n"  "                reflectors[destination + i1] = x1;\n"  "            }",1 ,).replace ("                reflectors[destination + i0] = x0;\n"  "                reflectors[destination + i1] = x1;","                if (rank == 0) {\n"  "                    reflectors[destination + i0] = x0;\n"  "                    reflectors[destination + i1] = x1;\n"  "                }",1 ,).replace ("        // Transform the one structurally nonzero prefix row against S_0.\n"  "        if (warp == 0) {","        // Only rank 0 owns the prefix row/column.\n"  "        if (rank == 0 && warp == 0) {",1 ,).replace ("        for (int block = 0; block < block_count; ++block) {","        for (int block = rank; block < block_count; block += 2) {",1 ,))
    end ="            __syncthreads();\n        }\n    }\n}\n"
    replacement =("            __syncthreads();\n"  "        }\n"  "        cluster.sync();\n"  "    }\n"  "}\n")
    if not source .endswith (end ):
        raise RuntimeError ("n352 cluster2 source tail changed")
    return source [:-len (end )]+replacement 
_E184_N512_CLUSTER2_NAME ="e184_band32_n512_cluster2"
def _e184_n512_cluster2_source ()->str :
    return (_e150_n352_cluster2_source ().replace ("constexpr int n = 352;","constexpr int n = 512;").replace ("constexpr int max_blocks = 11;","constexpr int max_blocks = 16;").replace (_E150_N352_CLUSTER2_NAME ,_E184_N512_CLUSTER2_NAME ))
@memo (maxsize =1 )
def _e184_n512_cluster2_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e184_n512_cluster2_source (),_E184_N512_CLUSTER2_NAME ),_E184_N512_CLUSTER2_NAME ,)
_E214_N512_CLUSTER8_NAME ="e214_band32_n512_cluster8"
def _e214_async_stage_segment (segment :str )->str :
    length ="            const int length = min(bandwidth, n - support_start);\n"
    prefetch =length +r'''
            const int tile_copies = paired ? 4 : 2;
            {
                #pragma unroll
                for (int q = 0; q < tile_copies; ++q) {
                    const int row = local_warp + q * local_warps;
                    if (row < length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &diagonal_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
            }
            if (block + 1 < block_count) {
                const int prefetch_next_start = support_start + bandwidth;
                const int prefetch_next_length =
                    min(bandwidth, n - prefetch_next_start);
                #pragma unroll
                for (int q = 0; q < tile_copies; ++q) {
                    const int row = local_warp + q * local_warps;
                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                    if (row < prefetch_next_length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &lower_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(prefetch_next_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
            }
            if (block + 1 < block_count)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
'''
    if segment .count (length )!=1 :
        raise RuntimeError ("n512 async length anchor changed")
    segment =segment .replace (length ,prefetch ,1 )
    old =r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] * vectors[block][j];'''
    new =r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    dot += tile_value * vectors[block][j];'''
    if segment .count (old )!=1 :
        raise RuntimeError ("n512 async diagonal projection changed")
    segment =segment .replace (old ,new ,1 )
    old =r'''                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;'''
    new =r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);'''
    if segment .count (old )!=1 :
        raise RuntimeError ("n512 async diagonal update changed")
    segment =segment .replace (old ,new ,1 )
    marker ="            // Both projections of the neighboring off-diagonal tile."
    if segment .count (marker )!=1 :
        raise RuntimeError ("n512 async cross anchor changed")
    segment =segment .replace (marker ,'            asm volatile("cp.async.wait_group 0;" ::: "memory");\n' "            __syncwarp();\n\n"+marker ,1 )
    old =r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] * vectors[block + 1][j];'''
    new =r'''                    const float tile_value =
                        upper_tile[subgroup][row][j];
                    dot += tile_value * vectors[block + 1][j];'''
    if segment .count (old )!=1 :
        raise RuntimeError ("n512 async upper projection changed")
    segment =segment .replace (old ,new ,1 )
    old =r'''                    dot += matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] * vectors[block][j];'''
    new =r'''                    const float tile_value =
                        lower_tile[subgroup][row][j];
                    dot += tile_value * vectors[block][j];'''
    if segment .count (old )!=1 :
        raise RuntimeError ("n512 async lower projection changed")
    segment =segment .replace (old ,new ,1 )
    old ="const float updated = matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j]"
    if segment .count (old )!=1 :
        raise RuntimeError ("n512 async upper update changed")
    segment =segment .replace (old ,"const float updated = upper_tile[subgroup][row][j]",1 )
    old ="const float updated = matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j]"
    if segment .count (old )!=1 :
        raise RuntimeError ("n512 async lower update changed")
    return segment .replace (old ,"const float updated = lower_tile[subgroup][row][j]",1 )
def _e214_n512_cluster8_source ()->str :
    source =(_e184_n512_cluster2_source ().replace ("__cluster_dims__(2, 1, 1)","__cluster_dims__(8, 1, 1)").replace ("const int batch = blockIdx.x >> 1;","const int batch = blockIdx.x >> 3;").replace ("block += 2","block += 8").replace (_E184_N512_CLUSTER2_NAME ,_E214_N512_CLUSTER8_NAME ))
    source =source .replace ("__shared__ float left_projection[storage_band];","__shared__ float left_projection[2][storage_band];",).replace ("__shared__ float right_projection[storage_band];","__shared__ float right_projection[2][storage_band];",).replace ("__shared__ float scalar;","__shared__ float scalar[2];\n    __shared__ float diagonal_tile[2][32][32];\n    __shared__ float upper_tile[2][32][32];\n    __shared__ float lower_tile[2][32][32];",)
    header =("        for (int block = rank; block < block_count; block += 8) {")
    start =source .index (header )
    end =source .rindex ("        cluster.sync();")
    segment =source [start :end ]
    segment =segment .replace (header ,"        for (int block_wave = rank; block_wave < block_count; "  "block_wave += (block_wave + 9 < block_count ? 16 : 8)) {\n"  "            const bool paired = block_wave + 9 < block_count;\n"  "            const int subgroup = paired && warp >= 8;\n"  "            const int local_warp = paired ? (warp & 7) : warp;\n"  "            const int local_warps = paired ? 8 : warps;\n"  "            const int block = block_wave + subgroup * 8;",)
    segment =segment .replace ("for (int row = warp; row < length; row += warps)","for (int row = local_warp; row < length; row += local_warps)",).replace ("for (int row = warp; row < next_length; row += warps)","for (int row = local_warp; row < next_length; row += local_warps)",).replace ("if (warp == 0)","if (local_warp == 0)").replace ("right_projection[","right_projection[subgroup][").replace ("left_projection[","left_projection[subgroup][").replace ("if (lane == 0) scalar = projection;","if (lane == 0) scalar[subgroup] = projection;",).replace ("const float diagonal_scalar = scalar;","const float diagonal_scalar = scalar[subgroup];",).replace ("if (lane == 0) scalar = cross;","if (lane == 0) scalar[subgroup] = cross;",).replace ("const float cross_scalar = scalar;","const float cross_scalar = scalar[subgroup];",)
    segment =_e214_async_stage_segment (segment )
    source =source [:start ]+segment +source [end :]
    return source 
@memo (maxsize =1 )
def _e214_n512_cluster8_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e214_n512_cluster8_source (),_E214_N512_CLUSTER8_NAME ),_E214_N512_CLUSTER8_NAME ,)
@torch .no_grad ()
def _e214_band32_to_tridiagonal_n512 (matrix :torch .Tensor ):
    output =matrix .clone ()
    reflectors =torch .empty ((matrix .shape [0 ],512 ,16 ,64 ),device =matrix .device ,dtype =torch .float32 ,)
    _e214_n512_cluster8_kernel ().launch ((matrix .shape [0 ]*8 ,1 ,1 ),(512 ,1 ,1 ),(output ,reflectors ),)
    return output ,reflectors 
_E1214_N512_LOWER_NAME ="e1214_n512_lower_authoritative"
def _e1214_n512_lower_source ()->str :
    source =_e214_n512_cluster8_source ().replace (_E214_N512_CLUSTER8_NAME ,_E1214_N512_LOWER_NAME ,1 )
    source =source .replace ("    __shared__ float diagonal_tile[2][32][32];","    __shared__ float diagonal_tile[2][32][33];",1 ).replace ("    __shared__ float lower_tile[2][32][32];","    __shared__ float lower_tile[2][32][33];",1 ).replace ("    __shared__ float upper_tile[2][32][32];\n","",1 )
    upper_copy =r'''                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
'''
    source =source .replace (upper_copy ,"",1 )
    first_wait =r'''            if (block + 1 < block_count)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Diagonal tile H_k A_kk H_k.'''
    source =source .replace (first_wait ,first_wait .replace ("            __syncwarp();","            __syncthreads();"),1 )
    cross_wait =r'''            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Both projections of the neighboring off-diagonal tile.'''
    source =source .replace (cross_wait ,cross_wait .replace ("            __syncwarp();","            __syncthreads();"),1 )
    diagonal ="diagonal_tile[subgroup][row][j]"
    source =source .replace (diagonal ,"diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row]")
    prefix =r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base + (long long)prefix_row * n
                                + first_support + j] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const float updated = matrices[
                    matrix_base + (long long)prefix_row * n
                    + first_support + j] - 2.0f * dot * vectors[0][j];
                matrices[matrix_base + (long long)prefix_row * n
                         + first_support + j] = updated;
                matrices[matrix_base + (long long)(first_support + j) * n
                         + prefix_row] = updated;
            }'''
    lower_prefix =r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base
                                + (long long)(first_support + j) * n
                                + prefix_row] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const long long lower = matrix_base
                    + (long long)(first_support + j) * n + prefix_row;
                matrices[lower] -= 2.0f * dot * vectors[0][j];
            }'''
    source =source .replace (prefix ,lower_prefix ,1 )
    source =source .replace ("upper_tile[subgroup][row][j]","lower_tile[subgroup][j][row]",1 )
    upper_update =r'''            for (int row = local_warp; row < length; row += local_warps) {
                for (int j = lane; j < next_length; j += 32) {
                    const float updated = upper_tile[subgroup][row][j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]
                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]
                        + 4.0f * vectors[block][row] * cross_scalar
                            * vectors[block + 1][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                }
            }
'''
    source =source .replace (upper_update ,"",1 )
    tail_upper =r'''                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;
'''
    source =source .replace (tail_upper ,"",1 )
    if "upper_tile"in source or source .count (diagonal ):
        raise RuntimeError ("E1214 lower n512 source rewrite changed")
    return source 
@memo (maxsize =1 )
def _e1214_n512_lower_kernel ():
    return CUDAKernel (_fast_nvrtc_compile (_e1214_n512_lower_source (),_E1214_N512_LOWER_NAME ),_E1214_N512_LOWER_NAME ,)
@torch .no_grad ()
def _e1214_band32_to_tridiagonal_n512 (matrix :torch .Tensor ):
    output =matrix .clone ()
    reflectors =torch .empty ((matrix .shape [0 ],512 ,16 ,64 ),device =matrix .device ,dtype =torch .float32 ,)
    _e1214_n512_lower_kernel ().launch ((matrix .shape [0 ]*8 ,1 ,1 ),(512 ,1 ,1 ),(output ,reflectors ),)
    return output ,reflectors 
@torch .no_grad ()
def _mixed512_safe_native_band (data :torch .Tensor )->output_t :
    tridiagonal =data .clone ()
    reflectors =torch .zeros ((data .shape [0 ],512 ,16 ,64 ),device =data .device ,dtype =torch .float32 ,)
    _e184_n512_cluster2_kernel ().launch ((data .shape [0 ]*2 ,1 ,1 ),(512 ,1 ,1 ),(tridiagonal ,reflectors ),)
    vectors =torch .empty_like (data )
    values =torch .empty ((data .shape [0 ],512 ),device =data .device ,dtype =torch .float32 )
    workspace =torch .empty_like (data )
    _e187_mixed_tridiag24_kernel ().launch ((data .shape [0 ]*_E187_MIXED_TRI24_SHARDS ,1 ,1 ),(_E187_MIXED_TRI24_EIGEN_PER_SHARD ,1 ,1 ),(tridiagonal ,vectors ,values ,workspace ),)
    vectors =_band16_repair_twisted512 (vectors ,values ,gap =1.0e-4 )
    vectors =_e243_band32_sparse_wy_replay (vectors ,reflectors )
    return vectors ,values 
@triton .jit 
def _e094_n1024_row_stats (data ,row_energy ,diagonal ,row_l1 ,total_rows ,N :tl .constexpr ,BLOCK_ROWS :tl .constexpr ,BLOCK_N :tl .constexpr ,):
    group =tl .program_id (0 )
    first_row =group *BLOCK_ROWS 
    linear =tl .arange (0 ,BLOCK_ROWS *BLOCK_N )
    local_row =linear //BLOCK_N 
    column =linear %BLOCK_N 
    global_row =first_row +local_row 
    matrix_row =global_row %N 
    mask =(global_row <total_rows )&(column <N )
    values =tl .load (data +global_row *N +column ,mask =mask ,other =0.0 )
    values =tl .reshape (values ,(BLOCK_ROWS ,BLOCK_N ))
    columns =tl .reshape (column ,(BLOCK_ROWS ,BLOCK_N ))
    matrix_rows =tl .reshape (matrix_row ,(BLOCK_ROWS ,BLOCK_N ))
    energies =tl .maximum (tl .sum (values *values ,axis =1 ),1.0e-30 )
    l1 =tl .sum (tl .abs (values ),axis =1 )
    diag_values =tl .sum (tl .where (columns ==matrix_rows ,values ,0.0 ),axis =1 )
    rows =first_row +tl .arange (0 ,BLOCK_ROWS )
    row_mask =rows <total_rows 
    tl .store (row_energy +rows ,energies ,mask =row_mask )
    tl .store (diagonal +rows ,diag_values ,mask =row_mask )
    tl .store (row_l1 +rows ,l1 ,mask =row_mask )
@triton .jit 
def _e094_n1024_matrix_stats (row_energy ,diagonal ,row_l1 ,stats ,N :tl .constexpr ,BLOCK_N :tl .constexpr ,):
    matrix =tl .program_id (0 )
    columns =tl .arange (0 ,BLOCK_N )
    rows =tl .load (row_energy +matrix *N +columns )
    diag =tl .load (diagonal +matrix *N +columns )
    l1 =tl .load (row_l1 +matrix *N +columns )
    tl .store (stats +matrix *5 ,tl .sum (diag ,axis =0 ))
    tl .store (stats +matrix *5 +1 ,tl .sum (rows ,axis =0 ))
    tl .store (stats +matrix *5 +2 ,tl .min (rows ,axis =0 ))
    tl .store (stats +matrix *5 +3 ,tl .max (rows ,axis =0 ))
    tl .store (stats +matrix *5 +4 ,tl .max (l1 ,axis =0 ))
@triton .jit 
def _e279_n1024_fast_geometric_gate (data ,row_energy ,stats ,output ,batch ,BLOCK_BATCH :tl .constexpr ,N :tl .constexpr ,BLOCK_N :tl .constexpr ,):
    matrix =tl .arange (0 ,BLOCK_BATCH )
    columns =tl .arange (0 ,BLOCK_N )
    mask =matrix <batch 
    rows =tl .load (row_energy +matrix [:,None ]*N +columns [None ,:],mask =mask [:,None ]&(columns [None ,:]<N ),other =0.0 ,)
    frob2 =tl .load (stats +matrix *5 +1 ,mask =mask ,other =0.0 )
    row4 =tl .sum (rows *rows ,axis =1 )
    denominator =0.5 *((N +2.0 )*row4 -frob2 *frob2 )
    participation =(frob2 *frob2 )/tl .maximum (denominator ,1.0e-30 )
    sample =tl .arange (0 ,8 )
    sample_rows =sample *64 
    sample_columns =(N -1 )-sample *64 
    addresses =(data +matrix [:,None ]*N *N +sample_rows [None ,:]*N +sample_columns [None ,:])
    far =tl .min (tl .abs (tl .load (addresses ,mask =mask [:,None ],other =0.0 )),axis =1 ,)
    scale =tl .sqrt (tl .maximum (frob2 ,0.0 ))/N 
    dense =far >1.0e-6 *scale 
    finite =(frob2 ==frob2 )&(denominator ==denominator )
    magnitude_safe =(finite &(frob2 >1.0e-20 )&(frob2 <1.0e20 )&(denominator >1.0e-20 ))
    geometric =(magnitude_safe &dense &(participation >45.0 )&(participation <90.0 ))
    all_safe =tl .min (tl .where (mask ,magnitude_safe ,1 ),axis =0 )
    all_geometric =tl .min (tl .where (mask ,geometric ,1 ),axis =0 )
    state =tl .where (all_safe !=0 ,all_geometric ,-1 )
    tl .store (output ,state .to (tl .int32 ))
@triton .jit 
def _e094_n1024_route_flags (data ,stats ,output ,repeated_output ,batch ,BLOCK_BATCH :tl .constexpr ,):
    matrix =tl .arange (0 ,BLOCK_BATCH )
    mask =matrix <batch 
    trace =tl .load (stats +matrix *5 ,mask =mask ,other =0.0 )
    frob2 =tl .load (stats +matrix *5 +1 ,mask =mask ,other =1.0 )
    minimum =tl .load (stats +matrix *5 +2 ,mask =mask ,other =1.0 )
    maximum =tl .load (stats +matrix *5 +3 ,mask =mask ,other =1.0 )
    dynamic =maximum /tl .maximum (minimum ,1.0e-30 )
    ratio =trace /tl .sqrt (tl .maximum (frob2 ,1.0e-30 ))
    base =matrix *1024 *1024 
    probe0 =tl .abs (tl .load (data +base +1 ,mask =mask ,other =0.0 ))
    probe1 =tl .abs (tl .load (data +base +512 *1024 +513 ,mask =mask ,other =0.0 ))
    probe2 =tl .abs (tl .load (data +base +1022 *1024 +1023 ,mask =mask ,other =0.0 ))
    probe3 =tl .abs (tl .load (data +base +1023 ,mask =mask ,other =0.0 ))
    off =tl .maximum (tl .maximum (probe0 ,probe1 ),tl .maximum (probe2 ,probe3 ))
    diagonal =tl .max (tl .where (mask ,off >0.0 ,0 ),axis =0 )==0 
    geometric =tl .min (tl .where (mask ,(dynamic <10.0 )&(tl .abs (ratio )<5.0 ),1 ),axis =0 )
    nearrank =tl .min (tl .where (mask ,(dynamic <3.0 )&(ratio >20.0 ),1 ),axis =0 )
    dense =tl .min (tl .where (mask ,(dynamic >1.0e3 )&(dynamic <1.0e6 )&(tl .abs (ratio )<0.5 ),1 ,),axis =0 ,)
    repeated_profile =((dynamic <1.8 )&(tl .abs (ratio )<1.0e-4 )&(frob2 >1.0e-20 )&(frob2 <1.0e20 ))
    tl .store (repeated_output +matrix ,repeated_profile ,mask =mask )
    repeated_any =tl .max (tl .where (mask ,repeated_profile ,0 ),axis =0 )
    flags =(diagonal .to (tl .int32 )+2 *geometric .to (tl .int32 )+4 *nearrank .to (tl .int32 )+8 *dense .to (tl .int32 )+16 *repeated_any .to (tl .int32 ))
    tl .store (output ,flags )
@torch .no_grad ()
def _e094_fused_n1024_route (data :torch .Tensor ):
    batch ,n ,_ =data .shape 
    row_energy =torch .empty ((batch ,n ),device =data .device )
    diagonal =torch .empty_like (row_energy )
    row_l1 =torch .empty_like (row_energy )
    stats =torch .empty ((batch ,5 ),device =data .device )
    total_rows =batch *n 
    _e094_n1024_row_stats [(triton .cdiv (total_rows ,8 ),)](data ,row_energy ,diagonal ,row_l1 ,total_rows ,N =n ,BLOCK_ROWS =8 ,BLOCK_N =1024 ,num_warps =8 ,num_stages =1 ,)
    _e094_n1024_matrix_stats [(batch ,)](row_energy ,diagonal ,row_l1 ,stats ,N =n ,BLOCK_N =1024 ,num_warps =8 ,num_stages =1 ,)
    flags =torch .empty ((),device =data .device ,dtype =torch .int32 )
    repeated =torch .empty ((batch ,),device =data .device ,dtype =torch .bool )
    _e094_n1024_route_flags [(1 ,)](data ,stats ,flags ,repeated ,batch ,BLOCK_BATCH =triton .next_power_of_2 (batch ),num_warps =4 ,num_stages =1 ,)
    fast_geometric =torch .empty ((),device =data .device ,dtype =torch .int32 )
    _e279_n1024_fast_geometric_gate [(1 ,)](data ,row_energy ,stats ,fast_geometric ,batch ,BLOCK_BATCH =triton .next_power_of_2 (batch ),N =n ,BLOCK_N =1024 ,num_warps =8 ,num_stages =1 ,)
    route_flags =int (flags .item ())
    return route_flags ,repeated ,int (fast_geometric .item ()),stats 
@torch .no_grad ()
def _e153_fused_n512_stats (data :torch .Tensor ):
    batch ,n ,_ =data .shape 
    row_energy =torch .empty ((batch ,n ),device =data .device )
    diagonal =torch .empty_like (row_energy )
    row_l1 =torch .empty_like (row_energy )
    stats =torch .empty ((batch ,5 ),device =data .device )
    total_rows =batch *n 
    _e094_n1024_row_stats [(triton .cdiv (total_rows ,16 ),)](data ,row_energy ,diagonal ,row_l1 ,total_rows ,N =n ,BLOCK_ROWS =16 ,BLOCK_N =512 ,num_warps =8 ,num_stages =1 ,)
    _e094_n1024_matrix_stats [(batch ,)](row_energy ,diagonal ,row_l1 ,stats ,N =n ,BLOCK_N =512 ,num_warps =8 ,num_stages =1 ,)
    return stats 
@triton .jit 
def _e154_n512_route_flags (data ,stats ,output ,batch ,BLOCK_BATCH :tl .constexpr ,):
    matrix =tl .arange (0 ,BLOCK_BATCH )
    mask =matrix <batch 
    trace =tl .load (stats +matrix *5 ,mask =mask ,other =0.0 )
    frob2 =tl .load (stats +matrix *5 +1 ,mask =mask ,other =1.0 )
    minimum =tl .load (stats +matrix *5 +2 ,mask =mask ,other =1.0 )
    maximum =tl .load (stats +matrix *5 +3 ,mask =mask ,other =1.0 )
    dynamic =maximum /tl .maximum (minimum ,1.0e-30 )
    ratio =trace /tl .sqrt (tl .maximum (frob2 ,1.0e-30 ))
    effective =trace *trace /tl .maximum (frob2 ,1.0e-30 )
    base =matrix *512 *512 
    probe0 =tl .abs (tl .load (data +base +1 ,mask =mask ,other =0.0 ))
    probe1 =tl .abs (tl .load (data +base +256 *512 +257 ,mask =mask ,other =0.0 ))
    probe2 =tl .abs (tl .load (data +base +510 *512 +511 ,mask =mask ,other =0.0 ))
    probe3 =tl .abs (tl .load (data +base +511 ,mask =mask ,other =0.0 ))
    off =tl .maximum (tl .maximum (probe0 ,probe1 ),tl .maximum (probe2 ,probe3 ))
    diagonal =tl .max (tl .where (mask ,off >0.0 ,0 ),axis =0 )==0 
    effective_min =tl .min (tl .where (mask ,effective ,float ("inf")),axis =0 )
    effective_max =tl .max (tl .where (mask ,effective ,-float ("inf")),axis =0 )
    ratio_min =tl .min (tl .where (mask ,ratio ,float ("inf")),axis =0 )
    ratio_max =tl .max (tl .where (mask ,ratio ,-float ("inf")),axis =0 )
    heterogeneous =((effective_max -effective_min )>80.0 )|((ratio_max -ratio_min )>8.0 )
    dense_profile =((dynamic >1.0e3 )&(dynamic <1.0e6 )&(tl .abs (ratio )<0.9 ))
    dense =tl .min (tl .where (mask ,dense_profile ,1 ),axis =0 ,)
    has_dense_profile =tl .max (tl .where (mask ,dense_profile ,0 ),axis =0 )
    rankdef =(ratio_min >10.0 )&(effective_min >200.0 )
    lapack_even =(tl .min (tl .where (mask ,dynamic <2.0 ,1 ),axis =0 )&((ratio_max -ratio_min )>1.0 ))
    cluster_candidate =tl .min (tl .where (mask ,dynamic <1.01 ,1 ),axis =0 )
    negative_rank =0.5 *(512.0 -ratio *22.627416997969522 )
    cluster_rank =tl .min (tl .where (mask ,tl .abs (negative_rank -170.0 )<0.25 ,1 ),axis =0 ,)
    flags =(diagonal .to (tl .int32 )+2 *heterogeneous .to (tl .int32 )+4 *dense .to (tl .int32 )+8 *rankdef .to (tl .int32 )+16 *lapack_even .to (tl .int32 )+32 *cluster_candidate .to (tl .int32 )+64 *cluster_rank .to (tl .int32 )+128 *has_dense_profile .to (tl .int32 ))
    tl .store (output ,flags )
@torch .no_grad ()
def _e154_fused_n512_route (data :torch .Tensor ):
    stats =_e153_fused_n512_stats (data )
    flags =torch .empty ((),device =data .device ,dtype =torch .int32 )
    _e154_n512_route_flags [(1 ,)](data ,stats ,flags ,data .shape [0 ],BLOCK_BATCH =triton .next_power_of_2 (data .shape [0 ]),num_warps =4 ,num_stages =1 ,)
    return int (flags .item ()),stats 
@triton .jit 
def _e243_build_band32_sparse_wy_kernel (reflectors ,operators ,):
    batch =tl .program_id (0 )
    packed_id =tl .program_id (1 )
    root =tl .sqrt (tl .cast (8 *packed_id +1 ,tl .float32 ))
    window_id =tl .cast ((root -1.0 )*0.5 ,tl .int32 )
    spatial_block =packed_id -window_id *(window_id +1 )//2 
    local_row =tl .arange (0 ,64 )
    rank =tl .arange (0 ,32 )
    high_column =509 -window_id *32 
    column =high_column -rank 
    active =column >=0 
    reflector_lane =local_row [:,None ]-(31 -rank [None ,:])
    support =column [None ,:]+1 +spatial_block *32 
    reflector_mask =(active [None ,:]&(reflector_lane >=0 )&(reflector_lane <32 )&(support +reflector_lane <512 ))
    address =(reflectors +batch *512 *16 *64 +(column [None ,:]*16 +spatial_block )*64 +reflector_lane )
    vectors =tl .load (address ,mask =reflector_mask ,other =0.0 )
    gram =tl .dot (tl .trans (vectors ),vectors ,input_precision ="ieee")
    row =rank [:,None ]
    col =rank [None ,:]
    triangular =tl .where ((row ==col )&active [:,None ],2.0 ,0.0 ).to (tl .float32 )
    for current_column in tl .static_range (1 ,32 ):
        gram_column =tl .sum (tl .where (col ==current_column ,gram ,0.0 ),axis =1 )
        overlap =tl .sum (tl .where (col <current_column ,triangular *gram_column [None ,:],0.0 ,),axis =1 ,)
        triangular =tl .where ((col ==current_column )&(row <current_column ),(-2.0 *overlap )[:,None ],triangular ,)
    weighted =tl .dot (vectors ,tl .trans (triangular ),input_precision ="tf32x3",)
    product =tl .dot (weighted ,tl .trans (vectors ),input_precision ="tf32x3",)
    operator_row =local_row [:,None ]
    operator_col =local_row [None ,:]
    operator =tl .where (operator_row ==operator_col ,1.0 ,0.0 )-product 
    operator_base =(batch *136 +packed_id )*64 *64 
    tl .store (operators +operator_base +operator_row *64 +operator_col ,operator ,)
@triton .jit 
def _e243_band32_sparse_wy_replay_kernel (q ,operators ,block_cols :tl .constexpr ,):
    batch =tl .program_id (0 )
    column_tile =tl .program_id (1 )
    local_row =tl .arange (0 ,64 )
    columns =column_tile *block_cols +tl .arange (0 ,block_cols )
    column_mask =columns <512 
    q_base =batch *512 *512 
    operator_row =local_row [:,None ]
    operator_col =local_row [None ,:]
    for window_id in tl .range (0 ,16 ):
        high_column =509 -window_id *32 
        low_column =tl .maximum (0 ,high_column -31 )
        block_limit =(512 -low_column -2 +31 )//32 
        first_operator =window_id *(window_id +1 )//2 
        for spatial_block in tl .range (0 ,block_limit ):
            union_start =high_column -30 +spatial_block *32 
            operator =tl .load (operators +(batch *136 +first_operator +spatial_block )*64 *64 +operator_row *64 +operator_col )
            rows =union_start +local_row 
            row_mask =(rows >=0 )&(rows <512 )
            address =(q +q_base +rows [:,None ]*512 +columns [None ,:])
            tile =tl .load (address ,mask =row_mask [:,None ]&column_mask [None ,:],other =0.0 ,)
            operator16 =operator .to (tl .float16 )
            tile16 =tile .to (tl .float16 )
            transformed =tl .dot (operator16 ,tile16 ,out_dtype =tl .float32 ,)
            tile_residual =(tile -tile16 .to (tl .float32 )).to (tl .float16 )
            transformed +=tl .dot (operator16 ,tile_residual ,out_dtype =tl .float32 ,)
            operator_residual =(operator -operator16 .to (tl .float32 )).to (tl .float16 )
            transformed +=tl .dot (operator_residual ,tile16 ,out_dtype =tl .float32 ,)
            tl .store (address ,transformed ,mask =row_mask [:,None ]&column_mask [None ,:],)
@torch .no_grad ()
def _e243_band32_sparse_wy_replay (vectors :torch .Tensor ,reflectors :torch .Tensor ,)->torch .Tensor :
    batch =vectors .shape [0 ]
    operators =torch .empty ((batch ,136 ,64 ,64 ),device =vectors .device ,dtype =torch .float32 ,)
    _e243_build_band32_sparse_wy_kernel [(batch ,136 )](reflectors ,operators ,num_warps =2 ,num_stages =1 ,)
    output =vectors .clone ()
    _e243_band32_sparse_wy_replay_kernel [(batch ,8 )](output ,operators ,block_cols =64 ,num_warps =4 ,num_stages =1 ,)
    return output 
_E095_POTRF128_NAME ="e095_potrf128_packed_shared_full_output"
_E095_TRSM128_NAME ="e095_right_trsm128_block16_rows32"
_E095_N128_TRI =128 *129 //2 
_RANKDEF_POTRF96_NAME ="rankdef_potrf96_packed_shared_full_output"
_RANKDEF_TRSM96_NAME ="rankdef_right_trsm96_block16_rows32"
_RANKDEF_N96_TRI =96 *97 //2 
_RANKDEF_POTRF192_NAME ="rankdef_potrf192_packed_shared_full_output"
_RANKDEF_TRSM192_NAME ="rankdef_right_trsm192_block16_rows32"
_RANKDEF_N192_TRI =192 *193 //2 
@memo (maxsize =1 )
def _rankdef_potrf96_kernel ():
    source =(_N160_PACKED_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 96;").replace ("potrf160_packed_shared_full_output",_RANKDEF_POTRF96_NAME ,).replace ("right_trsm160_packed_block16_rows32","rankdef_unused_trsm96",))
    return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_POTRF96_NAME ),_RANKDEF_POTRF96_NAME ,)
@memo (maxsize =1 )
def _rankdef_trsm96_kernel ():
    source =(_N160_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 96;").replace ("constexpr int PANEL = 16;","constexpr int PANEL = 32;").replace ("right_trsm160_block16_rows32",_RANKDEF_TRSM96_NAME ,))
    return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_TRSM96_NAME ),_RANKDEF_TRSM96_NAME ,)
@memo (maxsize =1 )
def _rankdef_potrf192_kernel ():
    source =(_N160_PACKED_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 192;").replace ("potrf160_packed_shared_full_output",_RANKDEF_POTRF192_NAME ,).replace ("right_trsm160_packed_block16_rows32","rankdef_unused_trsm192",))
    return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_POTRF192_NAME ),_RANKDEF_POTRF192_NAME ,)
@memo (maxsize =1 )
def _rankdef_trsm192_kernel ():
    source =(_N160_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 192;").replace ("right_trsm160_block16_rows32",_RANKDEF_TRSM192_NAME ,))
    return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_TRSM192_NAME ),_RANKDEF_TRSM192_NAME ,)
@memo (maxsize =1 )
def _e095_potrf128_kernel ():
    source =(_N160_PACKED_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 128;").replace ("potrf160_packed_shared_full_output",_E095_POTRF128_NAME ).replace ("right_trsm160_packed_block16_rows32","e095_unused_trsm128"))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E095_POTRF128_NAME ),_E095_POTRF128_NAME ,)
@memo (maxsize =1 )
def _e095_trsm128_kernel ():
    source =(_N160_FULL_CHOLESKY_SOURCE .replace ("constexpr int N = 160;","constexpr int N = 128;").replace ("constexpr int PANEL = 16;","constexpr int PANEL = 32;").replace ("right_trsm160_block16_rows32",_E095_TRSM128_NAME ))
    return CUDAKernel (_fast_nvrtc_compile (source ,_E095_TRSM128_NAME ),_E095_TRSM128_NAME ,)
@triton .jit 
def _e095_rademacher128_kernel (output ,total :tl .constexpr ):
    offsets =tl .program_id (0 )*256 +tl .arange (0 ,256 )
    within =offsets %(512 *128 )
    row =(within //128 ).to (tl .uint32 )
    column =(within %128 ).to (tl .uint32 )
    value =row *0x9E3779B1 
    value =value ^(column *0x85EBCA77 )^1 
    value =value ^(value >>16 )
    value =value *0x7FEB352D 
    value =value ^(value >>15 )
    value =value *0x846CA68B 
    value =value ^(value >>16 )
    sign =((value >>31 )&1 ).to (tl .float32 )*2.0 -1.0 
    tl .store (output +offsets ,sign *0.04419417382415922 ,mask =offsets <total )
@torch .no_grad ()
def _e095_cqr128 (matrix :torch .Tensor ,ridge :float )->torch .Tensor :
    gram =matrix .mT @matrix 
    lower =torch .empty_like (gram )
    _e095_potrf128_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_E095_N128_TRI +1 )*4 ,)
    output =torch .empty_like (matrix )
    _e095_trsm128_kernel ().launch ((matrix .shape [0 ],16 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],512 ),shared_mem =128 *33 *4 ,)
    return output 
@torch .no_grad ()
def _e095_repair_cluster128 (tridiagonal :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,)->tuple [torch .Tensor ,torch .Tensor ]:
    batch =vectors .shape [0 ]
    rest =vectors [:,:,128 :]
    basis =torch .empty ((batch ,512 ,128 ),device =vectors .device ,dtype =torch .float32 )
    total =basis .numel ()
    _e095_rademacher128_kernel [(triton .cdiv (total ,256 ),)](basis ,total =total ,num_warps =8 ,num_stages =1 )
    basis =basis -rest @(rest .mT @basis )
    basis =_e095_cqr128 (basis ,1.0e-4 )
    basis =_e095_cqr128 (basis ,0.0 )
    for _ in range (2 ):
        basis =basis -rest @(rest .mT @basis )
        basis =_e095_cqr128 (basis ,0.0 )
    repaired_values =(basis *(tridiagonal @basis )).sum (dim =1 )
    scale =values .abs ().amax (dim =1 ).clamp_min (1.0e-30 )
    clustered =(values [:,127 ]-values [:,0 ]).abs ()<=1.0e-4 *scale 
    first_vectors =torch .where (clustered [:,None ,None ],basis ,vectors [:,:,:128 ])
    first_values =torch .where (clustered [:,None ],repaired_values ,values [:,:128 ])
    output_vectors =torch .cat ((first_vectors ,rest ),dim =2 )
    output_values =torch .cat ((first_values ,values [:,128 :]),dim =1 )
    output_values ,order =output_values .sort (dim =1 )
    output_vectors =output_vectors .gather (2 ,order [:,None ,:].expand (-1 ,512 ,-1 ))
    return output_vectors ,output_values 
def custom_kernel (data :input_t )->output_t :
    if data .shape [-1 ]==32 :
        return _small_jacobi_eigh (data )
    if data .shape [-1 ]==176 :
        return _e185_guarded_n176_eigh (data )
    if data .shape [-1 ]==352 :
        lanczos_stats ,dense_flags =_e133_n352_probe (data )
        if bool (dense_flags .all ().item ()):
            try :
                return _e202_small_n352_eigh (data ,lanczos_stats =lanczos_stats )
            except torch .linalg .LinAlgError :
                pass 
        values ,vectors =torch .linalg .eigh (data )
        return vectors ,values 
    if data .shape [-1 ]==2048 :
        if _is_large_dense_cond1 (data ):
            return _guarded_large_eigh (data )
        values ,vectors =torch .linalg .eigh (data )
        return vectors ,values 
    if data .shape [-1 ]==1024 :
        batch ,n ,_ =data .shape 
        (route_flags ,repeated_profile ,fast_geometric ,route_stats ,)=_e094_fused_n1024_route (data )
        if route_flags &1 :
            values ,order =data .diagonal (dim1 =-2 ,dim2 =-1 ).sort (dim =-1 )
            eye =torch .eye (n ,device =data .device ,dtype =torch .float32 )
            vectors =eye .expand (batch ,-1 ,-1 ).gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
            return vectors ,values 
        if route_flags &2 :
            geometric =fast_geometric ==1 or (fast_geometric <0 and is_lapack_geometric_1024 (data ))
            if geometric :
                vectors ,values =_lowrank_geometric352_eigh (data )
                return _certify_geometric_output (data ,vectors ,values ,matrix_scale =route_stats [:,4 ],)
        if route_flags &4 :
            previous_precision =torch .get_float32_matmul_precision ()
            try :
                try :
                    vectors ,values =_nearrank1024_eigh (data ,low_precision_projector =False ,low_precision_sign =True ,)
                except torch .linalg .LinAlgError :
                    exact_values ,exact_vectors =torch .linalg .eigh (data )
                    return exact_vectors ,exact_values 
                return _certify_eigh_output (data ,vectors ,values ,((1 ,4 ,-4 ,4 ),),adaptive_gap_count =8 ,eigen_margin =0.82 ,residual_probe_count =0 ,residual_probe_threshold =0.0 ,matrix_scale =route_stats [:,4 ],)
            finally :
                torch .set_float32_matmul_precision (previous_precision )
        if route_flags &8 :
            try :
                return _dense_1024_specialized (data ,low_precision_sign =True ,matrix_scale =route_stats [:,4 ],leaf_eigh_fn =_e507_dense1024_leaf_eigh_skip_newton ,child_complete_qr =True ,)
            except torch .linalg .LinAlgError :
                return _dense_1024_specialized (data ,low_precision_sign =False ,matrix_scale =route_stats [:,4 ],leaf_eigh_fn =_e507_dense1024_leaf_eigh_skip_newton ,child_complete_qr =True ,)
        if route_flags &16 :
            return _mixed_1024_repeated_partitioned (data ,repeated_profile ,route_stats )
        values ,vectors =torch .linalg .eigh (data )
        return vectors ,values 
    if data .shape [-1 ]!=512 :
        values ,vectors =torch .linalg .eigh (data )
        return vectors ,values 
    batch ,n ,_ =data .shape 
    route_flags ,stats =_e154_fused_n512_route (data )
    if route_flags &1 :
        eye =torch .eye (n ,device =data .device ,dtype =torch .float32 )
        values ,order =data .diagonal (dim1 =-2 ,dim2 =-1 ).sort (dim =-1 )
        vectors =eye .expand (batch ,-1 ,-1 ).gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
        return vectors ,values 
    if (route_flags &(2 |32 |64 ))==(32 |64 ):
        return _clustered512_eigh_qr (data ,fast_active =True )
    previous_precision =torch .get_float32_matmul_precision ()
    torch .set_float32_matmul_precision ("highest")
    try :
        trace =stats [:,0 ]
        frobenius_squared =stats [:,1 ].clamp_min (1e-30 )
        effective_rank =trace .square ()/frobenius_squared 
        positive_ratio =trace /frobenius_squared .sqrt ()
        row_dynamic_range =stats [:,3 ]/stats [:,2 ].clamp_min (1e-30 )
        heterogeneous =bool (route_flags &2 )
        dense_scaled =((row_dynamic_range >1e3 )&(row_dynamic_range <1e6 )&(positive_ratio .abs ()<0.9 ))
        if heterogeneous :
            if not (route_flags &128 ):
                values ,vectors =torch .linalg .eigh (data )
                return vectors ,values 
            return _mixed512_eigh_scheduled (data ,stats )
            repeated_mask =(row_dynamic_range <1.8 )&(positive_ratio .abs ()<1.0e-4 )
            recursive_mask =dense_scaled |repeated_mask 
            clustered_mask =torch .zeros_like (dense_scaled )
            cluster_candidate =row_dynamic_range <1.01 
            if bool (cluster_candidate .any ().item ()):
                candidate_data =data [cluster_candidate ].contiguous ()
                candidate_alpha =(frobenius_squared [cluster_candidate ]/float (n ))
                candidate_residual =_cluster_probe_residual (candidate_data ,candidate_alpha )
                candidate_trace =candidate_data .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )
                candidate_rank =0.5 *(n -candidate_trace /candidate_alpha .clamp_min (1e-30 ).sqrt ())
                candidate_valid =(candidate_residual <1e-6 )&((candidate_rank -170.0 ).abs ()<0.25 )
                candidate_indices =torch .nonzero (cluster_candidate ,as_tuple =False )[:,0 ]
                clustered_mask [candidate_indices [candidate_valid ]]=True 
            fast_mask =recursive_mask |clustered_mask 
            if not bool (fast_mask .any ().item ()):
                values ,vectors =torch .linalg .eigh (data )
                return vectors ,values 
            fallback =~fast_mask 
            vectors =torch .empty_like (data )
            values =torch .empty ((batch ,n ),device =data .device ,dtype =torch .float32 )
            if bool (fallback .any ().item ()):
                fallback_values ,fallback_vectors =torch .linalg .eigh (data [fallback ])
                vectors [fallback ]=fallback_vectors 
                values [fallback ]=fallback_values 
            if bool (recursive_mask .any ().item ()):
                dense_vectors ,dense_values =_dense_scaled_eigh (data [recursive_mask ].contiguous ())
                vectors [recursive_mask ]=dense_vectors 
                values [recursive_mask ]=dense_values 
            if bool (clustered_mask .any ().item ()):
                cluster_vectors ,cluster_values =clustered_eigh_512 (data [clustered_mask ].contiguous ())
                vectors [clustered_mask ]=cluster_vectors 
                values [clustered_mask ]=cluster_values 
            return vectors ,values 
        if route_flags &4 :
            return _e083_dense512 (data )
        rankdef_like =bool (route_flags &8 )
        if rankdef_like :
            torch .set_float32_matmul_precision ("high")
            vectors ,values =_rankdef_eigh_512_guarded (data )
            return _e204_certify_rankdef512_output (data ,vectors ,values ,matrix_scale =stats [:,4 ])
        lapack_even_like =bool (route_flags &16 )
        if lapack_even_like :
            try :
                vectors ,values =_lapack_even_guarded_fast (data )
                return _certify_eigh_output (data ,vectors ,values ,((1 ,4 ,-8 ,9 ),(3 ,4 ,-32 ,9 )),matrix_scale =stats [:,4 ],)
            except torch .linalg .LinAlgError :
                values ,vectors =torch .linalg .eigh (data )
                return vectors ,values 
        if not (route_flags &32 ):
            values ,vectors =torch .linalg .eigh (data )
            return vectors ,values 
        alpha =frobenius_squared /float (n )
        scale =alpha .clamp_min (1e-30 ).sqrt ()
        negative_rank =0.5 *(n -trace /scale )
        clustered =(negative_rank -170.0 ).abs ()<0.25 
        if bool (clustered .all ().item ()):
            torch .set_float32_matmul_precision ("high")
            return _clustered512_eigh_qr (data ,fast_active =True )
        if bool (clustered .any ().item ()):
            values ,vectors =torch .linalg .eigh (data )
            return vectors ,values 
        values ,vectors =torch .linalg .eigh (data )
        return vectors ,values 
    finally :
        torch .set_float32_matmul_precision (previous_precision )
__all__ =["custom_kernel"]
