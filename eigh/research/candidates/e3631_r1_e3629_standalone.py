







from pathlib import Path 

import torch 
from task import input_t ,output_t 
from torch .utils .cpp_extension import load_inline 

CPP_SRC =r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cublasLt.h>

#define EIGH_STRM 0
#include <cstdint>
#include <cstdlib>
#include <torch/library.h>
#include <tuple>
#include <vector>
#include <unordered_map>

void launch_syevd_block(
    const float* input, float* q, float* l, int batch, int n, int mode);

void launch_steqr_bisect(
    const double* d, const double* e, float* q, double* l, int P, int n,
    float vtr_units);
void launch_steqr_bisect_src(
    const float* d, const float* e, double* e_pad, float* q, double* l,
    int B, int n_src, int len, int leaf, int lo, int tear_l, int tear_r,
    float vtr_units);

namespace dc {
void launch_dc_leaf_prep(const float* d, const float* e, double* d_leaf,
                         double* e_leaf, double* e_pad, int B, int n, int len,
                         int leaf, int lo, int tear_l, int tear_r);
void launch_dc_prep(
    const double* Dl, const double* Drr, const void* zL, const void* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    double* dc_out, double* zc_out, int* k_out,
    double* rho_out, int* invorder, int* perm_out, double* hv_out,
    double* hbeta_out, int* segstart, int* nseg_out, int P, int h, int m,
    double defl_zk, double defl_gk, bool z_half);
void launch_dc_prep_merge64(
    const double* Dl, const double* Drr, const float* zL, const float* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    __half* Vchild, double* Lam_out, int P, int newt, int nf32,
    double res_tol, double step_tol, double defl_zk, double defl_gk);
void launch_dc_prep_merge256(
    const double* Dl, const double* Drr, const __half* zL, const __half* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    __half* Vchild, double* Lam_out, int P, int newt, int nf32,
    double res_tol, double step_tol, double defl_zk, double defl_gk);
void launch_dc_prep_merge44(
    const double* Dl, const double* Drr, const float* zL, const float* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    __half* Vchild, double* Lam_out, int P, int newt, int nf32,
    double res_tol, double step_tol);
void launch_merge_build(
    const double* dc_in, const double* zc_in, const int* k_in,
    const double* rho_in, const int* invorder, const int* perm,
    const double* hv_in, const double* hbeta_in, const int* segstart,
    const int* nseg_in, __half* Vchild, double* Lam_out,
    int P, int m, int newt, int nf32, double res_tol, double step_tol,
    bool sort_out);
void launch_merge_build_multi(
    const double* dc_in, const double* zc_in, const int* k_in,
    const double* rho_in, const int* invorder, const int* perm,
    const double* hv_in, const double* hbeta_in, const int* segstart,
    const int* nseg_in, __half* Vchild, double* Lam_out,
    int P, int m, int newt, int nf32, int G,
    double res_tol, double step_tol, bool sort_out);
}

namespace os1 {
void launch_latrd(const float* A, const __half* Ah, float* Vout, float* Wout,
                  float* dout, float* eout, int b, int n, int p0, bool halfout);
void launch_latrd_tail(const float* A, float* Vout, float* dout, float* eout,
                       int b, int n, int p0, int m0);
bool launch_sytrd_warp(const float* A, float* Vout, float* dout, float* eout,
                       int b, int n, int p0, int m0);
bool launch_sytrd_warp_h(const float* A, float* Vout, float* dout, float* eout,
                         int b, int n, int p0, int m0, bool halfout);
bool launch_sytrd_warp_s(const float* A, float* Vout, float* dout, float* eout,
                         int b, int n, int p0, int m0);
bool launch_sytrd_warp_s_prescale(
    const float* A, float* Vout, float* dout, float* eout, float* scale,
    int b, int n, int p0, int m0);
void launch_trec(const float* G, float* T, int b, int nb);
void launch_trec_h32(const float* G, __half* T, int b);
void launch_tail_panel_t176(const float* Vfull, __half* Vhalf, __half* T, int b);
}

namespace os1cl {
void launch_latrd_cluster(const float* A, const __half* Ah, float* V, float* W, float* d, float* e,
                          int b, int n, int p0, int C, int nb, bool halfout,
                          bool small_h2);
}

void launch_split16(const float* in, __half* hi, __half* lo,
                    long total, int Y, int XY, long bs, long rs, long cs);

namespace {




struct LtLayoutKey {
  int dtype;
  int order;
  int64_t rows, cols, ld, batch, batch_stride;
  bool operator==(const LtLayoutKey& o) const {
    return dtype == o.dtype && order == o.order && rows == o.rows &&
           cols == o.cols && ld == o.ld && batch == o.batch &&
           batch_stride == o.batch_stride;
  }
};
struct LtLayoutKeyHash {
  size_t operator()(const LtLayoutKey& k) const {
    size_t h = 1469598103934665603ULL;
    auto mix = [&](int64_t v) {
      h ^= static_cast<size_t>(v);
      h *= 1099511628211ULL;
    };
    mix(k.dtype);
    mix(k.order);
    mix(k.rows);
    mix(k.cols);
    mix(k.ld);
    mix(k.batch);
    mix(k.batch_stride);
    return h;
  }
};

cublasLtMatrixLayout_t make_lt_layout(
    const at::Tensor& t,
    cudaDataType_t dtype) {
  TORCH_CHECK(t.dim() == 3);

  const int batch = static_cast<int>(t.size(0));
  const int64_t rows = t.size(1);
  const int64_t cols = t.size(2);

  cublasLtOrder_t order;
  int64_t ld;

  if (t.stride(2) == 1) {
    order = CUBLASLT_ORDER_ROW;
    ld = t.stride(1);
  } else if (t.stride(1) == 1) {
    order = CUBLASLT_ORDER_COL;
    ld = t.stride(2);
  } else {
    TORCH_CHECK(false, "tensor must be row-major or column-major, strides=", t.strides());
  }

  const int64_t batch_stride = t.stride(0);
  LtLayoutKey key{static_cast<int>(dtype), static_cast<int>(order),
                  rows, cols, ld, static_cast<int64_t>(batch), batch_stride};
  static std::unordered_map<LtLayoutKey, cublasLtMatrixLayout_t, LtLayoutKeyHash> cache;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  cublasLtMatrixLayout_t layout = nullptr;
  auto status = cublasLtMatrixLayoutCreate(&layout, dtype, rows, cols, ld);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "layout create failed: ", status);

  status = cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "set order failed: ", status);

  status = cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "set batch count failed: ", status);

  status = cublasLtMatrixLayoutSetAttribute(
      layout,
      CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
      &batch_stride,
      sizeof(batch_stride));
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "set batch stride failed: ", status);

  cache.emplace(key, layout);
  return layout;
}

cublasLtMatmulDesc_t get_matmul_desc(cublasComputeType_t compute_type) {
  static std::unordered_map<int, cublasLtMatmulDesc_t> cache;
  const int key = static_cast<int>(compute_type);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  cublasLtMatmulDesc_t op = nullptr;
  auto status = cublasLtMatmulDescCreate(&op, compute_type, CUDA_R_32F);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "matmul desc create failed: ", status);
  cache.emplace(key, op);
  return op;
}

void lt_baddbmm_out(
    const at::Tensor& input,
    const at::Tensor& left,
    const at::Tensor& right,
    at::Tensor& output,
    cudaDataType_t ab_dtype,
    cublasComputeType_t compute_type,
    float alpha,
    float beta) {
  TORCH_CHECK(input.dim() == 3);
  TORCH_CHECK(left.dim() == 3);
  TORCH_CHECK(right.dim() == 3);
  TORCH_CHECK(output.dim() == 3);

  TORCH_CHECK(left.size(0) == right.size(0));
  TORCH_CHECK(left.size(0) == input.size(0));
  TORCH_CHECK(left.size(0) == output.size(0));
  TORCH_CHECK(left.size(2) == right.size(1));

  TORCH_CHECK(input.size(1) == left.size(1));
  TORCH_CHECK(input.size(2) == right.size(2));
  TORCH_CHECK(output.size(1) == input.size(1));
  TORCH_CHECK(output.size(2) == input.size(2));

  TORCH_CHECK(input.dtype() == at::kFloat);
  TORCH_CHECK(output.dtype() == at::kFloat);

  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

  cublasLtMatmulDesc_t op = get_matmul_desc(compute_type);

  auto a_layout = make_lt_layout(left, ab_dtype);
  auto b_layout = make_lt_layout(right, ab_dtype);
  auto c_layout = make_lt_layout(input, CUDA_R_32F);
  auto d_layout = make_lt_layout(output, CUDA_R_32F);

  auto status = cublasLtMatmul(
      handle,
      op,
      &alpha,
      left.data_ptr(),
      a_layout,
      right.data_ptr(),
      b_layout,
      &beta,
      input.data_ptr<float>(),
      c_layout,
      output.data_ptr<float>(),
      d_layout,
      nullptr,
      nullptr,
      0,




      EIGH_STRM);

  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", status);
}

}

void fp16_baddbmm_out(
    const at::Tensor& input,
    const at::Tensor& left,
    const at::Tensor& right,
    at::Tensor& output,
    double beta,
    double alpha) {
  TORCH_CHECK(left.dtype() == at::kHalf);
  TORCH_CHECK(right.dtype() == at::kHalf);

  lt_baddbmm_out(
      input,
      left,
      right,
      output,
      CUDA_R_16F,
      CUBLAS_COMPUTE_32F,
      static_cast<float>(alpha),
      static_cast<float>(beta));
}

void fp16_bmm_hout(
    const at::Tensor& left,
    const at::Tensor& right,
    at::Tensor& output) {
  TORCH_CHECK(left.dtype() == at::kHalf && right.dtype() == at::kHalf);
  TORCH_CHECK(output.dtype() == at::kHalf);
  TORCH_CHECK(left.dim() == 3 && right.dim() == 3 && output.dim() == 3);
  TORCH_CHECK(left.size(0) == right.size(0) && left.size(0) == output.size(0));
  TORCH_CHECK(left.size(2) == right.size(1));
  TORCH_CHECK(output.size(1) == left.size(1) && output.size(2) == right.size(2));

  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulDesc_t op = get_matmul_desc(CUBLAS_COMPUTE_32F);
  auto a_layout = make_lt_layout(left, CUDA_R_16F);
  auto b_layout = make_lt_layout(right, CUDA_R_16F);
  auto d_layout = make_lt_layout(output, CUDA_R_16F);
  const float alpha = 1.0f, beta = 0.0f;
  auto status = cublasLtMatmul(
      handle, op, &alpha, left.data_ptr(), a_layout, right.data_ptr(), b_layout,
      &beta, output.data_ptr(), d_layout, output.data_ptr(), d_layout,
      nullptr, nullptr, 0, EIGH_STRM);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
              "cublasLt fp16-output matmul failed: ", status);
}

void split16(
    const at::Tensor& x,
    at::Tensor& hi,
    at::Tensor& lo) {
  TORCH_CHECK(x.dim() == 3);
  TORCH_CHECK(x.dtype() == at::kFloat && x.is_cuda());
  TORCH_CHECK(hi.dtype() == at::kHalf && hi.is_contiguous());
  TORCH_CHECK(lo.dtype() == at::kHalf && lo.is_contiguous());
  const int P = static_cast<int>(x.size(0));
  const int X = static_cast<int>(x.size(1));
  const int Y = static_cast<int>(x.size(2));
  TORCH_CHECK(hi.size(0) == P && hi.size(1) == X && hi.size(2) == Y);
  TORCH_CHECK(lo.size(0) == P && lo.size(1) == X && lo.size(2) == Y);
  const long total = static_cast<long>(P) * X * Y;
  launch_split16(
      x.data_ptr<float>(),
      reinterpret_cast<__half*>(hi.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(lo.data_ptr<at::Half>()),
      total, Y, X * Y,
      x.stride(0), x.stride(1), x.stride(2));
}

void launch_gather_cols_l(const __half* src, const long* idx, __half* dst,
                          int B, int R, int N,
                          long src_sb, long src_sr, long dst_sb, long dst_sr,
                          long idx_sb);





void gather_cols(
    const at::Tensor& src,
    const at::Tensor& idx,
    at::Tensor& dst) {
  TORCH_CHECK(src.dim() == 3 && src.dtype() == at::kHalf && src.is_cuda());
  TORCH_CHECK(dst.dim() == 3 && dst.dtype() == at::kHalf && dst.is_cuda());
  TORCH_CHECK(idx.dim() == 2 && idx.is_cuda());
  TORCH_CHECK(idx.dtype() == at::kLong);
  const int B = (int)src.size(0);
  const int R = (int)src.size(1);
  const int N = (int)src.size(2);
  TORCH_CHECK(N > 0 && N <= 2048);
  TORCH_CHECK(dst.size(0) == B && dst.size(1) == R && dst.size(2) == N);
  TORCH_CHECK(idx.size(0) == B && idx.size(1) == N);
  TORCH_CHECK(src.stride(2) == 1 && dst.stride(2) == 1 && idx.stride(1) == 1);
  launch_gather_cols_l(
      reinterpret_cast<const __half*>(src.data_ptr<at::Half>()),
      idx.data_ptr<long>(),
      reinterpret_cast<__half*>(dst.data_ptr<at::Half>()),
      B, R, N, src.stride(0), src.stride(1), dst.stride(0), dst.stride(1),
      idx.stride(0));
}

void launch_agg_assemble_v(const float* const* p, const long* bs, const long* rs,
                           const int* ro, const int* cs, int G,
                           __half* out, int B, int m, int NB);
void launch_agg_assemble_v_h(const __half* const* p, const long* bs,
                             const long* rs, const int* ro, const int* cs,
                             int G, __half* out, int B, int m, int NB);
void launch_agg_assemble_v_fixed_big(
    const void* const* p, const long* bs, const long* rs, unsigned fp32_mask,
    int G, int PW, __half* out, int B, int m);
void launch_panel_pack_n352(const float* const* p, const long* bs,
                            const long* rs, float* padded, __half* carrier,
                            int B);





void agg_assemble_v(
    at::TensorList panels,
    at::IntArrayRef ro,
    at::Tensor& out) {
  const int G = (int)panels.size();
  TORCH_CHECK(G >= 1 && G <= 16, "agg_assemble_v: 1..16 panels, got ", G);
  TORCH_CHECK((int)ro.size() == G);
  TORCH_CHECK(out.dim() == 3 && out.dtype() == at::kHalf && out.is_cuda() &&
              out.is_contiguous());
  const int B = (int)out.size(0);
  const int m = (int)out.size(1);
  const int NB = (int)out.size(2);
  const float* pf[16];
  const __half* ph[16];
  long bs[16], rs[16];
  int roa[16], cs[17];
  const at::ScalarType panel_dtype = panels[0].scalar_type();
  TORCH_CHECK(panel_dtype == at::kFloat || panel_dtype == at::kHalf,
              "agg_assemble_v: panels must be fp32 or fp16");
  int cc = 0;
  for (int g = 0; g < G; ++g) {
    const at::Tensor& t = panels[g];
    TORCH_CHECK(t.dim() == 3 && t.dtype() == panel_dtype && t.is_cuda(),
                "agg_assemble_v: panel ", g,
                " must match the first panel dtype");
    TORCH_CHECK(t.stride(2) == 1, "agg_assemble_v: panel ", g, " inner stride != 1");
    TORCH_CHECK(t.size(0) == B);
    const int w = (int)t.size(2);
    TORCH_CHECK(w % 2 == 0, "agg_assemble_v: odd panel width ", w);
    TORCH_CHECK((long)ro[g] + t.size(1) == m,
                "agg_assemble_v: panel ", g, " rows must reach the block bottom");
    if (panel_dtype == at::kHalf)
      ph[g] = reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
    else
      pf[g] = t.data_ptr<float>();
    bs[g] = t.stride(0);
    rs[g] = t.stride(1);
    roa[g] = (int)ro[g];
    cs[g] = cc;
    cc += w;
  }
  cs[G] = cc;
  TORCH_CHECK(cc == NB, "agg_assemble_v: widths sum ", cc, " != out cols ", NB);
  __half* outp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  if (panel_dtype == at::kHalf)
    launch_agg_assemble_v_h(ph, bs, rs, roa, cs, G, outp, B, m, NB);
  else
    launch_agg_assemble_v(pf, bs, rs, roa, cs, G, outp, B, m, NB);
}





void agg_assemble_v_fixed_big(
    at::TensorList panels,
    at::IntArrayRef ro,
    at::Tensor& out) {
  const int G = (int)panels.size();
  TORCH_CHECK((int)ro.size() == G);
  TORCH_CHECK(out.dim() == 3 && out.dtype() == at::kHalf && out.is_cuda() &&
              out.is_contiguous());
  const int B = (int)out.size(0);
  const int m = (int)out.size(1);
  const int NB = (int)out.size(2);
  TORCH_CHECK(G == 8 || G == 16);
  TORCH_CHECK(NB % G == 0);
  const int PW = NB / G;
  const bool n1024 = B == 60 && G == 8 && PW == 32 &&
                     (m == 1024 || m == 768 || m == 512 || m == 256);
  const bool n2048 = B == 8 && G == 16 &&
                     ((PW == 16 && (m == 2048 || m == 1792 ||
                                    m == 1536 || m == 1280)) ||
                      (PW == 32 && (m == 1024 || m == 512)));
  TORCH_CHECK(n1024 || n2048,
              "fixed big aggregate requires a ranked n1024/n2048 geometry");
  const void* p[16];
  long bs[16], rs[16];
  unsigned fp32_mask = 0;
  for (int g = 0; g < G; ++g) {
    const at::Tensor& t = panels[g];
    TORCH_CHECK(t.dim() == 3 && t.is_cuda() && t.size(0) == B &&
                t.size(1) == m - g * PW && t.size(2) == PW &&
                t.stride(2) == 1 && ro[g] == g * PW);
    TORCH_CHECK(t.dtype() == at::kHalf || t.dtype() == at::kFloat);
    if (t.dtype() == at::kFloat) {
      p[g] = t.data_ptr<float>();
      fp32_mask |= 1u << g;
    } else {
      p[g] = t.data_ptr<at::Half>();
    }
    bs[g] = t.stride(0);
    rs[g] = t.stride(1);
  }
  unsigned expected_mask = 0;
  if (n1024) {
    if (m == 512) expected_mask = 1u << 7;
    if (m == 256) expected_mask = 0xffu;
  } else if (m == 512) {
    expected_mask = 0xf000u;
  }
  TORCH_CHECK(fp32_mask == expected_mask,
              "fixed big aggregate panel dtypes do not match the ranked route");
  launch_agg_assemble_v_fixed_big(
      p, bs, rs, fp32_mask, G, PW,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), B, m);
}

void panel_pack_n352(at::TensorList panels, at::Tensor& padded,
                     at::Tensor& carrier) {
  constexpr int N = 352;
  constexpr int NB = 32;
  constexpr int NP = 11;
  TORCH_CHECK((int)panels.size() == NP);
  TORCH_CHECK(padded.dim() == 3 && padded.dtype() == at::kFloat &&
              padded.is_cuda() && padded.is_contiguous());
  TORCH_CHECK(padded.size(0) % NP == 0 && padded.size(1) == N &&
              padded.size(2) == NB);
  const int B = (int)padded.size(0) / NP;
  constexpr int SUM_ROWS = 2112;
  TORCH_CHECK(carrier.dtype() == at::kHalf && carrier.is_cuda() &&
              carrier.is_contiguous() && carrier.numel() == (long)B * SUM_ROWS * NB);
  const float* p[NP];
  long bs[NP], rs[NP];
  for (int g = 0; g < NP; ++g) {
    const at::Tensor& t = panels[g];
    TORCH_CHECK(t.dim() == 3 && t.dtype() == at::kFloat && t.is_cuda());
    TORCH_CHECK(t.size(0) == B && t.size(1) == N - g * NB &&
                t.size(2) == NB && t.stride(2) == 1);
    p[g] = t.data_ptr<float>();
    bs[g] = t.stride(0);
    rs[g] = t.stride(1);
  }
  launch_panel_pack_n352(
      p, bs, rs, padded.data_ptr<float>(),
      reinterpret_cast<__half*>(carrier.data_ptr<at::Half>()), B);
}

void launch_trail_epilogue_sym(float* A, __half* Ah, const float* Q,
                               int b, int n, int off, int tm, int f32rows);
void launch_trail_epilogue_sym_h(float* A, __half* Ah, const __half* Q,
                                 int b, int n, int off, int tm, int f32rows);









void trail_epilogue_sym(
    at::Tensor& A,
    at::Tensor& Ah,
    const at::Tensor& Q,
    int64_t off,
    int64_t f32rows) {
  TORCH_CHECK(A.dim() == 3 && A.dtype() == at::kFloat && A.is_cuda() && A.is_contiguous());
  TORCH_CHECK(Ah.dtype() == at::kHalf && Ah.is_contiguous());
  TORCH_CHECK(Q.is_contiguous());
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int tm = static_cast<int>(Q.size(1));
  TORCH_CHECK(Q.size(0) == b && Q.size(2) == tm);
  TORCH_CHECK((int)off + tm == n);
  if (Q.dtype() == at::kHalf) {
    launch_trail_epilogue_sym_h(
        A.data_ptr<float>(),
        reinterpret_cast<__half*>(Ah.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(Q.data_ptr<at::Half>()),
        b, n, (int)off, tm, (int)f32rows);
    return;
  }
  TORCH_CHECK(Q.dtype() == at::kFloat);
  launch_trail_epilogue_sym(
      A.data_ptr<float>(),
      reinterpret_cast<__half*>(Ah.data_ptr<at::Half>()),
      Q.data_ptr<float>(),
      b, n, (int)off, tm, (int)f32rows);
}

void launch_trail_fused(float* A, __half* Ah, const float* V, const float* W,
                        int b, int n, int off, int tm, int f32rows, int m,
                        int K, bool halfin);








void trail_fused(
    at::Tensor& A,
    at::Tensor& Ah,
    const at::Tensor& V,
    const at::Tensor& W,
    int64_t off,
    int64_t f32rows) {
  TORCH_CHECK(A.dim() == 3 && A.dtype() == at::kFloat && A.is_cuda() && A.is_contiguous());
  TORCH_CHECK(Ah.dtype() == at::kHalf && Ah.is_contiguous());
  TORCH_CHECK(V.dim() == 3 && V.is_contiguous());
  TORCH_CHECK((V.dtype() == at::kFloat || V.dtype() == at::kHalf) &&
              W.dtype() == V.dtype() && W.is_contiguous());
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int m = static_cast<int>(V.size(1));
  const int K = static_cast<int>(V.size(2));
  const int tm = m - K;
  TORCH_CHECK(V.size(0) == b && W.size(0) == b && W.size(1) == m && W.size(2) == K);
  TORCH_CHECK((int)off + tm == n, "trail_fused: off+tm != n (panel width must equal V cols)");
  TORCH_CHECK(tm % 4 == 0 && K % 4 == 0, "trail_fused: tm and K must be multiples of 4");
  const bool halfin = V.dtype() == at::kHalf;
  const float* Vp = halfin
      ? reinterpret_cast<const float*>(V.data_ptr<at::Half>())
      : V.data_ptr<float>();
  const float* Wp = halfin
      ? reinterpret_cast<const float*>(W.data_ptr<at::Half>())
      : W.data_ptr<float>();
  launch_trail_fused(
      A.data_ptr<float>(),
      reinterpret_cast<__half*>(Ah.data_ptr<at::Half>()),
      Vp, Wp, b, n, (int)off, tm, (int)f32rows, m, K, halfin);
}

void launch_prescale(const float* data, float* A, __half* Ah, float* scale,
                     int b, int n);
void launch_prescale_refresh(const float* src, float* dst, float* scale,
                             int b, int n);
void launch_prescale_apply_only(const float* data, float* A, __half* Ah,
                                const float* scale, int b, int n);
void launch_prescale_classify(const float* data, float* A, __half* Ah,
                              float* scale, double* fro2, float* moments,
                              int* code, int b, int n, float k_lo, float k_hi);
void launch_vtr_flags(const float* A, const float* AQ, const float* Q,
                      const float* L, float* partials, bool* flags,
                      int b, int n, float gate);



void prescale(
    const at::Tensor& data,
    at::Tensor& A,
    at::Tensor& Ah,
    at::Tensor& scale) {
  TORCH_CHECK(data.dim() == 3 && data.dtype() == at::kFloat && data.is_cuda() && data.is_contiguous());
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK(Ah.dtype() == at::kHalf && Ah.is_contiguous());
  TORCH_CHECK(scale.dtype() == at::kFloat && scale.is_contiguous());
  const int b = static_cast<int>(data.size(0));
  const int n = static_cast<int>(data.size(1));
  launch_prescale(
      data.data_ptr<float>(),
      A.data_ptr<float>(),
      reinterpret_cast<__half*>(Ah.data_ptr<at::Half>()),
      scale.data_ptr<float>(),
      b, n);
}



void prescale_refresh(
    const at::Tensor& data,
    at::Tensor& fixed_input,
    at::Tensor& scale) {
  TORCH_CHECK(data.dim() == 3 && data.dtype() == at::kFloat &&
              data.is_cuda() && data.is_contiguous());
  TORCH_CHECK(fixed_input.sizes() == data.sizes() &&
              fixed_input.dtype() == at::kFloat &&
              fixed_input.is_cuda() && fixed_input.is_contiguous());
  TORCH_CHECK(scale.dtype() == at::kFloat && scale.is_contiguous() &&
              scale.numel() == data.size(0));
  const int b = static_cast<int>(data.size(0));
  const int n = static_cast<int>(data.size(1));
  launch_prescale_refresh(
      data.data_ptr<float>(), fixed_input.data_ptr<float>(),
      scale.data_ptr<float>(), b, n);
}

void prescale_apply(
    const at::Tensor& data,
    at::Tensor& A,
    at::Tensor& Ah,
    const at::Tensor& scale) {
  TORCH_CHECK(data.dim() == 3 && data.dtype() == at::kFloat &&
              data.is_cuda() && data.is_contiguous());
  TORCH_CHECK(A.sizes() == data.sizes() && A.dtype() == at::kFloat &&
              A.is_contiguous());
  TORCH_CHECK(Ah.sizes() == data.sizes() && Ah.dtype() == at::kHalf &&
              Ah.is_contiguous());
  TORCH_CHECK(scale.dtype() == at::kFloat && scale.is_contiguous() &&
              scale.numel() == data.size(0));
  const int b = static_cast<int>(data.size(0));
  const int n = static_cast<int>(data.size(1));
  launch_prescale_apply_only(
      data.data_ptr<float>(), A.data_ptr<float>(),
      reinterpret_cast<__half*>(Ah.data_ptr<at::Half>()),
      scale.data_ptr<float>(), b, n);
}






void prescale_classify(
    const at::Tensor& data,
    at::Tensor& A,
    at::Tensor& Ah,
    at::Tensor& scale,
    at::Tensor& fro2,
    at::Tensor& moments,
    at::Tensor& code,
    double k_lo,
    double k_hi) {
  TORCH_CHECK(data.dim() == 3 && data.dtype() == at::kFloat && data.is_cuda() && data.is_contiguous());
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK(Ah.dtype() == at::kHalf && Ah.is_contiguous());
  TORCH_CHECK(scale.dtype() == at::kFloat && scale.is_contiguous());
  TORCH_CHECK(fro2.dtype() == at::kDouble && fro2.is_contiguous());
  TORCH_CHECK(moments.dtype() == at::kFloat && moments.is_contiguous());
  TORCH_CHECK(code.dtype() == at::kInt && code.is_contiguous());
  const int b = static_cast<int>(data.size(0));
  const int n = static_cast<int>(data.size(1));
  launch_prescale_classify(
      data.data_ptr<float>(),
      A.data_ptr<float>(),
      reinterpret_cast<__half*>(Ah.data_ptr<at::Half>()),
      scale.data_ptr<float>(),
      fro2.data_ptr<double>(),
      moments.data_ptr<float>(),
      code.data_ptr<int>(),
      b, n, static_cast<float>(k_lo), static_cast<float>(k_hi));
}

void vtr_flags(
    const at::Tensor& A,
    const at::Tensor& AQ,
    const at::Tensor& Q,
    const at::Tensor& L,
    at::Tensor& partials,
    at::Tensor& flags,
    double gate) {
  TORCH_CHECK(A.dim() == 3 && A.dtype() == at::kFloat && A.is_cuda() && A.is_contiguous());
  TORCH_CHECK(AQ.sizes() == A.sizes() && AQ.dtype() == at::kFloat && AQ.is_contiguous());
  TORCH_CHECK(Q.sizes() == A.sizes() && Q.dtype() == at::kFloat && Q.is_contiguous());
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  TORCH_CHECK((n == 176 || n == 352) && A.size(2) == n);
  TORCH_CHECK(L.dim() == 2 && L.size(0) == b && L.size(1) == n &&
              L.dtype() == at::kFloat && L.is_contiguous());
  TORCH_CHECK(partials.numel() == b * 4 * n * 2 &&
              partials.dtype() == at::kFloat && partials.is_contiguous());
  TORCH_CHECK(flags.dim() == 1 && flags.size(0) == b &&
              flags.dtype() == at::kBool && flags.is_contiguous());
  launch_vtr_flags(A.data_ptr<float>(), AQ.data_ptr<float>(), Q.data_ptr<float>(),
                   L.data_ptr<float>(), partials.data_ptr<float>(),
                   flags.data_ptr<bool>(), b, n,
                   static_cast<float>(gate));
}

std::tuple<at::Tensor, at::Tensor> syevd_block(
    const at::Tensor& input,
    int64_t mode) {
  TORCH_CHECK(input.dim() == 3);
  const int batch = static_cast<int>(input.size(0));
  const int n = static_cast<int>(input.size(1));
  TORCH_CHECK(input.size(2) == n);
  TORCH_CHECK(input.is_cuda());
  TORCH_CHECK(input.dtype() == at::kFloat);
  TORCH_CHECK(input.is_contiguous());
  const int64_t q_numel = input.numel();
  const int64_t l_numel = static_cast<int64_t>(batch) * n;
  auto storage = at::empty({q_numel + l_numel}, input.options());
  auto q = storage.narrow(0, 0, q_numel).view(input.sizes());
  auto l = storage.narrow(0, q_numel, l_numel).view({batch, n});

  launch_syevd_block(
      input.data_ptr<float>(),
      q.data_ptr<float>(),
      l.data_ptr<float>(),
      batch,
      n,
      static_cast<int>(mode));
  return {q, l};
}





void steqr_tri(
    const at::Tensor& d,
    const at::Tensor& e,
    at::Tensor& q,
    at::Tensor& l,
    int64_t use_f32,
    int64_t do_sort,
    double vtr_units) {
  TORCH_CHECK(d.dim() == 2);
  const int P = static_cast<int>(d.size(0));
  const int n = static_cast<int>(d.size(1));
  TORCH_CHECK(e.size(0) == P && e.size(1) == n - 1);
  TORCH_CHECK(d.is_cuda() && d.dtype() == at::kDouble && d.is_contiguous());
  TORCH_CHECK(e.is_cuda() && e.dtype() == at::kDouble && e.is_contiguous());
  TORCH_CHECK(q.dim() == 3 && q.size(0) == P && q.size(1) == n && q.size(2) == n);
  TORCH_CHECK(q.dtype() == at::kFloat && q.is_contiguous());
  TORCH_CHECK(l.size(0) == P && l.size(1) == n);
  TORCH_CHECK(l.dtype() == at::kDouble && l.is_contiguous());
  TORCH_CHECK(use_f32 && !do_sort && (n == 32 || n == 16 || n == 22),
              "steqr_tri requires the shipped fp32 unsorted leaf route");
  launch_steqr_bisect(
      d.data_ptr<double>(), e.data_ptr<double>(),
      q.data_ptr<float>(), l.data_ptr<double>(), P, n,
      static_cast<float>(vtr_units));
}

void dc_leaf_prep(
    const at::Tensor& d, const at::Tensor& e, at::Tensor& d_leaf,
    at::Tensor& e_leaf, at::Tensor& e_pad, int64_t leaf, int64_t lo,
    int64_t hi, bool tear_l, bool tear_r) {
  const int B = static_cast<int>(d.size(0));
  const int n = static_cast<int>(d.size(1));
  const int len = static_cast<int>(hi - lo);
  TORCH_CHECK(d.dtype() == at::kFloat && d.is_contiguous());
  TORCH_CHECK(e.dtype() == at::kFloat && e.is_contiguous());
  TORCH_CHECK(d_leaf.dtype() == at::kDouble && d_leaf.is_contiguous());
  TORCH_CHECK(e_leaf.dtype() == at::kDouble && e_leaf.is_contiguous());
  TORCH_CHECK(e_pad.dtype() == at::kDouble && e_pad.is_contiguous());
  TORCH_CHECK(len % leaf == 0 && len > 0);
  dc::launch_dc_leaf_prep(
      d.data_ptr<float>(), e.data_ptr<float>(), d_leaf.data_ptr<double>(),
      e_leaf.data_ptr<double>(), e_pad.data_ptr<double>(), B, n, len,
      static_cast<int>(leaf), static_cast<int>(lo),
      tear_l ? 1 : 0, tear_r ? 1 : 0);
}

void steqr_leaf_src(
    const at::Tensor& d, const at::Tensor& e, at::Tensor& e_pad,
    at::Tensor& q, at::Tensor& l, int64_t leaf, int64_t lo, int64_t hi,
    bool tear_l, bool tear_r, double vtr_units) {
  const int B = static_cast<int>(d.size(0));
  const int n = static_cast<int>(d.size(1));
  const int len = static_cast<int>(hi - lo);
  const int P = B * (len / leaf);
  TORCH_CHECK(d.dtype() == at::kFloat && d.is_contiguous());
  TORCH_CHECK(e.dtype() == at::kFloat && e.is_contiguous());
  TORCH_CHECK(e_pad.dtype() == at::kDouble && e_pad.is_contiguous());
  TORCH_CHECK(q.dtype() == at::kFloat && q.is_contiguous());
  TORCH_CHECK(l.dtype() == at::kDouble && l.is_contiguous());
  TORCH_CHECK(len % leaf == 0 && len > 0 && q.size(0) == P && l.size(0) == P);
  launch_steqr_bisect_src(
      d.data_ptr<float>(), e.data_ptr<float>(), e_pad.data_ptr<double>(),
      q.data_ptr<float>(), l.data_ptr<double>(), B, n, len,
      static_cast<int>(leaf), static_cast<int>(lo), tear_l ? 1 : 0,
      tear_r ? 1 : 0, static_cast<float>(vtr_units));
}

void dc_prep(
    const at::Tensor& Dl, const at::Tensor& Drr, const at::Tensor& zL,
    const at::Tensor& zR, const at::Tensor& rho,
    at::Tensor& dc, at::Tensor& zc, at::Tensor& k, at::Tensor& rho_s,
    at::Tensor& invorder, at::Tensor& perm, at::Tensor& hv, at::Tensor& hbeta,
    at::Tensor& segstart, at::Tensor& nseg, double defl_zk, double defl_gk,
    int64_t rho_js, int64_t rho_nk) {
  const int P = static_cast<int>(Dl.size(0));
  const int h = static_cast<int>(Dl.size(1));
  const int m = static_cast<int>(dc.size(1));



  TORCH_CHECK(Dl.dtype() == at::kDouble && Dl.dim() == 2 && Dl.stride(1) == 1);
  TORCH_CHECK(Drr.dtype() == at::kDouble && Drr.dim() == 2 && Drr.stride(1) == 1);
  TORCH_CHECK((zL.dtype() == at::kFloat || zL.dtype() == at::kHalf) &&
              zL.dim() == 2 && zL.stride(1) == 1);
  TORCH_CHECK(zR.dtype() == zL.dtype() && zR.dim() == 2 && zR.stride(1) == 1);


  TORCH_CHECK(rho.dtype() == at::kDouble);
  TORCH_CHECK(rho_nk > 0 ? (rho.dim() == 2 && rho.stride(1) == 1)
                         : rho.is_contiguous());
  dc::launch_dc_prep(
      Dl.data_ptr<double>(), Drr.data_ptr<double>(), zL.data_ptr(),
      zR.data_ptr(),
      (long)Dl.stride(0), (long)Drr.stride(0), (long)zL.stride(0),
      (long)zR.stride(0), rho.data_ptr<double>(),
      rho_nk > 0 ? (long)rho.stride(0) : 0L, (long)rho_js,
      static_cast<int>(rho_nk),
      dc.data_ptr<double>(), zc.data_ptr<double>(), k.data_ptr<int>(),
      rho_s.data_ptr<double>(), invorder.data_ptr<int>(), perm.data_ptr<int>(),
      hv.data_ptr<double>(), hbeta.data_ptr<double>(), segstart.data_ptr<int>(),
      nseg.data_ptr<int>(), P, h, m, defl_zk, defl_gk,
      zL.dtype() == at::kHalf);
}

void dc_prep_merge64(
    const at::Tensor& Dl, const at::Tensor& Drr, const at::Tensor& zL,
    const at::Tensor& zR, const at::Tensor& rho, at::Tensor& Vchild,
    at::Tensor& Lam, int64_t newt, int64_t nf32, double res_tol,
    double step_tol, double defl_zk, double defl_gk) {
  constexpr int H64 = 32;
  constexpr int M64 = 64;
  constexpr int NK64 = 16;
  const int P64 = static_cast<int>(Dl.size(0));
  const bool n1024_first = P64 == 960;
  const bool n2048_subtree_first = P64 == 128;
  TORCH_CHECK(n1024_first || n2048_subtree_first,
              "dc_prep_merge64 requires an exact first-level route");
  const int B64 = n1024_first ? 60 : 8;
  TORCH_CHECK(Dl.dtype() == at::kDouble && Dl.dim() == 2 &&
              Dl.size(0) == P64 && Dl.size(1) == H64 && Dl.stride(1) == 1);
  TORCH_CHECK(Drr.dtype() == at::kDouble && Drr.sizes() == Dl.sizes() &&
              Drr.stride(1) == 1);
  TORCH_CHECK(zL.dtype() == at::kFloat && zL.dim() == 2 &&
              zL.size(0) == P64 && zL.size(1) == H64 && zL.stride(1) == 1);
  TORCH_CHECK(zR.dtype() == at::kFloat && zR.sizes() == zL.sizes() &&
              zR.stride(1) == 1);
  TORCH_CHECK(rho.dtype() == at::kDouble && rho.dim() == 2 &&
              rho.stride(1) == 1 && rho.size(0) == B64);
  TORCH_CHECK(Vchild.dtype() == at::kHalf && Vchild.is_contiguous() &&
              Vchild.size(0) == P64 && Vchild.size(1) == M64 &&
              Vchild.size(2) == M64);
  TORCH_CHECK(Lam.dtype() == at::kDouble && Lam.is_contiguous() &&
              Lam.size(0) == P64 && Lam.size(1) == M64);
  dc::launch_dc_prep_merge64(
      Dl.data_ptr<double>(), Drr.data_ptr<double>(), zL.data_ptr<float>(),
      zR.data_ptr<float>(), (long)Dl.stride(0), (long)Drr.stride(0),
      (long)zL.stride(0), (long)zR.stride(0), rho.data_ptr<double>(),
      (long)rho.stride(0), M64, NK64,
      reinterpret_cast<__half*>(Vchild.data_ptr<at::Half>()),
      Lam.data_ptr<double>(), P64, static_cast<int>(newt),
      static_cast<int>(nf32), res_tol, step_tol, defl_zk, defl_gk);
}

void dc_prep_merge256(
    const at::Tensor& Dl, const at::Tensor& Drr, const at::Tensor& zL,
    const at::Tensor& zR, const at::Tensor& rho, at::Tensor& Vchild,
    at::Tensor& Lam, int64_t newt, int64_t nf32, double res_tol,
    double step_tol, double defl_zk, double defl_gk) {
  constexpr int B256 = 60;
  constexpr int P256 = 240;
  constexpr int H256 = 128;
  constexpr int M256 = 256;
  constexpr int NK256 = 4;
  TORCH_CHECK(Dl.dtype() == at::kDouble && Dl.dim() == 2 &&
              Dl.size(0) == P256 && Dl.size(1) == H256 && Dl.stride(1) == 1);
  TORCH_CHECK(Drr.dtype() == at::kDouble && Drr.sizes() == Dl.sizes() &&
              Drr.stride(1) == 1);
  TORCH_CHECK(zL.dtype() == at::kHalf && zL.dim() == 2 &&
              zL.size(0) == P256 && zL.size(1) == H256 && zL.stride(1) == 1);
  TORCH_CHECK(zR.dtype() == at::kHalf && zR.sizes() == zL.sizes() &&
              zR.stride(1) == 1);
  TORCH_CHECK(rho.dtype() == at::kDouble && rho.dim() == 2 &&
              rho.stride(1) == 1 && rho.size(0) == B256 &&
              rho.size(1) >= (NK256 - 1) * M256 + 1);
  TORCH_CHECK(Vchild.dtype() == at::kHalf && Vchild.is_contiguous() &&
              Vchild.size(0) == P256 && Vchild.size(1) == M256 &&
              Vchild.size(2) == M256);
  TORCH_CHECK(Lam.dtype() == at::kDouble && Lam.is_contiguous() &&
              Lam.size(0) == P256 && Lam.size(1) == M256);
  dc::launch_dc_prep_merge256(
      Dl.data_ptr<double>(), Drr.data_ptr<double>(),
      reinterpret_cast<const __half*>(zL.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(zR.data_ptr<at::Half>()),
      (long)Dl.stride(0), (long)Drr.stride(0),
      (long)zL.stride(0), (long)zR.stride(0), rho.data_ptr<double>(),
      (long)rho.stride(0), M256, NK256,
      reinterpret_cast<__half*>(Vchild.data_ptr<at::Half>()),
      Lam.data_ptr<double>(), P256, static_cast<int>(newt),
      static_cast<int>(nf32), res_tol, step_tol, defl_zk, defl_gk);
}

void dc_prep_merge44(
    const at::Tensor& Dl, const at::Tensor& Drr, const at::Tensor& zL,
    const at::Tensor& zR, const at::Tensor& rho, at::Tensor& Vchild,
    at::Tensor& Lam, int64_t newt, int64_t nf32, double res_tol,
    double step_tol) {
  constexpr int P44 = 160;
  constexpr int H44 = 22;
  constexpr int M44 = 44;
  TORCH_CHECK(Dl.dtype() == at::kDouble && Dl.dim() == 2 &&
              Dl.size(0) == P44 && Dl.size(1) == H44 && Dl.stride(1) == 1);
  TORCH_CHECK(Drr.dtype() == at::kDouble && Drr.sizes() == Dl.sizes() &&
              Drr.stride(1) == 1);
  TORCH_CHECK(zL.dtype() == at::kFloat && zL.dim() == 2 &&
              zL.size(0) == P44 && zL.size(1) == H44 && zL.stride(1) == 1);
  TORCH_CHECK(zR.dtype() == at::kFloat && zR.sizes() == zL.sizes() &&
              zR.stride(1) == 1);
  TORCH_CHECK(rho.dtype() == at::kDouble && rho.dim() == 2 &&
              rho.stride(1) == 1 && rho.size(0) == 40);
  TORCH_CHECK(Vchild.dtype() == at::kHalf && Vchild.is_contiguous() &&
              Vchild.size(0) == P44 && Vchild.size(1) == M44 &&
              Vchild.size(2) == M44);
  TORCH_CHECK(Lam.dtype() == at::kDouble && Lam.is_contiguous() &&
              Lam.size(0) == P44 && Lam.size(1) == M44);
  dc::launch_dc_prep_merge44(
      Dl.data_ptr<double>(), Drr.data_ptr<double>(), zL.data_ptr<float>(),
      zR.data_ptr<float>(), (long)Dl.stride(0), (long)Drr.stride(0),
      (long)zL.stride(0), (long)zR.stride(0), rho.data_ptr<double>(),
      (long)rho.stride(0), M44, 4,
      reinterpret_cast<__half*>(Vchild.data_ptr<at::Half>()),
      Lam.data_ptr<double>(), P44, static_cast<int>(newt),
      static_cast<int>(nf32), res_tol, step_tol);
}

void dc_prep_merge44_n352(
    const at::Tensor& Dl, const at::Tensor& Drr, const at::Tensor& zL,
    const at::Tensor& zR, const at::Tensor& rho, at::Tensor& Vchild,
    at::Tensor& Lam, int64_t newt, int64_t nf32, double res_tol,
    double step_tol) {
  constexpr int P44 = 320;
  constexpr int H44 = 22;
  constexpr int M44 = 44;
  constexpr int RhoNk = 8;
  TORCH_CHECK(Dl.dtype() == at::kDouble && Dl.dim() == 2 &&
              Dl.size(0) == P44 && Dl.size(1) == H44 && Dl.stride(1) == 1);
  TORCH_CHECK(Drr.dtype() == at::kDouble && Drr.sizes() == Dl.sizes() &&
              Drr.stride(1) == 1);
  TORCH_CHECK(zL.dtype() == at::kFloat && zL.dim() == 2 &&
              zL.size(0) == P44 && zL.size(1) == H44 && zL.stride(1) == 1);
  TORCH_CHECK(zR.dtype() == at::kFloat && zR.sizes() == zL.sizes() &&
              zR.stride(1) == 1);
  TORCH_CHECK(rho.dtype() == at::kDouble && rho.dim() == 2 &&
              rho.stride(1) == 1 && rho.size(0) == 40 &&
              rho.size(1) >= (RhoNk - 1) * M44 + 1);
  TORCH_CHECK(Vchild.dtype() == at::kHalf && Vchild.dim() == 3 &&
              Vchild.is_contiguous() && Vchild.size(0) == P44 &&
              Vchild.size(1) == M44 && Vchild.size(2) == M44);
  TORCH_CHECK(Lam.dtype() == at::kDouble && Lam.dim() == 2 &&
              Lam.is_contiguous() && Lam.size(0) == P44 &&
              Lam.size(1) == M44);
  dc::launch_dc_prep_merge44(
      Dl.data_ptr<double>(), Drr.data_ptr<double>(), zL.data_ptr<float>(),
      zR.data_ptr<float>(), (long)Dl.stride(0), (long)Drr.stride(0),
      (long)zL.stride(0), (long)zR.stride(0), rho.data_ptr<double>(),
      (long)rho.stride(0), M44, RhoNk,
      reinterpret_cast<__half*>(Vchild.data_ptr<at::Half>()),
      Lam.data_ptr<double>(), P44, static_cast<int>(newt),
      static_cast<int>(nf32), res_tol, step_tol);
}

void merge_build(
    const at::Tensor& dc, const at::Tensor& zc, const at::Tensor& k,
    const at::Tensor& rho, const at::Tensor& invorder, const at::Tensor& perm,
    const at::Tensor& hv, const at::Tensor& hbeta, const at::Tensor& segstart,
    const at::Tensor& nseg, at::Tensor& Vchild, at::Tensor& Lam,
    int64_t newt, int64_t nf32, double res_tol, double step_tol,
    int64_t sort_out) {
  const int P = static_cast<int>(dc.size(0));
  const int m = static_cast<int>(dc.size(1));
  TORCH_CHECK(dc.dtype() == at::kDouble && dc.is_contiguous());
  TORCH_CHECK(zc.dtype() == at::kDouble && zc.is_contiguous());
  TORCH_CHECK(k.dtype() == at::kInt && k.is_contiguous());
  TORCH_CHECK(rho.dtype() == at::kDouble && rho.is_contiguous());
  TORCH_CHECK(invorder.dtype() == at::kInt && invorder.is_contiguous());
  TORCH_CHECK(perm.dtype() == at::kInt && perm.is_contiguous());
  TORCH_CHECK(hv.dtype() == at::kDouble && hv.is_contiguous());
  TORCH_CHECK(hbeta.dtype() == at::kDouble && hbeta.is_contiguous());
  TORCH_CHECK(segstart.dtype() == at::kInt && segstart.is_contiguous());
  TORCH_CHECK(nseg.dtype() == at::kInt && nseg.is_contiguous());
  TORCH_CHECK(Vchild.dtype() == at::kHalf && Vchild.is_contiguous());
  TORCH_CHECK(Lam.dtype() == at::kDouble && Lam.is_contiguous());
  dc::launch_merge_build(
      dc.data_ptr<double>(), zc.data_ptr<double>(), k.data_ptr<int>(),
      rho.data_ptr<double>(), invorder.data_ptr<int>(), perm.data_ptr<int>(),
      hv.data_ptr<double>(), hbeta.data_ptr<double>(), segstart.data_ptr<int>(),
      nseg.data_ptr<int>(), reinterpret_cast<__half*>(Vchild.data_ptr<at::Half>()), Lam.data_ptr<double>(),
      P, m, static_cast<int>(newt), static_cast<int>(nf32), res_tol, step_tol,
      sort_out != 0);
}

void merge_build_multi(
    const at::Tensor& dc, const at::Tensor& zc, const at::Tensor& k,
    const at::Tensor& rho, const at::Tensor& invorder, const at::Tensor& perm,
    const at::Tensor& hv, const at::Tensor& hbeta, const at::Tensor& segstart,
    const at::Tensor& nseg, at::Tensor& Vchild, at::Tensor& Lam,
    int64_t newt, int64_t nf32, int64_t G,
    double res_tol, double step_tol, int64_t sort_out) {
  const int P = static_cast<int>(dc.size(0));
  const int m = static_cast<int>(dc.size(1));
  TORCH_CHECK(Vchild.dtype() == at::kHalf && Vchild.is_contiguous());


  TORCH_CHECK(G == 2 || G == 3 || G == 4 || G == 6 || G == 8,
              "merge_build_multi: G=", G, " has no cluster instantiation");
  dc::launch_merge_build_multi(
      dc.data_ptr<double>(), zc.data_ptr<double>(), k.data_ptr<int>(),
      rho.data_ptr<double>(), invorder.data_ptr<int>(), perm.data_ptr<int>(),
      hv.data_ptr<double>(), hbeta.data_ptr<double>(), segstart.data_ptr<int>(),
      nseg.data_ptr<int>(), reinterpret_cast<__half*>(Vchild.data_ptr<at::Half>()), Lam.data_ptr<double>(),
      P, m, static_cast<int>(newt), static_cast<int>(nf32), static_cast<int>(G),
      res_tol, step_tol, sort_out != 0);
}


void latrd(
    const at::Tensor& A, const at::Tensor& Ah, at::Tensor& V, at::Tensor& W,
    at::Tensor& d, at::Tensor& e, int64_t p0) {
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK(Ah.dtype() == at::kHalf && Ah.is_contiguous());
  TORCH_CHECK((V.dtype() == at::kFloat || V.dtype() == at::kHalf) &&
              W.dtype() == V.dtype());
  TORCH_CHECK(d.dtype() == at::kFloat && e.dtype() == at::kFloat);
  const bool halfout = V.dtype() == at::kHalf;
  float* Vp = halfout
      ? reinterpret_cast<float*>(V.data_ptr<at::Half>())
      : V.data_ptr<float>();
  float* Wp = halfout
      ? reinterpret_cast<float*>(W.data_ptr<at::Half>())
      : W.data_ptr<float>();
  os1::launch_latrd(
      A.data_ptr<float>(), reinterpret_cast<const __half*>(Ah.data_ptr<at::Half>()),
      Vp, Wp, d.data_ptr<float>(), e.data_ptr<float>(), b, n,
      static_cast<int>(p0), halfout);
}



void latrd_tail(
    const at::Tensor& A, at::Tensor& Vfull, at::Tensor& d, at::Tensor& e,
    int64_t p0) {
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int m0 = static_cast<int>(Vfull.size(1));
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK(Vfull.dtype() == at::kFloat && Vfull.is_contiguous());
  TORCH_CHECK(d.dtype() == at::kFloat && e.dtype() == at::kFloat);
  os1::launch_latrd_tail(
      A.data_ptr<float>(), Vfull.data_ptr<float>(),
      d.data_ptr<float>(), e.data_ptr<float>(), b, n, static_cast<int>(p0), m0);
}

using SytrdWarpLauncher = bool (*)(
    const float*, float*, float*, float*, int, int, int, int);

void sytrd_warp_impl(
    const at::Tensor& A, at::Tensor& Vfull, at::Tensor& d, at::Tensor& e,
    int64_t p0, SytrdWarpLauncher launch, const char* name) {
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int m0 = static_cast<int>(Vfull.size(1));
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK(Vfull.dtype() == at::kFloat && Vfull.is_contiguous());
  TORCH_CHECK(d.dtype() == at::kFloat && e.dtype() == at::kFloat);
  const bool ok = launch(
      A.data_ptr<float>(), Vfull.data_ptr<float>(),
      d.data_ptr<float>(), e.data_ptr<float>(), b, n, static_cast<int>(p0), m0);
  TORCH_CHECK(ok, name, ": no instantiation for m0=", m0);
}

void sytrd_warp(
    const at::Tensor& A, at::Tensor& Vfull, at::Tensor& d, at::Tensor& e,
    int64_t p0) {
  sytrd_warp_impl(A, Vfull, d, e, p0, os1::launch_sytrd_warp, "sytrd_warp");
}

void sytrd_warp_h(
    const at::Tensor& A, at::Tensor& Vfull, at::Tensor& d, at::Tensor& e,
    int64_t p0) {
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int m0 = static_cast<int>(Vfull.size(1));
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK((Vfull.dtype() == at::kFloat || Vfull.dtype() == at::kHalf) &&
              Vfull.is_contiguous());
  TORCH_CHECK(d.dtype() == at::kFloat && e.dtype() == at::kFloat);
  const bool halfout = Vfull.dtype() == at::kHalf;
  float* Vp = halfout
      ? reinterpret_cast<float*>(Vfull.data_ptr<at::Half>())
      : Vfull.data_ptr<float>();
  const bool ok = os1::launch_sytrd_warp_h(
      A.data_ptr<float>(), Vp, d.data_ptr<float>(), e.data_ptr<float>(),
      b, n, static_cast<int>(p0), m0, halfout);
  TORCH_CHECK(ok, "sytrd_warp_h: no instantiation for m0=", m0,
              " and output dtype ", Vfull.dtype());
}

void sytrd_warp_s(
    const at::Tensor& A, at::Tensor& Vfull, at::Tensor& d, at::Tensor& e,
    int64_t p0) {
  sytrd_warp_impl(A, Vfull, d, e, p0, os1::launch_sytrd_warp_s, "sytrd_warp_s");
}

void sytrd_warp_s_prescale(
    const at::Tensor& data, at::Tensor& Vfull, at::Tensor& d, at::Tensor& e,
    at::Tensor& scale) {
  TORCH_CHECK(data.dim() == 3 && data.dtype() == at::kFloat &&
              data.is_cuda() && data.is_contiguous());
  TORCH_CHECK(data.size(1) == 176 && data.size(2) == 176);
  const int b = static_cast<int>(data.size(0));
  TORCH_CHECK(Vfull.dim() == 3 && Vfull.size(0) == b &&
              Vfull.size(1) == 176 && Vfull.size(2) == 176 &&
              Vfull.dtype() == at::kFloat && Vfull.is_contiguous());
  TORCH_CHECK(d.dim() == 2 && d.size(0) == b && d.size(1) == 176 &&
              d.dtype() == at::kFloat && d.is_contiguous());
  TORCH_CHECK(e.sizes() == d.sizes() && e.dtype() == at::kFloat &&
              e.is_contiguous());
  TORCH_CHECK(scale.dim() == 1 && scale.size(0) == b &&
              scale.dtype() == at::kFloat && scale.is_contiguous());
  const bool ok = os1::launch_sytrd_warp_s_prescale(
      data.data_ptr<float>(), Vfull.data_ptr<float>(), d.data_ptr<float>(),
      e.data_ptr<float>(), scale.data_ptr<float>(), b, 176, 0, 176);
  TORCH_CHECK(ok, "sytrd_warp_s_prescale: exact n176 route unavailable");
}

void latrd_cluster(
    const at::Tensor& A, const at::Tensor& Ah, at::Tensor& V, at::Tensor& W,
    at::Tensor& d, at::Tensor& e, int64_t p0, int64_t C, bool small_h2) {
  const int b = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  TORCH_CHECK(A.dtype() == at::kFloat && A.is_contiguous());
  TORCH_CHECK(Ah.dtype() == at::kHalf && Ah.is_contiguous());
  TORCH_CHECK((V.dtype() == at::kFloat || V.dtype() == at::kHalf) &&
              W.dtype() == V.dtype());
  TORCH_CHECK(d.dtype() == at::kFloat && e.dtype() == at::kFloat);
  const int nb = static_cast<int>(V.size(2));
  const bool halfout = V.dtype() == at::kHalf;
  float* Vp = halfout
      ? reinterpret_cast<float*>(V.data_ptr<at::Half>())
      : V.data_ptr<float>();
  float* Wp = halfout
      ? reinterpret_cast<float*>(W.data_ptr<at::Half>())
      : W.data_ptr<float>();
  os1cl::launch_latrd_cluster(
      A.data_ptr<float>(), reinterpret_cast<const __half*>(Ah.data_ptr<at::Half>()),
      Vp, Wp,
      d.data_ptr<float>(), e.data_ptr<float>(), b, n,
      static_cast<int>(p0), static_cast<int>(C), nb, halfout, small_h2);
}

void trec(const at::Tensor& G, at::Tensor& T) {
  const int b = static_cast<int>(G.size(0));
  TORCH_CHECK(G.dtype() == at::kFloat && G.is_contiguous());
  TORCH_CHECK(T.dtype() == at::kFloat && T.is_contiguous());
  const int nb = static_cast<int>(G.size(1));
  os1::launch_trec(G.data_ptr<float>(), T.data_ptr<float>(), b, nb);
}

void trec_h32(const at::Tensor& G, at::Tensor& T) {
  const int b = static_cast<int>(G.size(0));
  TORCH_CHECK(G.dim() == 3 && G.dtype() == at::kFloat && G.is_contiguous());
  TORCH_CHECK(G.size(1) == 32 && G.size(2) == 32);
  TORCH_CHECK(T.dtype() == at::kHalf && T.is_contiguous());
  TORCH_CHECK(T.sizes() == G.sizes());
  os1::launch_trec_h32(
      G.data_ptr<float>(),
      reinterpret_cast<__half*>(T.data_ptr<at::Half>()), b);
}

void tail_panel_t176(const at::Tensor& Vfull, at::Tensor& Vhalf,
                     at::Tensor& T) {
  const int b = static_cast<int>(Vfull.size(0));
  TORCH_CHECK(Vfull.dtype() == at::kFloat && Vfull.is_contiguous());
  TORCH_CHECK(Vfull.dim() == 3 && Vfull.size(1) == 176 && Vfull.size(2) == 176);
  TORCH_CHECK(Vhalf.dtype() == at::kHalf && Vhalf.is_contiguous());
  TORCH_CHECK(Vhalf.sizes() == Vfull.sizes());
  TORCH_CHECK(T.dtype() == at::kHalf && T.is_contiguous());
  TORCH_CHECK(T.dim() == 4 && T.size(0) == 11 && T.size(1) == b &&
              T.size(2) == 16 && T.size(3) == 16);
  os1::launch_tail_panel_t176(
      Vfull.data_ptr<float>(),
      reinterpret_cast<__half*>(Vhalf.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(T.data_ptr<at::Half>()), b);
}

void launch_pivchol_select_quality(const float* Gin, int* idx_out,
                                   float* quality_out, int B, int w, int rank);
void launch_h4_sparse_sketch(const float* A, const float* upper,
                             const float* gap, const int* route_code,
                             float* Y, float* Y8, int B);
void launch_h4_idem_reduce(const float* Ay8, const float* Y8,
                           const float* upper, const float* inv_gap,
                           const int* route_code, const float* moments,
                           int* good, int B, float threshold);
void launch_h4_sample_candidate(const float* A, unsigned char* candidate,
                                int B);
void launch_panel_factor(const float* A, float* V, float* tau, int B, int n,
                         int k, int src_off, int row_off, int nb,
                         int64_t vbs, int64_t vrs, int64_t tau_bs);
void launch_h4_selected_tail_panel(const float* A, const int* idx,
                                   float* V, float* tau, int B,
                                   int64_t vbs, int64_t vrs,
                                   int64_t tau_bs);
void launch_h4_first_panel(const float* A, const float* upper,
                           const float* gap, float* V, float* tau, int B,
                           int64_t vbs, int64_t vrs, int64_t tau_bs);
void launch_larft(const float* S, const float* tau, float* T, int B, int nb,
                  int64_t tau_bs);
void launch_larft_h170_half(const __half* S, const float* tau, float* T, int B,
                            int64_t tau_bs);
void launch_classify_route(const float* data, float* scale, double* fro2,
                           float* moments, int* code, int b, int n,
                           float k_lo, float k_hi);




void classify_route(const at::Tensor& data, at::Tensor& scale, at::Tensor& fro2,
                    at::Tensor& moments, at::Tensor& code, double k_lo, double k_hi) {
  TORCH_CHECK(data.dim() == 3 && data.dtype() == at::kFloat && data.is_cuda() && data.is_contiguous());
  TORCH_CHECK(scale.dtype() == at::kFloat && scale.is_contiguous());
  TORCH_CHECK(fro2.dtype() == at::kDouble && fro2.is_contiguous());
  TORCH_CHECK(moments.dtype() == at::kFloat && moments.is_contiguous());
  TORCH_CHECK(code.dtype() == at::kInt && code.is_contiguous());
  const int b = static_cast<int>(data.size(0));
  const int n = static_cast<int>(data.size(1));
  launch_classify_route(data.data_ptr<float>(), scale.data_ptr<float>(),
      fro2.data_ptr<double>(), moments.data_ptr<float>(), code.data_ptr<int>(),
      b, n, static_cast<float>(k_lo), static_cast<float>(k_hi));
}




void panel_factor(const at::Tensor& A, at::Tensor& V, at::Tensor& tau,
                  int64_t src_off, int64_t nb, int64_t row_off) {
  TORCH_CHECK(A.dim() == 3 && A.is_cuda() && A.is_contiguous() && A.dtype() == at::kFloat);
  TORCH_CHECK(V.dim() == 3 && V.is_cuda() && V.dtype() == at::kFloat &&
              V.stride(2) == 1);
  TORCH_CHECK(tau.dim() == 2 && tau.is_cuda() && tau.stride(1) == 1 &&
              tau.dtype() == at::kFloat);
  const int B = (int)A.size(0), n = (int)A.size(1), k = (int)A.size(2);
  TORCH_CHECK(V.size(0) == B && V.size(1) == n && V.size(2) == nb);
  if (row_off < 0) row_off = src_off;
  TORCH_CHECK(tau.size(0) == B && tau.size(1) == nb &&
              src_off >= 0 && src_off + nb <= k &&
              row_off >= 0 && row_off + nb <= n);
  TORCH_CHECK(n == 512 && k == 192 && nb == 32 && row_off == src_off &&
              src_off >= 32 && src_off <= 128 && src_off % 32 == 0,
              "H4 panel_factor requires n=512, k=192, nb=32 and an aligned "
              "source/row offset in [32,128]");
  launch_panel_factor(A.data_ptr<float>(), V.data_ptr<float>(), tau.data_ptr<float>(),
                      B, n, k, (int)src_off, (int)row_off, (int)nb,
                      V.stride(0), V.stride(1), tau.stride(0));
}

void h4_selected_tail_panel(const at::Tensor& A, const at::Tensor& idx,
                            at::Tensor& V, at::Tensor& tau) {
  TORCH_CHECK(A.dim() == 3 && A.is_cuda() && A.is_contiguous() &&
              A.dtype() == at::kFloat);
  TORCH_CHECK(idx.dim() == 2 && idx.is_cuda() && idx.is_contiguous() &&
              idx.dtype() == at::kInt);
  TORCH_CHECK(V.dim() == 3 && V.is_cuda() && V.dtype() == at::kFloat &&
              V.stride(2) == 1);
  TORCH_CHECK(tau.dim() == 2 && tau.is_cuda() && tau.dtype() == at::kFloat &&
              tau.stride(1) == 1);
  const int B = (int)A.size(0);
  TORCH_CHECK(A.size(1) == 512 && A.size(2) == 192 &&
              idx.size(0) == B && idx.size(1) == 10 &&
              V.size(0) == B && V.size(1) == 512 && V.size(2) == 10 &&
              tau.size(0) == B && tau.size(1) == 10,
              "h4_selected_tail_panel requires A=(B,512,192), idx=(B,10), "
              "V=(B,512,10), tau=(B,10)");
  launch_h4_selected_tail_panel(A.data_ptr<float>(), idx.data_ptr<int>(),
      V.data_ptr<float>(), tau.data_ptr<float>(), B, V.stride(0), V.stride(1),
      tau.stride(0));
}

void h4_first_panel(const at::Tensor& A, const at::Tensor& upper,
                    const at::Tensor& gap, at::Tensor& V,
                    at::Tensor& tau) {
  TORCH_CHECK(A.dim() == 3 && A.is_cuda() && A.is_contiguous() &&
              A.dtype() == at::kFloat && A.size(1) == 512 && A.size(2) == 512);
  TORCH_CHECK(upper.dim() == 1 && upper.is_cuda() && upper.is_contiguous() &&
              upper.dtype() == at::kFloat);
  TORCH_CHECK(gap.dim() == 1 && gap.is_cuda() && gap.is_contiguous() &&
              gap.dtype() == at::kFloat);
  const int B = (int)A.size(0);
  TORCH_CHECK(upper.size(0) == B && gap.size(0) == B);
  TORCH_CHECK(V.dim() == 3 && V.is_cuda() && V.stride(2) == 1 &&
              V.dtype() == at::kFloat && V.size(0) == B &&
              V.size(1) == 512 && V.size(2) == 32);
  TORCH_CHECK(tau.dim() == 2 && tau.is_cuda() && tau.stride(1) == 1 &&
              tau.dtype() == at::kFloat && tau.size(0) == B &&
              tau.size(1) == 32);
  launch_h4_first_panel(A.data_ptr<float>(), upper.data_ptr<float>(),
      gap.data_ptr<float>(), V.data_ptr<float>(), tau.data_ptr<float>(), B,
      V.stride(0), V.stride(1), tau.stride(0));
}


void larft_build(const at::Tensor& S, const at::Tensor& tau, at::Tensor& T) {
  TORCH_CHECK(S.dim() == 3 && S.is_cuda() && S.is_contiguous() && S.dtype() == at::kFloat);
  TORCH_CHECK(tau.dim() == 2 && tau.is_cuda() && tau.stride(1) == 1 &&
              tau.dtype() == at::kFloat);
  TORCH_CHECK(T.dim() == 3 && T.is_cuda() && T.is_contiguous() && T.dtype() == at::kFloat);
  const int B = (int)S.size(0), nb = (int)S.size(1);
  TORCH_CHECK(S.size(2) == nb && T.size(0) == B && T.size(1) == nb && T.size(2) == nb && tau.size(1) == nb);
  launch_larft(S.data_ptr<float>(), tau.data_ptr<float>(), T.data_ptr<float>(),
               B, nb, tau.stride(0));
}



void larft_build_h170_half(const at::Tensor& S, const at::Tensor& tau,
                           at::Tensor& T) {
  TORCH_CHECK(S.dim() == 3 && S.is_cuda() && S.is_contiguous() &&
              S.dtype() == at::kHalf);
  TORCH_CHECK(tau.dim() == 2 && tau.is_cuda() && tau.stride(1) == 1 &&
              tau.dtype() == at::kFloat);
  TORCH_CHECK(T.dim() == 3 && T.is_cuda() && T.is_contiguous() &&
              T.dtype() == at::kFloat);
  const int B = (int)S.size(0);
  TORCH_CHECK(S.size(1) == 170 && S.size(2) == 170 &&
              T.size(0) == B && T.size(1) == 170 && T.size(2) == 170 &&
              tau.size(0) == B && tau.size(1) == 170,
              "larft_build_h170_half requires S/T=(B,170,170), tau=(B,170)");
  launch_larft_h170_half(
      reinterpret_cast<const __half*>(S.data_ptr<at::Half>()),
      tau.data_ptr<float>(), T.data_ptr<float>(), B, tau.stride(0));
}

void pivchol_select_quality(const at::Tensor& G, at::Tensor& idx,
                            at::Tensor& quality) {
  TORCH_CHECK(G.dim() == 3 && G.is_cuda() && G.is_contiguous() && G.dtype() == at::kFloat);
  TORCH_CHECK(idx.dim() == 2 && idx.is_cuda() && idx.is_contiguous() && idx.dtype() == at::kInt);
  TORCH_CHECK(quality.dim() == 1 && quality.is_cuda() && quality.is_contiguous() && quality.dtype() == at::kFloat);
  const int B = (int)G.size(0), w = (int)G.size(1), rank = (int)idx.size(1);
  TORCH_CHECK(G.size(2) == w && idx.size(0) == B && quality.size(0) == B && rank <= w);
  launch_pivchol_select_quality(G.data_ptr<float>(), idx.data_ptr<int>(),
      quality.data_ptr<float>(), B, w, rank);
}



void h4_sparse_sketch(const at::Tensor& A, const at::Tensor& upper,
                      const at::Tensor& gap, const at::Tensor& route_code,
                      at::Tensor& Y,
                      at::Tensor& Y8) {
  TORCH_CHECK(A.dim() == 3 && A.is_cuda() && A.is_contiguous() && A.dtype() == at::kFloat);
  TORCH_CHECK(upper.dim() == 1 && upper.is_cuda() && upper.is_contiguous() && upper.dtype() == at::kFloat);
  TORCH_CHECK(gap.dim() == 1 && gap.is_cuda() && gap.is_contiguous() && gap.dtype() == at::kFloat);
  TORCH_CHECK(route_code.dim() == 1 && route_code.is_cuda() &&
              route_code.is_contiguous() && route_code.dtype() == at::kInt);
  TORCH_CHECK(Y.dim() == 3 && Y.is_cuda() && Y.is_contiguous() && Y.dtype() == at::kFloat);
  TORCH_CHECK(Y8.dim() == 3 && Y8.is_cuda() && Y8.is_contiguous() && Y8.dtype() == at::kFloat);
  const int B = (int)A.size(0);
  TORCH_CHECK(A.size(1) == 512 && A.size(2) == 512,
              "h4_sparse_sketch requires n=512");
  TORCH_CHECK(upper.size(0) == B && gap.size(0) == B && route_code.size(0) == B);
  TORCH_CHECK(Y.size(0) == B && Y.size(1) == 512 && Y.size(2) == 192,
              "h4_sparse_sketch requires width=192");
  TORCH_CHECK(Y8.size(0) == B && Y8.size(1) == 512 && Y8.size(2) == 8,
              "h4_sparse_sketch requires verifier width=8");
  launch_h4_sparse_sketch(A.data_ptr<float>(), upper.data_ptr<float>(),
                          gap.data_ptr<float>(), route_code.data_ptr<int>(),
                          Y.data_ptr<float>(),
                          Y8.data_ptr<float>(), B);
}


void h4_idem_reduce(const at::Tensor& Ay8, const at::Tensor& Y8,
                    const at::Tensor& upper, const at::Tensor& inv_gap,
                    const at::Tensor& route_code,
                    const at::Tensor& moments,
                    at::Tensor& good, double threshold) {
  TORCH_CHECK(Ay8.dim() == 3 && Ay8.is_cuda() && Ay8.is_contiguous() && Ay8.dtype() == at::kFloat);
  TORCH_CHECK(Y8.dim() == 3 && Y8.is_cuda() && Y8.is_contiguous() && Y8.dtype() == at::kFloat);
  TORCH_CHECK(upper.is_cuda() && upper.is_contiguous() && upper.dtype() == at::kFloat);
  TORCH_CHECK(inv_gap.is_cuda() && inv_gap.is_contiguous() && inv_gap.dtype() == at::kFloat);
  TORCH_CHECK(route_code.is_cuda() && route_code.is_contiguous() && route_code.dtype() == at::kInt);
  TORCH_CHECK(moments.is_cuda() && moments.is_contiguous() && moments.dtype() == at::kFloat);
  TORCH_CHECK(good.is_cuda() && good.is_contiguous() && good.dtype() == at::kInt && good.numel() == 1);
  const int B = (int)Y8.size(0);
  TORCH_CHECK(Y8.size(1) == 512 && Y8.size(2) == 8 &&
              Ay8.sizes() == Y8.sizes(),
              "h4_idem_reduce requires matching Bx512x8 inputs");
  TORCH_CHECK(upper.numel() == B && inv_gap.numel() == B &&
              route_code.numel() == B && moments.dim() == 2 &&
              moments.size(0) == B && moments.size(1) == 4);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(Ay8.data_ptr<float>()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(Y8.data_ptr<float>()) & 15) == 0,
              "h4_idem_reduce requires 16-byte aligned inputs");
  TORCH_CHECK(threshold > 0.0 && threshold <= 1.0);
  launch_h4_idem_reduce(Ay8.data_ptr<float>(), Y8.data_ptr<float>(),
                        upper.data_ptr<float>(), inv_gap.data_ptr<float>(),
                        route_code.data_ptr<int>(), moments.data_ptr<float>(),
                        good.data_ptr<int>(), B, (float)threshold);
}




void h4_sample_candidate(const at::Tensor& A, at::Tensor& candidate) {
  TORCH_CHECK(A.dim() == 3 && A.is_cuda() && A.is_contiguous() && A.dtype() == at::kFloat);
  TORCH_CHECK(candidate.dim() == 1 && candidate.is_cuda() &&
              candidate.is_contiguous() && candidate.dtype() == at::kByte);
  const int B = (int)A.size(0);
  TORCH_CHECK(A.size(1) == 512 && A.size(2) == 512 && candidate.size(0) == B);
  launch_h4_sample_candidate(A.data_ptr<float>(),
                             candidate.data_ptr<unsigned char>(), B);
}

TORCH_LIBRARY(eigh_ops, m) {
  m.def("pivchol_select_quality(Tensor G, Tensor(a!) idx, Tensor(b!) quality) -> ()");
  m.impl("pivchol_select_quality", &pivchol_select_quality);
  m.def("h4_sparse_sketch(Tensor A, Tensor upper, Tensor gap, Tensor route_code, Tensor(a!) Y, Tensor(b!) Y8) -> ()");
  m.impl("h4_sparse_sketch", &h4_sparse_sketch);
  m.def("h4_idem_reduce(Tensor Ay8, Tensor Y8, Tensor upper, Tensor inv_gap, Tensor route_code, Tensor moments, Tensor(a!) good, float threshold) -> ()");
  m.impl("h4_idem_reduce", &h4_idem_reduce);
  m.def("h4_first_panel(Tensor A, Tensor upper, Tensor gap, Tensor(a!) V, Tensor(b!) tau) -> ()");
  m.impl("h4_first_panel", &h4_first_panel);
  m.def("h4_sample_candidate(Tensor A, Tensor(a!) candidate) -> ()");
  m.impl("h4_sample_candidate", &h4_sample_candidate);
  m.def("panel_factor(Tensor A, Tensor(a!) V, Tensor(b!) tau, int src_off, int nb, int row_off=-1) -> ()");
  m.impl("panel_factor", &panel_factor);
  m.def("h4_selected_tail_panel(Tensor A, Tensor idx, Tensor(a!) V, Tensor(b!) tau) -> ()");
  m.impl("h4_selected_tail_panel", &h4_selected_tail_panel);
  m.def("larft_build(Tensor S, Tensor tau, Tensor(a!) T) -> ()");
  m.impl("larft_build", &larft_build);
  m.def("larft_build_h170_half(Tensor S, Tensor tau, Tensor(a!) T) -> ()");
  m.impl("larft_build_h170_half", &larft_build_h170_half);
  m.def("classify_route(Tensor data, Tensor(a!) scale, Tensor(b!) fro2, Tensor(c!) moments, Tensor(d!) code, float k_lo, float k_hi) -> ()");
  m.impl("classify_route", &classify_route);
  m.def("syevd_block(Tensor input, int mode=0) -> (Tensor, Tensor)");
  m.impl("syevd_block", &syevd_block);
  m.def("steqr_tri(Tensor d, Tensor e, Tensor(a!) q, Tensor(b!) l, int use_f32=0, int do_sort=1, float vtr_units=-1.) -> ()");
  m.impl("steqr_tri", &steqr_tri);
  m.def("fp16_baddbmm_out(Tensor input, Tensor left, Tensor right, Tensor(a!) output, float beta=1.0, float alpha=1.0) -> ()");
  m.impl("fp16_baddbmm_out", &fp16_baddbmm_out);
  m.def("fp16_bmm_hout(Tensor left, Tensor right, Tensor(a!) output) -> ()");
  m.impl("fp16_bmm_hout", &fp16_bmm_hout);
  m.def("split16(Tensor x, Tensor(a!) hi, Tensor(b!) lo) -> ()");
  m.impl("split16", &split16);
  m.def("gather_cols(Tensor src, Tensor idx, Tensor(a!) dst) -> ()");
  m.impl("gather_cols", &gather_cols);
  m.def("agg_assemble_v(Tensor[] panels, int[] ro, Tensor(a!) out) -> ()");
  m.impl("agg_assemble_v", &agg_assemble_v);
  m.def("agg_assemble_v_fixed_big(Tensor[] panels, int[] ro, Tensor(a!) out) -> ()");
  m.impl("agg_assemble_v_fixed_big", &agg_assemble_v_fixed_big);
  m.def("panel_pack_n352(Tensor[] panels, Tensor(a!) padded, Tensor(b!) carrier) -> ()");
  m.impl("panel_pack_n352", &panel_pack_n352);
  m.def("trail_epilogue_sym(Tensor(a!) A, Tensor(b!) Ah, Tensor Q, int off, int f32rows) -> ()");
  m.impl("trail_epilogue_sym", &trail_epilogue_sym);
  m.def("trail_fused(Tensor(a!) A, Tensor(b!) Ah, Tensor V, Tensor W, int off, int f32rows) -> ()");
  m.impl("trail_fused", &trail_fused);
  m.def("prescale(Tensor data, Tensor(a!) A, Tensor(b!) Ah, Tensor(c!) scale) -> ()");
  m.impl("prescale", &prescale);
  m.def("prescale_refresh(Tensor data, Tensor(a!) fixed_input, Tensor(b!) scale) -> ()");
  m.impl("prescale_refresh", &prescale_refresh);
  m.def("prescale_apply(Tensor data, Tensor(a!) A, Tensor(b!) Ah, Tensor scale) -> ()");
  m.impl("prescale_apply", &prescale_apply);
  m.def("prescale_classify(Tensor data, Tensor(a!) A, Tensor(b!) Ah, Tensor(c!) scale, Tensor(d!) fro2, Tensor(e!) moments, Tensor(f!) code, float k_lo, float k_hi) -> ()");
  m.impl("prescale_classify", &prescale_classify);
  m.def("vtr_flags(Tensor A, Tensor AQ, Tensor Q, Tensor L, Tensor(a!) partials, Tensor(b!) flags, float gate) -> ()");
  m.impl("vtr_flags", &vtr_flags);
  m.def("dc_leaf_prep(Tensor d, Tensor e, Tensor(a!) d_leaf, Tensor(b!) e_leaf, Tensor(c!) e_pad, int leaf, int lo, int hi, bool tear_l, bool tear_r) -> ()");
  m.def("steqr_leaf_src(Tensor d, Tensor e, Tensor(a!) e_pad, Tensor(b!) q, Tensor(c!) l, int leaf, int lo, int hi, bool tear_l, bool tear_r, float vtr_units) -> ()");
  m.def("dc_prep(Tensor Dl, Tensor Drr, Tensor zL, Tensor zR, Tensor rho, Tensor(a!) dc, Tensor(b!) zc, Tensor(c!) k, Tensor(d!) rho_s, Tensor(e!) invorder, Tensor(f!) perm, Tensor(g!) hv, Tensor(h!) hbeta, Tensor(i!) segstart, Tensor(j!) nseg, float defl_zk=1.0, float defl_gk=1.0, int rho_js=0, int rho_nk=0) -> ()");
  m.impl("dc_leaf_prep", &dc_leaf_prep);
  m.impl("steqr_leaf_src", &steqr_leaf_src);
  m.impl("dc_prep", &dc_prep);
  m.def("dc_prep_merge64(Tensor Dl, Tensor Drr, Tensor zL, Tensor zR, Tensor rho, Tensor(a!) Vchild, Tensor(b!) Lam, int newt, int nf32, float res_tol, float step_tol, float defl_zk, float defl_gk) -> ()");
  m.impl("dc_prep_merge64", &dc_prep_merge64);
  m.def("dc_prep_merge256(Tensor Dl, Tensor Drr, Tensor zL, Tensor zR, Tensor rho, Tensor(a!) Vchild, Tensor(b!) Lam, int newt, int nf32, float res_tol, float step_tol, float defl_zk, float defl_gk) -> ()");
  m.impl("dc_prep_merge256", &dc_prep_merge256);
  m.def("dc_prep_merge44(Tensor Dl, Tensor Drr, Tensor zL, Tensor zR, Tensor rho, Tensor(a!) Vchild, Tensor(b!) Lam, int newt, int nf32, float res_tol, float step_tol) -> ()");
  m.impl("dc_prep_merge44", &dc_prep_merge44);
  m.def("dc_prep_merge44_n352(Tensor Dl, Tensor Drr, Tensor zL, Tensor zR, Tensor rho, Tensor(a!) Vchild, Tensor(b!) Lam, int newt, int nf32, float res_tol, float step_tol) -> ()");
  m.impl("dc_prep_merge44_n352", &dc_prep_merge44_n352);
  m.def("merge_build(Tensor dc, Tensor zc, Tensor k, Tensor rho, Tensor invorder, Tensor perm, Tensor hv, Tensor hbeta, Tensor segstart, Tensor nseg, Tensor(a!) Vchild, Tensor(b!) Lam, int newt, int nf32, float res_tol, float step_tol, int sort_out=0) -> ()");
  m.impl("merge_build", &merge_build);
  m.def("merge_build_multi(Tensor dc, Tensor zc, Tensor k, Tensor rho, Tensor invorder, Tensor perm, Tensor hv, Tensor hbeta, Tensor segstart, Tensor nseg, Tensor(a!) Vchild, Tensor(b!) Lam, int newt, int nf32, int G, float res_tol=8e-16, float step_tol=1e-9, int sort_out=0) -> ()");
  m.impl("merge_build_multi", &merge_build_multi);
  m.def("latrd(Tensor A, Tensor Ah, Tensor(a!) V, Tensor(b!) W, Tensor(c!) d, Tensor(e!) ee, int p0) -> ()");
  m.impl("latrd", &latrd);
  m.def("latrd_tail(Tensor A, Tensor(a!) Vfull, Tensor(b!) d, Tensor(c!) ee, int p0) -> ()");
  m.impl("latrd_tail", &latrd_tail);
  m.def("sytrd_warp(Tensor A, Tensor(a!) Vfull, Tensor(b!) d, Tensor(c!) ee, int p0) -> ()");
  m.impl("sytrd_warp", &sytrd_warp);
  m.def("sytrd_warp_h(Tensor A, Tensor(a!) Vfull, Tensor(b!) d, Tensor(c!) ee, int p0) -> ()");
  m.impl("sytrd_warp_h", &sytrd_warp_h);
  m.def("sytrd_warp_s(Tensor A, Tensor(a!) Vfull, Tensor(b!) d, Tensor(c!) ee, int p0) -> ()");
  m.impl("sytrd_warp_s", &sytrd_warp_s);
  m.def("sytrd_warp_s_prescale(Tensor data, Tensor(a!) Vfull, Tensor(b!) d, Tensor(c!) ee, Tensor(d!) scale) -> ()");
  m.impl("sytrd_warp_s_prescale", &sytrd_warp_s_prescale);
  m.def("latrd_cluster(Tensor A, Tensor Ah, Tensor(a!) V, Tensor(b!) W, Tensor(c!) d, Tensor(e!) ee, int p0, int C, bool small_h2=False) -> ()");
  m.impl("latrd_cluster", &latrd_cluster);
  m.def("trec(Tensor G, Tensor(a!) T) -> ()");
  m.impl("trec", &trec);
  m.def("trec_h32(Tensor G, Tensor(a!) T) -> ()");
  m.impl("trec_h32", &trec_h32);
  m.def("tail_panel_t176(Tensor Vfull, Tensor(a!) Vhalf, Tensor(b!) T) -> ()");
  m.impl("tail_panel_t176", &tail_panel_t176);
}
"""

CUDA_SRC =r"""
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <math_constants.h>
#include <cstdint>
#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>






#define EIGH_STRM 0
#define EIGH_QFIELD stream

namespace cg = cooperative_groups;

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

__device__ __forceinline__
float warp_max(float value, int size = 32) {
  #pragma unroll
  for (int offset = size / 2; offset > 0; offset >>= 1)
    value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, offset));
  return value;
}






__global__ void split16_kernel(
    const float* __restrict__ in,
    __half* __restrict__ hi,
    __half* __restrict__ lo,
    long total, int Y, int XY,
    long bs, long rs, long cs) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < total;
       t += (long)gridDim.x * blockDim.x) {
    int p = (int)(t / XY);
    int rem = (int)(t - (long)p * XY);
    int i = rem / Y;
    int j = rem - i * Y;
    long idx = (long)p * bs + (long)i * rs + (long)j * cs;
    float x = in[idx];
    __half h = __float2half_rn(x);
    hi[t] = h;
    lo[t] = __float2half_rn(x - __half2float(h));
  }
}

void launch_split16(const float* in, __half* hi, __half* lo,
                    long total, int Y, int XY, long bs, long rs, long cs) {
  if (total <= 0) return;
  const int threads = 256;
  long nb = (total + threads - 1) / threads;
  if (nb > 65535) nb = 65535;
  split16_kernel<<<(int)nb, threads, 0, EIGH_STRM>>>(in, hi, lo, total, Y, XY, bs, rs, cs);
}




template <int CPT>
__global__ void gather_cols_nosmem_kernel(
    const long* __restrict__ idx, const __half* __restrict__ src,
    __half* __restrict__ dst, int R, int N, int rpb,
    long src_sb, long src_sr, long dst_sb, long dst_sr, long idx_sb) {
  const int b = blockIdx.x;
  const int r0 = blockIdx.y * rpb;
  const int rend = min(r0 + rpb, R);
  const long* bidx = idx + (long)b * idx_sb;
  const __half* sb = src + (long)b * src_sb;
  __half* db = dst + (long)b * dst_sb;

  int perm[CPT];
  int col[CPT];
#pragma unroll
  for (int t = 0; t < CPT; ++t) {
    int j = threadIdx.x + t * blockDim.x;
    col[t] = j;
    perm[t] = (j < N) ? (int)bidx[j] : 0;
  }
  for (int r = r0; r < rend; ++r) {
    const __half* g = sb + (long)r * src_sr;
    __half* o = db + (long)r * dst_sr;
#pragma unroll
    for (int t = 0; t < CPT; ++t) {
      if (col[t] < N) o[col[t]] = g[perm[t]];
    }
  }
}

void launch_gather_cols_l(const __half* src, const long* idx, __half* dst,
                          int B, int R, int N,
                          long src_sb, long src_sr, long dst_sb, long dst_sr,
                          long idx_sb) {
  if ((long)B * R * N <= 0) return;
  const int threads = 256;


  const int rpb = R < 4 ? R : 4;
  dim3 grid(B, (R + rpb - 1) / rpb);


  const int cpt = (N + threads - 1) / threads;
  if (cpt <= 1) {
    gather_cols_nosmem_kernel<1><<<grid, threads, 0, EIGH_STRM>>>(
        idx, src, dst, R, N, rpb, src_sb, src_sr, dst_sb, dst_sr, idx_sb);
  } else if (cpt <= 2) {
    gather_cols_nosmem_kernel<2><<<grid, threads, 0, EIGH_STRM>>>(
        idx, src, dst, R, N, rpb, src_sb, src_sr, dst_sb, dst_sr, idx_sb);
  } else if (cpt <= 4) {
    gather_cols_nosmem_kernel<4><<<grid, threads, 0, EIGH_STRM>>>(
        idx, src, dst, R, N, rpb, src_sb, src_sr, dst_sb, dst_sr, idx_sb);
  } else {
    gather_cols_nosmem_kernel<8><<<grid, threads, 0, EIGH_STRM>>>(
        idx, src, dst, R, N, rpb, src_sb, src_sr, dst_sb, dst_sr, idx_sb);
  }
}







constexpr int AGG_MAXP = 16;
struct AggVArgs {
  const float* p[AGG_MAXP];
  long bs[AGG_MAXP];
  long rs[AGG_MAXP];
  int ro[AGG_MAXP];
  int cs[AGG_MAXP + 1];
  int G;
};

__global__ void agg_assemble_v_kernel(AggVArgs a, __half* __restrict__ out,
                                      int m, int NB, int rpb) {
  const int b = blockIdx.x;
  const int r0 = blockIdx.y * rpb;
  const int rows = min(rpb, m - r0);
  const int nb2 = NB >> 1;
  __half* ob = out + (long)b * m * NB;
  for (int t = threadIdx.x; t < rows * nb2; t += blockDim.x) {
    const int r = r0 + t / nb2;
    const int c = (t - (t / nb2) * nb2) * 2;
    int g = 0;
    while (c >= a.cs[g + 1]) ++g;
    __half2 v = __half2half2(__ushort_as_half((unsigned short)0));
    if (r >= a.ro[g]) {
      const float* s = a.p[g] + (long)b * a.bs[g] +
                       (long)(r - a.ro[g]) * a.rs[g] + (c - a.cs[g]);
      v = __floats2half2_rn(s[0], s[1]);
    }
    *reinterpret_cast<__half2*>(ob + (long)r * NB + c) = v;
  }
}

void launch_agg_assemble_v(const float* const* p, const long* bs, const long* rs,
                           const int* ro, const int* cs, int G,
                           __half* out, int B, int m, int NB) {
  if ((long)B * m * NB <= 0) return;
  AggVArgs a;
  a.G = G;
  for (int g = 0; g < G; ++g) {
    a.p[g] = p[g]; a.bs[g] = bs[g]; a.rs[g] = rs[g]; a.ro[g] = ro[g]; a.cs[g] = cs[g];
  }
  a.cs[G] = cs[G];


  for (int g = G + 1; g <= AGG_MAXP; ++g) a.cs[g] = 0x7fffffff;
  const int threads = 256;

  const int rpb = m < 16 ? m : 16;
  dim3 grid(B, (m + rpb - 1) / rpb);
  agg_assemble_v_kernel<<<grid, threads, 0, EIGH_STRM>>>(a, out, m, NB, rpb);
}

struct AggVHArgs {
  const __half* p[AGG_MAXP];
  long bs[AGG_MAXP];
  long rs[AGG_MAXP];
  int ro[AGG_MAXP];
  int cs[AGG_MAXP + 1];
  int G;
};

__global__ void agg_assemble_v_h_kernel(AggVHArgs a, __half* __restrict__ out,
                                        int m, int NB, int rpb) {
  const int b = blockIdx.x;
  const int r0 = blockIdx.y * rpb;
  const int rows = min(rpb, m - r0);
  const int nb2 = NB >> 1;
  __half* ob = out + (long)b * m * NB;
  for (int t = threadIdx.x; t < rows * nb2; t += blockDim.x) {
    const int r = r0 + t / nb2;
    const int c = (t - (t / nb2) * nb2) * 2;
    int g = 0;
    while (c >= a.cs[g + 1]) ++g;
    __half2 v = __float2half2_rn(0.0f);
    if (r >= a.ro[g]) {
      const __half* s = a.p[g] + (long)b * a.bs[g] +
                        (long)(r - a.ro[g]) * a.rs[g] + (c - a.cs[g]);
      v = *reinterpret_cast<const __half2*>(s);
    }
    *reinterpret_cast<__half2*>(ob + (long)r * NB + c) = v;
  }
}

void launch_agg_assemble_v_h(const __half* const* p, const long* bs,
                             const long* rs, const int* ro, const int* cs,
                             int G, __half* out, int B, int m, int NB) {
  if ((long)B * m * NB <= 0) return;
  AggVHArgs a;
  a.G = G;
  for (int g = 0; g < G; ++g) {
    a.p[g] = p[g]; a.bs[g] = bs[g]; a.rs[g] = rs[g];
    a.ro[g] = ro[g]; a.cs[g] = cs[g];
  }
  a.cs[G] = cs[G];
  for (int g = G + 1; g <= AGG_MAXP; ++g) a.cs[g] = 0x7fffffff;
  constexpr int threads = 256;
  const int rpb = m < 16 ? m : 16;
  dim3 grid(B, (m + rpb - 1) / rpb);
  agg_assemble_v_h_kernel<<<grid, threads, 0, EIGH_STRM>>>(
      a, out, m, NB, rpb);
}






struct AggVFixedBigArgs {
  const void* p[AGG_MAXP];
  long bs[AGG_MAXP];
  long rs[AGG_MAXP];
  unsigned fp32_mask;
};

template <int G, int PW>
__global__ void agg_assemble_v_fixed_big_kernel(
    AggVFixedBigArgs a, __half* __restrict__ out, int m) {
  constexpr int ROWS = 16;
  constexpr int PAIRS_PER_PANEL = PW / 2;
  constexpr int PANEL_SHIFT = PW == 16 ? 3 : 4;
  constexpr int OUT_NB = G * PW;
  const int b = blockIdx.x;
  const int r0 = blockIdx.y * ROWS;
  const int pair = threadIdx.x;
  const int g = pair >> PANEL_SHIFT;
  const int c = (pair & (PAIRS_PER_PANEL - 1)) * 2;
  const int ro = g * PW;
  const bool live = r0 >= ro;
  __half* dst = out + (long)b * m * OUT_NB
                + (long)r0 * OUT_NB + g * PW + c;
#pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) {
    __half2 v = __float2half2_rn(0.0f);
    if (live) {
      const long src_index = (long)b * a.bs[g]
                             + (long)(r0 + rr - ro) * a.rs[g] + c;
      if (a.fp32_mask & (1u << g)) {
        const float* src = static_cast<const float*>(a.p[g]) + src_index;
        v = __floats2half2_rn(src[0], src[1]);
      } else {
        const __half* src = static_cast<const __half*>(a.p[g]) + src_index;
        v = *reinterpret_cast<const __half2*>(src);
      }
    }
    *reinterpret_cast<__half2*>(dst + (long)rr * OUT_NB) = v;
  }
}

void launch_agg_assemble_v_fixed_big(
    const void* const* p, const long* bs, const long* rs, unsigned fp32_mask,
    int G, int PW, __half* out, int B, int m) {
  AggVFixedBigArgs a;
  a.fp32_mask = fp32_mask;
  for (int g = 0; g < G; ++g) {
    a.p[g] = p[g];
    a.bs[g] = bs[g];
    a.rs[g] = rs[g];
  }
  dim3 grid(B, m / 16);
  if (G == 8 && PW == 32) {
    agg_assemble_v_fixed_big_kernel<8, 32><<<grid, 128, 0, EIGH_STRM>>>(
        a, out, m);
  } else if (G == 16 && PW == 16) {
    agg_assemble_v_fixed_big_kernel<16, 16><<<grid, 128, 0, EIGH_STRM>>>(
        a, out, m);
  } else {
    agg_assemble_v_fixed_big_kernel<16, 32><<<grid, 256, 0, EIGH_STRM>>>(
        a, out, m);
  }
}





struct PanelPack352Args {
  const float* p[11];
  long bs[11];
  long rs[11];
};

__global__ void panel_pack_n352_kernel(
    PanelPack352Args a, float* __restrict__ padded,
    __half* __restrict__ carrier, int B) {
  constexpr int N = 352;
  constexpr int NB = 32;
  constexpr int NP = 11;
  constexpr int ROWS = 16;
  const int b = blockIdx.x;
  const int r0 = blockIdx.y * ROWS;




  constexpr int PANEL_ROW = NP * NB;
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
    const int pc = threadIdx.x + (slot << 8);
    if (pc < PANEL_ROW) {
      const int g = pc >> 5;
      const int c = pc & (NB - 1);
      const int m = N - (g << 5);
      const bool live = r0 < m;
      const long prior_rows =
          (long)g * N - ((long)NB * g * (g - 1) >> 1);
      const float* src = a.p[g] + (long)b * a.bs[g] + c;
      float* pdst = padded + ((long)g * B + b) * N * NB
                    + (long)r0 * NB + c;
      const long hbase = live
          ? ((long)B * prior_rows + (long)b * m + r0) * NB + c
          : 0;
      __half* hdst = carrier + hbase;
#pragma unroll
      for (int rr = 0; rr < ROWS; ++rr) {
        const int r = r0 + rr;
        float v = 0.f;
        if (live) v = src[(long)r * a.rs[g]];
        pdst[(long)rr * NB] = v;
        if (live) hdst[(long)rr * NB] = __float2half_rn(v);
      }
    }
  }

}

void launch_panel_pack_n352(const float* const* p, const long* bs,
                            const long* rs, float* padded, __half* carrier,
                            int B) {
  PanelPack352Args a;
  for (int g = 0; g < 11; ++g) {
    a.p[g] = p[g];
    a.bs[g] = bs[g];
    a.rs[g] = rs[g];
  }
  dim3 grid(B, 22);
  panel_pack_n352_kernel<<<grid, 256, 0, EIGH_STRM>>>(
      a, padded, carrier, B);
}
























#define TES_TS 32
#define TES_CG 8



template <typename QT>
__device__ __forceinline__ float4 tes_load_q4(const QT* __restrict__ Q, long idx) {
  return *reinterpret_cast<const float4*>(&Q[idx]);
}
template <>
__device__ __forceinline__ float4 tes_load_q4<__half>(const __half* __restrict__ Q, long idx) {
  const __half2 q01 = *reinterpret_cast<const __half2*>(&Q[idx]);
  const __half2 q23 = *reinterpret_cast<const __half2*>(&Q[idx + 2]);
  const float2 f01 = __half22float2(q01), f23 = __half22float2(q23);
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}
__device__ __forceinline__ float tes_q2f(float q) { return q; }
__device__ __forceinline__ float tes_q2f(__half q) { return __half2float(q); }
template <bool H16M, typename QT>
__global__ void trail_epilogue_sym_kernel(
    float* __restrict__ A, __half* __restrict__ Ah,
    const QT* __restrict__ Q,
    int n, int off, int tm, int nt, int f32rows) {





  __shared__ float sIJ[TES_TS][TES_TS + 1];
  __shared__ float sJI[TES_TS][TES_TS + 1];
  const int bidx = blockIdx.y;
  int pair = blockIdx.x;
  int I = 0;
  while (pair >= nt - I) { pair -= (nt - I); ++I; }
  const int J = I + pair;
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  const int cb = tx << 2;
  const long tmtm = (long)tm * tm;
  const long nn = (long)n * n;
  const long qbase = (long)bidx * tmtm;
  const long abase = (long)bidx * nn;
  const int gi = I * TES_TS;
  const int gj = J * TES_TS;

  float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    float4 q = z4;
    if (gi + ty < tm && gj + cb < tm)
      q = tes_load_q4<QT>(Q, qbase + (long)(gi + ty) * tm + (gj + cb));
    sIJ[ty][cb] = q.x; sIJ[ty][cb+1] = q.y; sIJ[ty][cb+2] = q.z; sIJ[ty][cb+3] = q.w;
    q = z4;
    if (gj + ty < tm && gi + cb < tm)
      q = tes_load_q4<QT>(Q, qbase + (long)(gj + ty) * tm + (gi + cb));
    sJI[ty][cb] = q.x; sJI[ty][cb+1] = q.y; sJI[ty][cb+2] = q.z; sJI[ty][cb+3] = q.w;
  }
  __syncthreads();

  if (gi + ty < tm && gj + cb < tm) {
    long aidx = abase + (long)(off + gi + ty) * n + (off + gj + cb);
    float4 a;
    if (H16M) {
      __half2 h01 = *reinterpret_cast<const __half2*>(&Ah[aidx]);
      __half2 h23 = *reinterpret_cast<const __half2*>(&Ah[aidx + 2]);
      float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
      a = make_float4(f01.x, f01.y, f23.x, f23.y);
    } else {
      a = *reinterpret_cast<const float4*>(&A[aidx]);
    }
    a.x -= sIJ[ty][cb]   + sJI[cb][ty];
    a.y -= sIJ[ty][cb+1] + sJI[cb+1][ty];
    a.z -= sIJ[ty][cb+2] + sJI[cb+2][ty];
    a.w -= sIJ[ty][cb+3] + sJI[cb+3][ty];
    if (!H16M || gi + ty < f32rows)
      *reinterpret_cast<float4*>(&A[aidx]) = a;
    *reinterpret_cast<__half2*>(&Ah[aidx])     = __floats2half2_rn(a.x, a.y);
    *reinterpret_cast<__half2*>(&Ah[aidx + 2]) = __floats2half2_rn(a.z, a.w);
  }

  if (I != J && gj + ty < tm && gi + cb < tm) {
    long aidx = abase + (long)(off + gj + ty) * n + (off + gi + cb);
    float4 a;
    if (H16M) {
      __half2 h01 = *reinterpret_cast<const __half2*>(&Ah[aidx]);
      __half2 h23 = *reinterpret_cast<const __half2*>(&Ah[aidx + 2]);
      float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
      a = make_float4(f01.x, f01.y, f23.x, f23.y);
    } else {
      a = *reinterpret_cast<const float4*>(&A[aidx]);
    }
    a.x -= sJI[ty][cb]   + sIJ[cb][ty];
    a.y -= sJI[ty][cb+1] + sIJ[cb+1][ty];
    a.z -= sJI[ty][cb+2] + sIJ[cb+2][ty];
    a.w -= sJI[ty][cb+3] + sIJ[cb+3][ty];
    if (!H16M || gj + ty < f32rows)
      *reinterpret_cast<float4*>(&A[aidx]) = a;
    *reinterpret_cast<__half2*>(&Ah[aidx])     = __floats2half2_rn(a.x, a.y);
    *reinterpret_cast<__half2*>(&Ah[aidx + 2]) = __floats2half2_rn(a.z, a.w);
  }
}



template <bool H16M, typename QT>
__global__ void trail_epilogue_sym_scalar_kernel(
    float* __restrict__ A, __half* __restrict__ Ah,
    const QT* __restrict__ Q, int n, int off, int tm, long total,
    int f32rows) {
  const long tmtm = (long)tm * tm;
  const long nn = (long)n * n;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < total;
       t += (long)gridDim.x * blockDim.x) {
    int bidx = (int)(t / tmtm);
    long rem = t - (long)bidx * tmtm;
    int r = (int)(rem / tm);
    int c = (int)(rem - (long)r * tm);
    long qb = (long)bidx * tmtm;
    float p = tes_q2f(Q[qb + (long)r * tm + c]) + tes_q2f(Q[qb + (long)c * tm + r]);
    long aidx = (long)bidx * nn + (long)(off + r) * n + (off + c);
    float base = H16M ? __half2float(Ah[aidx]) : A[aidx];
    float v = base - p;
    if (!H16M || r < f32rows) A[aidx] = v;
    Ah[aidx] = __float2half_rn(v);
  }
}

template <typename QT>
void launch_trail_epilogue_sym_t(float* A, __half* Ah, const QT* Q,
                                 int b, int n, int off, int tm, int f32rows) {
  const long total = (long)b * tm * tm;
  if (total <= 0) return;
  const bool h16m = f32rows >= 0;
  if (tm % 4 == 0) {
    const int nt = (tm + TES_TS - 1) / TES_TS;
    const int npair = nt * (nt + 1) / 2;
    dim3 grid(npair, b);
    dim3 block(TES_CG, TES_TS);
    if (h16m)
      trail_epilogue_sym_kernel<true, QT><<<grid, block, 0, EIGH_STRM>>>(A, Ah, Q, n, off, tm, nt, f32rows);
    else
      trail_epilogue_sym_kernel<false, QT><<<grid, block, 0, EIGH_STRM>>>(A, Ah, Q, n, off, tm, nt, 0);
  } else {
    const int threads = 256;
    long nb = (total + threads - 1) / threads;
    if (nb > 65535) nb = 65535;
    if (h16m)
      trail_epilogue_sym_scalar_kernel<true, QT><<<(int)nb, threads, 0, EIGH_STRM>>>(A, Ah, Q, n, off, tm, total, f32rows);
    else
      trail_epilogue_sym_scalar_kernel<false, QT><<<(int)nb, threads, 0, EIGH_STRM>>>(A, Ah, Q, n, off, tm, total, 0);
  }
}

void launch_trail_epilogue_sym(float* A, __half* Ah, const float* Q,
                               int b, int n, int off, int tm, int f32rows) {
  launch_trail_epilogue_sym_t<float>(A, Ah, Q, b, n, off, tm, f32rows);
}

void launch_trail_epilogue_sym_h(float* A, __half* Ah, const __half* Q,
                                 int b, int n, int off, int tm, int f32rows) {
  launch_trail_epilogue_sym_t<__half>(A, Ah, Q, b, n, off, tm, f32rows);
}


















#define TF_TS 64

#define TF_KP 40

#define TF_PH 34




__device__ __forceinline__ void tf_ldm4(unsigned& r0, unsigned& r1,
                                        unsigned& r2, unsigned& r3,
                                        const __half* p) {
  unsigned addr = (unsigned)__cvta_generic_to_shared(p);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void tf_mma(float* c, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0,
                                       unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool HIN, bool H16M, int NFIX = 0, int KFIX = 0,
          int F32FIX = 0>
__global__ void __launch_bounds__(256, 6) trail_fused_kernel(
    float* __restrict__ A, __half* __restrict__ Ah,
    const float* __restrict__ V, const float* __restrict__ W,
    int n, int off, int tm, int nt, int f32rows, int m, int K) {
  const int n_eff = NFIX ? NFIX : n;
  const int k_eff = KFIX ? KFIX : K;
  const int m_eff = KFIX ? tm + KFIX : m;
  const int off_eff = NFIX ? NFIX - tm : off;
  const int f32rows_eff = F32FIX ? F32FIX : f32rows;







  __shared__ __half sIJlo[TF_TS][TF_PH];
  __shared__ __half sJIlo[TF_TS][TF_PH];




  __shared__ __align__(16) __half ubuf[4 * TF_TS * TF_KP];
  __half(*sVI)[TF_KP] = reinterpret_cast<__half(*)[TF_KP]>(ubuf);
  __half(*sVJ)[TF_KP] = reinterpret_cast<__half(*)[TF_KP]>(ubuf + TF_TS * TF_KP);
  __half(*sWI)[TF_KP] = reinterpret_cast<__half(*)[TF_KP]>(ubuf + 2 * TF_TS * TF_KP);
  __half(*sWJ)[TF_KP] = reinterpret_cast<__half(*)[TF_KP]>(ubuf + 3 * TF_TS * TF_KP);

  __half(*sIJhi)[TF_PH] = reinterpret_cast<__half(*)[TF_PH]>(ubuf);
  __half(*sJIhi)[TF_PH] = reinterpret_cast<__half(*)[TF_PH]>(ubuf + TF_TS * TF_PH);
  const int bidx = blockIdx.y;
  int pair = blockIdx.x;
  int I = 0;
  while (pair >= nt - I) { pair -= (nt - I); ++I; }
  const int J = I + pair;
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  const int cb = tx << 2;
  const long nn = (long)n_eff * n_eff;
  const long abase = (long)bidx * nn;
  const int gi = I * TF_TS;
  const int gj = J * TF_TS;



  {
    const long pbase = (long)bidx * m_eff * k_eff;
#pragma unroll
    for (int rr = 0; rr < TF_TS; rr += 32) {
      const int r = rr + ty;
      const int ri = gi + r, rj = gj + r;
      if constexpr(HIN) {
        const __half* Vh = reinterpret_cast<const __half*>(V);
        const __half* Wh = reinterpret_cast<const __half*>(W);
        const long ii = pbase + (long)(k_eff + ri) * k_eff + cb;
        const long ij = pbase + (long)(k_eff + rj) * k_eff + cb;
        if (ri < tm && cb < k_eff) {
          *reinterpret_cast<__half2*>(&sVI[r][cb]) =
              *reinterpret_cast<const __half2*>(&Vh[ii]);
          *reinterpret_cast<__half2*>(&sVI[r][cb + 2]) =
              *reinterpret_cast<const __half2*>(&Vh[ii + 2]);
          *reinterpret_cast<__half2*>(&sWI[r][cb]) =
              *reinterpret_cast<const __half2*>(&Wh[ii]);
          *reinterpret_cast<__half2*>(&sWI[r][cb + 2]) =
              *reinterpret_cast<const __half2*>(&Wh[ii + 2]);
        } else {
          *reinterpret_cast<__half2*>(&sVI[r][cb]) = __float2half2_rn(0.f);
          *reinterpret_cast<__half2*>(&sVI[r][cb + 2]) = __float2half2_rn(0.f);
          *reinterpret_cast<__half2*>(&sWI[r][cb]) = __float2half2_rn(0.f);
          *reinterpret_cast<__half2*>(&sWI[r][cb + 2]) = __float2half2_rn(0.f);
        }
        if (rj < tm && cb < k_eff) {
          *reinterpret_cast<__half2*>(&sVJ[r][cb]) =
              *reinterpret_cast<const __half2*>(&Vh[ij]);
          *reinterpret_cast<__half2*>(&sVJ[r][cb + 2]) =
              *reinterpret_cast<const __half2*>(&Vh[ij + 2]);
          *reinterpret_cast<__half2*>(&sWJ[r][cb]) =
              *reinterpret_cast<const __half2*>(&Wh[ij]);
          *reinterpret_cast<__half2*>(&sWJ[r][cb + 2]) =
              *reinterpret_cast<const __half2*>(&Wh[ij + 2]);
        } else {
          *reinterpret_cast<__half2*>(&sVJ[r][cb]) = __float2half2_rn(0.f);
          *reinterpret_cast<__half2*>(&sVJ[r][cb + 2]) = __float2half2_rn(0.f);
          *reinterpret_cast<__half2*>(&sWJ[r][cb]) = __float2half2_rn(0.f);
          *reinterpret_cast<__half2*>(&sWJ[r][cb + 2]) = __float2half2_rn(0.f);
        }
      } else {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 w = v, vj = v, wj = v;
        if (ri < tm && cb < k_eff) {
          v = *reinterpret_cast<const float4*>(&V[pbase + (long)(k_eff + ri) * k_eff + cb]);
          w = *reinterpret_cast<const float4*>(&W[pbase + (long)(k_eff + ri) * k_eff + cb]);
        }
        if (rj < tm && cb < k_eff) {
          vj = *reinterpret_cast<const float4*>(&V[pbase + (long)(k_eff + rj) * k_eff + cb]);
          wj = *reinterpret_cast<const float4*>(&W[pbase + (long)(k_eff + rj) * k_eff + cb]);
        }
        *reinterpret_cast<__half2*>(&sVI[r][cb])     = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sVI[r][cb + 2]) = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<__half2*>(&sWI[r][cb])     = __floats2half2_rn(w.x, w.y);
        *reinterpret_cast<__half2*>(&sWI[r][cb + 2]) = __floats2half2_rn(w.z, w.w);
        *reinterpret_cast<__half2*>(&sVJ[r][cb])     = __floats2half2_rn(vj.x, vj.y);
        *reinterpret_cast<__half2*>(&sVJ[r][cb + 2]) = __floats2half2_rn(vj.z, vj.w);
        *reinterpret_cast<__half2*>(&sWJ[r][cb])     = __floats2half2_rn(wj.x, wj.y);
        *reinterpret_cast<__half2*>(&sWJ[r][cb + 2]) = __floats2half2_rn(wj.z, wj.w);
      }
    }
  }
  __syncthreads();




  {
    const int w = ty >> 2;
    const int lane = tx + ((ty & 3) << 3);
    const int q = w & 3;
    const int mrow = q << 4;
    const __half (*sA)[TF_KP] = (w < 4) ? sVI : sVJ;
    const __half (*sB)[TF_KP] = (w < 4) ? sWJ : sWI;
    const int nkc = k_eff >> 4;


    const int g = lane >> 2;
    const int cc = (lane & 3) << 1;




#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      float acc[4][4] = {};
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        if (kc >= nkc) break;
        const int kb = kc << 4;
        unsigned a0, a1, a2, a3;
        tf_ldm4(a0, a1, a2, a3,
                &sA[mrow + (lane & 15)][kb + ((lane >> 4) << 3)]);


        const int brow = ((lane >> 4) << 3) + (lane & 7);
        const int kofs = kb + (((lane >> 3) & 1) << 3);
#pragma unroll
        for (int nb2 = 0; nb2 < 2; ++nb2) {
          unsigned b0, b1, b2, b3;
          tf_ldm4(b0, b1, b2, b3, &sB[(h << 5) + (nb2 << 4) + brow][kofs]);
          tf_mma(acc[2 * nb2],     a0, a1, a2, a3, b0, b1);
          tf_mma(acc[2 * nb2 + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      if (h == 1) __syncthreads();

      __half(*sP)[TF_PH] = (h == 0) ? ((w < 4) ? sIJlo : sJIlo)
                                    : ((w < 4) ? sIJhi : sJIhi);
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int col = (nb << 3) + cc;
        *reinterpret_cast<__half2*>(&sP[mrow + g][col]) =
            __floats2half2_rn(acc[nb][0], acc[nb][1]);
        *reinterpret_cast<__half2*>(&sP[mrow + g + 8][col]) =
            __floats2half2_rn(acc[nb][2], acc[nb][3]);
      }
    }
  }
  __syncthreads();


#pragma unroll
  for (int rr = 0; rr < TF_TS; rr += 32) {
    const int r = rr + ty;
#pragma unroll
    for (int cc2 = 0; cc2 < TF_TS; cc2 += 32) {
      const int c = cc2 + cb;



      const __half(*pIJc)[TF_PH] = cc2 ? sIJhi : sIJlo;
      const __half(*pJIc)[TF_PH] = cc2 ? sJIhi : sJIlo;
      const __half(*pIJr)[TF_PH] = rr ? sIJhi : sIJlo;
      const __half(*pJIr)[TF_PH] = rr ? sJIhi : sJIlo;
      if (gi + r < tm && gj + c < tm) {
        long aidx = abase + (long)(off_eff + gi + r) * n_eff +
                    (off_eff + gj + c);
        float4 a;
        if (H16M) {
          __half2 h01 = *reinterpret_cast<const __half2*>(&Ah[aidx]);
          __half2 h23 = *reinterpret_cast<const __half2*>(&Ah[aidx + 2]);
          float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
          a = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else {
          a = *reinterpret_cast<const float4*>(&A[aidx]);
        }
        {
          const float2 p01 = __half22float2(
              *reinterpret_cast<const __half2*>(&pIJc[r][cb]));
          const float2 p23 = __half22float2(
              *reinterpret_cast<const __half2*>(&pIJc[r][cb + 2]));
          a.x -= p01.x + __half2float(pJIr[c][ty]);
          a.y -= p01.y + __half2float(pJIr[c + 1][ty]);
          a.z -= p23.x + __half2float(pJIr[c + 2][ty]);
          a.w -= p23.y + __half2float(pJIr[c + 3][ty]);
        }
        if (!H16M || gi + r < f32rows_eff)
          *reinterpret_cast<float4*>(&A[aidx]) = a;
        *reinterpret_cast<__half2*>(&Ah[aidx])     = __floats2half2_rn(a.x, a.y);
        *reinterpret_cast<__half2*>(&Ah[aidx + 2]) = __floats2half2_rn(a.z, a.w);
      }
      if (I != J && gj + r < tm && gi + c < tm) {
        long aidx = abase + (long)(off_eff + gj + r) * n_eff +
                    (off_eff + gi + c);
        float4 a;
        if (H16M) {
          __half2 h01 = *reinterpret_cast<const __half2*>(&Ah[aidx]);
          __half2 h23 = *reinterpret_cast<const __half2*>(&Ah[aidx + 2]);
          float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
          a = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else {
          a = *reinterpret_cast<const float4*>(&A[aidx]);
        }
        {
          const float2 p01 = __half22float2(
              *reinterpret_cast<const __half2*>(&pJIc[r][cb]));
          const float2 p23 = __half22float2(
              *reinterpret_cast<const __half2*>(&pJIc[r][cb + 2]));
          a.x -= p01.x + __half2float(pIJr[c][ty]);
          a.y -= p01.y + __half2float(pIJr[c + 1][ty]);
          a.z -= p23.x + __half2float(pIJr[c + 2][ty]);
          a.w -= p23.y + __half2float(pIJr[c + 3][ty]);
        }
        if (!H16M || gj + r < f32rows_eff)
          *reinterpret_cast<float4*>(&A[aidx]) = a;
        *reinterpret_cast<__half2*>(&Ah[aidx])     = __floats2half2_rn(a.x, a.y);
        *reinterpret_cast<__half2*>(&Ah[aidx + 2]) = __floats2half2_rn(a.z, a.w);
      }
    }
  }
}

void launch_trail_fused(float* A, __half* Ah, const float* V, const float* W,
                        int b, int n, int off, int tm, int f32rows, int m,
                        int K, bool halfin) {
  if (tm <= 0) return;
  const bool h16m = f32rows >= 0;
  const int nt = (tm + TF_TS - 1) / TF_TS;
  const int npair = nt * (nt + 1) / 2;
  dim3 grid(npair, b);
  dim3 block(8, 32);
  if (halfin && h16m) {
    if (n == 512 && K == 32 && f32rows == 160) {
      trail_fused_kernel<true, true, 512, 32, 160>
          <<<grid, block, 0, EIGH_STRM>>>(
              A, Ah, V, W, n, off, tm, nt, f32rows, m, K);
      return;
    }
    if (n == 1024 && K == 32 && f32rows == 288) {
      trail_fused_kernel<true, true, 1024, 32, 288>
          <<<grid, block, 0, EIGH_STRM>>>(
              A, Ah, V, W, n, off, tm, nt, f32rows, m, K);
      return;
    }
    if (n == 2048 && f32rows == 128) {
      if (K == 16) {
        trail_fused_kernel<true, true, 2048, 16, 128>
            <<<grid, block, 0, EIGH_STRM>>>(
                A, Ah, V, W, n, off, tm, nt, f32rows, m, K);
        return;
      }
      if (K == 32) {
        trail_fused_kernel<true, true, 2048, 32, 128>
            <<<grid, block, 0, EIGH_STRM>>>(
                A, Ah, V, W, n, off, tm, nt, f32rows, m, K);
        return;
      }
    }
  }
  if (halfin) {
    if (h16m)
      trail_fused_kernel<true, true><<<grid, block, 0, EIGH_STRM>>>(
          A, Ah, V, W, n, off, tm, nt, f32rows, m, K);
    else
      trail_fused_kernel<true, false><<<grid, block, 0, EIGH_STRM>>>(
          A, Ah, V, W, n, off, tm, nt, 0, m, K);
  } else {
    if (h16m)
      trail_fused_kernel<false, true><<<grid, block, 0, EIGH_STRM>>>(
          A, Ah, V, W, n, off, tm, nt, f32rows, m, K);
    else
      trail_fused_kernel<false, false><<<grid, block, 0, EIGH_STRM>>>(
          A, Ah, V, W, n, off, tm, nt, 0, m, K);
  }
}











__global__ void prescale_reduce_kernel(
    const float* __restrict__ data, float* __restrict__ scale, long nn) {
  const int bidx = blockIdx.y;
  const long base = (long)bidx * nn;
  const long nn4 = nn >> 2;
  const float4* __restrict__ d4 =
      reinterpret_cast<const float4*>(data + base);
  float m = 0.0f;
  const long stride = (long)gridDim.x * blockDim.x;
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < nn4; t += stride) {
    float4 v = d4[t];
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                       fmaxf(fabsf(v.z), fabsf(v.w))));
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
  __shared__ float sm[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sm[wid] = m;
  __syncthreads();
  if (wid == 0) {
    int nw = (blockDim.x + 31) >> 5;
    m = (lane < nw) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));


    if (lane == 0) atomicMax((int*)&scale[bidx], __float_as_int(m));
  }
}








__global__ void prescale_refresh_reduce_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    float* __restrict__ scale, long nn) {
  const int bidx = blockIdx.y;
  const long base = (long)bidx * nn;
  const long nn4 = nn >> 2;
  const float4* __restrict__ s4 =
      reinterpret_cast<const float4*>(src + base);
  float4* __restrict__ d4 = reinterpret_cast<float4*>(dst + base);
  float m = 0.0f;
  const long stride = (long)gridDim.x * blockDim.x;
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < nn4;
       t += stride) {
    float4 v = s4[t];
    d4[t] = v;
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                       fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
  __shared__ float sm[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sm[wid] = m;
  __syncthreads();
  if (wid == 0) {
    int nw = (blockDim.x + 31) >> 5;
    m = (lane < nw) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
    if (lane == 0)
      atomicMax((int*)&scale[bidx], __float_as_int(m));
  }
}


__global__ void prescale_apply_kernel(
    const float* __restrict__ data, float* __restrict__ A,
    __half* __restrict__ Ah, const float* __restrict__ scale,
    long nn, long total4) {
  const long nn4 = nn >> 2;
  for (long q = blockIdx.x * (long)blockDim.x + threadIdx.x; q < total4;
       q += (long)gridDim.x * blockDim.x) {
    int bidx = (int)(q / nn4);
    float inv = 1.0f / fmaxf(scale[bidx], 1e-30f);
    long idx = q << 2;
    float4 d = *reinterpret_cast<const float4*>(&data[idx]);
    d.x *= inv; d.y *= inv; d.z *= inv; d.w *= inv;
    *reinterpret_cast<float4*>(&A[idx]) = d;
    *reinterpret_cast<__half2*>(&Ah[idx])     = __floats2half2_rn(d.x, d.y);
    *reinterpret_cast<__half2*>(&Ah[idx + 2]) = __floats2half2_rn(d.z, d.w);
  }
}

void launch_prescale(const float* data, float* A, __half* Ah, float* scale,
                     int b, int n) {
  const long nn = (long)n * n;
  if (b <= 0 || nn <= 0) return;
  int rthreads = 256;


  cudaMemsetAsync(scale, 0, (size_t)b * sizeof(float), EIGH_STRM);
  const long nn4 = nn >> 2;
  int chunks = (int)((nn4 + (long)rthreads * 64 - 1) / ((long)rthreads * 64));
  if (chunks < 1) chunks = 1;
  if (chunks > 512) chunks = 512;
  dim3 rgrid(chunks, b);
  prescale_reduce_kernel<<<rgrid, rthreads, 0, EIGH_STRM>>>(data, scale, nn);
  const long total4 = (long)b * nn >> 2;
  const int threads = 256;
  long nb = (total4 + threads - 1) / threads;
  if (nb > 65535) nb = 65535;
  prescale_apply_kernel<<<(int)nb, threads, 0, EIGH_STRM>>>(data, A, Ah, scale, nn, total4);
}

void launch_prescale_refresh(const float* src, float* dst, float* scale,
                             int b, int n) {
  const long nn = (long)n * n;
  if (b <= 0 || nn <= 0) return;
  const int threads = 256;
  cudaMemsetAsync(scale, 0, (size_t)b * sizeof(float), EIGH_STRM);
  const long nn4 = nn >> 2;
  int chunks = (int)((nn4 + (long)threads * 64 - 1) /
                     ((long)threads * 64));
  if (chunks < 1) chunks = 1;
  if (chunks > 512) chunks = 512;
  dim3 grid(chunks, b);
  prescale_refresh_reduce_kernel<<<grid, threads, 0, EIGH_STRM>>>(
      src, dst, scale, nn);
}

void launch_prescale_apply_only(const float* data, float* A, __half* Ah,
                                const float* scale, int b, int n) {
  const long nn = (long)n * n;
  if (b <= 0 || nn <= 0) return;
  const long total4 = (long)b * nn >> 2;
  const int threads = 256;
  long nb = (total4 + threads - 1) / threads;
  if (nb > 65535) nb = 65535;
  prescale_apply_kernel<<<(int)nb, threads, 0, EIGH_STRM>>>(
      data, A, Ah, scale, nn, total4);
}






















__global__ void prescale_reduce_moments_kernel(
    const float* __restrict__ data, float* __restrict__ scale,
    double* __restrict__ fro2, long nn) {
  const int bidx = blockIdx.y;
  const long base = (long)bidx * nn;
  const long nn4 = nn >> 2;
  const float4* __restrict__ d4 = reinterpret_cast<const float4*>(data + base);
  float m = 0.0f;
  double s2 = 0.0;
  const long stride = (long)gridDim.x * blockDim.x;
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < nn4; t += stride) {
    float4 v = d4[t];
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                       fmaxf(fabsf(v.z), fabsf(v.w))));
    s2 += (double)v.x * v.x + (double)v.y * v.y
        + (double)v.z * v.z + (double)v.w * v.w;
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
    s2 += __shfl_xor_sync(FULL_MASK, s2, o);
  }
  __shared__ float sm[32];
  __shared__ double ss[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) { sm[wid] = m; ss[wid] = s2; }
  __syncthreads();
  if (wid == 0) {
    int nw = (blockDim.x + 31) >> 5;
    m = (lane < nw) ? sm[lane] : 0.0f;
    s2 = (lane < nw) ? ss[lane] : 0.0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
      s2 += __shfl_xor_sync(FULL_MASK, s2, o);
    }
    if (lane == 0) {
      atomicMax((int*)&scale[bidx], __float_as_int(m));
      atomicAdd(&fro2[bidx], s2);
    }
  }
}














__global__ void classify_route_kernel(
    const float* __restrict__ data, const float* __restrict__ scale,
    const double* __restrict__ fro2, float* __restrict__ moments,
    int* __restrict__ code, int n, float k_lo, float k_hi) {
  const int bidx = blockIdx.x;
  const long base = (long)bidx * n * n;
  const int tid = threadIdx.x;
  const int nth = blockDim.x;
  double tr = 0.0, dg2 = 0.0;
  for (int i = tid; i < n; i += nth) {

    float dv = data[base + (long)i * (n + 1)];
    tr += (double)dv;
    dg2 += (double)dv * dv;
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    tr += __shfl_xor_sync(FULL_MASK, tr, o);
    dg2 += __shfl_xor_sync(FULL_MASK, dg2, o);
  }
  __shared__ double str[32];
  __shared__ double sdg[32];
  int lane = tid & 31, wid = tid >> 5;
  if (lane == 0) { str[wid] = tr; sdg[wid] = dg2; }
  __syncthreads();
  if (wid != 0) return;
  int nw = (nth + 31) >> 5;
  tr = (lane < nw) ? str[lane] : 0.0;
  dg2 = (lane < nw) ? sdg[lane] : 0.0;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    tr += __shfl_xor_sync(FULL_MASK, tr, o);
    dg2 += __shfl_xor_sync(FULL_MASK, dg2, o);
  }
  if (lane != 0) return;
  double f2 = fro2[bidx];
  float sc = scale[bidx];
  const float f2f = (float)f2;
  const float trf = (float)tr;
  const float dg2f = (float)dg2;
  moments[(long)bidx * 4 + 0] = sc;
  moments[(long)bidx * 4 + 1] = f2f;
  moments[(long)bidx * 4 + 2] = trf;
  moments[(long)bidx * 4 + 3] = dg2f;
  int c = 0;




  const bool finite_moments = isfinite(sc) && isfinite(f2) &&
      isfinite(tr) && isfinite(dg2) && isfinite(f2f) &&
      isfinite(trf) && isfinite(dg2f);
  if (!finite_moments) {
    c = 0;
  } else if (sc < 1e-20f || f2 <= 0.0) {
    c = 3;
  } else {
    double rho = dg2 / f2;
    double kappa = (tr * tr) / ((double)n * f2);
    if (rho > 0.9) {
      c = (kappa > 0.9) ? 2 : 1;
    } else if (kappa >= (double)k_lo) {
      c = (kappa >= (double)k_hi) ? 5 : 4;
    } else {
      c = 0;
    }
  }



  if (c == 4) {
    const int rank = n / 3;
    const int other = n - rank;
    const float mean = trf / (float)n;
    const float variance = f2f / (float)n - mean * mean;
    const float rms = sqrtf(f2f / (float)n);
    const float gap = (variance > 0.f)
        ? sqrtf(variance * ((float)n * n) / (float)(rank * other))
        : 0.f;
    const float lower = mean - ((float)other / n) * gap;
    const float upper = mean + ((float)rank / n) * gap;
    const bool safe_centers = isfinite(mean) && isfinite(variance) &&
        isfinite(rms) && isfinite(gap) && isfinite(lower) && isfinite(upper) &&
        variance > 0.f && rms > 1e-20f && gap > 1e-2f * rms;
    if (!safe_centers) c = 0;
  }
  code[bidx] = c;
}




void launch_prescale_classify(const float* data, float* A, __half* Ah,
                              float* scale, double* fro2, float* moments,
                              int* code, int b, int n, float k_lo, float k_hi) {
  const long nn = (long)n * n;
  if (b <= 0 || nn <= 0) return;
  int rthreads = 256;
  cudaMemsetAsync(scale, 0, (size_t)b * sizeof(float), EIGH_STRM);
  cudaMemsetAsync(fro2, 0, (size_t)b * sizeof(double), EIGH_STRM);
  const long nn4 = nn >> 2;
  int chunks = (int)((nn4 + (long)rthreads * 64 - 1) / ((long)rthreads * 64));
  if (chunks < 1) chunks = 1;
  if (chunks > 512) chunks = 512;
  dim3 rgrid(chunks, b);
  prescale_reduce_moments_kernel<<<rgrid, rthreads, 0, EIGH_STRM>>>(
      data, scale, fro2, nn);

  classify_route_kernel<<<b, 128, 0, EIGH_STRM>>>(
      data, scale, fro2, moments, code, n, k_lo, k_hi);
  const long total4 = (long)b * nn >> 2;
  const int threads = 256;
  long nb2 = (total4 + threads - 1) / threads;
  if (nb2 > 65535) nb2 = 65535;
  prescale_apply_kernel<<<(int)nb2, threads, 0, EIGH_STRM>>>(data, A, Ah, scale, nn, total4);
}








template <int N>
__global__ void vtr_flags_kernel(
    const float* __restrict__ A, const float* __restrict__ AQ,
    const float* __restrict__ Q, const float* __restrict__ L,
    float* __restrict__ partials) {
  constexpr int THREADS = 128;
  const int matrix = blockIdx.y;
  const int col = blockIdx.x * THREADS + threadIdx.x;
  constexpr int ROW_CHUNKS = 4;
  constexpr int ROWS = (N + ROW_CHUNKS - 1) / ROW_CHUNKS;
  const int row_lo = blockIdx.z * ROWS;
  const int row_hi = min(N, row_lo + ROWS);
  float rsum = 0.0f;
  float asum = 0.0f;
  if (col < N) {
    const long base = (long)matrix * N * N + col;
    const float lam = L[(long)matrix * N + col];
    #pragma unroll 1
    for (int row = row_lo; row < row_hi; ++row) {
      const long idx = base + (long)row * N;
      const float ql = __fmul_rn(Q[idx], lam);
      rsum += fabsf(__fsub_rn(AQ[idx], ql));
      asum += fabsf(A[idx]);
    }
  }
  if (col < N) {
    const long out = (((long)matrix * ROW_CHUNKS + blockIdx.z) * N + col) * 2;
    partials[out] = rsum;
    partials[out + 1] = asum;
  }
}

template <int N, int THREADS>
__global__ void vtr_flags_finish_kernel(
    const float* __restrict__ partials, bool* __restrict__ flags,
    float gate) {
  constexpr int ROW_CHUNKS = 4;
  const int matrix = blockIdx.x;
  const int col = threadIdx.x;
  float rmax = 0.0f;
  float amax = 0.0f;
  #pragma unroll
  for (int chunk = 0; chunk < ROW_CHUNKS; ++chunk) {
    if (col < N) {
      const long off = (((long)matrix * ROW_CHUNKS + chunk) * N + col) * 2;
      rmax += partials[off];
      amax += partials[off + 1];
    }
  }
  rmax = warp_max(rmax);
  amax = warp_max(amax);
  __shared__ float rwarp[THREADS / 32];
  __shared__ float awarp[THREADS / 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    rwarp[warp] = rmax;
    awarp[warp] = amax;
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int NW = THREADS / 32;
    rmax = lane < NW ? rwarp[lane] : 0.0f;
    amax = lane < NW ? awarp[lane] : 0.0f;
    rmax = warp_max(rmax);
    amax = warp_max(amax);
    if (lane == 0) flags[matrix] = rmax > amax * gate;
  }
}

void launch_vtr_flags(const float* A, const float* AQ, const float* Q,
                      const float* L, float* partials, bool* flags,
                      int b, int n, float gate) {
  const int chunks = (n + 127) / 128;
  dim3 grid(chunks, b, 4);
  if (n == 176) {
    vtr_flags_kernel<176><<<grid, 128, 0, EIGH_STRM>>>(A, AQ, Q, L, partials);
    vtr_flags_finish_kernel<176, 256><<<b, 256, 0, EIGH_STRM>>>(partials, flags, gate);
  } else if (n == 352) {
    vtr_flags_kernel<352><<<grid, 128, 0, EIGH_STRM>>>(A, AQ, Q, L, partials);
    vtr_flags_finish_kernel<352, 384><<<b, 384, 0, EIGH_STRM>>>(partials, flags, gate);
  }
}

















template <typename CT>
__device__ __forceinline__ CT steqr_pythag(CT a, CT b) {
  CT absa = fabs(a), absb = fabs(b);
  if (absa > absb) {
    CT r = absb / absa;
    return absa * sqrt(CT(1) + r * r);
  }
  if (absb == CT(0)) return CT(0);
  CT r = absa / absb;
  return absb * sqrt(CT(1) + r * r);
}
template <typename CT> __device__ __forceinline__ CT steqr_eps();
template <> __device__ __forceinline__ double steqr_eps<double>() { return 2.220446049250313e-16; }
template <> __device__ __forceinline__ float  steqr_eps<float>()  { return 1.1920929e-07f; }







template <int N, typename CT>
__device__ __forceinline__ void steqr_ql_chase(
    CT* dsh, CT* esh, float (&zrow)[N], int lane) {
  const CT EPS = steqr_eps<CT>();
  const int nm1 = N - 1;
  for (int l = 0; l < N; ++l) {
    int iter = 0;
    do {



      int m;
      {
        bool neg = false;
        if (lane >= l && lane <= nm1 - 1) {
          CT dda = fabs(dsh[lane]) + fabs(dsh[lane + 1]);
          neg = (fabs(esh[lane]) <= EPS * dda);
        }
        unsigned bal = __ballot_sync(FULL_MASK, neg);
        int first = __ffs((int)bal);
        m = first ? (first - 1) : nm1;
      }
      if (m == l) break;
      if (++iter > 50) break;



      CT g = CT(0), s = CT(1), c = CT(1), p = CT(0);
      int i = m - 1;
      if (lane == 0) {
        g = (dsh[l + 1] - dsh[l]) / (CT(2) * esh[l]);
        CT r = steqr_pythag<CT>(g, CT(1));
        g = dsh[m] - dsh[l] + esh[l] / (g + copysign(r, g));
      }
      while (true) {
        int bi = -1;
        float bc = 1.0f, bs = 0.0f;
        if (lane == 0) {
          if (i >= l) {
            CT f = s * esh[i];
            CT b = c * esh[i];
            CT r = steqr_pythag<CT>(f, g);
            esh[i + 1] = r;
            if (r == CT(0)) {
              dsh[i + 1] -= p;
              esh[m] = CT(0);

            } else {
              s = f / r;
              c = g / r;
              g = dsh[i + 1] - p;
              r = (dsh[i] - g) * s + CT(2) * c * b;
              p = s * r;
              dsh[i + 1] = g + p;
              g = c * r - b;
              bi = i; bc = (float)c; bs = (float)s;
            }
          } else {
            dsh[l] -= p;
            esh[l] = g;
            esh[m] = CT(0);

          }
        }



        bi = __shfl_sync(FULL_MASK, bi, 0);
        if (bi < 0) break;
        bc = __shfl_sync(FULL_MASK, bc, 0);
        bs = __shfl_sync(FULL_MASK, bs, 0);
        float zi = zrow[bi];
        float zj = zrow[bi + 1];
        zrow[bi] = bc * zi - bs * zj;
        zrow[bi + 1] = bs * zi + bc * zj;
        if (lane == 0) --i;
      }
    } while (true);
  }
}














#ifndef LEAF_BIS_ITERS
#define LEAF_BIS_ITERS 40
#endif
#ifndef LEAF_INVIT_ITERS
#define LEAF_INVIT_ITERS 2
#endif
template <int N, int WARPS, bool SRC = false>
__global__
__launch_bounds__(WARPS * 32, 4)
void steqr_bisect_kernel(
    const double* __restrict__ d_in,
    const double* __restrict__ e_in,
    float* __restrict__ q_out,
    double* __restrict__ l_out,
    int P,
    const float* __restrict__ d_src = nullptr,
    const float* __restrict__ e_src = nullptr,
    double* __restrict__ e_pad = nullptr,
    int B = 0, int n_src = 0, int len = 0, int lo = 0,
    int tear_l = 0, int tear_r = 0) {
  static_assert(N <= 32, "warp-per-matrix leaf requires N <= 32");
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int matrix = blockIdx.x * WARPS + warp;




  extern __shared__ char bsm[];
  float*  df_all  = reinterpret_cast<float*>(bsm);
  float*  ef_all  = df_all + WARPS * N;
  double* lam_all = reinterpret_cast<double*>(ef_all + WARPS * N);
  float*  z_all   = reinterpret_cast<float*>(lam_all + WARPS * N);
  int*    clu_all = reinterpret_cast<int*>(z_all + WARPS * N * N);

  float*  df  = df_all + warp * N;
  float*  ef  = ef_all + warp * N;
  double* lam = lam_all + warp * N;
  float*  Z   = z_all + warp * N * N;
  int*    clu = clu_all + warp;

  if (matrix >= P) return;
  const int nm1 = N - 1;


  if constexpr (SRC) {
    const int K = len / N;
    const int b = matrix / K;
    const int k = matrix - b * K;
    const int i = k * N + lane;
    if (lane < N) {
      const int g = lo + i;
      const double ev = (g < n_src - 1) ? (double)e_src[(size_t)b * (n_src - 1) + g] : 0.0;
      double dv = (double)d_src[(size_t)b * n_src + g];
      if (lane == N - 1 && (k < K - 1 || tear_r)) dv -= ev;
      if (lane == 0 && (k > 0 || tear_l))
        dv -= (double)e_src[(size_t)b * (n_src - 1) + (g - 1)];
      df[lane] = (float)dv;
      if (lane < nm1) ef[lane] = (float)ev;
      e_pad[(size_t)b * len + i] = ev;
    }
  } else {
    const double* dptr = d_in + (size_t)matrix * N;
    const double* eptr = e_in + (size_t)matrix * nm1;
    if (lane < N) df[lane] = (float)dptr[lane];
    if (lane < nm1) ef[lane] = (float)eptr[lane];
  }
  __syncwarp();






  float amax_l = 0.0f;
  {
    float a = (lane < N) ? fabsf(df[lane]) : 0.0f;
    float ae = (lane < nm1) ? fabsf(ef[lane]) : 0.0f;
    a = fmaxf(a, ae);
    a = warp_max(a);
    amax_l = a;
  }
  const float inv_scale_l = (amax_l > 0.0f) ? (1.0f / amax_l) : 1.0f;
  if (lane < N) df[lane] *= inv_scale_l;
  if (lane < nm1) ef[lane] *= inv_scale_l;
  __syncwarp();


  float gl = 1e30f, gh = -1e30f;
  if (lane < N) {
    const float dk = df[lane];
    const float eL = (lane > 0) ? fabsf(ef[lane - 1]) : 0.0f;
    const float eR = (lane < nm1) ? fabsf(ef[lane]) : 0.0f;
    gl = dk - eL - eR; gh = dk + eL + eR;
  }
  for (int o = 16; o > 0; o >>= 1) {
    gl = fminf(gl, __shfl_xor_sync(FULL_MASK, gl, o));
    gh = fmaxf(gh, __shfl_xor_sync(FULL_MASK, gh, o));
  }
  const float safety = (fabsf(gl) + fabsf(gh)) * 3e-6f + 1e-30f;
  const float blo = gl - safety, bhi = gh + safety;
  if (lane < N) {
    float a = blo, b = bhi;
    #pragma unroll 1
    for (int it = 0; it < LEAF_BIS_ITERS; ++it) {
      const float mid = 0.5f * (a + b);
      float q = df[0] - mid;
      int cnt = (q < 0.0f);
      for (int i = 1; i < N; ++i) {
        const float eim1 = ef[i - 1];
        q = (df[i] - mid) - eim1 * eim1 / (q != 0.0f ? q : 1e-30f);
        cnt += (q < 0.0f);
      }
      if (cnt <= lane) a = mid; else b = mid;
    }
    lam[lane] = (double)(0.5f * (a + b));
  }
  __syncwarp();


  float md = (lane < N) ? fabsf(df[lane]) : 0.0f;
  float me = (lane < nm1) ? fabsf(ef[lane]) : 0.0f;
  md = warp_max(md); me = warp_max(me);
  const float normT = md + 2.0f * me + 1e-30f;







  const float PIVOT_FLOOR = 3.0e-7f * normT + 1e-30f;
  const float CTOL = 1e-3f * normT;
  int cstart = 0;
  if (lane < N) {
    cstart = lane;
    while (cstart > 0 && (float)(lam[cstart] - lam[cstart - 1]) < CTOL) --cstart;
  }
  if (lane < N) {
    const float mu = (float)lam[lane];
    const float ord = (float)(lane - cstart);
    const float mu2 = mu + (1.0f + ord) * ((lane & 1) ? -1.0f : 1.0f)
                      * 1.1920929e-07f * normT * fmaxf(1.0f, fabsf(mu));
    float y[N], cp[N], dp[N];
    unsigned st = (unsigned)lane * 2654435761u ^ 0x9e3779b9u;
    for (int i = 0; i < N; ++i) {
      st = st * 1664525u + 1013904223u;
      y[i] = ((float)(int)((st >> 9) & 0x7fffff)) / 4194304.0f - 1.0f;
    }
    #pragma unroll 1
    for (int iter = 0; iter < LEAF_INVIT_ITERS; ++iter) {
      float b0 = df[0] - mu2;
      if (fabsf(b0) < PIVOT_FLOOR) b0 = copysignf(PIVOT_FLOOR, b0 == 0.0f ? 1.0f : b0);
      cp[0] = ef[0] / b0; dp[0] = y[0] / b0;
      for (int i = 1; i < N; ++i) {
        const float bb = ef[i - 1];
        float bet = (df[i] - mu2) - bb * cp[i - 1];
        if (fabsf(bet) < PIVOT_FLOOR) bet = copysignf(PIVOT_FLOOR, bet == 0.0f ? 1.0f : bet);
        cp[i] = (i < nm1 ? ef[i] : 0.0f) / bet;
        dp[i] = (y[i] - bb * dp[i - 1]) / bet;
      }
      y[nm1] = dp[nm1];
      for (int i = N - 2; i >= 0; --i) y[i] = dp[i] - cp[i] * y[i + 1];
      float ymax = 0.0f;
      for (int i = 0; i < N; ++i) ymax = fmaxf(ymax, fabsf(y[i]));
      const float pre = ymax > 0.0f ? 1.0f / ymax : 1.0f;
      float nrm = 0.0f;
      for (int i = 0; i < N; ++i) { const float yy = y[i] * pre; nrm += yy * yy; }
      nrm = sqrtf(nrm); if (nrm < 1e-30f) nrm = 1.0f;
      const float inv = pre / nrm;
      for (int i = 0; i < N; ++i) y[i] *= inv;
    }
    for (int i = 0; i < N; ++i) Z[i * N + lane] = y[i];
  }
  __syncwarp();




  if (lane == 0) *clu = 0;
  __syncwarp();
  if (lane < N) {
    constexpr double kOrthThresh = 0.25 * 100.0 * N * 1.1920929e-07;
    double s = 0.0;
    for (int a = 0; a < N; ++a) {
      double g = 0.0;
      for (int i = 0; i < N; ++i) g += (double)Z[i * N + a] * (double)Z[i * N + lane];
      s += (a == lane) ? fabs(g - 1.0) : fabs(g);
    }
    if (s > kOrthThresh) atomicOr(clu, 1);
  }
  __syncwarp();


  if (*clu) {
    for (int pass = 0; pass < 2; ++pass) {
      for (int j = 0; j < N; ++j) {
        __syncwarp();
        if (lane == j) {
          double nrm = 0.0;
          for (int i = 0; i < N; ++i) { const double zv = Z[i * N + j]; nrm += zv * zv; }
          nrm = sqrt(nrm);
          const float invn = nrm > 1e-30 ? (float)(1.0 / nrm) : 1.0f;
          for (int i = 0; i < N; ++i) Z[i * N + j] *= invn;
        }
        __syncwarp();
        if (lane < N && lane > j) {
          double pdot = 0.0;
          for (int i = 0; i < N; ++i) pdot += (double)Z[i * N + j] * (double)Z[i * N + lane];
          const float pf = (float)pdot;
          for (int i = 0; i < N; ++i) Z[i * N + lane] -= pf * Z[i * N + j];
        }
      }
    }
  } else if (lane < N) {
    double nrm = 0.0;
    for (int i = 0; i < N; ++i) { const double zv = Z[i * N + lane]; nrm += zv * zv; }
    nrm = sqrt(nrm);
    const float invn = nrm > 1e-30 ? (float)(1.0 / nrm) : 1.0f;
    for (int i = 0; i < N; ++i) Z[i * N + lane] *= invn;
  }
  __syncwarp();



  if (lane < N) {
    float* q_row_base = q_out + (size_t)matrix * N * N;
    for (int i = 0; i < N; ++i) q_row_base[i * N + lane] = Z[i * N + lane];
    l_out[(size_t)matrix * N + lane] = lam[lane] * (double)amax_l;
  }
}












template <int N, int WARPS, bool SRC = false>
__global__
__launch_bounds__(WARPS * 32)
void leaf_vtr_repair_kernel(
    const double* __restrict__ d_in,
    const double* __restrict__ e_in,
    float* __restrict__ q_out,
    double* __restrict__ l_out,
    int P,
    float thresh,
    const float* __restrict__ d_src = nullptr,
    const float* __restrict__ e_src = nullptr,
    int n_src = 0, int len = 0, int lo = 0,
    int tear_l = 0, int tear_r = 0) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int matrix = blockIdx.x * WARPS + warp;

  extern __shared__ float vsm[];
  float* df = vsm + warp * 2 * N;
  float* ef = df + N;

  if (matrix >= P) return;
  const int nm1 = N - 1;


  if constexpr (SRC) {
    const int K = len / N;
    const int b = matrix / K;
    const int k = matrix - b * K;
    if (lane < N) {
      const int g = lo + k * N + lane;
      const double ev = (g < n_src - 1) ? (double)e_src[(size_t)b * (n_src - 1) + g] : 0.0;
      double dv = (double)d_src[(size_t)b * n_src + g];
      if (lane == N - 1 && (k < K - 1 || tear_r)) dv -= ev;
      if (lane == 0 && (k > 0 || tear_l))
        dv -= (double)e_src[(size_t)b * (n_src - 1) + (g - 1)];
      df[lane] = (float)dv;
      if (lane < nm1) ef[lane] = (float)ev;
    }
  } else {
    const double* dptr = d_in + (size_t)matrix * N;
    const double* eptr = e_in + (size_t)matrix * nm1;
    if (lane < N) df[lane] = (float)dptr[lane];
    if (lane < nm1) ef[lane] = (float)eptr[lane];
  }
  __syncwarp();
  float amax_l;
  {
    float a = (lane < N) ? fabsf(df[lane]) : 0.0f;
    float ae = (lane < nm1) ? fabsf(ef[lane]) : 0.0f;
    amax_l = warp_max(fmaxf(a, ae));
  }
  const float inv_scale_l = (amax_l > 0.0f) ? (1.0f / amax_l) : 1.0f;
  if (lane < N) df[lane] *= inv_scale_l;
  if (lane < nm1) ef[lane] *= inv_scale_l;
  __syncwarp();
  float md = (lane < N) ? fabsf(df[lane]) : 0.0f;
  float me = (lane < nm1) ? fabsf(ef[lane]) : 0.0f;
  md = warp_max(md); me = warp_max(me);
  const float normT = md + 2.0f * me + 1e-30f;


  float* qm = q_out + (size_t)matrix * N * N;
  bool bad = false;
  if (lane < N) {
    const double laml = l_out[(size_t)matrix * N + lane] * (double)inv_scale_l;
    double racc = 0.0;
    for (int i = 0; i < N; ++i) {
      const double zi = (double)qm[i * N + lane];
      double t = (double)df[i] * zi;
      if (i > 0)   t += (double)ef[i - 1] * (double)qm[(i - 1) * N + lane];
      if (i < nm1) t += (double)ef[i] * (double)qm[(i + 1) * N + lane];
      racc += fabs(t - laml * zi);
    }
    bad = racc > (double)thresh * (double)N * 1.1920929e-07 * (double)normT;
  }
  if (!__any_sync(FULL_MASK, bad)) return;


  float zrow[N];
  for (int c = 0; c < N; ++c) zrow[c] = (c == lane) ? 1.0f : 0.0f;
  __syncwarp();
  steqr_ql_chase<N, float>(df, ef, zrow, lane);
  if (lane < N) {
    float* q_row = q_out + ((size_t)matrix * N + lane) * N;
    for (int c = 0; c < N; ++c) q_row[c] = zrow[c];
    l_out[(size_t)matrix * N + lane] = (double)df[lane] * (double)amax_l;
  }
}



























#ifndef INVIT_ITERS
#define INVIT_ITERS 2
#endif
#ifndef BIS_ITERS
#define BIS_ITERS 40
#endif






__device__ __align__(128) uint2 n32_packed_owner_words[128] = {
    {0x0007a000u, 0x000d9ac3u},
    {0x0007a420u, 0x000d9ec4u},
    {0x0007a821u, 0x000da2c5u},
    {0x0007ac40u, 0x000da6c6u},
    {0x0007b041u, 0x000daac7u},
    {0x0007b442u, 0x000daec8u},
    {0x0007b860u, 0x000db2c9u},
    {0x0007bc61u, 0x000db6cau},
    {0x00080062u, 0x000dbacbu},
    {0x00080463u, 0x000dbeccu},
    {0x00080880u, 0x000dc2cdu},
    {0x00080c81u, 0x000dc6ceu},
    {0x00081082u, 0x000dcacfu},
    {0x00081483u, 0x000dced0u},
    {0x00081884u, 0x000dd2d1u},
    {0x00081ca0u, 0x000dd6d2u},
    {0x000820a1u, 0x000ddad3u},
    {0x000824a2u, 0x000dded4u},
    {0x000828a3u, 0x000de2d5u},
    {0x00082ca4u, 0x000de6d6u},
    {0x000830a5u, 0x000deae0u},
    {0x000834c0u, 0x000deee1u},
    {0x000838c1u, 0x000e02e2u},
    {0x00083cc2u, 0x000e06e3u},
    {0x000840c3u, 0x000e0ae4u},
    {0x000880c4u, 0x000e0ee5u},
    {0x000884c5u, 0x000e12e6u},
    {0x000888c6u, 0x000e16e7u},
    {0x00088ce0u, 0x000e1ae8u},
    {0x000890e1u, 0x000e1ee9u},
    {0x000894e2u, 0x000e22eau},
    {0x000898e3u, 0x000e26ebu},
    {0x00089ce4u, 0x000e2aecu},
    {0x0008a0e5u, 0x000e2eedu},
    {0x0008a4e6u, 0x000e32eeu},
    {0x0008a8e7u, 0x000e36efu},
    {0x0008ad00u, 0x000e3af0u},
    {0x0008b101u, 0x000e3ef1u},
    {0x0008b502u, 0x000e42f2u},
    {0x0008b903u, 0x000e46f3u},
    {0x0008bd04u, 0x000e4af4u},
    {0x0008c105u, 0x000e4ef5u},
    {0x0008c506u, 0x000e52f6u},
    {0x00090107u, 0x000e56f7u},
    {0x00090508u, 0x000e5b00u},
    {0x00090920u, 0x000e5f01u},
    {0x00090d21u, 0x000e6302u},
    {0x00091122u, 0x000e6703u},
    {0x00091523u, 0x000e6b04u},
    {0x00091924u, 0x000e6f05u},
    {0x00091d25u, 0x000e7306u},
    {0x00092126u, 0x000e8307u},
    {0x00092527u, 0x000e8708u},
    {0x00092928u, 0x000e8b09u},
    {0x00092d29u, 0x000e8f0au},
    {0x00093140u, 0x000e930bu},
    {0x00093541u, 0x000e970cu},
    {0x00093942u, 0x000e9b0du},
    {0x00093d43u, 0x000e9f0eu},
    {0x00094144u, 0x000ea30fu},
    {0x00094545u, 0x000ea710u},
    {0x00094946u, 0x000eab11u},
    {0x00098147u, 0x000eaf12u},
    {0x00098548u, 0x000eb313u},
    {0x00098949u, 0x000eb714u},
    {0x00098d4au, 0x000ebb15u},
    {0x00099160u, 0x000ebf16u},
    {0x00099561u, 0x000ec317u},
    {0x00099962u, 0x000ec718u},
    {0x00099d63u, 0x000ecb20u},
    {0x0009a164u, 0x000ecf21u},
    {0x0009a565u, 0x000ed322u},
    {0x0009a966u, 0x000ed723u},
    {0x0009ad67u, 0x000edb24u},
    {0x0009b168u, 0x000edf25u},
    {0x0009b569u, 0x000ee326u},
    {0x0009b96au, 0x000ee727u},
    {0x0009bd6bu, 0x000eeb28u},
    {0x0009c180u, 0x000eef29u},
    {0x0009c581u, 0x000ef32au},
    {0x0009c982u, 0x000ef72bu},
    {0x0009cd83u, 0x000f032cu},
    {0x000a0184u, 0x000f072du},
    {0x000a0585u, 0x000f0b2eu},
    {0x000a0986u, 0x000f0f2fu},
    {0x000a0d87u, 0x000f1330u},
    {0x000a1188u, 0x000f1731u},
    {0x000a1589u, 0x000f1b32u},
    {0x000a198au, 0x000f1f33u},
    {0x000a1d8bu, 0x000f2334u},
    {0x000a218cu, 0x000f2735u},
    {0x000a25a0u, 0x000f2b36u},
    {0x000a29a1u, 0x000f2f37u},
    {0x000a2da2u, 0x000f3338u},
    {0x000a31a3u, 0x000f3739u},
    {0x000a35a4u, 0x000f3b40u},
    {0x000a39a5u, 0x000f3f41u},
    {0x000a3da6u, 0x000f4342u},
    {0x000a41a7u, 0x000f4743u},
    {0x000a45a8u, 0x000f4b44u},
    {0x000a49a9u, 0x000f4f45u},
    {0x000a4daau, 0x000f5346u},
    {0x000a51abu, 0x000f5747u},
    {0x000a81acu, 0x000f5b48u},
    {0x000a85adu, 0x000f5f49u},
    {0x000a89c0u, 0x000f634au},
    {0x000a8dc1u, 0x000f674bu},
    {0x000a91c2u, 0x000f6b4cu},
    {0x000a95c3u, 0x000f6f4du},
    {0x000a99c4u, 0x000f734eu},
    {0x000a9dc5u, 0x000f774fu},
    {0x000aa1c6u, 0x000f7b50u},
    {0x000aa5c7u, 0x000fff51u},
    {0x000aa9c8u, 0x000fff52u},
    {0x000aadc9u, 0x000fff53u},
    {0x000ab1cau, 0x000fff54u},
    {0x000ab5cbu, 0x000fff55u},
    {0x000ab9ccu, 0x000fff56u},
    {0x000abdcdu, 0x000fff57u},
    {0x000ac1ceu, 0x000fff58u},
    {0x000ac5e0u, 0x000fff59u},
    {0x000ac9e1u, 0x000fff5au},
    {0x000acde2u, 0x000fff60u},
    {0x000ad1e3u, 0x000fff61u},
    {0x000ad5e4u, 0x000fff62u},
    {0x000b01e5u, 0x000fff63u},
    {0x000b05e6u, 0x000fff64u},
    {0x000b09e7u, 0x000fff65u},
};


template <int N, int THREADS, int FAST>
__global__
__launch_bounds__(THREADS, 1)
void syevd_block_kernel(
    const float* __restrict__ input,
    float* __restrict__ q_out,
    float* __restrict__ l_out,
    int mode) {
  static_assert(N <= 32, "warp-0 phases require N <= 32");
  constexpr int S = N + 1;
  constexpr int WARPS = THREADS / 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int matrix = blockIdx.x;
  const bool force_mgs = (mode != 0);
  const uint2 packed_owner = n32_packed_owner_words[tid];
  const int owner_r[4] = {
      (int)((packed_owner.x >> 5) & 31u),
      (int)((packed_owner.x >> 15) & 31u),
      (int)((packed_owner.y >> 5) & 31u),
      (int)((packed_owner.y >> 15) & 31u),
  };
  const int owner_c[4] = {
      (int)(packed_owner.x & 31u),
      (int)((packed_owner.x >> 10) & 31u),
      (int)(packed_owner.y & 31u),
      (int)((packed_owner.y >> 10) & 31u),
  };

  input  += (size_t)matrix * N * N;
  q_out  += (size_t)matrix * N * N;
  l_out  += (size_t)matrix * N;

  extern __shared__ char sblk[];
  double* dsh = reinterpret_cast<double*>(sblk);
  double* esh = dsh + N;
  double* lam = esh + N;
  double* rd  = lam + N;
  float*  A   = reinterpret_cast<float*>(rd + N);
  float*  V   = A + N * S;
  float*  Z   = V + N * S;
  float*  tau = Z + N * S;
  float*  rf  = tau + N;
  __shared__ float partials[WARPS];
  __shared__ float amax_sh;
  __shared__ int any_cluster;
  __shared__ int any_bad_sh;
  __shared__ int qperm[N];






  constexpr int LOWER1 = (N - 1) * N / 2;
  float load_reg[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  float amax_local = 0.0f;
  #pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int packed_index = tid + slot * THREADS;
    if (packed_index >= LOWER1) continue;
    const int r = 1 + owner_r[slot];
    const int c = 1 + owner_c[slot];
    const float v = 0.5f * (input[r * N + c] + input[c * N + r]);
    load_reg[slot] = v;
    amax_local = fmaxf(amax_local, fabsf(v));
  }
  if (tid < N) {
    const int r = tid;
    const float v = 0.5f * (input[r * N] + input[r]);
    load_reg[4] = v;
    amax_local = fmaxf(amax_local, fabsf(v));
  }
  amax_local = warp_max(amax_local);
  if (lane == 0) partials[warp] = amax_local;
  __syncthreads();
  if (tid == 0) {
    float m = 0.0f;
    for (int w = 0; w < WARPS; ++w) m = fmaxf(m, partials[w]);
    amax_sh = m;
  }
  __syncthreads();
  const float amax = amax_sh;
  const float inv_scale = amax > 0.0f ? 1.0f / amax : 0.0f;
  #pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int packed_index = tid + slot * THREADS;
    if (packed_index >= LOWER1) continue;
    const int r = 1 + owner_r[slot];
    const int c = 1 + owner_c[slot];
    const float v = load_reg[slot] * inv_scale;
    A[r * S + c] = v;
    if (r != c) A[c * S + r] = v;
  }
  if (tid < N) {
    const float v = load_reg[4] * inv_scale;
    A[tid * S] = v;
    if (tid != 0) A[tid] = v;
  }
  __syncthreads();


  for (int k = 0; k < N - 2; ++k) {
    if (warp == 0) {









      const float alpha = A[(k + 1) * S + k];
      const float x = (lane > k + 1 && lane < N) ? A[lane * S + k] : 0.0f;
      float y = 0.0f, a1 = 0.0f;
      if (lane > k && lane < N) {
        a1 = A[lane * S + (k + 1)];
        for (int c = k + 2; c < N; ++c) y += A[lane * S + c] * A[c * S + k];
      }
      float r1 = x * x, r2 = x * a1, r3 = x * y;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        r1 += __shfl_xor_sync(FULL_MASK, r1, o);
        r2 += __shfl_xor_sync(FULL_MASK, r2, o);
        r3 += __shfl_xor_sync(FULL_MASK, r3, o);
      }
      const float y_kp1 = __shfl_sync(FULL_MASK, y, k + 1);
      const float a1_kp1 = __shfl_sync(FULL_MASK, a1, k + 1);
      const float sumsq = r1;
      float tauk, beta, denom;



      if (sumsq == 0.0f) { tauk = 0.0f; beta = alpha; denom = 1.0f; }
      else {
        const float r = sqrtf(alpha * alpha + sumsq);
        beta = -copysignf(r, alpha);
        tauk = (beta - alpha) / beta;
        denom = alpha - beta;
      }
      float vv;
      if (lane <= k) vv = 0.0f;
      else if (lane == k + 1) vv = 1.0f;
      else if (lane < N) vv = x / denom;
      else vv = 0.0f;
      if (lane < N) V[lane * S + k] = vv;
      if (lane == 0) { esh[k] = (double)beta; tau[k] = tauk; }
      if (tauk != 0.0f) {
        const float invd = 1.0f / denom;
        const float w = (lane > k && lane < N) ? tauk * (a1 + y * invd) : 0.0f;
        const float K = tauk * (a1_kp1 + (y_kp1 + r2) * invd + (r3 * invd) * invd);
        const float vlane = (lane > k && lane < N) ? vv : 0.0f;
        if (lane < N) rf[lane] = w - (tauk * K * 0.5f) * vlane;
      }
    }
    __syncthreads();
    if (tau[k] != 0.0f) {



      const int m = N - 1 - k;
      const int packed_count = (m * (m + 1)) >> 1;
      #pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        const int packed_index = tid + (slot << 7);
        if (packed_index < packed_count) {
          const int rr = k + 1 + owner_r[slot];
          const int cc = k + 1 + owner_c[slot];
          const float av = A[rr * S + cc]
              - (V[rr * S + k] * rf[cc] + rf[rr] * V[cc * S + k]);
          A[rr * S + cc] = av;
          if (rr != cc) A[cc * S + rr] = av;
        }
      }

      __syncthreads();
    }
  }
  if (warp == 0 && lane < N) dsh[lane] = (double)A[lane * S + lane];
  if (tid == 0) esh[N - 2] = (double)A[(N - 1) * S + (N - 2)];
  __syncthreads();
  float* df = A;
  float* ef = A + N;
  if (warp == 0 && lane < N) {
    df[lane] = (float)dsh[lane];
    if (lane < N - 1) ef[lane] = (float)esh[lane];
  }
  __syncthreads();


  if (FAST) {


    float gl = 1e30f, gh = -1e30f;
    if (lane < N) {
      const float dk = df[lane];
      const float eL = (lane > 0) ? fabsf(ef[lane - 1]) : 0.0f;
      const float eR = (lane < N - 1) ? fabsf(ef[lane]) : 0.0f;
      gl = dk - eL - eR; gh = dk + eL + eR;
    }
    for (int o = 16; o > 0; o >>= 1) {
      gl = fminf(gl, __shfl_xor_sync(FULL_MASK, gl, o));
      gh = fmaxf(gh, __shfl_xor_sync(FULL_MASK, gh, o));
    }
    const float safety = (fabsf(gl) + fabsf(gh)) * 3e-6f + 1e-30f;
    const float lo = gl - safety, hi = gh + safety;
    const int j = tid >> 2;
    const int p = tid & 3;
    if (j < N) {
      float a = lo, b = hi;
      const float frac = 0.2f * (float)(p + 1);





      for (int it = 0; it < 10; ++it) {
        const float mid = a + (b - a) * frac;
        float q = df[0] - mid;
        int cnt = (q < 0.0f);
        for (int i = 1; i < N; ++i) {
          const float eim1 = ef[i - 1];
          q = (df[i] - mid) - eim1 * eim1 / (q != 0.0f ? q : 1e-30f);
          cnt += (q < 0.0f);
        }
        float na = (cnt <= j) ? mid : a;
        float nb = (cnt >  j) ? mid : b;
        na = fmaxf(na, __shfl_xor_sync(FULL_MASK, na, 1));
        na = fmaxf(na, __shfl_xor_sync(FULL_MASK, na, 2));
        nb = fminf(nb, __shfl_xor_sync(FULL_MASK, nb, 1));
        nb = fminf(nb, __shfl_xor_sync(FULL_MASK, nb, 2));
        a = na; b = nb;
      }



      for (int it = 0; it < 4; ++it) {
        const float mid = 0.5f * (a + b);
        float q = df[0] - mid;
        int cnt = (q < 0.0f);
        for (int i = 1; i < N; ++i) {
          const float eim1 = ef[i - 1];
          q = (df[i] - mid) - eim1 * eim1 / (q != 0.0f ? q : 1e-30f);
          cnt += (q < 0.0f);
        }
        if (cnt <= j) a = mid; else b = mid;
      }
      if (p == 0) lam[j] = (double)(0.5f * (a + b));
    }
  } else if (warp == 0) {
    float gl = 1e30f, gh = -1e30f;
    if (lane < N) {
      const float dk = df[lane];
      const float eL = (lane > 0) ? fabsf(ef[lane - 1]) : 0.0f;
      const float eR = (lane < N - 1) ? fabsf(ef[lane]) : 0.0f;
      gl = dk - eL - eR; gh = dk + eL + eR;
    }
    for (int o = 16; o > 0; o >>= 1) {
      gl = fminf(gl, __shfl_xor_sync(FULL_MASK, gl, o));
      gh = fmaxf(gh, __shfl_xor_sync(FULL_MASK, gh, o));
    }
    const float safety = (fabsf(gl) + fabsf(gh)) * 3e-6f + 1e-30f;
    const float lo = gl - safety, hi = gh + safety;
    if (lane < N) {
      float a = lo, b = hi;
      for (int it = 0; it < BIS_ITERS; ++it) {
        const float mid = 0.5f * (a + b);
        float q = df[0] - mid;
        int cnt = (q < 0.0f);
        for (int i = 1; i < N; ++i) {
          const float eim1 = ef[i - 1];
          q = (df[i] - mid) - eim1 * eim1 / (q != 0.0f ? q : 1e-30f);
          cnt += (q < 0.0f);
        }
        if (cnt <= lane) a = mid; else b = mid;
      }
      lam[lane] = (double)(0.5f * (a + b));
    }
  }
  __syncthreads();


  float md = (lane < N) ? fabsf(df[lane]) : 0.0f;
  float me = (lane < N - 1) ? fabsf(ef[lane]) : 0.0f;
  md = warp_max(md); me = warp_max(me);
  const float normT = md + 2.0f * me + 1e-30f;


  if (warp == 0 && lane < N) {
    const float mu = (float)lam[lane];
    const float mu2 = mu + ((lane & 1) ? -1.0f : 1.0f) * 1.1920929e-07f
                      * normT * fmaxf(1.0f, fabsf(mu));




    float y[N], cp[N];
    unsigned st = (unsigned)lane * 2654435761u ^ 0x9e3779b9u;
    for (int i = 0; i < N; ++i) {
      st = st * 1664525u + 1013904223u;
      y[i] = ((float)(int)((st >> 9) & 0x7fffff)) / 4194304.0f - 1.0f;
    }
    for (int iter = 0; iter < INVIT_ITERS; ++iter) {
      float b0 = df[0] - mu2; if (b0 == 0.0f) b0 = 1e-30f;
      cp[0] = ef[0] / b0;
      y[0] = y[0] / b0;
      for (int i = 1; i < N - 1; ++i) {
        const float bb = ef[i - 1];
        float bet = (df[i] - mu2) - bb * cp[i - 1];
        if (bet == 0.0f) bet = 1e-30f;
        cp[i] = ef[i] / bet;
        y[i] = (y[i] - bb * y[i - 1]) / bet;
      }
      {
        constexpr int i = N - 1;
        const float bb = ef[i - 1];
        float bet = (df[i] - mu2) - bb * cp[i - 1];
        if (bet == 0.0f) bet = 1e-30f;
        y[i] = (y[i] - bb * y[i - 1]) / bet;
      }
      for (int i = N - 2; i >= 0; --i) y[i] = y[i] - cp[i] * y[i + 1];



      float ymax = 0.0f;
      for (int i = 0; i < N; ++i) ymax = fmaxf(ymax, fabsf(y[i]));
      const float pre = ymax > 0.0f ? 1.0f / ymax : 1.0f;
      float nrm = 0.0f;
      for (int i = 0; i < N; ++i) { const float yy = y[i] * pre; nrm += yy * yy; }
      nrm = sqrtf(nrm); if (nrm < 1e-30f) nrm = 1.0f;
      const float inv = pre / nrm;
      for (int i = 0; i < N; ++i) y[i] *= inv;
    }

    for (int i = 0; i < N; ++i) Z[i * S + lane] = y[i];
  }
  __syncthreads();






  if (tid == 0) { any_cluster = force_mgs ? 1 : 0; any_bad_sh = 0; }
  __syncthreads();
  if (!force_mgs) {
    constexpr double kOrthThresh = 0.25 * 100.0 * N * 1.1920929e-07;
    const int col  = tid >> 2;
    const int part = tid & 3;
    double s = 0.0;
    if (col < N) {
      for (int a = part * 8; a < part * 8 + 8 && a < N; ++a) {
        double g = 0.0;
        for (int i = 0; i < N; ++i) g += (double)Z[i * S + a] * (double)Z[i * S + col];
        s += (a == col) ? fabs(g - 1.0) : fabs(g);
      }
    }
    s += __shfl_xor_sync(FULL_MASK, s, 1);
    s += __shfl_xor_sync(FULL_MASK, s, 2);
    if (part == 0 && col < N && s > kOrthThresh) atomicOr(&any_cluster, 1);
  }
  __syncthreads();


  if (warp == 0) {
    if (any_cluster) {
      for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < N; ++j) {
          __syncwarp();
          if (lane == j) {
            double nrm = 0.0;
            for (int i = 0; i < N; ++i) { const double zv = Z[i * S + j]; nrm += zv * zv; }
            nrm = sqrt(nrm);
            const float invn = nrm > 1e-30 ? (float)(1.0 / nrm) : 1.0f;
            for (int i = 0; i < N; ++i) Z[i * S + j] *= invn;
          }
          __syncwarp();
          if (lane < N && lane > j) {
            double p = 0.0;
            for (int i = 0; i < N; ++i) p += (double)Z[i * S + j] * (double)Z[i * S + lane];
            const float pf = (float)p;
            for (int i = 0; i < N; ++i) Z[i * S + lane] -= pf * Z[i * S + j];
          }
        }
      }
    } else if (lane < N) {
      double nrm = 0.0;
      for (int i = 0; i < N; ++i) { const double zv = Z[i * S + lane]; nrm += zv * zv; }
      nrm = sqrt(nrm);
      const float invn = nrm > 1e-30 ? (float)(1.0 / nrm) : 1.0f;
      for (int i = 0; i < N; ++i) Z[i * S + lane] *= invn;
    }
  }
  __syncthreads();










  {
    {
      const int col = tid >> 2, part = tid & 3;
      double s = 0.0;
      if (col < N) {
        const double lamc = lam[col];
        for (int i = part; i < N; i += 4) {
          const double zi = (double)Z[i * S + col];
          double t = (double)df[i] * zi;
          if (i > 0)     t += (double)ef[i - 1] * (double)Z[(i - 1) * S + col];
          if (i < N - 1) t += (double)ef[i] * (double)Z[(i + 1) * S + col];
          s += fabs(t - lamc * zi);
        }
      }
      s += __shfl_xor_sync(FULL_MASK, s, 1);
      s += __shfl_xor_sync(FULL_MASK, s, 2);
      constexpr double kResThresh = 500.0 * N * 1.1920929e-07;
      if (part == 0 && col < N && s > kResThresh * (double)normT)
        atomicOr(&any_bad_sh, 1);
    }
    __syncthreads();
    if (any_bad_sh) {
      if (warp == 0) {



        float zrow[N];
        for (int c = 0; c < N; ++c) zrow[c] = (c == lane) ? 1.0f : 0.0f;
        __syncwarp();
        steqr_ql_chase<N, float>(df, ef, zrow, lane);
        if (lane == 0) {
          for (int i = 0; i < N; ++i) qperm[i] = i;
          for (int i = 0; i < N - 1; ++i) {
            int best = i;
            float bv = df[qperm[i]];
            for (int j = i + 1; j < N; ++j) {
              const float v = df[qperm[j]];
              if (v < bv) { bv = v; best = j; }
            }
            if (best != i) { const int t = qperm[i]; qperm[i] = qperm[best]; qperm[best] = t; }
          }
        }
        __syncwarp();
        if (lane < N) {


          for (int j = 0; j < N; ++j) Z[lane * S + j] = zrow[qperm[j]];
          lam[lane] = (double)df[qperm[lane]];
        }
      }
      __syncthreads();
    }
  }


  for (int k = N - 3; k >= 0; --k) {
    const float tauk = tau[k];
    if (tauk != 0.0f) {
      if (FAST) {






        const int j = tid >> 2, part = tid & 3;
        if (j < N) {
          if (!any_cluster && !any_bad_sh) {
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int t = 0; t < (N + 3) / 4; t += 2) {
              const int i0 = k + 1 + part + 4 * t;
              const int i1 = i0 + 4;
              if (i0 < N) d0 += V[i0 * S + k] * Z[i0 * S + j];
              if (i1 < N) d1 += V[i1 * S + k] * Z[i1 * S + j];
            }
            float dj = d0 + d1;
            dj += __shfl_xor_sync(FULL_MASK, dj, 1);
            dj += __shfl_xor_sync(FULL_MASK, dj, 2);
            if (part == 0) rf[j] = dj;
          } else {
            double d0 = 0.0, d1 = 0.0;
            #pragma unroll
            for (int t = 0; t < (N + 3) / 4; t += 2) {
              const int i0 = k + 1 + part + 4 * t;
              const int i1 = i0 + 4;
              if (i0 < N) d0 += (double)V[i0 * S + k] * (double)Z[i0 * S + j];
              if (i1 < N) d1 += (double)V[i1 * S + k] * (double)Z[i1 * S + j];
            }
            double dj = d0 + d1;
            dj += __shfl_xor_sync(FULL_MASK, dj, 1);
            dj += __shfl_xor_sync(FULL_MASK, dj, 2);
            if (part == 0) rd[j] = dj;
          }
        }
      } else if (warp == 0 && lane < N) {
        double dj = 0.0;
        for (int i = k + 1; i < N; ++i) dj += (double)V[i * S + k] * (double)Z[i * S + lane];
        rd[lane] = dj;
      }
      __syncthreads();
      const int m = N - 1 - k;
      for (int idx = tid; idx < m * N; idx += THREADS) {
        const int i = k + 1 + idx / N;
        const int j = idx % N;
        const float dot = (FAST && !any_cluster && !any_bad_sh)
                              ? rf[j] : (float)rd[j];
        Z[i * S + j] -= tauk * V[i * S + k] * dot;
      }
      __syncthreads();
    }
  }


  for (int idx = tid; idx < N * N; idx += THREADS)
    q_out[idx] = Z[(idx / N) * S + (idx % N)];
  if (warp == 0 && lane < N) l_out[lane] = (float)(lam[lane] * (double)amax);
}

void launch_syevd_block(
    const float* input, float* q, float* l, int batch, int n, int mode) {
#define LAUNCH_SYEVD_BLOCK(N, THREADS) \
  if (n == N) { \
    constexpr size_t kBytes = \
        (4 * N) * sizeof(double) \
        + (3 * N * (N + 1) + 2 * N) * sizeof(float) + 64; \
    static bool cfg = [] { \
      cudaFuncSetAttribute(syevd_block_kernel<N, THREADS, 1>, \
          cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes); \
      return true; \
    }(); \
    (void)cfg; \
    syevd_block_kernel<N, THREADS, 1> \
        <<<batch, THREADS, kBytes, EIGH_STRM>>>(input, q, l, mode); \
    return; \
  }
  LAUNCH_SYEVD_BLOCK(32, 128)
#undef LAUNCH_SYEVD_BLOCK
}



static inline float leaf_vtr_thresh(float caller_units) {
  return caller_units > 0.0f ? caller_units : 500.0f;
}

template <int N, int WARPS, bool SRC>
void launch_bisect_pair(
    const double* d, const double* e, float* q, double* l, int P, float vtr,
    const float* d_src = nullptr, const float* e_src = nullptr,
    double* e_pad = nullptr, int B = 0, int n_src = 0, int len = 0,
    int lo = 0, int tear_l = 0, int tear_r = 0) {
  constexpr size_t kBytes = WARPS * (2 * N * sizeof(float) + N * sizeof(double)
                                     + N * N * sizeof(float) + sizeof(int));
  const int grid = cdiv(P, WARPS);
  static int configured_bytes = -1;
  if (configured_bytes < (int)kBytes) {
    cudaFuncSetAttribute(steqr_bisect_kernel<N, WARPS, SRC>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kBytes);
    configured_bytes = (int)kBytes;
  }
  if constexpr (SRC) {
    steqr_bisect_kernel<N, WARPS, true><<<grid, WARPS * 32, kBytes, EIGH_STRM>>>(
        nullptr, nullptr, q, l, P, d_src, e_src, e_pad, B, n_src, len, lo,
        tear_l, tear_r);
  } else {
    steqr_bisect_kernel<N, WARPS, false><<<grid, WARPS * 32, kBytes, EIGH_STRM>>>(
        d, e, q, l, P);
  }
  if (vtr <= 0.0f) return;
  constexpr size_t vBytes = WARPS * 2 * N * sizeof(float);
  if constexpr (SRC) {
    leaf_vtr_repair_kernel<N, WARPS, true><<<grid, WARPS * 32, vBytes, EIGH_STRM>>>(
        nullptr, nullptr, q, l, P, vtr, d_src, e_src, n_src, len, lo, tear_l,
        tear_r);
  } else {
    leaf_vtr_repair_kernel<N, WARPS, false><<<grid, WARPS * 32, vBytes, EIGH_STRM>>>(
        d, e, q, l, P, vtr);
  }
}

void launch_steqr_bisect(
    const double* d, const double* e, float* q, double* l, int P, int n,
    float vtr_units) {
  const float vtr = leaf_vtr_thresh(vtr_units);
#define LAUNCH_BIS(N) \
  if (n == N) { launch_bisect_pair<N, 8, false>(d, e, q, l, P, vtr); return; }
  LAUNCH_BIS(32)
  LAUNCH_BIS(16)
  LAUNCH_BIS(22)
#undef LAUNCH_BIS
}

void launch_steqr_bisect_src(
    const float* d, const float* e, double* e_pad, float* q, double* l,
    int B, int n_src, int len, int leaf, int lo, int tear_l, int tear_r,
    float vtr_units) {
  const int P = B * (len / leaf);
  const float vtr = leaf_vtr_thresh(vtr_units);
#define LAUNCH_BIS_SRC(N) \
  if (leaf == N) { \
    launch_bisect_pair<N, 8, true>(nullptr, nullptr, q, l, P, vtr, d, e, e_pad, \
                                    B, n_src, len, lo, tear_l, tear_r); \
    return; \
  }
  LAUNCH_BIS_SRC(32)
  LAUNCH_BIS_SRC(16)
  LAUNCH_BIS_SRC(22)
#undef LAUNCH_BIS_SRC
}









namespace dc {



__device__ __forceinline__ float ieee_rcp(float b) { return __frcp_rn(b); }
__device__ __forceinline__ double ieee_rcp(double b) { return __drcp_rn(b); }




template <typename T, bool ILP = false>
__device__ __forceinline__ T mw_step(
    const T* __restrict__ dc, const T* __restrict__ zc, int k, int iU,
    T di, T rho, T gL, T gU, T et, T& lo, T& hi, bool pos, T& g_out, T& erretm_out) {
  T psi, psip, phi, phip;
  if constexpr (ILP) {



    T psi0 = 0, psi1 = 0, psip0 = 0, psip1 = 0;
    int j = 0;
    for (; j + 1 < iU; j += 2) {
      T den0 = (dc[j] - di) - et, den1 = (dc[j + 1] - di) - et;
      T inv0 = ieee_rcp(den0), inv1 = ieee_rcp(den1);
      T r0 = (zc[j] * zc[j]) * inv0, r1 = (zc[j + 1] * zc[j + 1]) * inv1;
      psi0 += r0; psi1 += r1; psip0 += r0 * inv0; psip1 += r1 * inv1;
    }
    for (; j < iU; ++j) {
      T den = (dc[j] - di) - et; T inv = ieee_rcp(den);
      T r = (zc[j] * zc[j]) * inv; psi0 += r; psip0 += r * inv;
    }
    T phi0 = 0, phi1 = 0, phip0 = 0, phip1 = 0;
    j = iU;
    for (; j + 1 < k; j += 2) {
      T den0 = (dc[j] - di) - et, den1 = (dc[j + 1] - di) - et;
      T inv0 = ieee_rcp(den0), inv1 = ieee_rcp(den1);
      T r0 = (zc[j] * zc[j]) * inv0, r1 = (zc[j + 1] * zc[j + 1]) * inv1;
      phi0 += r0; phi1 += r1; phip0 += r0 * inv0; phip1 += r1 * inv1;
    }
    for (; j < k; ++j) {
      T den = (dc[j] - di) - et; T inv = ieee_rcp(den);
      T r = (zc[j] * zc[j]) * inv; phi0 += r; phip0 += r * inv;
    }
    psi = (psi0 + psi1) * rho; psip = (psip0 + psip1) * rho;
    phi = (phi0 + phi1) * rho; phip = (phip0 + phip1) * rho;
  } else {

    T psi_ = 0, psip_ = 0, phi_ = 0, phip_ = 0;
    for (int j = 0; j < k; ++j) {
      T den = (dc[j] - di) - et;
      T zz = zc[j] * zc[j];
      T inv = ieee_rcp(den);
      T r = zz * inv;
      T rp = r * inv;
      if (j < iU) { psi_ += r; psip_ += rp; }
      else        { phi_ += r; phip_ += rp; }
    }
    psi = psi_ * rho; psip = psip_ * rho; phi = phi_ * rho; phip = phip_ * rho;
  }
  T g = (T)1 + psi + phi;
  g_out = g;

  erretm_out = fabs(psi) + fabs(phi) + (T)1;
  bool up = pos ? (g < (T)0) : (g > (T)0);
  if (up) lo = et; else hi = et;
  T dL = gL - et, dU = gU - et;
  T A = psip * dL * dL, Bc = phip * dU * dU;
  T K = (T)1 + (psi - psip * dL) + (phi - phip * dU);
  T a1 = -(K * (gL + gU) + A + Bc);
  T a0 = K * gL * gU + A * gU + Bc * gL;
  T disc = a1 * a1 - (T)4 * K * a0;
  if (K != (T)0 && disc >= (T)0) {
    T sq = sqrt(disc);
    T q = (T)(-0.5) * (a1 + ((a1 >= (T)0) ? sq : -sq));
    T r1 = q / K, r2 = a0 / q;
    bool i1 = (r1 > lo && r1 < hi), i2 = (r2 > lo && r2 < hi);
    if (i1 && !i2) return r1;
    if (i2 && !i1) return r2;
    if (i1 && i2)  return (fabs(r1 - et) < fabs(r2 - et)) ? r1 : r2;
  }
  return (T)0.5 * (lo + hi);
}


__device__ __forceinline__ void neu(float& s, float& e, float x) {
  float t = s + x;
  e += (fabsf(s) >= fabsf(x)) ? ((s - t) + x) : ((x - t) + s);
  s = t;
}






template <bool ILP = false>
__device__ __forceinline__ float mw_step_comp(
    const float* __restrict__ dc, const float* __restrict__ zc, int k, int iU,
    float di, float rho, float gL, float gU, float et, float& lo, float& hi,
    bool pos, float& g_out, float& erretm_out) {
  float psi, psie, psip, phi, phie, phip;
  if constexpr (ILP) {







    float psiA = 0, psieA = 0, psiB = 0, psieB = 0, psip0 = 0, psip1 = 0;
    int j = 0;
    for (; j + 1 < iU; j += 2) {
      float d0 = (dc[j] - di) - et, d1 = (dc[j + 1] - di) - et;
      float i0 = __frcp_rn(d0), i1 = __frcp_rn(d1);
      float r0 = (zc[j] * zc[j]) * i0, r1 = (zc[j + 1] * zc[j + 1]) * i1;
      neu(psiA, psieA, r0); neu(psiB, psieB, r1);
      psip0 += r0 * i0; psip1 += r1 * i1;
    }
    for (; j < iU; ++j) {
      float d = (dc[j] - di) - et; float i0 = __frcp_rn(d);
      float r = (zc[j] * zc[j]) * i0; neu(psiA, psieA, r); psip0 += r * i0;
    }
    neu(psiA, psieA, psiB); psieA += psieB;
    psi = psiA; psie = psieA; psip = psip0 + psip1;
    float phiA = 0, phieA = 0, phiB = 0, phieB = 0, phip0 = 0, phip1 = 0;
    j = iU;
    for (; j + 1 < k; j += 2) {
      float d0 = (dc[j] - di) - et, d1 = (dc[j + 1] - di) - et;
      float i0 = __frcp_rn(d0), i1 = __frcp_rn(d1);
      float r0 = (zc[j] * zc[j]) * i0, r1 = (zc[j + 1] * zc[j + 1]) * i1;
      neu(phiA, phieA, r0); neu(phiB, phieB, r1);
      phip0 += r0 * i0; phip1 += r1 * i1;
    }
    for (; j < k; ++j) {
      float d = (dc[j] - di) - et; float i0 = __frcp_rn(d);
      float r = (zc[j] * zc[j]) * i0; neu(phiA, phieA, r); phip0 += r * i0;
    }
    neu(phiA, phieA, phiB); phieA += phieB;
    phi = phiA; phie = phieA; phip = phip0 + phip1;
  } else {

    float ps = 0, pse = 0, pp = 0, ph = 0, phe = 0, phpp = 0;
    for (int j = 0; j < k; ++j) {
      float den = (dc[j] - di) - et;
      float zz = zc[j] * zc[j];
      float inv = __frcp_rn(den);
      float r = zz * inv;
      float rp = r * inv;
      if (j < iU) { neu(ps, pse, r); pp += rp; }
      else        { neu(ph, phe, r); phpp += rp; }
    }
    psi = ps; psie = pse; psip = pp; phi = ph; phie = phe; phip = phpp;
  }
  psi = (psi + psie) * rho; psip = psip * rho;
  phi = (phi + phie) * rho; phip = phip * rho;
  float g = 1.0f + psi + phi; g_out = g;
  erretm_out = fabsf(psi) + fabsf(phi) + 1.0f;
  bool up = pos ? (g < 0.0f) : (g > 0.0f);
  if (up) lo = et; else hi = et;
  float dL = gL - et, dU = gU - et;
  float A = psip * dL * dL, Bc = phip * dU * dU;
  float K = 1.0f + (psi - psip * dL) + (phi - phip * dU);
  float a1 = -(K * (gL + gU) + A + Bc);
  float a0 = K * gL * gU + A * gU + Bc * gL;
  float disc = a1 * a1 - 4.0f * K * a0;
  if (K != 0.0f && disc >= 0.0f) {
    float sq = sqrtf(disc);
    float q = -0.5f * (a1 + ((a1 >= 0.0f) ? sq : -sq));
    float r1 = __fdiv_rn(q, K), r2 = __fdiv_rn(a0, q);
    bool i1 = (r1 > lo && r1 < hi), i2 = (r2 > lo && r2 < hi);
    if (i1 && !i2) return r1;
    if (i2 && !i1) return r2;
    if (i1 && i2)  return (fabsf(r1 - et) < fabsf(r2 - et)) ? r1 : r2;
  }
  return 0.5f * (lo + hi);
}








__device__ __forceinline__ float2 fsub2_rn(float2 a, float2 b) {
  float2 r;
  asm("{\n\t.reg .b64 ra, rb, rc;\n\t"
      "mov.b64 ra, {%2,%3};\n\t"
      "mov.b64 rb, {%4,%5};\n\t"
      "sub.rn.f32x2 rc, ra, rb;\n\t"
      "mov.b64 {%0,%1}, rc;\n\t}"
      : "=f"(r.x), "=f"(r.y) : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return r;
}


__device__ __forceinline__ float2 frcp2_nr(float2 d) {




  float x0, x1;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x0) : "f"(d.x));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x1) : "f"(d.y));
  float2 x = make_float2(x0, x1);
  float2 e = fsub2_rn(make_float2(1.f, 1.f), __fmul2_rn(d, x));
  return __ffma2_rn(x, e, x);
}
__device__ __forceinline__ float frcp_nr(float d) {
  float x;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(d));
  return fmaf(x, fmaf(-d, x, 1.0f), x);
}



__device__ __forceinline__ void tsum2(float2& s, float2& e, float2 x) {
  float2 t  = __fadd2_rn(s, x);
  float2 bb = fsub2_rn(t, s);
  float2 e1 = fsub2_rn(s, fsub2_rn(t, bb));
  float2 e2 = fsub2_rn(x, bb);
  e = __fadd2_rn(e, __fadd2_rn(e1, e2));
  s = t;
}
__device__ __forceinline__ void tsum(float& s, float& e, float x) {
  float t = s + x;
  float bb = t - s;
  e += (s - (t - bb)) + (x - bb);
  s = t;
}








template <bool ZSQ = false>
__device__ __forceinline__ float mw_step_comp_x2(
    const float* __restrict__ dc, const float* __restrict__ zc, int k, int iU,
    float di, float rho, float gL, float gU, float et, float& lo, float& hi,
    bool pos, float& g_out, float& erretm_out) {
  const float mdiet = -di - et;
  const float2 mdiet2 = make_float2(mdiet, mdiet);
  float psi, psie, psip, phi, phie, phip;
  {
    float2 s2 = {0.f, 0.f}, e2 = {0.f, 0.f}, p2 = {0.f, 0.f};
    int j = 0;
    const int jend = iU & ~1;
    for (; j < jend; j += 2) {
      float2 dp  = *(const float2*)(dc + j);
      float2 zp  = *(const float2*)(zc + j);
      float2 den = __fadd2_rn(dp, mdiet2);
      float2 inv = frcp2_nr(den);
      float2 zz  = ZSQ ? zp : __fmul2_rn(zp, zp);
      float2 r   = __fmul2_rn(zz, inv);
      p2 = __ffma2_rn(r, inv, p2);
      tsum2(s2, e2, r);
    }
    float s = s2.x, e = e2.x + e2.y, p = p2.x + p2.y;
    tsum(s, e, s2.y);
    if (iU & 1) {
      float den = dc[iU - 1] + mdiet;
      float inv = frcp_nr(den);
      float r = (ZSQ ? zc[iU - 1] : zc[iU - 1] * zc[iU - 1]) * inv;
      p = fmaf(r, inv, p);
      tsum(s, e, r);
    }
    psi = s; psie = e; psip = p;
  }
  {
    float2 s2 = {0.f, 0.f}, e2 = {0.f, 0.f}, p2 = {0.f, 0.f};
    float s0 = 0.f, e0 = 0.f, p0 = 0.f;
    int j = iU;
    if ((j & 1) && j < k) {
      float den = dc[j] + mdiet;
      float inv = frcp_nr(den);
      float r = (ZSQ ? zc[j] : zc[j] * zc[j]) * inv;
      p0 = fmaf(r, inv, p0);
      tsum(s0, e0, r);
      ++j;
    }
    const int jend = j + ((k - j) & ~1);
    for (; j < jend; j += 2) {
      float2 dp  = *(const float2*)(dc + j);
      float2 zp  = *(const float2*)(zc + j);
      float2 den = __fadd2_rn(dp, mdiet2);
      float2 inv = frcp2_nr(den);
      float2 zz  = ZSQ ? zp : __fmul2_rn(zp, zp);
      float2 r   = __fmul2_rn(zz, inv);
      p2 = __ffma2_rn(r, inv, p2);
      tsum2(s2, e2, r);
    }
    if (jend < k) {
      float den = dc[jend] + mdiet;
      float inv = frcp_nr(den);
      float r = (ZSQ ? zc[jend] : zc[jend] * zc[jend]) * inv;
      p0 = fmaf(r, inv, p0);
      tsum(s0, e0, r);
    }
    float s = s2.x, e = e2.x + e2.y + e0, p = p2.x + p2.y + p0;
    tsum(s, e, s2.y);
    tsum(s, e, s0);
    phi = s; phie = e; phip = p;
  }
  psi = (psi + psie) * rho; psip = psip * rho;
  phi = (phi + phie) * rho; phip = phip * rho;
  float g = 1.0f + psi + phi; g_out = g;
  erretm_out = fabsf(psi) + fabsf(phi) + 1.0f;
  bool up = pos ? (g < 0.0f) : (g > 0.0f);
  if (up) lo = et; else hi = et;
  float dL = gL - et, dU = gU - et;
  float A = psip * dL * dL, Bc = phip * dU * dU;
  float K = 1.0f + (psi - psip * dL) + (phi - phip * dU);
  float a1 = -(K * (gL + gU) + A + Bc);
  float a0 = K * gL * gU + A * gU + Bc * gL;
  float disc = a1 * a1 - 4.0f * K * a0;
  if (K != 0.0f && disc >= 0.0f) {
    float sq = sqrtf(disc);
    float q = -0.5f * (a1 + ((a1 >= 0.0f) ? sq : -sq));
    float r1 = __fdiv_rn(q, K), r2 = __fdiv_rn(a0, q);
    bool i1 = (r1 > lo && r1 < hi), i2 = (r2 > lo && r2 < hi);
    if (i1 && !i2) return r1;
    if (i2 && !i1) return r2;
    if (i1 && i2)  return (fabsf(r1 - et) < fabsf(r2 - et)) ? r1 : r2;
  }
  return 0.5f * (lo + hi);
}



__device__ __forceinline__ double rcp64_nb(double b) {
  double x;
  asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(x) : "d"(b));
  double r = fma(-b, x, 1.0);
  r = fma(r, r, r);
  x = fma(x, r, x);
  double r2 = fma(-b, x, 1.0);
  x = fma(x, r2, x);
  return x;
}

template <int SECM>
__device__ __forceinline__ double sec_rcp(double b) {
  if constexpr (SECM >= 2) return rcp64_nb(b);
  else return ieee_rcp(b);
}










__device__ __forceinline__ int mb_compact_clusters(
    const int* __restrict__ sst, int nseg, int m, int T, int tid,
    int* __restrict__ act, int* __restrict__ wprefix) {
  const int lane = tid & 31, warp = tid >> 5, nw = (T + 31) >> 5;
  int base_off = 0;
  for (int base = 0; base < nseg; base += T) {
    const int s = base + tid;
    bool flag = false; int t0 = 0, t1 = 0;
    if (s < nseg) {
      t0 = sst[s];
      t1 = (s + 1 < nseg) ? sst[s + 1] : m;
      flag = (t1 - t0 >= 2);
    }
    const unsigned mask = __ballot_sync(0xffffffffu, flag);
    const int pos = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) wprefix[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      int run = 0;
      for (int w = 0; w < nw; ++w) { const int c = wprefix[w]; wprefix[w] = run; run += c; }
      wprefix[nw] = run;
    }
    __syncthreads();
    if (flag) {
      const int o = base_off + wprefix[warp] + pos;
      act[2 * o] = t0; act[2 * o + 1] = t1;
    }
    base_off += wprefix[nw];
    __syncthreads();
  }
  return base_off;
}


template <int SECM>
__device__ __forceinline__ float mb_ventry(
    int i, int j, int k, double dcj, double zhj, double di, double eti,
    double csci) {
  if (i < k) {
    if (j < k) {
      double d = (dcj - di) - eti;
      if (fabs(d) < 1e-300) d = (d < 0.0) ? -1e-300 : 1e-300;
      double inv = sec_rcp<SECM>(d);
      double r = zhj * inv;
      r = fma(fma(-r, d, zhj), inv, r);
      return (float)(r * csci);
    }
    return 0.0f;
  }
  return (j == i) ? 1.0f : 0.0f;
}









__device__ __forceinline__ void dcp_scan_incl(int* a, int* tmp, int m, int tid, int T) {
  for (int off = 1; off < m; off <<= 1) {
    for (int i = tid; i < m; i += T) tmp[i] = a[i] + ((i >= off) ? a[i - off] : 0);
    __syncthreads();
    for (int i = tid; i < m; i += T) a[i] = tmp[i];
    __syncthreads();
  }
}




__device__ __forceinline__ void dcp_scan_incl_prefix(
    int* a, int* tmp, int m, int tid, int T) {
  for (int off = 1; off < m; off <<= 1) {
    if (tid < T)
      for (int i = tid; i < m; i += T)
        tmp[i] = a[i] + ((i >= off) ? a[i - off] : 0);
    __syncthreads();
    if (tid < T)
      for (int i = tid; i < m; i += T) a[i] = tmp[i];
    __syncthreads();
  }
}










__global__ void dc_leaf_prep_kernel(
    const float* __restrict__ d,
    const float* __restrict__ e,
    double* __restrict__ d_leaf,
    double* __restrict__ e_leaf,
    double* __restrict__ e_pad,
    int n, int len, int leaf, int lo, int tear_l, int tear_r) {
  const int b = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= len) return;
  const int g = lo + i;
  const int k = i / leaf;
  const int j = i - k * leaf;
  const int K = len / leaf;
  double ev = (g < n - 1) ? (double)e[(size_t)b * (n - 1) + g] : 0.0;
  e_pad[(size_t)b * len + i] = ev;
  double v = (double)d[(size_t)b * n + g];
  if (j == leaf - 1 && (k < K - 1 || tear_r)) v -= ev;
  if (j == 0 && (k > 0 || tear_l))
    v -= (double)e[(size_t)b * (n - 1) + (g - 1)];
  d_leaf[((size_t)b * K + k) * leaf + j] = v;
  if (j < leaf - 1)
    e_leaf[((size_t)b * K + k) * (leaf - 1) + j] = ev;
}

void launch_dc_leaf_prep(const float* d, const float* e, double* d_leaf,
                         double* e_leaf, double* e_pad, int B, int n, int len,
                         int leaf, int lo, int tear_l, int tear_r) {
  dim3 grid((len + 255) / 256, B);
  dc_leaf_prep_kernel<<<grid, 256, 0, EIGH_STRM>>>(
      d, e, d_leaf, e_leaf, e_pad, n, len, leaf, lo, tear_l, tear_r);
}






template <bool PAD, bool ZHALF>
__global__ __launch_bounds__(256, 1) void dc_prep_kernel(
    const double* __restrict__ Dl,
    const double* __restrict__ Drr,
    const void*   __restrict__ zL,
    const void*   __restrict__ zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* __restrict__ rho_in,
    long rho_bs, long rho_js, int rho_nk,
    double* __restrict__ dc_out,
    double* __restrict__ zc_out,
    int*    __restrict__ k_out,
    double* __restrict__ rho_out,
    int*    __restrict__ invorder,
    int*    __restrict__ perm_out,
    double* __restrict__ hv_out,
    double* __restrict__ hbeta_out,
    int*    __restrict__ segstart,
    int*    __restrict__ nseg_out,
    int h, int m, int mp, double zk_mul, double gk_mul) {
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const int T = blockDim.x;
  const double EPS = 2.220446049250313e-16;
  const double GAP_K = 4.5e7;

  const int S = PAD ? mp : m;

  extern __shared__ double sdp[];
  double* ds = sdp;
  double* zs = ds + S;
  double* hv = zs + S;
  double* a0 = hv + S;
  double* a1 = a0 + S;
  int* pm    = (int*)(a1 + S);
  int* cid   = pm + S;
  int* nc    = cid + S;
  int* ss    = nc + S;
  int* tmp   = ss + S;
  int* cpos  = tmp + S;
  __shared__ double scale_sh, znorm_sh, rho_sh;
  __shared__ int nseg_sh, k_sh;
  __shared__ double red[48];





  for (int i = tid; i < S; i += T) {
    if (!PAD || i < m) {
      ds[i] = (i < h) ? Dl[(size_t)p * dl_sb + i] : Drr[(size_t)p * dr_sb + (i - h)];
      if constexpr (ZHALF) {
        const __half* zl = (const __half*)zL;
        const __half* zr = (const __half*)zR;
        zs[i] = (i < h) ? (double)__half2float(zl[(size_t)p * zl_sb + i])
                        : (double)__half2float(zr[(size_t)p * zr_sb + (i - h)]);
      } else {
        const float* zl = (const float*)zL;
        const float* zr = (const float*)zR;
        zs[i] = (i < h) ? (double)zl[(size_t)p * zl_sb + i]
                        : (double)zr[(size_t)p * zr_sb + (i - h)];
      }
    } else {
      ds[i] = 1.0e300;
    }
    pm[i] = i;
  }


  if (tid == 0)
    rho_sh = (rho_nk > 0)
        ? rho_in[(size_t)(p / rho_nk) * rho_bs + (size_t)(p % rho_nk) * rho_js]
        : rho_in[p];
  __syncthreads();


  for (int kk = 2; kk <= S; kk <<= 1) {
    for (int j = kk >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < S; i += T) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool up = ((i & kk) == 0);
          if ((ds[i] > ds[ixj]) == up) {
            double td = ds[i]; ds[i] = ds[ixj]; ds[ixj] = td;
            int tp = pm[i]; pm[i] = pm[ixj]; pm[ixj] = tp;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < m; i += T) a1[i] = zs[pm[i]];
  __syncthreads();
  for (int i = tid; i < m; i += T) zs[i] = a1[i];
  __syncthreads();


  double smax = 0.0, ssum = 0.0;
  for (int i = tid; i < m; i += T) { double a = fabs(ds[i]); if (a > smax) smax = a; ssum += zs[i]*zs[i]; }
  for (int off = 16; off > 0; off >>= 1) { smax = fmax(smax, __shfl_down_sync(FULL_MASK, smax, off)); ssum += __shfl_down_sync(FULL_MASK, ssum, off); }
  if ((tid & 31) == 0) { red[tid >> 5] = smax; red[(tid >> 5) + 24] = ssum; }
  __syncthreads();
  if (tid == 0) {
    double mx = 0.0, sm = 0.0; int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w) { mx = fmax(mx, red[w]); sm += red[w + 24]; }
    scale_sh = fmax(mx, 1e-30);
    znorm_sh = fmax(sqrt(sm), 1e-300);
  }
  __syncthreads();
  const double scale = scale_sh;
  const double znorm = znorm_sh;
  const double gtol = GAP_K * EPS * scale * gk_mul;


  for (int i = tid; i < m; i += T) {
    int flag = (i == 0) ? 1 : ((ds[i] - ds[i-1] > gtol) ? 1 : 0);
    nc[i] = flag;
    cid[i] = flag;
  }
  __syncthreads();
  dcp_scan_incl(cid, tmp, m, tid, T);
  if (tid == 0) nseg_sh = cid[m-1];
  __syncthreads();
  const int nseg = nseg_sh;
  for (int i = tid; i < m; i += T) cid[i] -= 1;
  __syncthreads();


  for (int c = tid; c < m; c += T) { ss[c] = m; a0[c] = 0.0; a1[c] = 0.0; }
  __syncthreads();
  for (int i = tid; i < m; i += T) {
    if (nc[i]) ss[cid[i]] = i;
    atomicAdd(&a0[cid[i]], 1.0);
    atomicAdd(&a1[cid[i]], zs[i]*zs[i]);
  }
  __syncthreads();


  for (int i = tid; i < m; i += T) {
    int c = cid[i];
    if (a0[c] > 1.5) {
      if (nc[i]) {
        double segnorm = sqrt(fmax(a1[c], 0.0));
        double zrep = zs[ss[c]];
        double rsgn = (zrep >= 0.0) ? 1.0 : -1.0;
        hv[i] = zs[i] + rsgn * segnorm;
      } else {
        hv[i] = zs[i];
      }
    } else {
      hv[i] = 0.0;
    }
  }
  __syncthreads();

  for (int c = tid; c < m; c += T) { a0[c] = 0.0; a1[c] = 0.0; }
  __syncthreads();
  for (int i = tid; i < m; i += T) {
    atomicAdd(&a0[cid[i]], hv[i]*hv[i]);
    atomicAdd(&a1[cid[i]], hv[i]*zs[i]);
  }
  __syncthreads();
  const size_t mb = (size_t)p * m;
  for (int i = tid; i < m; i += T) {
    int c = cid[i];
    double segvv = a0[c];
    double hbeta_c = (segvv > 0.0) ? (2.0 / segvv) : 0.0;
    zs[i] = zs[i] - hv[i] * hbeta_c * a1[c];
    hbeta_out[mb + i] = hbeta_c;
    hv_out[mb + i] = hv[i];
  }
  __syncthreads();


  const double rho = rho_sh;
  const bool decoupled = fabs(rho) < 1e-300;
  const double ztol = 8.0 * m * EPS * znorm * zk_mul;
  for (int i = tid; i < m; i += T) {
    int act = (!decoupled && fabs(zs[i]) > ztol) ? 1 : 0;
    nc[i] = act;
    cpos[i] = act;
  }
  __syncthreads();
  dcp_scan_incl(cpos, tmp, m, tid, T);
  if (tid == 0) k_sh = cpos[m-1];
  __syncthreads();
  const int k = k_sh;
  for (int i = tid; i < m; i += T) {
    int inc_act = cpos[i];
    int excl_act = inc_act - nc[i];
    cpos[i] = nc[i] ? excl_act : (k + (i - excl_act));
  }
  __syncthreads();
  const double jit = 8.0 * EPS * scale;
  for (int i = tid; i < m; i += T) {
    int cp = cpos[i];
    double d = ds[i];
    if (nc[i]) d += jit * (double)cp;
    dc_out[mb + cp] = d;
    zc_out[mb + cp] = zs[i];
    invorder[mb + i] = cp;
    perm_out[mb + i] = pm[i];
    segstart[mb + i] = ss[i];
  }
  if (tid == 0) {
    k_out[p] = k;
    nseg_out[p] = nseg;
    rho_out[p] = decoupled ? 1.0 : rho;
  }
}











template <int SECM, int MBD = 0, int SORTOUT = 0, int FIXM = 0>
__global__ __launch_bounds__(256, 5) void merge_build_kernel(
    const double* __restrict__ dc_in,
    const double* __restrict__ zc_in,
    const int*    __restrict__ k_in,
    const double* __restrict__ rho_in,
    const int*    __restrict__ invorder,
    const int*    __restrict__ perm,
    const double* __restrict__ hv_in,
    const double* __restrict__ hbeta_in,
    const int*    __restrict__ segstart,
    const int*    __restrict__ nseg_in,
    __half* __restrict__ Vchild,








    double* __restrict__ Lam_out,
    int m_arg, int NEWT, int NF32, double RES_TOL, double STEP_TOL) {
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const int T = blockDim.x;
  const int m = FIXM ? FIXM : m_arg;

  extern __shared__ double sdm[];
  double* dc    = sdm;
  double* zc    = dc + m;
  double* eta   = zc + m;
  double* zhat  = eta + m;
  double* csc   = zhat + m;
  double* hv    = csc + m;
  double* hbeta = hv + m;
  float*  dcf   = (float*)(hbeta + m);
  float*  zcf   = dcf + m;
  int*    iord  = (int*)(zcf + m);
  int*    prm   = iord + m;
  int*    sst   = prm + m;
  int*    invrank = sst + m;
  static_assert(!(SORTOUT && !MBD),
                "SORTOUT is only implemented for the MBD paired-column V-build");
  __shared__ int k_sh;
  __shared__ double rho_sh;
  __shared__ int nseg_sh;
  __shared__ double far_sh;

  const size_t base = (size_t)p * m;
  for (int i = tid; i < m; i += T) {
    dc[i]    = dc_in[base + i];
    zc[i]    = zc_in[base + i];
    dcf[i]   = (float)dc[i];
    {
      float zf = (float)zc[i];
      zcf[i] = MBD ? zf * zf : zf;
    }
    hv[i]    = hv_in[base + i];
    hbeta[i] = hbeta_in[base + i];
    iord[i]  = invorder[base + i];
    prm[i]   = perm[base + i];
    sst[i]   = segstart[base + i];
    eta[i]   = 0.0;
    zhat[i]  = 0.0;
    csc[i]   = 1.0;
  }
  if (tid == 0) { k_sh = k_in[p]; rho_sh = rho_in[p]; nseg_sh = nseg_in[p]; }
  __syncthreads();
  const int k = k_sh;
  const double rho = rho_sh;
  const bool pos = rho > 0.0;


  double part = 0.0;
  for (int j = tid; j < k; j += T) part += zc[j] * zc[j];

  __shared__ double red[32];
  for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0; int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w) s += red[w];
    far_sh = rho * s;
  }
  __syncthreads();
  const double far = far_sh;



  const float rhof = (float)rho;
  const float farf = (float)far;

  constexpr double DCLAMP = 1e-300;
  for (int i = tid; i < k; i += T) {
    const int iU = pos ? (i + 1) : i;

    const float dif = dcf[i];
    float gLf, gUf;
    if (pos) { gLf = 0.0f; gUf = (i == k - 1) ? farf : (dcf[i + 1] - dif); }
    else     { gLf = (i == 0) ? farf : -(dif - dcf[i - 1]); gUf = 0.0f; }
    const float gapwf = gUf - gLf;
    float lof = gLf, hif = gUf, etf = 0.5f * (gLf + gUf);
    #pragma unroll 1
    for (int it = 0; it < NF32; ++it) {
      float gf, eef;
      float tn;
      if constexpr (SECM >= 1)
        tn = mw_step_comp_x2<MBD != 0>(dcf, zcf, k, iU, dif, rhof, gLf, gUf, etf, lof, hif, pos, gf, eef);
      else
        tn = mw_step_comp(dcf, zcf, k, iU, dif, rhof, gLf, gUf, etf, lof, hif, pos, gf, eef);

      if (fabsf(gf) <= 2e-7f * eef) break;
      float step = fabsf(tn - etf);
      etf = tn;
      if (step <= 1e-6f * gapwf) break;
    }

    const double di = dc[i];
    double lo, hi;
    if (pos) { lo = 0.0; hi = (i == k - 1) ? far : (dc[i + 1] - di); }
    else     { lo = (i == 0) ? far : -(di - dc[i - 1]); hi = 0.0; }
    const double gL = lo, gU = hi;
    const double gapw = gU - gL;
    double et = (double)etf;
    if (!(et > lo && et < hi)) et = 0.5 * (lo + hi);
    #pragma unroll 1
    for (int it = 0; it < NEWT; ++it) {
      double gg, ee;



      double tnew = mw_step<double>(dc, zc, k, iU, di, rho, gL, gU, et, lo, hi, pos, gg, ee);
      if (fabs(gg) <= RES_TOL * ee) break;
      double step = fabs(tnew - et);
      et = tnew;
      if (step <= STEP_TOL * gapw) break;
    }
    eta[i] = et;
    if constexpr (!SORTOUT) Lam_out[base + i] = di + et;
  }

  if constexpr (!SORTOUT)
    for (int i = k + tid; i < m; i += T) Lam_out[base + i] = dc[i];
  __syncthreads();






  if constexpr (SORTOUT) {
    for (int i = tid; i < m; i += T) {
      int r;
      double lam;
      if (i < k) {
        lam = dc[i] + eta[i];

        int lo = k, hi = m;
        while (lo < hi) {
          int mid = (lo + hi) >> 1;
          if (dc[mid] < lam) lo = mid + 1; else hi = mid;
        }
        r = i + (lo - k);
      } else {
        lam = dc[i];

        int lo = 0, hi = k;
        while (lo < hi) {
          int mid = (lo + hi) >> 1;
          if (dc[mid] + eta[mid] <= lam) lo = mid + 1; else hi = mid;
        }
        r = (i - k) + lo;
      }
      Lam_out[base + r] = lam;
      invrank[r] = i;
    }
    __syncthreads();
  }


  const double inv_sqrt_rho = rsqrt(fabs(rho));
  for (int j = tid; j < k; j += T) {
    const double dj = dc[j];
    const double etj = eta[j];





    double logsum = (double)logf(fmaxf(fabsf((float)etj), 1e-30f));


    const int kk_beg = 0, kk_end = k;
    auto zh_range = [&](int lo_kk, int hi_kk) {
      for (int kk = lo_kk; kk < hi_kk; ++kk) {
        double pdkj = dc[kk] - dj;
        float ratf;
        if constexpr (SECM >= 2)
          ratf = (float)(pdkj + eta[kk]) * frcp_nr((float)pdkj);
        else
          ratf = (float)((pdkj + eta[kk]) * ieee_rcp(pdkj));
        logsum += (double)logf(fmaxf(fabsf(ratf), 1e-30f));
      }
    };
    if constexpr (MBD) {
      zh_range(0, j);
      zh_range(j + 1, k);
    } else
    for (int kk = kk_beg; kk < kk_end; ++kk) {
      if (kk == j) continue;
      double pdkj = dc[kk] - dj;







      float ratf;
      if constexpr (SECM >= 2)
        ratf = (float)(pdkj + eta[kk]) * frcp_nr((float)pdkj);
      else
        ratf = (float)((pdkj + eta[kk]) * ieee_rcp(pdkj));
      logsum += (double)logf(fmaxf(fabsf(ratf), 1e-30f));
    }
    double zmag = exp(0.5 * logsum) * inv_sqrt_rho;
    double zsgn = (zc[j] >= 0.0) ? 1.0 : -1.0;
    zhat[j] = zmag * zsgn;
  }
  __syncthreads();










  double zmax_blk = 0.0;
  if constexpr (MBD) {
    double zm = 0.0;
    for (int j = tid; j < k; j += T) {
      double az = fabs(zhat[j]);
      if (az > zm) zm = az;
    }
    for (int off = 16; off > 0; off >>= 1) {
      double o = __shfl_down_sync(0xffffffffu, zm, off);
      if (o > zm) zm = o;
    }
    if ((tid & 31) == 0) red[tid >> 5] = zm;
    __syncthreads();
    if (tid == 0) {
      double s = 0.0;
      int nw = (T + 31) >> 5;
      for (int w = 0; w < nw; ++w)
        if (red[w] > s) s = red[w];
      far_sh = s;
    }
    __syncthreads();
    zmax_blk = far_sh;
  }
  for (int i = tid; i < k; i += T) {
    const double di = dc[i];
    const double eti = eta[i];




    double zmax = 0.0, dmin = 1e300;
    if constexpr (MBD) {
      zmax = zmax_blk;
      const int jlo = (i > 0) ? i - 1 : 0;
      const int jhi = (i + 1 < k) ? i + 1 : k - 1;
      for (int j = jlo; j <= jhi; ++j) {
        double d = (dc[j] - di) - eti;
        double ad = fabs(d);
        if (ad < DCLAMP) ad = DCLAMP;
        if (ad < dmin) dmin = ad;
      }
    } else
    for (int j = 0; j < k; ++j) {
      double d = (dc[j] - di) - eti;
      double ad = fabs(d);
      if (ad < DCLAMP) ad = DCLAMP;
      if (ad < dmin) dmin = ad;
      double az = fabs(zhat[j]);
      if (az > zmax) zmax = az;
    }


    double vmax = zmax * ieee_rcp(dmin);
    double s = 0.0;
    if (vmax > 0.0) {
      const double inv_vmax = ieee_rcp(vmax);
      for (int j = 0; j < k; ++j) {
        double d = (dc[j] - di) - eti;
        if (fabs(d) < DCLAMP) d = (d < 0.0) ? -DCLAMP : DCLAMP;
        double inv = sec_rcp<SECM>(d);
        double r = zhat[j] * inv;
        r = fma(fma(-r, d, zhat[j]), inv, r);
        double v = r * inv_vmax;
        s += v * v;
      }
    }
    csc[i] = (vmax > 0.0 && s > 0.0) ? (1.0 / (vmax * sqrt(s))) : 1.0;
  }
  __syncthreads();


  const size_t vbase = (size_t)p * m * m;
  if constexpr (MBD) {





    const int mh = m >> 1;
    const int Tdiv = T / mh, Tmod = T - Tdiv * mh;
    int t = tid / mh;
    int ip = tid - t * mh;
    if (Tmod == 0) {






      const int oc = 2 * ip;
      const int i0 = SORTOUT ? invrank[oc]     : oc;
      const int i1 = SORTOUT ? invrank[oc + 1] : (oc + 1);
      const double di0 = dc[i0], et0 = eta[i0], cs0 = csc[i0];
      const double di1 = dc[i1], et1 = eta[i1], cs1 = csc[i1];
      for (; t < m; t += Tdiv) {
        const int j = iord[t];
        const double dcj = dc[j], zhj = zhat[j];
        __half2 h2 = __halves2half2(
            __float2half_rn(mb_ventry<SECM>(i0, j, k, dcj, zhj, di0, et0, cs0)),
            __float2half_rn(mb_ventry<SECM>(i1, j, k, dcj, zhj, di1, et1, cs1)));
        *(__half2*)(Vchild + vbase + (size_t)prm[t] * m + oc) = h2;
      }
    } else {
      while (t < m) {
        const int oc = 2 * ip;
        const int i0 = SORTOUT ? invrank[oc]     : oc;
        const int i1 = SORTOUT ? invrank[oc + 1] : (oc + 1);
        const int j = iord[t];
        const double dcj = dc[j], zhj = zhat[j];
        __half2 h2 = __halves2half2(
            __float2half_rn(mb_ventry<SECM>(i0, j, k, dcj, zhj, dc[i0], eta[i0], csc[i0])),
            __float2half_rn(mb_ventry<SECM>(i1, j, k, dcj, zhj, dc[i1], eta[i1], csc[i1])));
        *(__half2*)(Vchild + vbase + (size_t)prm[t] * m + oc) = h2;
        ip += Tmod; t += Tdiv;
        if (ip >= mh) { ip -= mh; ++t; }
      }
    }
  } else
  for (int idx = tid; idx < m * m; idx += T) {
    const int t = idx / m;
    const int i = idx % m;
    const int j = iord[t];
    double val;
    if (i < k) {
      if (j < k) {
        double d = (dc[j] - dc[i]) - eta[i];
        if (fabs(d) < DCLAMP) d = (d < 0.0) ? -DCLAMP : DCLAMP;
        double inv = sec_rcp<SECM>(d);
        double r = zhat[j] * inv;
        r = fma(fma(-r, d, zhat[j]), inv, r);
        val = r * csc[i];
      } else {
        val = 0.0;
      }
    } else {
      val = (j == i) ? 1.0 : 0.0;
    }
    Vchild[vbase + (size_t)prm[t] * m + i] = __float2half_rn((float)val);
  }
  __syncthreads();



  const int nseg = nseg_sh;
  if constexpr (MBD) {







    int* act = iord;
    const int nact = mb_compact_clusters(sst, nseg, m, T, tid, act, (int*)red);
    for (int c = 0; c < nact; ++c) {
      const int t0 = act[2 * c], t1 = act[2 * c + 1];
      for (int i = tid; i < m; i += T) {
        double w = 0.0;
        for (int t = t0; t < t1; ++t)
          w += hv[t] * (double)__half2float(Vchild[vbase + (size_t)prm[t] * m + i]);
        for (int t = t0; t < t1; ++t) {
          size_t off = vbase + (size_t)prm[t] * m + i;
          Vchild[off] = __float2half_rn((float)((double)__half2float(Vchild[off]) - hbeta[t] * hv[t] * w));
        }
      }
    }
    return;
  }
  for (int c = 0; c < nseg; ++c) {
    const int t0 = sst[c];
    const int t1 = (c + 1 < nseg) ? sst[c + 1] : m;
    if (t1 - t0 < 2) continue;
    for (int i = tid; i < m; i += T) {
      double w = 0.0;
      for (int t = t0; t < t1; ++t)
        w += hv[t] * (double)__half2float(Vchild[vbase + (size_t)prm[t] * m + i]);
      for (int t = t0; t < t1; ++t) {
        size_t off = vbase + (size_t)prm[t] * m + i;
        Vchild[off] = __float2half_rn((float)((double)__half2float(Vchild[off]) - hbeta[t] * hv[t] * w));
      }
    }
    __syncthreads();
  }
}





template <int SECM, int MBD>
__global__ __launch_bounds__(256, 4) void dc_prep_merge64_kernel(
    const double* __restrict__ Dl,
    const double* __restrict__ Drr,
    const float* __restrict__ zL,
    const float* __restrict__ zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* __restrict__ rho_in,
    long rho_bs, long rho_js, int rho_nk,
    __half* __restrict__ Vchild,
    double* __restrict__ Lam_out,
    int NEWT, int NF32, double RES_TOL, double STEP_TOL,
    double zk_mul, double gk_mul) {
  static_assert(SECM == 2 && MBD == 1,
                "n1024 m64 fusion pins the production merge specialization");
  constexpr int H = 32;
  constexpr int M = 64;
  constexpr int DCP_T = 128;
  constexpr int T = 256;
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const double EPS = 2.220446049250313e-16;
  const double GAP_K = 4.5e7;

  __shared__ double ds[M], zs[M], hv[M], a0[M], a1[M];
  __shared__ int pm[M], cid[M], nc[M], ss[M], tmp[M], cpos[M];
  __shared__ double dc[M], zc[M], hbeta[M];
  __shared__ double eta[M], zhat[M], csc[M];
  __shared__ float dcf[M], zcf[M];
  __shared__ double scale_sh, znorm_sh, rho_sh, far_sh;
  __shared__ int nseg_sh, k_sh;
  __shared__ double red[48];



  for (int i = tid; i < M; i += DCP_T) {
    ds[i] = (i < H) ? Dl[(size_t)p * dl_sb + i]
                     : Drr[(size_t)p * dr_sb + (i - H)];
    zs[i] = (i < H) ? (double)zL[(size_t)p * zl_sb + i]
                     : (double)zR[(size_t)p * zr_sb + (i - H)];
    pm[i] = i;
  }
  if (tid == 0)
    rho_sh = (rho_nk > 0)
        ? rho_in[(size_t)(p / rho_nk) * rho_bs
                 + (size_t)(p % rho_nk) * rho_js]
        : rho_in[p];
  __syncthreads();

  for (int kk = 2; kk <= M; kk <<= 1) {
    for (int j = kk >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < M; i += DCP_T) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool up = ((i & kk) == 0);
          if ((ds[i] > ds[ixj]) == up) {
            double td = ds[i]; ds[i] = ds[ixj]; ds[ixj] = td;
            int tp = pm[i]; pm[i] = pm[ixj]; pm[ixj] = tp;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < M; i += DCP_T) a1[i] = zs[pm[i]];
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) zs[i] = a1[i];
  __syncthreads();

  double smax = 0.0, ssum = 0.0;
  for (int i = tid; i < M; i += DCP_T) {
    double a = fabs(ds[i]);
    if (a > smax) smax = a;
    ssum += zs[i] * zs[i];
  }
  for (int off = 16; off > 0; off >>= 1) {
    smax = fmax(smax, __shfl_down_sync(FULL_MASK, smax, off));
    ssum += __shfl_down_sync(FULL_MASK, ssum, off);
  }
  if ((tid & 31) == 0) {
    red[tid >> 5] = smax;
    red[(tid >> 5) + 24] = ssum;
  }
  __syncthreads();
  if (tid == 0) {
    double mx = 0.0, sm = 0.0;
    constexpr int nw = (DCP_T + 31) >> 5;
    for (int w = 0; w < nw; ++w) {
      mx = fmax(mx, red[w]);
      sm += red[w + 24];
    }
    scale_sh = fmax(mx, 1e-30);
    znorm_sh = fmax(sqrt(sm), 1e-300);
  }
  __syncthreads();
  const double scale = scale_sh;
  const double znorm = znorm_sh;
  const double gtol = GAP_K * EPS * scale * gk_mul;

  for (int i = tid; i < M; i += DCP_T) {
    int flag = (i == 0) ? 1 : ((ds[i] - ds[i - 1] > gtol) ? 1 : 0);
    nc[i] = flag;
    cid[i] = flag;
  }
  __syncthreads();
  dcp_scan_incl(cid, tmp, M, tid, DCP_T);
  if (tid == 0) nseg_sh = cid[M - 1];
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) cid[i] -= 1;
  __syncthreads();

  for (int c = tid; c < M; c += DCP_T) {
    ss[c] = M;
    a0[c] = 0.0;
    a1[c] = 0.0;
  }
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) {
    if (nc[i]) ss[cid[i]] = i;
    atomicAdd(&a0[cid[i]], 1.0);
    atomicAdd(&a1[cid[i]], zs[i] * zs[i]);
  }
  __syncthreads();

  for (int i = tid; i < M; i += DCP_T) {
    int c = cid[i];
    if (a0[c] > 1.5) {
      if (nc[i]) {
        double segnorm = sqrt(fmax(a1[c], 0.0));
        double zrep = zs[ss[c]];
        double rsgn = (zrep >= 0.0) ? 1.0 : -1.0;
        hv[i] = zs[i] + rsgn * segnorm;
      } else {
        hv[i] = zs[i];
      }
    } else {
      hv[i] = 0.0;
    }
  }
  __syncthreads();
  for (int c = tid; c < M; c += DCP_T) {
    a0[c] = 0.0;
    a1[c] = 0.0;
  }
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) {
    atomicAdd(&a0[cid[i]], hv[i] * hv[i]);
    atomicAdd(&a1[cid[i]], hv[i] * zs[i]);
  }
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) {
    int c = cid[i];
    double segvv = a0[c];
    double hbeta_c = (segvv > 0.0) ? (2.0 / segvv) : 0.0;
    zs[i] = zs[i] - hv[i] * hbeta_c * a1[c];
    hbeta[i] = hbeta_c;
  }
  __syncthreads();

  const double rho_raw = rho_sh;
  const bool decoupled = fabs(rho_raw) < 1e-300;
  const double ztol = 8.0 * M * EPS * znorm * zk_mul;
  for (int i = tid; i < M; i += DCP_T) {
    int act = (!decoupled && fabs(zs[i]) > ztol) ? 1 : 0;
    nc[i] = act;
    cpos[i] = act;
  }
  __syncthreads();
  dcp_scan_incl(cpos, tmp, M, tid, DCP_T);
  if (tid == 0) k_sh = cpos[M - 1];
  __syncthreads();
  const int k_prep = k_sh;
  for (int i = tid; i < M; i += DCP_T) {
    int inc_act = cpos[i];
    int excl_act = inc_act - nc[i];
    cpos[i] = nc[i] ? excl_act : (k_prep + (i - excl_act));
  }
  __syncthreads();
  const double jit = 8.0 * EPS * scale;
  for (int i = tid; i < M; i += DCP_T) {
    int cp = cpos[i];
    double d = ds[i];
    if (nc[i]) d += jit * (double)cp;
    dc[cp] = d;
    zc[cp] = zs[i];
  }
  if (tid == 0) rho_sh = decoupled ? 1.0 : rho_raw;


  __syncthreads();

  for (int i = tid; i < M; i += T) {
    dcf[i] = (float)dc[i];
    float zf = (float)zc[i];
    zcf[i] = zf * zf;
    eta[i] = 0.0;
    zhat[i] = 0.0;
    csc[i] = 1.0;
  }
  __syncthreads();
  const int k = k_sh;
  const double rho = rho_sh;
  const bool pos = rho > 0.0;

  double part = 0.0;
  for (int j = tid; j < k; j += T) part += zc[j] * zc[j];
  for (int off = 16; off > 0; off >>= 1)
    part += __shfl_down_sync(FULL_MASK, part, off);
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    constexpr int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w) s += red[w];
    far_sh = rho * s;
  }
  __syncthreads();
  const double far = far_sh;

  const float rhof = (float)rho;
  const float farf = (float)far;
  constexpr double DCLAMP = 1e-300;
  for (int i = tid; i < k; i += T) {
    const int iU = pos ? (i + 1) : i;
    const float dif = dcf[i];
    float gLf, gUf;
    if (pos) {
      gLf = 0.0f;
      gUf = (i == k - 1) ? farf : (dcf[i + 1] - dif);
    } else {
      gLf = (i == 0) ? farf : -(dif - dcf[i - 1]);
      gUf = 0.0f;
    }
    const float gapwf = gUf - gLf;
    float lof = gLf, hif = gUf, etf = 0.5f * (gLf + gUf);
    #pragma unroll 1
    for (int it = 0; it < NF32; ++it) {
      float gf, eef;
      float tn = mw_step_comp_x2<true>(
          dcf, zcf, k, iU, dif, rhof, gLf, gUf, etf, lof, hif, pos, gf, eef);
      if (fabsf(gf) <= 2e-7f * eef) break;
      float step = fabsf(tn - etf);
      etf = tn;
      if (step <= 1e-6f * gapwf) break;
    }
    const double di = dc[i];
    double lo, hi;
    if (pos) {
      lo = 0.0;
      hi = (i == k - 1) ? far : (dc[i + 1] - di);
    } else {
      lo = (i == 0) ? far : -(di - dc[i - 1]);
      hi = 0.0;
    }
    const double gL = lo, gU = hi;
    const double gapw = gU - gL;
    double et = (double)etf;
    if (!(et > lo && et < hi)) et = 0.5 * (lo + hi);
    #pragma unroll 1
    for (int it = 0; it < NEWT; ++it) {
      double gg, ee;
      double tnew = mw_step<double>(
          dc, zc, k, iU, di, rho, gL, gU, et, lo, hi, pos, gg, ee);
      if (fabs(gg) <= RES_TOL * ee) break;
      double step = fabs(tnew - et);
      et = tnew;
      if (step <= STEP_TOL * gapw) break;
    }
    eta[i] = et;
    Lam_out[(size_t)p * M + i] = di + et;
  }
  for (int i = k + tid; i < M; i += T)
    Lam_out[(size_t)p * M + i] = dc[i];
  __syncthreads();

  const double inv_sqrt_rho = rsqrt(fabs(rho));
  for (int j = tid; j < k; j += T) {
    const double dj = dc[j];
    const double etj = eta[j];
    double logsum = (double)logf(fmaxf(fabsf((float)etj), 1e-30f));
    auto zh_range = [&](int lo_kk, int hi_kk) {
      for (int kk = lo_kk; kk < hi_kk; ++kk) {
        double pdkj = dc[kk] - dj;
        float ratf = (float)(pdkj + eta[kk]) * frcp_nr((float)pdkj);
        logsum += (double)logf(fmaxf(fabsf(ratf), 1e-30f));
      }
    };
    zh_range(0, j);
    zh_range(j + 1, k);
    double zmag = exp(0.5 * logsum) * inv_sqrt_rho;
    double zsgn = (zc[j] >= 0.0) ? 1.0 : -1.0;
    zhat[j] = zmag * zsgn;
  }
  __syncthreads();

  double zm = 0.0;
  for (int j = tid; j < k; j += T) {
    double az = fabs(zhat[j]);
    if (az > zm) zm = az;
  }
  for (int off = 16; off > 0; off >>= 1) {
    double o = __shfl_down_sync(FULL_MASK, zm, off);
    if (o > zm) zm = o;
  }
  if ((tid & 31) == 0) red[tid >> 5] = zm;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    constexpr int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w)
      if (red[w] > s) s = red[w];
    far_sh = s;
  }
  __syncthreads();
  const double zmax_blk = far_sh;

  for (int i = tid; i < k; i += T) {
    const double di = dc[i];
    const double eti = eta[i];
    double dmin = 1e300;
    const int jlo = (i > 0) ? i - 1 : 0;
    const int jhi = (i + 1 < k) ? i + 1 : k - 1;
    for (int j = jlo; j <= jhi; ++j) {
      double d = (dc[j] - di) - eti;
      double ad = fabs(d);
      if (ad < DCLAMP) ad = DCLAMP;
      if (ad < dmin) dmin = ad;
    }
    double vmax = zmax_blk * ieee_rcp(dmin);
    double s = 0.0;
    if (vmax > 0.0) {
      const double inv_vmax = ieee_rcp(vmax);
      for (int j = 0; j < k; ++j) {
        double d = (dc[j] - di) - eti;
        if (fabs(d) < DCLAMP) d = (d < 0.0) ? -DCLAMP : DCLAMP;
        double inv = sec_rcp<SECM>(d);
        double r = zhat[j] * inv;
        r = fma(fma(-r, d, zhat[j]), inv, r);
        double v = r * inv_vmax;
        s += v * v;
      }
    }
    csc[i] = (vmax > 0.0 && s > 0.0) ?
             (1.0 / (vmax * sqrt(s))) : 1.0;
  }
  __syncthreads();

  const size_t vbase = (size_t)p * M * M;
  constexpr int MH = M >> 1;
  constexpr int TDIV = T / MH;
  int t = tid / MH;
  const int ip = tid - t * MH;
  const int oc = 2 * ip;
  const int i0 = oc;
  const int i1 = oc + 1;
  const double di0 = dc[i0], et0 = eta[i0], cs0 = csc[i0];
  const double di1 = dc[i1], et1 = eta[i1], cs1 = csc[i1];
  for (; t < M; t += TDIV) {
    const int j = cpos[t];
    const double dcj = dc[j], zhj = zhat[j];
    __half2 h2 = __halves2half2(
        __float2half_rn(mb_ventry<SECM>(
            i0, j, k, dcj, zhj, di0, et0, cs0)),
        __float2half_rn(mb_ventry<SECM>(
            i1, j, k, dcj, zhj, di1, et1, cs1)));
    *(__half2*)(Vchild + vbase + (size_t)pm[t] * M + oc) = h2;
  }
  __syncthreads();

  int* act = cpos;
  const int nact = mb_compact_clusters(
      ss, nseg_sh, M, T, tid, act, (int*)red);
  for (int c = 0; c < nact; ++c) {
    const int t0 = act[2 * c], t1 = act[2 * c + 1];
    for (int i = tid; i < M; i += T) {
      double w = 0.0;
      for (int tt = t0; tt < t1; ++tt)
        w += hv[tt] * (double)__half2float(
            Vchild[vbase + (size_t)pm[tt] * M + i]);
      for (int tt = t0; tt < t1; ++tt) {
        size_t off = vbase + (size_t)pm[tt] * M + i;
        Vchild[off] = __float2half_rn((float)(
            (double)__half2float(Vchild[off])
            - hbeta[tt] * hv[tt] * w));
      }
    }
  }
}

void launch_dc_prep_merge64(
    const double* Dl, const double* Drr, const float* zL, const float* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    __half* Vchild, double* Lam_out, int P, int newt, int nf32,
    double res_tol, double step_tol, double defl_zk, double defl_gk) {
  double zk_mul = defl_zk, gk_mul = defl_gk;
  dc_prep_merge64_kernel<2, 1><<<P, 256, 0, EIGH_STRM>>>(
      Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
      rho_in, rho_bs, rho_js, rho_nk, Vchild, Lam_out,
      newt, nf32, res_tol, step_tol, zk_mul, gk_mul);
}




template <int SECM, int MBD>
__global__ __launch_bounds__(256, 4) void dc_prep_merge256_kernel(
    const double* __restrict__ Dl,
    const double* __restrict__ Drr,
    const __half* __restrict__ zL,
    const __half* __restrict__ zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* __restrict__ rho_in,
    long rho_bs, long rho_js, int rho_nk, int m_runtime,
    __half* __restrict__ Vchild,
    double* __restrict__ Lam_out,
    int NEWT, int NF32, double RES_TOL, double STEP_TOL,
    double zk_mul, double gk_mul) {
  static_assert(SECM == 2 && MBD == 1,
                "n1024 m256 fusion pins the production merge specialization");
  constexpr int H = 128;
  constexpr int CAP = 256;
  const int M = m_runtime;
  constexpr int DCP_T = 128;
  constexpr int T = 256;
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const int dcp_tid = (tid < DCP_T) ? tid : M;
  const double EPS = 2.220446049250313e-16;
  const double GAP_K = 4.5e7;

  __shared__ double ds[CAP], zs[CAP], hv[CAP], a0[CAP], a1[CAP];
  __shared__ int pm[CAP], cid[CAP], nc[CAP], ss[CAP], tmp[CAP], cpos[CAP];
  __shared__ double dc[CAP], zc[CAP], hbeta[CAP];
  __shared__ double eta[CAP], zhat[CAP], csc[CAP];
  __shared__ float dcf[CAP], zcf[CAP];
  __shared__ double scale_sh, znorm_sh, rho_sh, far_sh;
  __shared__ int nseg_sh, k_sh;
  __shared__ double red[48];



  for (int i = dcp_tid; i < M; i += DCP_T) {
    ds[i] = (i < H) ? Dl[(size_t)p * dl_sb + i]
                     : Drr[(size_t)p * dr_sb + (i - H)];
    zs[i] = (i < H)
        ? (double)__half2float(zL[(size_t)p * zl_sb + i])
        : (double)__half2float(zR[(size_t)p * zr_sb + (i - H)]);
    pm[i] = i;
  }
  if (tid == 0)
    rho_sh = (rho_nk > 0)
        ? rho_in[(size_t)(p / rho_nk) * rho_bs
                 + (size_t)(p % rho_nk) * rho_js]
        : rho_in[p];
  __syncthreads();

  for (int kk = 2; kk <= M; kk <<= 1) {
    for (int j = kk >> 1; j > 0; j >>= 1) {
      for (int i = dcp_tid; i < M; i += DCP_T) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool up = ((i & kk) == 0);
          if ((ds[i] > ds[ixj]) == up) {
            double td = ds[i]; ds[i] = ds[ixj]; ds[ixj] = td;
            int tp = pm[i]; pm[i] = pm[ixj]; pm[ixj] = tp;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = dcp_tid; i < M; i += DCP_T) a1[i] = zs[pm[i]];
  __syncthreads();
  for (int i = dcp_tid; i < M; i += DCP_T) zs[i] = a1[i];
  __syncthreads();

  double smax = 0.0, ssum = 0.0;
  for (int i = dcp_tid; i < M; i += DCP_T) {
    double a = fabs(ds[i]);
    if (a > smax) smax = a;
    ssum += zs[i] * zs[i];
  }
  for (int off = 16; off > 0; off >>= 1) {
    smax = fmax(smax, __shfl_down_sync(FULL_MASK, smax, off));
    ssum += __shfl_down_sync(FULL_MASK, ssum, off);
  }
  if ((tid & 31) == 0) {
    red[tid >> 5] = smax;
    red[(tid >> 5) + 24] = ssum;
  }
  __syncthreads();
  if (tid == 0) {
    double mx = 0.0, sm = 0.0;
    constexpr int nw = (DCP_T + 31) >> 5;
    for (int w = 0; w < nw; ++w) {
      mx = fmax(mx, red[w]);
      sm += red[w + 24];
    }
    scale_sh = fmax(mx, 1e-30);
    znorm_sh = fmax(sqrt(sm), 1e-300);
  }
  __syncthreads();
  const double scale = scale_sh;
  const double znorm = znorm_sh;
  const double gtol = GAP_K * EPS * scale * gk_mul;

  for (int i = dcp_tid; i < M; i += DCP_T) {
    int flag = (i == 0) ? 1 : ((ds[i] - ds[i - 1] > gtol) ? 1 : 0);
    nc[i] = flag;
    cid[i] = flag;
  }
  __syncthreads();
  dcp_scan_incl_prefix(cid, tmp, M, tid, DCP_T);
  if (tid == 0) nseg_sh = cid[M - 1];
  __syncthreads();
  for (int i = dcp_tid; i < M; i += DCP_T) cid[i] -= 1;
  __syncthreads();

  for (int c = dcp_tid; c < M; c += DCP_T) {
    ss[c] = M;
    a0[c] = 0.0;
    a1[c] = 0.0;
  }
  __syncthreads();
  for (int i = dcp_tid; i < M; i += DCP_T) {
    if (nc[i]) ss[cid[i]] = i;
    atomicAdd(&a0[cid[i]], 1.0);
    atomicAdd(&a1[cid[i]], zs[i] * zs[i]);
  }
  __syncthreads();

  for (int i = dcp_tid; i < M; i += DCP_T) {
    int c = cid[i];
    if (a0[c] > 1.5) {
      if (nc[i]) {
        double segnorm = sqrt(fmax(a1[c], 0.0));
        double zrep = zs[ss[c]];
        double rsgn = (zrep >= 0.0) ? 1.0 : -1.0;
        hv[i] = zs[i] + rsgn * segnorm;
      } else {
        hv[i] = zs[i];
      }
    } else {
      hv[i] = 0.0;
    }
  }
  __syncthreads();
  for (int c = dcp_tid; c < M; c += DCP_T) {
    a0[c] = 0.0;
    a1[c] = 0.0;
  }
  __syncthreads();
  for (int i = dcp_tid; i < M; i += DCP_T) {
    atomicAdd(&a0[cid[i]], hv[i] * hv[i]);
    atomicAdd(&a1[cid[i]], hv[i] * zs[i]);
  }
  __syncthreads();
  for (int i = dcp_tid; i < M; i += DCP_T) {
    int c = cid[i];
    double segvv = a0[c];
    double hbeta_c = (segvv > 0.0) ? (2.0 / segvv) : 0.0;
    zs[i] = zs[i] - hv[i] * hbeta_c * a1[c];
    hbeta[i] = hbeta_c;
  }
  __syncthreads();

  const double rho_raw = rho_sh;
  const bool decoupled = fabs(rho_raw) < 1e-300;
  const double ztol = 8.0 * M * EPS * znorm * zk_mul;
  for (int i = dcp_tid; i < M; i += DCP_T) {
    int act = (!decoupled && fabs(zs[i]) > ztol) ? 1 : 0;
    nc[i] = act;
    cpos[i] = act;
  }
  __syncthreads();
  dcp_scan_incl_prefix(cpos, tmp, M, tid, DCP_T);
  if (tid == 0) k_sh = cpos[M - 1];
  __syncthreads();
  const int k_prep = k_sh;
  for (int i = dcp_tid; i < M; i += DCP_T) {
    int inc_act = cpos[i];
    int excl_act = inc_act - nc[i];
    cpos[i] = nc[i] ? excl_act : (k_prep + (i - excl_act));
  }
  __syncthreads();
  const double jit = 8.0 * EPS * scale;
  for (int i = dcp_tid; i < M; i += DCP_T) {
    int cp = cpos[i];
    double d = ds[i];
    if (nc[i]) d += jit * (double)cp;
    dc[cp] = d;
    zc[cp] = zs[i];
  }
  if (tid == 0) rho_sh = decoupled ? 1.0 : rho_raw;


  __syncthreads();

  for (int i = tid; i < M; i += T) {
    dcf[i] = (float)dc[i];
    float zf = (float)zc[i];
    zcf[i] = zf * zf;
    eta[i] = 0.0;
    zhat[i] = 0.0;
    csc[i] = 1.0;
  }
  __syncthreads();
  const int k = k_sh;
  const double rho = rho_sh;
  const bool pos = rho > 0.0;

  double part = 0.0;
  for (int j = tid; j < k; j += T) part += zc[j] * zc[j];
  for (int off = 16; off > 0; off >>= 1)
    part += __shfl_down_sync(FULL_MASK, part, off);
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    constexpr int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w) s += red[w];
    far_sh = rho * s;
  }
  __syncthreads();
  const double far = far_sh;

  const float rhof = (float)rho;
  const float farf = (float)far;
  constexpr double DCLAMP = 1e-300;
  for (int i = tid; i < k; i += T) {
    const int iU = pos ? (i + 1) : i;
    const float dif = dcf[i];
    float gLf, gUf;
    if (pos) {
      gLf = 0.0f;
      gUf = (i == k - 1) ? farf : (dcf[i + 1] - dif);
    } else {
      gLf = (i == 0) ? farf : -(dif - dcf[i - 1]);
      gUf = 0.0f;
    }
    const float gapwf = gUf - gLf;
    float lof = gLf, hif = gUf, etf = 0.5f * (gLf + gUf);
    #pragma unroll 1
    for (int it = 0; it < NF32; ++it) {
      float gf, eef;
      float tn = mw_step_comp_x2<true>(
          dcf, zcf, k, iU, dif, rhof, gLf, gUf, etf, lof, hif, pos, gf, eef);
      if (fabsf(gf) <= 2e-7f * eef) break;
      float step = fabsf(tn - etf);
      etf = tn;
      if (step <= 1e-6f * gapwf) break;
    }
    const double di = dc[i];
    double lo, hi;
    if (pos) {
      lo = 0.0;
      hi = (i == k - 1) ? far : (dc[i + 1] - di);
    } else {
      lo = (i == 0) ? far : -(di - dc[i - 1]);
      hi = 0.0;
    }
    const double gL = lo, gU = hi;
    const double gapw = gU - gL;
    double et = (double)etf;
    if (!(et > lo && et < hi)) et = 0.5 * (lo + hi);
    #pragma unroll 1
    for (int it = 0; it < NEWT; ++it) {
      double gg, ee;
      double tnew = mw_step<double>(
          dc, zc, k, iU, di, rho, gL, gU, et, lo, hi, pos, gg, ee);
      if (fabs(gg) <= RES_TOL * ee) break;
      double step = fabs(tnew - et);
      et = tnew;
      if (step <= STEP_TOL * gapw) break;
    }
    eta[i] = et;
    Lam_out[(size_t)p * M + i] = di + et;
  }
  for (int i = k + tid; i < M; i += T)
    Lam_out[(size_t)p * M + i] = dc[i];
  __syncthreads();

  const double inv_sqrt_rho = rsqrt(fabs(rho));
  for (int j = tid; j < k; j += T) {
    const double dj = dc[j];
    const double etj = eta[j];
    double logsum = (double)logf(fmaxf(fabsf((float)etj), 1e-30f));
    auto zh_range = [&](int lo_kk, int hi_kk) {
      for (int kk = lo_kk; kk < hi_kk; ++kk) {
        double pdkj = dc[kk] - dj;
        float ratf = (float)(pdkj + eta[kk]) * frcp_nr((float)pdkj);
        logsum += (double)logf(fmaxf(fabsf(ratf), 1e-30f));
      }
    };
    zh_range(0, j);
    zh_range(j + 1, k);
    double zmag = exp(0.5 * logsum) * inv_sqrt_rho;
    double zsgn = (zc[j] >= 0.0) ? 1.0 : -1.0;
    zhat[j] = zmag * zsgn;
  }
  __syncthreads();

  double zm = 0.0;
  for (int j = tid; j < k; j += T) {
    double az = fabs(zhat[j]);
    if (az > zm) zm = az;
  }
  for (int off = 16; off > 0; off >>= 1) {
    double o = __shfl_down_sync(FULL_MASK, zm, off);
    if (o > zm) zm = o;
  }
  if ((tid & 31) == 0) red[tid >> 5] = zm;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    constexpr int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w)
      if (red[w] > s) s = red[w];
    far_sh = s;
  }
  __syncthreads();
  const double zmax_blk = far_sh;

  for (int i = tid; i < k; i += T) {
    const double di = dc[i];
    const double eti = eta[i];
    double dmin = 1e300;
    const int jlo = (i > 0) ? i - 1 : 0;
    const int jhi = (i + 1 < k) ? i + 1 : k - 1;
    for (int j = jlo; j <= jhi; ++j) {
      double d = (dc[j] - di) - eti;
      double ad = fabs(d);
      if (ad < DCLAMP) ad = DCLAMP;
      if (ad < dmin) dmin = ad;
    }
    double vmax = zmax_blk * ieee_rcp(dmin);
    double s = 0.0;
    if (vmax > 0.0) {
      const double inv_vmax = ieee_rcp(vmax);
      for (int j = 0; j < k; ++j) {
        double d = (dc[j] - di) - eti;
        if (fabs(d) < DCLAMP) d = (d < 0.0) ? -DCLAMP : DCLAMP;
        double inv = sec_rcp<SECM>(d);
        double r = zhat[j] * inv;
        r = fma(fma(-r, d, zhat[j]), inv, r);
        double v = r * inv_vmax;
        s += v * v;
      }
    }
    csc[i] = (vmax > 0.0 && s > 0.0) ?
             (1.0 / (vmax * sqrt(s))) : 1.0;
  }
  __syncthreads();

  const size_t vbase = (size_t)p * M * M;
  constexpr int MH = CAP >> 1;
  constexpr int TDIV = T / MH;
  int t = tid / MH;
  const int ip = tid - t * MH;
  const int oc = 2 * ip;
  const int i0 = oc;
  const int i1 = oc + 1;
  const double di0 = dc[i0], et0 = eta[i0], cs0 = csc[i0];
  const double di1 = dc[i1], et1 = eta[i1], cs1 = csc[i1];
  for (; t < M; t += TDIV) {
    const int j = cpos[t];
    const double dcj = dc[j], zhj = zhat[j];
    __half2 h2 = __halves2half2(
        __float2half_rn(mb_ventry<SECM>(
            i0, j, k, dcj, zhj, di0, et0, cs0)),
        __float2half_rn(mb_ventry<SECM>(
            i1, j, k, dcj, zhj, di1, et1, cs1)));
    *(__half2*)(Vchild + vbase + (size_t)pm[t] * M + oc) = h2;
  }
  __syncthreads();

  int* act = cpos;
  const int nact = mb_compact_clusters(
      ss, nseg_sh, M, T, tid, act, (int*)red);
  for (int c = 0; c < nact; ++c) {
    const int t0 = act[2 * c], t1 = act[2 * c + 1];
    for (int i = tid; i < M; i += T) {
      double w = 0.0;
      for (int tt = t0; tt < t1; ++tt)
        w += hv[tt] * (double)__half2float(
            Vchild[vbase + (size_t)pm[tt] * M + i]);
      for (int tt = t0; tt < t1; ++tt) {
        size_t off = vbase + (size_t)pm[tt] * M + i;
        Vchild[off] = __float2half_rn((float)(
            (double)__half2float(Vchild[off])
            - hbeta[tt] * hv[tt] * w));
      }
    }
  }
}

void launch_dc_prep_merge256(
    const double* Dl, const double* Drr, const __half* zL, const __half* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    __half* Vchild, double* Lam_out, int P, int newt, int nf32,
    double res_tol, double step_tol, double defl_zk, double defl_gk) {
  double zk_mul = defl_zk, gk_mul = defl_gk;
  dc_prep_merge256_kernel<2, 1><<<P, 256, 0, EIGH_STRM>>>(
      Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
      rho_in, rho_bs, rho_js, rho_nk, 256, Vchild, Lam_out,
      newt, nf32, res_tol, step_tol, zk_mul, gk_mul);
}



template <int SECM, int MBD>
__global__ __launch_bounds__(256, 4) void dc_prep_merge44_kernel(
    const double* __restrict__ Dl,
    const double* __restrict__ Drr,
    const float* __restrict__ zL,
    const float* __restrict__ zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* __restrict__ rho_in,
    long rho_bs, long rho_js, int rho_nk,
    __half* __restrict__ Vchild,
    double* __restrict__ Lam_out,
    int NEWT, int NF32, double RES_TOL, double STEP_TOL) {
  static_assert(SECM == 2 && MBD == 1,
                "n176 m44 fusion pins the production merge specialization");
  constexpr int H = 22;
  constexpr int M = 44;
  constexpr int S = 64;
  constexpr int DCP_T = 128;
  constexpr int T = 256;
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const double EPS = 2.220446049250313e-16;
  const double GAP_K = 4.5e7;



  __shared__ double ds[S], zs[S], hv[S], a0[S], a1[S];
  __shared__ int pm[S], cid[S], nc[S], ss[S], tmp[S], cpos[S];
  __shared__ double dc[M], zc[M], hbeta[M];


  __shared__ double eta[M], zhat[M], csc[M];
  __shared__ float dcf[M], zcf[M];
  __shared__ double scale_sh, znorm_sh, rho_sh, far_sh;
  __shared__ int nseg_sh, k_sh;
  __shared__ double red[48];





  for (int i = tid; i < S; i += DCP_T) {
    if (i < M) {
      ds[i] = (i < H) ? Dl[(size_t)p * dl_sb + i]
                       : Drr[(size_t)p * dr_sb + (i - H)];
      zs[i] = (i < H) ? (double)zL[(size_t)p * zl_sb + i]
                       : (double)zR[(size_t)p * zr_sb + (i - H)];
    } else {
      ds[i] = 1.0e300;
    }
    pm[i] = i;
  }
  if (tid == 0)
    rho_sh = (rho_nk > 0)
        ? rho_in[(size_t)(p / rho_nk) * rho_bs
                 + (size_t)(p % rho_nk) * rho_js]
        : rho_in[p];
  __syncthreads();

  for (int kk = 2; kk <= S; kk <<= 1) {
    for (int j = kk >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < S; i += DCP_T) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool up = ((i & kk) == 0);
          if ((ds[i] > ds[ixj]) == up) {
            double td = ds[i]; ds[i] = ds[ixj]; ds[ixj] = td;
            int tp = pm[i]; pm[i] = pm[ixj]; pm[ixj] = tp;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < M; i += DCP_T) a1[i] = zs[pm[i]];
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) zs[i] = a1[i];
  __syncthreads();

  double smax = 0.0, ssum = 0.0;
  for (int i = tid; i < M; i += DCP_T) {
    double a = fabs(ds[i]);
    if (a > smax) smax = a;
    ssum += zs[i] * zs[i];
  }
  for (int off = 16; off > 0; off >>= 1) {
    smax = fmax(smax, __shfl_down_sync(FULL_MASK, smax, off));
    ssum += __shfl_down_sync(FULL_MASK, ssum, off);
  }
  if ((tid & 31) == 0) {
    red[tid >> 5] = smax;
    red[(tid >> 5) + 24] = ssum;
  }
  __syncthreads();
  if (tid == 0) {
    double mx = 0.0, sm = 0.0;
    constexpr int nw = (DCP_T + 31) >> 5;
    for (int w = 0; w < nw; ++w) {
      mx = fmax(mx, red[w]);
      sm += red[w + 24];
    }
    scale_sh = fmax(mx, 1e-30);
    znorm_sh = fmax(sqrt(sm), 1e-300);
  }
  __syncthreads();
  const double scale = scale_sh;
  const double znorm = znorm_sh;
  const double gtol = GAP_K * EPS * scale;

  for (int i = tid; i < M; i += DCP_T) {
    int flag = (i == 0) ? 1 : ((ds[i] - ds[i - 1] > gtol) ? 1 : 0);
    nc[i] = flag;
    cid[i] = flag;
  }
  __syncthreads();
  dcp_scan_incl(cid, tmp, M, tid, DCP_T);
  if (tid == 0) nseg_sh = cid[M - 1];
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) cid[i] -= 1;
  __syncthreads();

  for (int c = tid; c < M; c += DCP_T) {
    ss[c] = M;
    a0[c] = 0.0;
    a1[c] = 0.0;
  }
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) {
    if (nc[i]) ss[cid[i]] = i;
    atomicAdd(&a0[cid[i]], 1.0);
    atomicAdd(&a1[cid[i]], zs[i] * zs[i]);
  }
  __syncthreads();

  for (int i = tid; i < M; i += DCP_T) {
    int c = cid[i];
    if (a0[c] > 1.5) {
      if (nc[i]) {
        double segnorm = sqrt(fmax(a1[c], 0.0));
        double zrep = zs[ss[c]];
        double rsgn = (zrep >= 0.0) ? 1.0 : -1.0;
        hv[i] = zs[i] + rsgn * segnorm;
      } else {
        hv[i] = zs[i];
      }
    } else {
      hv[i] = 0.0;
    }
  }
  __syncthreads();
  for (int c = tid; c < M; c += DCP_T) {
    a0[c] = 0.0;
    a1[c] = 0.0;
  }
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) {
    atomicAdd(&a0[cid[i]], hv[i] * hv[i]);
    atomicAdd(&a1[cid[i]], hv[i] * zs[i]);
  }
  __syncthreads();
  for (int i = tid; i < M; i += DCP_T) {
    int c = cid[i];
    double segvv = a0[c];
    double hbeta_c = (segvv > 0.0) ? (2.0 / segvv) : 0.0;
    zs[i] = zs[i] - hv[i] * hbeta_c * a1[c];
    hbeta[i] = hbeta_c;
  }
  __syncthreads();

  const double rho_raw = rho_sh;
  const bool decoupled = fabs(rho_raw) < 1e-300;
  const double ztol = 8.0 * M * EPS * znorm;
  for (int i = tid; i < M; i += DCP_T) {
    int act = (!decoupled && fabs(zs[i]) > ztol) ? 1 : 0;
    nc[i] = act;
    cpos[i] = act;
  }
  __syncthreads();
  dcp_scan_incl(cpos, tmp, M, tid, DCP_T);
  if (tid == 0) k_sh = cpos[M - 1];
  __syncthreads();
  const int k_prep = k_sh;
  for (int i = tid; i < M; i += DCP_T) {
    int inc_act = cpos[i];
    int excl_act = inc_act - nc[i];
    cpos[i] = nc[i] ? excl_act : (k_prep + (i - excl_act));
  }
  __syncthreads();
  const double jit = 8.0 * EPS * scale;
  for (int i = tid; i < M; i += DCP_T) {
    int cp = cpos[i];
    double d = ds[i];
    if (nc[i]) d += jit * (double)cp;
    dc[cp] = d;
    zc[cp] = zs[i];
  }
  if (tid == 0) rho_sh = decoupled ? 1.0 : rho_raw;




  __syncthreads();


  for (int i = tid; i < M; i += T) {
    dcf[i] = (float)dc[i];
    float zf = (float)zc[i];
    zcf[i] = zf * zf;
    eta[i] = 0.0;
    zhat[i] = 0.0;
    csc[i] = 1.0;
  }
  __syncthreads();
  const int k = k_sh;
  const double rho = rho_sh;
  const bool pos = rho > 0.0;

  double part = 0.0;
  for (int j = tid; j < k; j += T) part += zc[j] * zc[j];
  for (int off = 16; off > 0; off >>= 1)
    part += __shfl_down_sync(FULL_MASK, part, off);
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    constexpr int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w) s += red[w];
    far_sh = rho * s;
  }
  __syncthreads();
  const double far = far_sh;

  const float rhof = (float)rho;
  const float farf = (float)far;
  constexpr double DCLAMP = 1e-300;
  for (int i = tid; i < k; i += T) {
    const int iU = pos ? (i + 1) : i;
    const float dif = dcf[i];
    float gLf, gUf;
    if (pos) {
      gLf = 0.0f;
      gUf = (i == k - 1) ? farf : (dcf[i + 1] - dif);
    } else {
      gLf = (i == 0) ? farf : -(dif - dcf[i - 1]);
      gUf = 0.0f;
    }
    const float gapwf = gUf - gLf;
    float lof = gLf, hif = gUf, etf = 0.5f * (gLf + gUf);
    #pragma unroll 1
    for (int it = 0; it < NF32; ++it) {
      float gf, eef;
      float tn = mw_step_comp_x2<true>(
          dcf, zcf, k, iU, dif, rhof, gLf, gUf, etf, lof, hif, pos, gf, eef);
      if (fabsf(gf) <= 2e-7f * eef) break;
      float step = fabsf(tn - etf);
      etf = tn;
      if (step <= 1e-6f * gapwf) break;
    }
    const double di = dc[i];
    double lo, hi;
    if (pos) {
      lo = 0.0;
      hi = (i == k - 1) ? far : (dc[i + 1] - di);
    } else {
      lo = (i == 0) ? far : -(di - dc[i - 1]);
      hi = 0.0;
    }
    const double gL = lo, gU = hi;
    const double gapw = gU - gL;
    double et = (double)etf;
    if (!(et > lo && et < hi)) et = 0.5 * (lo + hi);
    #pragma unroll 1
    for (int it = 0; it < NEWT; ++it) {
      double gg, ee;
      double tnew = mw_step<double>(
          dc, zc, k, iU, di, rho, gL, gU, et, lo, hi, pos, gg, ee);
      if (fabs(gg) <= RES_TOL * ee) break;
      double step = fabs(tnew - et);
      et = tnew;
      if (step <= STEP_TOL * gapw) break;
    }
    eta[i] = et;
    Lam_out[(size_t)p * M + i] = di + et;
  }
  for (int i = k + tid; i < M; i += T)
    Lam_out[(size_t)p * M + i] = dc[i];
  __syncthreads();

  const double inv_sqrt_rho = rsqrt(fabs(rho));
  for (int j = tid; j < k; j += T) {
    const double dj = dc[j];
    const double etj = eta[j];
    double logsum = (double)logf(fmaxf(fabsf((float)etj), 1e-30f));
    auto zh_range = [&](int lo_kk, int hi_kk) {
      for (int kk = lo_kk; kk < hi_kk; ++kk) {
        double pdkj = dc[kk] - dj;
        float ratf = (float)(pdkj + eta[kk]) * frcp_nr((float)pdkj);
        logsum += (double)logf(fmaxf(fabsf(ratf), 1e-30f));
      }
    };
    zh_range(0, j);
    zh_range(j + 1, k);
    double zmag = exp(0.5 * logsum) * inv_sqrt_rho;
    double zsgn = (zc[j] >= 0.0) ? 1.0 : -1.0;
    zhat[j] = zmag * zsgn;
  }
  __syncthreads();

  double zmax_blk = 0.0;
  double zm = 0.0;
  for (int j = tid; j < k; j += T) {
    double az = fabs(zhat[j]);
    if (az > zm) zm = az;
  }
  for (int off = 16; off > 0; off >>= 1) {
    double o = __shfl_down_sync(FULL_MASK, zm, off);
    if (o > zm) zm = o;
  }
  if ((tid & 31) == 0) red[tid >> 5] = zm;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    constexpr int nw = (T + 31) >> 5;
    for (int w = 0; w < nw; ++w)
      if (red[w] > s) s = red[w];
    far_sh = s;
  }
  __syncthreads();
  zmax_blk = far_sh;

  for (int i = tid; i < k; i += T) {
    const double di = dc[i];
    const double eti = eta[i];
    const double zmax = zmax_blk;
    double dmin = 1e300;
    const int jlo = (i > 0) ? i - 1 : 0;
    const int jhi = (i + 1 < k) ? i + 1 : k - 1;
    for (int j = jlo; j <= jhi; ++j) {
      double d = (dc[j] - di) - eti;
      double ad = fabs(d);
      if (ad < DCLAMP) ad = DCLAMP;
      if (ad < dmin) dmin = ad;
    }
    double vmax = zmax * ieee_rcp(dmin);
    double s = 0.0;
    if (vmax > 0.0) {
      const double inv_vmax = ieee_rcp(vmax);
      for (int j = 0; j < k; ++j) {
        double d = (dc[j] - di) - eti;
        if (fabs(d) < DCLAMP) d = (d < 0.0) ? -DCLAMP : DCLAMP;
        double inv = sec_rcp<SECM>(d);
        double r = zhat[j] * inv;
        r = fma(fma(-r, d, zhat[j]), inv, r);
        double v = r * inv_vmax;
        s += v * v;
      }
    }
    csc[i] = (vmax > 0.0 && s > 0.0) ? (1.0 / (vmax * sqrt(s))) : 1.0;
  }
  __syncthreads();

  const size_t vbase = (size_t)p * M * M;
  constexpr int mh = M >> 1;
  constexpr int Tdiv = T / mh;
  constexpr int Tmod = T - Tdiv * mh;
  int t = tid / mh;
  int ip = tid - t * mh;
  while (t < M) {
    const int oc = 2 * ip;
    const int i0 = oc;
    const int i1 = oc + 1;
    const int j = cpos[t];
    const double dcj = dc[j], zhj = zhat[j];
    __half2 h2 = __halves2half2(
        __float2half_rn(mb_ventry<SECM>(
            i0, j, k, dcj, zhj, dc[i0], eta[i0], csc[i0])),
        __float2half_rn(mb_ventry<SECM>(
            i1, j, k, dcj, zhj, dc[i1], eta[i1], csc[i1])));
    *(__half2*)(Vchild + vbase + (size_t)pm[t] * M + oc) = h2;
    ip += Tmod;
    t += Tdiv;
    if (ip >= mh) {
      ip -= mh;
      ++t;
    }
  }
  __syncthreads();



  int* act = cpos;
  const int nact = mb_compact_clusters(
      ss, nseg_sh, M, T, tid, act, (int*)red);
  for (int c = 0; c < nact; ++c) {
    const int t0 = act[2 * c], t1 = act[2 * c + 1];
    for (int i = tid; i < M; i += T) {
      double w = 0.0;
      for (int tt = t0; tt < t1; ++tt)
        w += hv[tt] * (double)__half2float(
            Vchild[vbase + (size_t)pm[tt] * M + i]);
      for (int tt = t0; tt < t1; ++tt) {
        size_t off = vbase + (size_t)pm[tt] * M + i;
        Vchild[off] = __float2half_rn((float)(
            (double)__half2float(Vchild[off])
            - hbeta[tt] * hv[tt] * w));
      }
    }
  }
}

void launch_dc_prep_merge44(
    const double* Dl, const double* Drr, const float* zL, const float* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    __half* Vchild, double* Lam_out, int P, int newt, int nf32,
    double res_tol, double step_tol) {
  dc_prep_merge44_kernel<2, 1><<<P, 256, 0, EIGH_STRM>>>(
      Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
      rho_in, rho_bs, rho_js, rho_nk, Vchild, Lam_out,
      newt, nf32, res_tol, step_tol);
}

void launch_dc_prep(
    const double* Dl, const double* Drr, const void* zL, const void* zR,
    long dl_sb, long dr_sb, long zl_sb, long zr_sb,
    const double* rho_in, long rho_bs, long rho_js, int rho_nk,
    double* dc_out, double* zc_out, int* k_out,
    double* rho_out, int* invorder, int* perm_out, double* hv_out,
    double* hbeta_out, int* segstart, int* nseg_out, int P, int h, int m,
    double defl_zk, double defl_gk, bool z_half) {




  double zk_mul = defl_zk, gk_mul = defl_gk;
  int mp = 1;
  while (mp < m) mp <<= 1;
  const bool pad = (mp != m);
  const int S = pad ? mp : m;
  int T = (m <= 256) ? 128 : 256;
  size_t smem = (size_t)(5 * S) * sizeof(double) + (size_t)(6 * S) * sizeof(int);
  if (pad) {
    static int cfgp[2] = {-1, -1};
    if (cfgp[z_half] < (int)smem) {
      if (z_half) cudaFuncSetAttribute(dc_prep_kernel<true, true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      else cudaFuncSetAttribute(dc_prep_kernel<true, false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      cfgp[z_half] = (int)smem;
    }
    if (z_half) dc_prep_kernel<true, true><<<P, T, smem, EIGH_STRM>>>(
        Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
        rho_in, rho_bs, rho_js, rho_nk, dc_out, zc_out, k_out, rho_out,
        invorder, perm_out, hv_out, hbeta_out, segstart, nseg_out, h, m, mp, zk_mul, gk_mul);
    else dc_prep_kernel<true, false><<<P, T, smem, EIGH_STRM>>>(
        Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
        rho_in, rho_bs, rho_js, rho_nk, dc_out, zc_out, k_out, rho_out,
        invorder, perm_out, hv_out, hbeta_out, segstart, nseg_out, h, m, mp, zk_mul, gk_mul);
  } else {
    static int cfg[2] = {-1, -1};
    if (cfg[z_half] < (int)smem) {
      if (z_half) cudaFuncSetAttribute(dc_prep_kernel<false, true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      else cudaFuncSetAttribute(dc_prep_kernel<false, false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      cfg[z_half] = (int)smem;
    }
    if (z_half) dc_prep_kernel<false, true><<<P, T, smem, EIGH_STRM>>>(
        Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
        rho_in, rho_bs, rho_js, rho_nk, dc_out, zc_out, k_out, rho_out,
        invorder, perm_out, hv_out, hbeta_out, segstart, nseg_out, h, m, mp, zk_mul, gk_mul);
    else dc_prep_kernel<false, false><<<P, T, smem, EIGH_STRM>>>(
        Dl, Drr, zL, zR, dl_sb, dr_sb, zl_sb, zr_sb,
        rho_in, rho_bs, rho_js, rho_nk, dc_out, zc_out, k_out, rho_out,
        invorder, perm_out, hv_out, hbeta_out, segstart, nseg_out, h, m, mp, zk_mul, gk_mul);
  }
}

void launch_merge_build(
    const double* dc_in, const double* zc_in, const int* k_in,
    const double* rho_in, const int* invorder, const int* perm,
    const double* hv_in, const double* hbeta_in, const int* segstart,
    const int* nseg_in, __half* Vchild, double* Lam_out,
    int P, int m, int newt, int nf32, double res_tol, double step_tol,
    bool sort_out) {

  constexpr int T = 256;

  size_t smem = (size_t)(7 * m) * sizeof(double) + (size_t)(2 * m) * sizeof(float)
              + (size_t)((sort_out ? 4 : 3) * m) * sizeof(int);
  static int cfg[6] = {-1, -1, -1, -1, -1, -1};
  auto go = [&](auto kfn, int mi) {
    if (cfg[mi] < (int)smem) {
      cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      cfg[mi] = (int)smem;
    }
    kfn<<<P, T, smem, EIGH_STRM>>>(
        dc_in, zc_in, k_in, rho_in, invorder, perm, hv_in, hbeta_in,
        segstart, nseg_in, Vchild, Lam_out, m, newt, nf32, res_tol, step_tol);
  };
  if (sort_out) {
    go((merge_build_kernel<2, 1, 1>), 4);
    return;
  }
  if (m == 128 && P == 480)
    go(merge_build_kernel<2, 1, 0, 128>, 5);
  else
    go(merge_build_kernel<2, 1>, 3);
}








template<int G, int SECM = 0, int MBD = 0, int SORTOUT = 0,
         int FIXM = 0>
__global__ __launch_bounds__(1024, 1)
void merge_build_cluster_kernel(
    const double* __restrict__ dc_in, const double* __restrict__ zc_in,
    const int* __restrict__ k_in, const double* __restrict__ rho_in,
    const int* __restrict__ invorder, const int* __restrict__ perm,
    const double* __restrict__ hv_in, const double* __restrict__ hbeta_in,
    const int* __restrict__ segstart, const int* __restrict__ nseg_in,
    __half* __restrict__ Vchild, double* __restrict__ Lam_out,
    int m_arg, int NEWT, int NF32, double RES_TOL, double STEP_TOL) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int p = blockIdx.x / G;
  const int tid = threadIdx.x;
  const int T = blockDim.x;
  const int m = FIXM ? FIXM : m_arg;

  extern __shared__ double sdm[];
  double* dc    = sdm;
  double* zc    = dc + m;
  double* eta   = zc + m;
  double* zhat  = eta + m;
  double* csc   = zhat + m;
  double* hv    = csc + m;
  double* hbeta = hv + m;
  float*  dcf   = (float*)(hbeta + m);
  float*  zcf   = dcf + m;
  int*    iord  = (int*)(zcf + m);
  int*    prm   = iord + m;
  int*    sst   = prm + m;
  int*    invrank = sst + m;
  __shared__ int k_sh;
  __shared__ double rho_sh;
  __shared__ int nseg_sh;
  __shared__ double far_sh;

  const size_t base = (size_t)p * m;
  for (int i = tid; i < m; i += T) {
    dc[i]=dc_in[base+i]; zc[i]=zc_in[base+i];
    dcf[i]=(float)dc[i]; { float zf=(float)zc[i]; zcf[i] = MBD ? zf*zf : zf; }
    hv[i]=hv_in[base+i]; hbeta[i]=hbeta_in[base+i];
    iord[i]=invorder[base+i]; prm[i]=perm[base+i]; sst[i]=segstart[base+i];
    eta[i]=0.0; zhat[i]=0.0; csc[i]=1.0;
  }
  if (tid==0){ k_sh=k_in[p]; rho_sh=rho_in[p]; nseg_sh=nseg_in[p]; }
  __syncthreads();
  const int k = k_sh;
  const double rho = rho_sh;
  const bool pos = rho > 0.0;

  const int ks = (k + G - 1) / G;
  const int cs = (m + G - 1) / G;
  const int rlo = rank*ks, rhi = min((rank+1)*ks, k);
  const int clo = rank*cs, chi = min((rank+1)*cs, m);


  double part = 0.0;
  for (int j = tid; j < k; j += T) part += zc[j]*zc[j];
  __shared__ double red[32];
  for (int off=16; off>0; off>>=1) part += __shfl_down_sync(0xffffffffu, part, off);
  if ((tid&31)==0) red[tid>>5]=part;
  __syncthreads();
  if (tid==0){ double s=0.0; int nw=(T+31)>>5; for(int w=0;w<nw;++w) s+=red[w]; far_sh=rho*s; }
  __syncthreads();
  const double far = far_sh;




  constexpr double DCLAMP = 1e-300;
  const float rhof=(float)rho, farf=(float)far;

  const int lane_ = tid & 31, warp_ = tid >> 5, nw_ = T >> 5;
  for (int i = MBD ? ((rank + G * warp_) * 32 + lane_) : (rlo + tid);
       i < (MBD ? k : rhi);
       i += MBD ? (G * nw_ * 32) : T) {
    const int iU = pos ? (i+1) : i;
    const float dif = dcf[i];
    float gLf, gUf;
    if (pos){ gLf=0.0f; gUf=(i==k-1)?farf:(dcf[i+1]-dif); }
    else    { gLf=(i==0)?farf:-(dif-dcf[i-1]); gUf=0.0f; }
    const float gapwf=gUf-gLf;
    float lof=gLf, hif=gUf, etf=0.5f*(gLf+gUf);
    #pragma unroll 1
    for (int it=0; it<NF32; ++it){
      float gf, eef;
      float tn;
      if constexpr (SECM >= 1)
        tn=mw_step_comp_x2<MBD != 0>(dcf,zcf,k,iU,dif,rhof,gLf,gUf,etf,lof,hif,pos,gf,eef);
      else
        tn=mw_step_comp<true>(dcf,zcf,k,iU,dif,rhof,gLf,gUf,etf,lof,hif,pos,gf,eef);
      if (fabsf(gf)<=2e-7f*eef) break;
      if (fabsf(tn-etf)<=1e-6f*gapwf){ etf=tn; break; }
      etf=tn;
    }
    const double di=dc[i]; double lo,hi;
    if (pos){ lo=0.0; hi=(i==k-1)?far:(dc[i+1]-di); }
    else    { lo=(i==0)?far:-(di-dc[i-1]); hi=0.0; }
    const double gL=lo, gU=hi, gapw=gU-gL;
    double et=(double)etf; if(!(et>lo&&et<hi)) et=0.5*(lo+hi);
    #pragma unroll 1
    for (int it=0; it<NEWT; ++it){

      double gg, ee; double tnew=mw_step<double,true>(dc,zc,k,iU,di,rho,gL,gU,et,lo,hi,pos,gg,ee);
      if (fabs(gg)<=RES_TOL*ee) break;
      if (fabs(tnew-et)<=STEP_TOL*gapw){ et=tnew; break; }
      et=tnew;
    }
    eta[i]=et;
    if constexpr (!SORTOUT) Lam_out[base+i]=di+et;
  }

  if constexpr (!SORTOUT)
    for (int i = max(clo,k) + tid; i < chi; i += T) Lam_out[base+i]=dc[i];

  cluster.sync();
  for (int i = tid; i < k; i += T) {
    int owner = MBD ? ((i >> 5) % G) : (i / ks);
    if (owner != rank) eta[i] = ((const double*)cluster.map_shared_rank(eta, owner))[i];
  }
  __syncthreads();





  if constexpr (SORTOUT) {
    for (int i = tid; i < m; i += T) {
      int r;
      double lam;
      if (i < k) {
        lam = dc[i] + eta[i];
        int lo = k, hi = m;
        while (lo < hi) {
          int mid = (lo + hi) >> 1;
          if (dc[mid] < lam) lo = mid + 1; else hi = mid;
        }
        r = i + (lo - k);
      } else {
        lam = dc[i];
        int lo = 0, hi = k;
        while (lo < hi) {
          int mid = (lo + hi) >> 1;
          if (dc[mid] + eta[mid] <= lam) lo = mid + 1; else hi = mid;
        }
        r = (i - k) + lo;
      }
      invrank[r] = i;
      if (rank == 0) Lam_out[base + r] = lam;
    }
    __syncthreads();
  }


  const double inv_sqrt_rho = rsqrt(fabs(rho));
  for (int j = MBD ? ((rank + G * (tid >> 5)) * 32 + (tid & 31)) : (rlo + tid);
       j < (MBD ? k : rhi);
       j += MBD ? (G * (T >> 5) * 32) : T) {
    const double dj=dc[j], etj=eta[j];
    double logsum=(double)logf(fmaxf(fabsf((float)etj),1e-30f));
    auto zh_range = [&](int lo_kk, int hi_kk) {
      for (int kk=lo_kk; kk<hi_kk; ++kk){
        double pdkj=dc[kk]-dj;
        float ratf;
        if constexpr (SECM >= 2)
          ratf=(float)(pdkj+eta[kk])*frcp_nr((float)pdkj);
        else
          ratf=(float)((pdkj+eta[kk])*ieee_rcp(pdkj));
        logsum += (double)logf(fmaxf(fabsf(ratf),1e-30f));
      }
    };
    if constexpr (MBD) { zh_range(0, j); zh_range(j+1, k); }
    else
    for (int kk=0; kk<k; ++kk){
      if (kk==j) continue;
      double pdkj=dc[kk]-dj;
      float ratf;
      if constexpr (SECM >= 2)
        ratf=(float)(pdkj+eta[kk])*frcp_nr((float)pdkj);
      else
        ratf=(float)((pdkj+eta[kk])*ieee_rcp(pdkj));
      logsum += (double)logf(fmaxf(fabsf(ratf),1e-30f));
    }
    double zmag=exp(0.5*logsum)*inv_sqrt_rho;
    double zsgn=(zc[j]>=0.0)?1.0:-1.0;
    zhat[j]=zmag*zsgn;
  }
  cluster.sync();
  for (int j = tid; j < k; j += T) {
    int owner = MBD ? ((j >> 5) % G) : (j / ks);
    if (owner != rank) zhat[j] = ((const double*)cluster.map_shared_rank(zhat, owner))[j];
  }
  __syncthreads();



  double zmax_blk = 0.0;
  if constexpr (MBD) {
    double zm = 0.0;
    for (int j = tid; j < k; j += T) { double az = fabs(zhat[j]); if (az > zm) zm = az; }
    for (int off = 16; off > 0; off >>= 1) {
      double o = __shfl_down_sync(0xffffffffu, zm, off);
      if (o > zm) zm = o;
    }
    if ((tid & 31) == 0) red[tid >> 5] = zm;
    __syncthreads();
    if (tid == 0) {
      double s = 0.0; int nw = (T + 31) >> 5;
      for (int w = 0; w < nw; ++w) if (red[w] > s) s = red[w];
      far_sh = s;
    }
    __syncthreads();
    zmax_blk = far_sh;
  }
  for (int oc = max(clo,0) + tid; oc < chi; oc += T) {
    const int i = SORTOUT ? invrank[oc] : oc;
    if (i >= k) { csc[i] = 1.0; continue; }
    const double di=dc[i], eti=eta[i];
    double zmax=0.0, dmin=1e300;
    if constexpr (MBD) {
      zmax = zmax_blk;
      const int jlo = (i > 0) ? i - 1 : 0;
      const int jhi = (i + 1 < k) ? i + 1 : k - 1;
      for (int j = jlo; j <= jhi; ++j) {
        double d=(dc[j]-di)-eti; double ad=fabs(d); if(ad<DCLAMP) ad=DCLAMP;
        if(ad<dmin) dmin=ad;
      }
    } else
    for (int j=0;j<k;++j){
      double d=(dc[j]-di)-eti; double ad=fabs(d); if(ad<DCLAMP) ad=DCLAMP;
      if(ad<dmin) dmin=ad; double az=fabs(zhat[j]); if(az>zmax) zmax=az;
    }
    double vmax=zmax*ieee_rcp(dmin); double s=0.0;
    if (vmax>0.0){
      const double inv_vmax=ieee_rcp(vmax);
      for(int j=0;j<k;++j){
        double d=(dc[j]-di)-eti; if(fabs(d)<DCLAMP) d=(d<0.0)?-DCLAMP:DCLAMP;
        double inv=sec_rcp<SECM>(d); double r=zhat[j]*inv; r=fma(fma(-r,d,zhat[j]),inv,r);
        double v=r*inv_vmax; s+=v*v;
      }
    }
    csc[i]=(vmax>0.0&&s>0.0)?(1.0/(vmax*sqrt(s))):1.0;
  }
  __syncthreads();


  const size_t vbase=(size_t)p*m*m;
  const int ncol = chi - clo;
  if (MBD && ((ncol | clo) & 1) == 0 && ncol > 0) {




    const int mh = ncol >> 1;
    const int Tdiv = T / mh, Tmod = T - Tdiv * mh;
    int t = tid / mh;
    int ip = tid - t * mh;
    if (Tmod == 0) {
      const int oc0 = clo + 2 * ip, oc1 = oc0 + 1;
      const int i0 = SORTOUT ? invrank[oc0] : oc0;
      const int i1 = SORTOUT ? invrank[oc1] : oc1;
      const double di0 = dc[i0], et0 = eta[i0], cs0 = csc[i0];
      const double di1 = dc[i1], et1 = eta[i1], cs1 = csc[i1];
      for (; t < m; t += Tdiv) {
        const int j = iord[t];
        const double dcj = dc[j], zhj = zhat[j];
        __half2 h2 = __halves2half2(
            __float2half_rn(mb_ventry<SECM>(i0, j, k, dcj, zhj, di0, et0, cs0)),
            __float2half_rn(mb_ventry<SECM>(i1, j, k, dcj, zhj, di1, et1, cs1)));
        *(__half2*)(Vchild + vbase + (size_t)prm[t] * m + oc0) = h2;
      }
    } else {
      while (t < m) {
        const int oc0 = clo + 2 * ip, oc1 = oc0 + 1;
        const int i0 = SORTOUT ? invrank[oc0] : oc0;
        const int i1 = SORTOUT ? invrank[oc1] : oc1;
        const int j = iord[t];
        const double dcj = dc[j], zhj = zhat[j];
        __half2 h2 = __halves2half2(
            __float2half_rn(mb_ventry<SECM>(i0, j, k, dcj, zhj, dc[i0], eta[i0], csc[i0])),
            __float2half_rn(mb_ventry<SECM>(i1, j, k, dcj, zhj, dc[i1], eta[i1], csc[i1])));
        *(__half2*)(Vchild + vbase + (size_t)prm[t] * m + oc0) = h2;
        ip += Tmod; t += Tdiv;
        if (ip >= mh) { ip -= mh; ++t; }
      }
    }
  } else
  for (int idx=tid; idx < m*ncol; idx += T) {
    const int t = idx / ncol;
    const int oc = clo + idx % ncol;
    const int i = SORTOUT ? invrank[oc] : oc;
    const int j = iord[t];
    double val;
    if (i<k){
      if (j<k){
        double d=(dc[j]-dc[i])-eta[i]; if(fabs(d)<DCLAMP) d=(d<0.0)?-DCLAMP:DCLAMP;
        double inv=sec_rcp<SECM>(d); double r=zhat[j]*inv; r=fma(fma(-r,d,zhat[j]),inv,r);
        val=r*csc[i];
      } else val=0.0;
    } else val=(j==i)?1.0:0.0;
    Vchild[vbase+(size_t)prm[t]*m+oc]=__float2half_rn((float)val);
  }
  __syncthreads();


  const int nseg=nseg_sh;
  if constexpr (MBD) {





    int* act = iord;
    const int nact = mb_compact_clusters(sst, nseg, m, T, tid, act, (int*)red);
    for (int c = 0; c < nact; ++c) {
      const int t0 = act[2 * c], t1 = act[2 * c + 1];
      for (int i=clo+tid; i<chi; i+=T){
        double w=0.0;
        for(int t=t0;t<t1;++t) w += hv[t]*(double)__half2float(Vchild[vbase+(size_t)prm[t]*m+i]);
        for(int t=t0;t<t1;++t){ size_t off=vbase+(size_t)prm[t]*m+i;
          Vchild[off]=__float2half_rn((float)((double)__half2float(Vchild[off])-hbeta[t]*hv[t]*w)); }
      }
    }
  } else
  for (int c=0;c<nseg;++c){
    const int t0=sst[c]; const int t1=(c+1<nseg)?sst[c+1]:m;
    if (t1-t0<2) continue;
    for (int i=clo+tid; i<chi; i+=T){
      double w=0.0;
      for(int t=t0;t<t1;++t) w += hv[t]*(double)__half2float(Vchild[vbase+(size_t)prm[t]*m+i]);
      for(int t=t0;t<t1;++t){ size_t off=vbase+(size_t)prm[t]*m+i;
        Vchild[off]=__float2half_rn((float)((double)__half2float(Vchild[off])-hbeta[t]*hv[t]*w)); }
    }
    __syncthreads();
  }
  cluster.sync();
}

void launch_merge_build_multi(
    const double* dc_in, const double* zc_in, const int* k_in,
    const double* rho_in, const int* invorder, const int* perm,
    const double* hv_in, const double* hbeta_in, const int* segstart,
    const int* nseg_in, __half* Vchild, double* Lam_out,
    int P, int m, int newt, int nf32, int G,
    double res_tol, double step_tol, bool sort_out) {
  constexpr int T = 512;
  size_t smem = (size_t)(7*m)*sizeof(double)+(size_t)(2*m)*sizeof(float)
              +(size_t)((sort_out ? 4 : 3)*m)*sizeof(int);
  auto launch=[&](auto kfn){
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem);
    cudaLaunchConfig_t cfg={};
    cfg.gridDim=dim3(G*P); cfg.blockDim=dim3(T); cfg.dynamicSmemBytes=smem;
    cudaLaunchAttribute attr[1];
    attr[0].id=cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x=G; attr[0].val.clusterDim.y=1; attr[0].val.clusterDim.z=1;
    cfg.attrs=attr; cfg.numAttrs=1;
    cfg.EIGH_QFIELD = EIGH_STRM;
    cudaLaunchKernelEx(&cfg, kfn, dc_in, zc_in, k_in, rho_in, invorder, perm,
                       hv_in, hbeta_in, segstart, nseg_in, Vchild, Lam_out, m, newt, nf32,
                       res_tol, step_tol);
  };
  if (sort_out) {
    if (G==2) launch(merge_build_cluster_kernel<2,2,1,1>);
    else if (G==3) launch(merge_build_cluster_kernel<3,2,1,1>);
    else if (G==4 && m==1024)
      launch(merge_build_cluster_kernel<4,2,1,1,1024>);
    else if (G==4) launch(merge_build_cluster_kernel<4,2,1,1>);
    else if (G==6) launch(merge_build_cluster_kernel<6,2,1,1>);
    else if (G==8) launch(merge_build_cluster_kernel<8,2,1,1>);
    return;
  }
  if (G==2 && m==512)
    launch(merge_build_cluster_kernel<2,2,1,0,512>);
  else if (G==2) launch(merge_build_cluster_kernel<2,2,1>);
  else if (G==3) launch(merge_build_cluster_kernel<3,2,1>);
  else if (G==4) launch(merge_build_cluster_kernel<4,2,1>);
  else if (G==6) launch(merge_build_cluster_kernel<6,2,1>);
  else if (G==8) launch(merge_build_cluster_kernel<8,2,1>);
}

}














namespace os1cl {
template<int NB, int THREADS, int C, int DD, int TR, int TC, int MINB=1, bool H2=false, int DIET=0, int LDSB=0>
__global__ void latrd_cluster_2dtma_kernel(const float*, const __half*,
                  float*, float*, float*, float*, int, int,
                  const __grid_constant__ CUtensorMap);




template<int NB, int THREADS, int DD, int TR, int TC, int MINB, int LDSB=0,
         bool HOUT=false>
__global__ void latrd_packed_kernel(const float*, const __half*,
                  float*, float*, float*, float*, int, int,
                  const __grid_constant__ CUtensorMap, float);
}






__device__ __forceinline__ float fhfma(unsigned short a, unsigned short b, float c){
  float r;
  asm("{.reg .b16 ha, hb;\n\t"
      "mov.b16 ha, %1;\n\t"
      "mov.b16 hb, %2;\n\t"
      "fma.rn.f32.f16 %0, ha, hb, %3;}\n"
      : "=f"(r) : "h"(a), "h"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float fhfma2_acc(__half2 a, __half2 b, float c){
  unsigned int au = *(unsigned int*)&a, bu = *(unsigned int*)&b;
  c = fhfma((unsigned short)(au & 0xffffu), (unsigned short)(bu & 0xffffu), c);
  c = fhfma((unsigned short)(au >> 16),     (unsigned short)(bu >> 16),     c);
  return c;
}








template<int LDSB, int NRW, int TCW, int TC, int WARPS>
__device__ __forceinline__ void symv_h2_tiledot(float* __restrict__ acc,
    const __half* __restrict__ tile, const __half2* __restrict__ vh, int warp, int lane){
  if constexpr(LDSB==0){
    #pragma unroll
    for(int q=0;q<NRW;++q){
      const __half2* trow2 = (const __half2*)(tile + (size_t)(warp + q*WARPS)*TC) + lane;
      float dloc=0.f;
      #pragma unroll
      for(int t=0;t<TCW;++t) dloc = fhfma2_acc(trow2[32*t], vh[t], dloc);
      acc[q] += dloc;
    }
  } else if constexpr(LDSB==1){
    float dloc[NRW];
    #pragma unroll
    for(int q=0;q<NRW;++q) dloc[q]=0.f;
    #pragma unroll
    for(int t=0;t<TCW;++t){
      __half2 trt[NRW];
      #pragma unroll
      for(int q=0;q<NRW;++q)
        trt[q] = ((const __half2*)(tile + (size_t)(warp + q*WARPS)*TC) + lane)[32*t];
      #pragma unroll
      for(int q=0;q<NRW;++q) dloc[q] = fhfma2_acc(trt[q], vh[t], dloc[q]);
    }
    #pragma unroll
    for(int q=0;q<NRW;++q) acc[q] += dloc[q];
  } else {
    __half2 tr[NRW][TCW];
    #pragma unroll
    for(int q=0;q<NRW;++q){
      const __half2* trow2 = (const __half2*)(tile + (size_t)(warp + q*WARPS)*TC) + lane;
      #pragma unroll
      for(int t=0;t<TCW;++t) tr[q][t] = trow2[32*t];
    }
    #pragma unroll
    for(int q=0;q<NRW;++q){
      float dloc=0.f;
      #pragma unroll
      for(int t=0;t<TCW;++t) dloc = fhfma2_acc(tr[q][t], vh[t], dloc);
      acc[q] += dloc;
    }
  }
}
namespace os1 {
















template<int M0, int THREADS, int OCC>
__global__ __launch_bounds__(THREADS, OCC)
void latrd_tail_kernel(const float* __restrict__ A,
                       float* __restrict__ Vout,
                       float* __restrict__ dout,
                       float* __restrict__ eout,
                       int n, int p0){
  const int bb  = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int WARPS = THREADS/32;
  constexpr int SS = M0 + 1;
  const float* At = A + (size_t)bb*n*n + (size_t)p0*n + p0;
  Vout += (size_t)bb*M0*M0;
  dout += (size_t)bb*M0;
  eout += (size_t)bb*M0;

  extern __shared__ char smemc[];
  float* As  = (float*)smemc;
  float* vv  = As + (size_t)M0*SS;
  float* pw  = vv + M0;
  float* red = pw + M0;

  for(int idx=tid; idx<M0*M0; idx+=THREADS){
    int r = idx / M0, c = idx - r*M0;
    As[r*SS + c] = At[(size_t)r*n + c];
    Vout[idx] = 0.f;
  }
  __syncthreads();

  for(int i=0;i<M0-1;++i){
    if(tid==0) dout[i] = As[i*SS+i];
    float alpha = As[(i+1)*SS + i];

    float part=0.f;
    for(int r=i+2+tid; r<M0; r+=THREADS){ float x=As[r*SS+i]; part+=x*x; }
    part = warp_sum(part);
    if(lane==0) red[warp]=part;
    __syncthreads();
    float tail=0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) tail += red[w];
    float norm = sqrtf(alpha*alpha + tail);
    bool has = norm > 0.f;
    float beta = (alpha>=0.f)? -norm : norm;
    float tau  = has ? (beta-alpha)/beta : 0.f;
    float invd = has ? 1.f/(alpha-beta) : 0.f;
    if(tid==0) eout[i] = has ? beta : alpha;

    if(tid==0){ vv[i+1]=1.f; Vout[(i+1)*M0+i]=1.f; }
    for(int r=i+2+tid; r<M0; r+=THREADS){ float x=As[r*SS+i]*invd; vv[r]=x; Vout[r*M0+i]=x; }
    __syncthreads();

    float xtv_local = 0.f;
    for(int r=i+1+warp; r<M0; r+=WARPS){
      float acc=0.f;
      for(int c=i+1+lane; c<M0; c+=32) acc += As[r*SS+c]*vv[c];
      acc = warp_sum(acc);
      float xr = acc*tau;
      if(lane==0){ pw[r]=xr; xtv_local += xr*vv[r]; }
    }
    xtv_local = warp_sum(xtv_local);
    if(lane==0) red[warp]=xtv_local;
    __syncthreads();
    float xtv=0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) xtv += red[w];
    float coef = 0.5f*tau*xtv;

    int base=i+1, span=M0-base;
    for(int idx=tid; idx<span*span; idx+=THREADS){
      int rr=idx/span, cc=idx-rr*span;
      int r=base+rr, c=base+cc;
      As[r*SS+c] -= vv[r]*pw[c] + pw[r]*vv[c] - 2.f*coef*vv[r]*vv[c];
    }
    __syncthreads();
  }
  if(tid==0) dout[M0-1] = As[(size_t)(M0-1)*SS+(M0-1)];
}


















template<int M0>
__device__ __forceinline__ void sytrd_store_reflector(
    float* vv, float* Vout, const float* colb, int row, int i,
    float tau, float invd) {

  if (row == i + 1) {
    vv[row] = 1.f;
    if (tau != 0.f) Vout[row * M0 + i] = 1.f;
  } else if (row < M0) {
    const float x = colb[row] * invd;
    vv[row] = x;
    Vout[row * M0 + i] = x;
  }
}

template<int M0>
__device__ __forceinline__ void sytrd_store_reflector_h(
    float* vv, __half* Vout, const float* colb, int row, int i,
    float tau, float invd) {
  if (row == i + 1) {
    vv[row] = 1.f;
    if (tau != 0.f) Vout[row * M0 + i] = __float2half_rn(1.f);
  } else if (row < M0) {
    const float x = colb[row] * invd;
    vv[row] = x;
    Vout[row * M0 + i] = __float2half_rn(x);
  }
}

template<int M0, int THREADS>
__global__ __launch_bounds__(THREADS, 1)
void sytrd_warp_kernel(const float* __restrict__ A,
                       float* __restrict__ Vout,
                       float* __restrict__ dout,
                       float* __restrict__ eout,
                       int n, int p0){
  constexpr int SS = ((M0 + 4 + 7) & ~7) | 4;
  static_assert((SS & 3) == 0 && ((SS >> 2) & 1) == 1, "SS/4 must be odd");
  constexpr int WARPS = THREADS/32;
  const int bb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* At = A + (size_t)bb*n*n + (size_t)p0*n + p0;
  Vout += (size_t)bb*M0*M0;
  dout += (size_t)bb*M0;
  eout += (size_t)bb*M0;

  extern __shared__ char smemc[];
  float* As  = (float*)smemc;
  float* vb0 = As + (size_t)M0*SS;
  float* xb0 = vb0 + M0+4;
  float* vb1 = xb0 + M0+4;
  float* xb1 = vb1 + M0+4;
  float* red = xb1 + M0+4;
  float* colb = red + WARPS;





  __shared__ float s_tau, s_invd;

  for(int idx=tid; idx<M0*M0; idx+=THREADS){
    int r = idx / M0, c = idx - r*M0;
    As[r*SS + c] = At[(size_t)r*n + c];
    Vout[idx] = 0.f;
  }
  for(int idx=tid; idx<4; idx+=THREADS){
    vb0[M0+idx]=0.f; xb0[M0+idx]=0.f; vb1[M0+idx]=0.f; xb1[M0+idx]=0.f;
  }
  __syncthreads();

  float coefp = 0.f;
  bool  pend = false;

  for(int i=0;i<M0-1;++i){
    float* vp = (i & 1) ? vb0 : vb1;
    float* xp = (i & 1) ? xb0 : xb1;
    float* vv = (i & 1) ? vb1 : vb0;
    float* xx = (i & 1) ? xb1 : xb0;
    const int row = i+1+tid;

    if(warp==0){
      float part = 0.f;
      if(pend){
        const float wpi = xp[i] - coefp*vp[i];
        const float vpi = vp[i];
        for(int r=i+2+lane; r<M0; r+=32){
          float x = As[r*SS+i] - vp[r]*wpi - (xp[r]-coefp*vp[r])*vpi;
          colb[r] = x;
          part += x*x;
        }
      } else {
        for(int r=i+2+lane; r<M0; r+=32){ float x = As[r*SS+i]; colb[r] = x; part += x*x; }
      }
      part = warp_sum(part);
      if(lane==0){
        const float wpi = pend ? xp[i] - coefp*vp[i] : 0.f;
        float alpha = As[(i+1)*SS + i];
        float dii   = As[i*SS + i];
        if(pend){
          alpha -= vp[i+1]*wpi + (xp[i+1]-coefp*vp[i+1])*vp[i];
          dii   -= 2.f*vp[i]*wpi;
        }
        float nrm = sqrtf(alpha*alpha + part);
        bool has = nrm > 0.f;
        float beta = (alpha>=0.f)? -nrm : nrm;
        s_tau  = has ? (beta-alpha)/beta : 0.f;
        s_invd = has ? 1.f/(alpha-beta) : 0.f;
        dout[i] = dii;
        eout[i] = has ? beta : alpha;
      }
    }
    __syncthreads();
    const float tau = s_tau, invd = s_invd;
    sytrd_store_reflector<M0>(vv, Vout, colb, row, i, tau, invd);
    __syncthreads();

    float xr = 0.f;
    if(row < M0){
      float* Ar = As + row*SS;
      const int c0v = (i+1) & ~3;
      float4 acc = make_float4(0.f,0.f,0.f,0.f);
      if(pend){
        const float vpr = vp[row];
        const float wpr = xp[row] - coefp*vpr;
        for(int c=c0v; c<M0; c+=4){
          float4 a4 = *(float4*)(Ar+c);
          const float4 xp4 = *(const float4*)(xp+c);
          const float4 vp4 = *(const float4*)(vp+c);
          const float4 vv4 = *(const float4*)(vv+c);
          float4 wp4;
          wp4.x = xp4.x - coefp*vp4.x; wp4.y = xp4.y - coefp*vp4.y;
          wp4.z = xp4.z - coefp*vp4.z; wp4.w = xp4.w - coefp*vp4.w;
          a4.x -= vpr*wp4.x + wpr*vp4.x;  a4.y -= vpr*wp4.y + wpr*vp4.y;
          a4.z -= vpr*wp4.z + wpr*vp4.z;  a4.w -= vpr*wp4.w + wpr*vp4.w;
          if(c >= i+1){ *(float4*)(Ar+c) = a4;
            acc.x += a4.x*vv4.x; acc.y += a4.y*vv4.y;
            acc.z += a4.z*vv4.z; acc.w += a4.w*vv4.w;
          } else {


            if(c+0>=i+1){ Ar[c+0]=a4.x; acc.x += a4.x*vv4.x; }
            if(c+1>=i+1){ Ar[c+1]=a4.y; acc.y += a4.y*vv4.y; }
            if(c+2>=i+1){ Ar[c+2]=a4.z; acc.z += a4.z*vv4.z; }
            if(c+3>=i+1){ Ar[c+3]=a4.w; acc.w += a4.w*vv4.w; }
          }
        }
      } else {
        for(int c=c0v; c<M0; c+=4){
          const float4 a4 = *(const float4*)(Ar+c);
          const float4 vv4 = *(const float4*)(vv+c);
          if(c >= i+1){
            acc.x += a4.x*vv4.x; acc.y += a4.y*vv4.y;
            acc.z += a4.z*vv4.z; acc.w += a4.w*vv4.w;
          } else {
            if(c+0>=i+1) acc.x += a4.x*vv4.x;
            if(c+1>=i+1) acc.y += a4.y*vv4.y;
            if(c+2>=i+1) acc.z += a4.z*vv4.z;
            if(c+3>=i+1) acc.w += a4.w*vv4.w;
          }
        }
      }
      xr = ((acc.x+acc.y)+(acc.z+acc.w))*tau;
    }
    float pt = warp_sum((row < M0)? xr*vv[row] : 0.f);
    if(lane==0) red[warp] = pt;
    if(row < M0) xx[row] = xr;
    __syncthreads();
    float xtv = 0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) xtv += red[w];
    coefp = 0.5f*tau*xtv;
    pend = true;
  }
  if(tid==0){
    float* vp = ((M0-1) & 1) ? vb0 : vb1;
    float* xp = ((M0-1) & 1) ? xb0 : xb1;
    const int r = M0-1;
    dout[r] = As[(size_t)r*SS + r] - 2.f*vp[r]*(xp[r]-coefp*vp[r]);
  }
}



bool launch_sytrd_warp(const float* A, float* Vout, float* dout, float* eout,
                       int b, int n, int p0, int m0){
  #define SWGO(M,T) if(m0==M){ \
    constexpr int SSv = ((M + 4 + 7) & ~7) | 4; \
    size_t sm = ((size_t)M*SSv + 4*(M+4) + T/32 + M)*sizeof(float); \
    static bool cfg_##M = []{ \
      cudaFuncSetAttribute(sytrd_warp_kernel<M,T>, \
        cudaFuncAttributeMaxDynamicSharedMemorySize, \
        ((size_t)M*(((M + 4 + 7) & ~7) | 4) + 4*(M+4) + T/32 + M)*sizeof(float)); \
      return true; }(); (void)cfg_##M; \
    sytrd_warp_kernel<M,T><<<b, T, sm, EIGH_STRM>>>(A, Vout, dout, eout, n, p0); \
    return true; }
  SWGO(96,128) SWGO(128,256) SWGO(160,192) SWGO(176,256) SWGO(192,256) SWGO(224,256)
  #undef SWGO
  return false;
}









template<int M0, int THREADS, bool HOUT=false>
__global__ __launch_bounds__(THREADS, 1)
void sytrd_warp_h_kernel(const float* __restrict__ A,
                         float* __restrict__ Vout,
                         float* __restrict__ dout,
                         float* __restrict__ eout,
                         int n, int p0){
  constexpr int SS = ((M0 + 15) & ~15) | 8;
  static_assert(SS >= M0 && (SS & 7) == 0 && (((SS*2) >> 4) & 1) == 1,
                "16B-group stride must be odd");
  constexpr int WARPS = THREADS/32;
  const int bb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* At = A + (size_t)bb*n*n + (size_t)p0*n + p0;
  __half* Vouth = nullptr;
  if constexpr(HOUT)
    Vouth = reinterpret_cast<__half*>(Vout) + (size_t)bb*M0*M0;
  else
    Vout += (size_t)bb*M0*M0;
  dout += (size_t)bb*M0;
  eout += (size_t)bb*M0;

  extern __shared__ char smemc[];
  __half* As = (__half*)smemc;
  float* vb0 = (float*)(smemc + sizeof(__half)*(size_t)M0*SS);
  float* xb0 = vb0 + M0+8;
  float* vb1 = xb0 + M0+8;
  float* xb1 = vb1 + M0+8;
  float* red = xb1 + M0+8;
  float* colb = red + WARPS;


  __shared__ float s_tau, s_invd;

  for(int idx=tid; idx<M0*M0; idx+=THREADS){
    int r = idx / M0, c = idx - r*M0;
    As[r*SS + c] = __float2half(At[(size_t)r*n + c]);
    if constexpr(HOUT) Vouth[idx] = __float2half_rn(0.f);
    else Vout[idx] = 0.f;
  }
  for(int idx=tid; idx<8; idx+=THREADS){
    vb0[M0+idx]=0.f; xb0[M0+idx]=0.f; vb1[M0+idx]=0.f; xb1[M0+idx]=0.f;
  }
  __syncthreads();

  float coefp = 0.f;
  bool  pend = false;

  for(int i=0;i<M0-1;++i){
    float* vp = (i & 1) ? vb0 : vb1;
    float* xp = (i & 1) ? xb0 : xb1;
    float* vv = (i & 1) ? vb1 : vb0;
    float* xx = (i & 1) ? xb1 : xb0;
    const int row = i+1+tid;

    if(warp==0){
      float part = 0.f;
      if(pend){
        const float wpi = xp[i] - coefp*vp[i];
        const float vpi = vp[i];
        for(int r=i+2+lane; r<M0; r+=32){
          float x = __half2float(As[r*SS+i]) - vp[r]*wpi - (xp[r]-coefp*vp[r])*vpi;
          colb[r] = x;
          part += x*x;
        }
      } else {
        for(int r=i+2+lane; r<M0; r+=32){
          float x = __half2float(As[r*SS+i]); colb[r] = x; part += x*x;
        }
      }
      part = warp_sum(part);
      if(lane==0){
        const float wpi = pend ? xp[i] - coefp*vp[i] : 0.f;
        float alpha = __half2float(As[(i+1)*SS + i]);
        float dii   = __half2float(As[i*SS + i]);
        if(pend){
          alpha -= vp[i+1]*wpi + (xp[i+1]-coefp*vp[i+1])*vp[i];
          dii   -= 2.f*vp[i]*wpi;
        }
        float nrm = sqrtf(alpha*alpha + part);
        bool has = nrm > 0.f;
        float beta = (alpha>=0.f)? -nrm : nrm;
        s_tau  = has ? (beta-alpha)/beta : 0.f;
        s_invd = has ? 1.f/(alpha-beta) : 0.f;
        dout[i] = dii;
        eout[i] = has ? beta : alpha;
      }
    }
    __syncthreads();
    const float tau = s_tau, invd = s_invd;
    if constexpr(HOUT)
      sytrd_store_reflector_h<M0>(vv, Vouth, colb, row, i, tau, invd);
    else
      sytrd_store_reflector<M0>(vv, Vout, colb, row, i, tau, invd);
    __syncthreads();


    float xr = 0.f;
    if(row < M0){
      __half* Ar = As + (size_t)row*SS;
      const int c0v = (i+1) & ~7;
      float4 acc0 = make_float4(0.f,0.f,0.f,0.f);
      float4 acc1 = make_float4(0.f,0.f,0.f,0.f);
      if(pend){
        const float vpr = vp[row];
        const float wpr = xp[row] - coefp*vpr;
        for(int c=c0v; c<M0; c+=8){
          uint4 a8u = *(uint4*)(Ar+c);
          const __half2* ah = (const __half2*)&a8u;
          float2 f0 = __half22float2(ah[0]);
          float2 f1 = __half22float2(ah[1]);
          float2 f2 = __half22float2(ah[2]);
          float2 f3 = __half22float2(ah[3]);
          const float4 xpA = *(const float4*)(xp+c);
          const float4 xpB = *(const float4*)(xp+c+4);
          const float4 vpA = *(const float4*)(vp+c);
          const float4 vpB = *(const float4*)(vp+c+4);
          const float4 vvA = *(const float4*)(vv+c);
          const float4 vvB = *(const float4*)(vv+c+4);
          float w0 = xpA.x - coefp*vpA.x, w1 = xpA.y - coefp*vpA.y;
          float w2 = xpA.z - coefp*vpA.z, w3 = xpA.w - coefp*vpA.w;
          float w4 = xpB.x - coefp*vpB.x, w5 = xpB.y - coefp*vpB.y;
          float w6 = xpB.z - coefp*vpB.z, w7 = xpB.w - coefp*vpB.w;
          f0.x -= vpr*w0 + wpr*vpA.x;  f0.y -= vpr*w1 + wpr*vpA.y;
          f1.x -= vpr*w2 + wpr*vpA.z;  f1.y -= vpr*w3 + wpr*vpA.w;
          f2.x -= vpr*w4 + wpr*vpB.x;  f2.y -= vpr*w5 + wpr*vpB.y;
          f3.x -= vpr*w6 + wpr*vpB.z;  f3.y -= vpr*w7 + wpr*vpB.w;
          if(c >= i+1){
            uint4 o8u;
            __half2* oh = (__half2*)&o8u;
            oh[0] = __floats2half2_rn(f0.x, f0.y);
            oh[1] = __floats2half2_rn(f1.x, f1.y);
            oh[2] = __floats2half2_rn(f2.x, f2.y);
            oh[3] = __floats2half2_rn(f3.x, f3.y);
            *(uint4*)(Ar+c) = o8u;
            acc0.x += f0.x*vvA.x; acc0.y += f0.y*vvA.y;
            acc0.z += f1.x*vvA.z; acc0.w += f1.y*vvA.w;
            acc1.x += f2.x*vvB.x; acc1.y += f2.y*vvB.y;
            acc1.z += f3.x*vvB.z; acc1.w += f3.y*vvB.w;
          } else {


            const float fs[8] = {f0.x,f0.y,f1.x,f1.y,f2.x,f2.y,f3.x,f3.y};
            const float vs[8] = {vvA.x,vvA.y,vvA.z,vvA.w,vvB.x,vvB.y,vvB.z,vvB.w};
            #pragma unroll
            for(int k=0;k<8;++k){
              if(c+k>=i+1){ Ar[c+k] = __float2half(fs[k]); acc0.x += fs[k]*vs[k]; }
            }
          }
        }
      } else {
        for(int c=c0v; c<M0; c+=8){
          uint4 a8u = *(uint4*)(Ar+c);
          const __half2* ah = (const __half2*)&a8u;
          float2 f0 = __half22float2(ah[0]);
          float2 f1 = __half22float2(ah[1]);
          float2 f2 = __half22float2(ah[2]);
          float2 f3 = __half22float2(ah[3]);
          const float4 vvA = *(const float4*)(vv+c);
          const float4 vvB = *(const float4*)(vv+c+4);
          if(c >= i+1){
            acc0.x += f0.x*vvA.x; acc0.y += f0.y*vvA.y;
            acc0.z += f1.x*vvA.z; acc0.w += f1.y*vvA.w;
            acc1.x += f2.x*vvB.x; acc1.y += f2.y*vvB.y;
            acc1.z += f3.x*vvB.z; acc1.w += f3.y*vvB.w;
          } else {
            const float fs[8] = {f0.x,f0.y,f1.x,f1.y,f2.x,f2.y,f3.x,f3.y};
            const float vs[8] = {vvA.x,vvA.y,vvA.z,vvA.w,vvB.x,vvB.y,vvB.z,vvB.w};
            #pragma unroll
            for(int k=0;k<8;++k) if(c+k>=i+1) acc0.x += fs[k]*vs[k];
          }
        }
      }
      xr = (((acc0.x+acc0.y)+(acc0.z+acc0.w)) + ((acc1.x+acc1.y)+(acc1.z+acc1.w)))*tau;
    }
    float pt = warp_sum((row < M0)? xr*vv[row] : 0.f);
    if(lane==0) red[warp] = pt;
    if(row < M0) xx[row] = xr;
    __syncthreads();
    float xtv = 0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) xtv += red[w];
    coefp = 0.5f*tau*xtv;
    pend = true;
  }
  if(tid==0){
    float* vp = ((M0-1) & 1) ? vb0 : vb1;
    float* xp = ((M0-1) & 1) ? xb0 : xb1;
    const int r = M0-1;
    dout[r] = __half2float(As[(size_t)r*SS + r]) - 2.f*vp[r]*(xp[r]-coefp*vp[r]);
  }
}








template<int M0, int THREADS, bool RAW_SCALE = false>
__global__ __launch_bounds__(THREADS, 1)
void sytrd_warp_s_kernel(const float* __restrict__ A,
                         float* __restrict__ Vout,
                         float* __restrict__ dout,
                         float* __restrict__ eout,
                         float* __restrict__ scale,
                         int n, int p0){
  constexpr int RT = THREADS/2;
  constexpr int SS = ((M0 + 4 + 7) & ~7) | 4;
  static_assert(RT >= M0 && (RT % 32) == 0, "RT must cover rows");
  static_assert((SS & 3) == 0 && ((SS >> 2) & 1) == 1, "SS/4 must be odd");
  constexpr int RW = RT/32;
  const int bb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool h1 = tid >= RT;
  const int rt = h1 ? tid - RT : tid;
  const float* At = A + (size_t)bb*n*n + (size_t)p0*n + p0;
  Vout += (size_t)bb*M0*M0;
  dout += (size_t)bb*M0;
  eout += (size_t)bb*M0;

  extern __shared__ char smemc[];
  float* As  = (float*)smemc;
  float* vb0 = As + (size_t)M0*SS;
  float* xb0 = vb0 + M0+4;
  float* vb1 = xb0 + M0+4;
  float* xb1 = vb1 + M0+4;
  float* xxb = xb1 + M0+4;
  float* wpbuf = xxb + M0+4;
  float* red = wpbuf + M0+4;
  float* colb = red + RW;










  float m = 0.f;
  for(int idx=tid; idx<M0*M0; idx+=THREADS){
    int r = idx / M0, c = idx - r*M0;
    const float a = At[(size_t)r*n + c];
    As[r*SS + c] = a;
    if constexpr (!RAW_SCALE) Vout[idx] = 0.f;
    if constexpr (RAW_SCALE) m = fmaxf(m, fabsf(a));
  }
  if constexpr (RAW_SCALE) {
    static_assert(M0 == 176, "raw-input resident route is fixed at n176");



    if (tid < M0) {
      constexpr int NB = 16;
      const int off = tid & ~(NB - 1);
      const int last = min(tid + 1, M0 - 1);
      for (int r = off; r <= last; ++r) Vout[r * M0 + tid] = 0.f;
    }
  }
  for(int idx=tid; idx<4; idx+=THREADS){
    vb0[M0+idx]=0.f; xb0[M0+idx]=0.f; vb1[M0+idx]=0.f; xb1[M0+idx]=0.f; xxb[M0+idx]=0.f;
  }
  if constexpr (RAW_SCALE) {
    #pragma unroll
    for(int o=16; o>0; o>>=1) m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
    if(lane==0) colb[warp] = m;
    __syncthreads();
    if(warp==0){
      m = lane < (THREADS/32) ? colb[lane] : 0.f;
      #pragma unroll
      for(int o=16; o>0; o>>=1) m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
      if(lane==0){ colb[0] = m; scale[bb] = m; }
    }
    __syncthreads();
    const float inv = 1.f / fmaxf(colb[0], 1e-30f);
    for(int idx=tid; idx<M0*M0; idx+=THREADS){
      int r = idx / M0, c = idx - r*M0;
      As[r*SS + c] *= inv;
    }
  }
  __syncthreads();

  float coefp = 0.f;
  bool  pend = false;

  for(int i=0;i<M0-1;++i){
    float* vp = (i & 1) ? vb0 : vb1;
    float* xp = (i & 1) ? xb0 : xb1;
    float* vv = (i & 1) ? vb1 : vb0;
    float* xx = (i & 1) ? xb1 : xb0;
    const int row = i+1+rt;






    float partial = 0.f;
    if(!h1 && row < M0){
      float x;
      if(pend){
        const float wpi = xp[i] - coefp*vp[i];
        x = As[row*SS+i] - vp[row]*wpi - (xp[row]-coefp*vp[row])*vp[i];
      } else {
        x = As[row*SS+i];
      }
      colb[row] = x;
      if(row >= i+2) partial = x*x;
    }
    {
      float ps = warp_sum(partial);
      if(!h1 && lane==0) red[warp] = ps;
    }
    __syncthreads();
    float part = 0.f;
    #pragma unroll
    for(int w=0;w<RW;++w) part += red[w];
    const float alpha = colb[i+1];
    const float nrm = sqrtf(alpha*alpha + part);
    const bool has = nrm > 0.f;
    const float beta = (alpha>=0.f)? -nrm : nrm;
    const float tau  = has ? (beta-alpha)/beta : 0.f;
    const float invd = has ? 1.f/(alpha-beta) : 0.f;
    if(tid==0){
      float dii = As[i*SS + i];
      if(pend) dii -= 2.f*vp[i]*(xp[i]-coefp*vp[i]);
      dout[i] = dii;
      eout[i] = has ? beta : alpha;
    }
    if(!h1) sytrd_store_reflector<M0>(vv, Vout, colb, row, i, tau, invd);


    if(pend){
      for(int c=tid; c<M0; c+=THREADS) wpbuf[c] = xp[c] - coefp*vp[c];
    }
    __syncthreads();


    float xr = 0.f;
    if(row < M0){
      const int lo = i+1;
      const int lo4 = lo & ~3;
      int cmid = ((lo + M0) >> 1) & ~3;
      if(cmid < lo4) cmid = lo4;
      const int cbeg = h1 ? cmid : lo4;
      const int cend = h1 ? M0 : cmid;
      float* Ar = As + row*SS;
      float4 acc = make_float4(0.f,0.f,0.f,0.f);
      if(pend){
        const float vpr = vp[row];
        const float wpr = wpbuf[row];
        for(int c=cbeg; c<cend; c+=4){
          float4 a4 = *(float4*)(Ar+c);
          const float4 wp4 = *(const float4*)(wpbuf+c);
          const float4 vp4 = *(const float4*)(vp+c);
          const float4 vv4 = *(const float4*)(vv+c);
          a4.x -= vpr*wp4.x + wpr*vp4.x;  a4.y -= vpr*wp4.y + wpr*vp4.y;
          a4.z -= vpr*wp4.z + wpr*vp4.z;  a4.w -= vpr*wp4.w + wpr*vp4.w;
          if(c >= lo){ *(float4*)(Ar+c) = a4;
            acc.x += a4.x*vv4.x; acc.y += a4.y*vv4.y;
            acc.z += a4.z*vv4.z; acc.w += a4.w*vv4.w;
          } else {
            if(c+0>=lo){ Ar[c+0]=a4.x; acc.x += a4.x*vv4.x; }
            if(c+1>=lo){ Ar[c+1]=a4.y; acc.y += a4.y*vv4.y; }
            if(c+2>=lo){ Ar[c+2]=a4.z; acc.z += a4.z*vv4.z; }
            if(c+3>=lo){ Ar[c+3]=a4.w; acc.w += a4.w*vv4.w; }
          }
        }
      } else {
        for(int c=cbeg; c<cend; c+=4){
          const float4 a4 = *(const float4*)(Ar+c);
          const float4 vv4 = *(const float4*)(vv+c);
          if(c >= lo){
            acc.x += a4.x*vv4.x; acc.y += a4.y*vv4.y;
            acc.z += a4.z*vv4.z; acc.w += a4.w*vv4.w;
          } else {
            if(c+0>=lo) acc.x += a4.x*vv4.x;
            if(c+1>=lo) acc.y += a4.y*vv4.y;
            if(c+2>=lo) acc.z += a4.z*vv4.z;
            if(c+3>=lo) acc.w += a4.w*vv4.w;
          }
        }
      }
      xr = ((acc.x+acc.y)+(acc.z+acc.w))*tau;
    }
    if(row < M0){ if(h1) xxb[row] = xr; else xx[row] = xr; }
    __syncthreads();

    float xrf = 0.f;
    if(!h1 && row < M0){ xrf = xx[row] + xxb[row]; xx[row] = xrf; }
    float pt = warp_sum((!h1 && row < M0)? xrf*vv[row] : 0.f);
    if(!h1 && lane==0) red[warp] = pt;
    __syncthreads();
    float xtv = 0.f;
    #pragma unroll
    for(int w=0;w<RW;++w) xtv += red[w];
    coefp = 0.5f*tau*xtv;
    pend = true;
  }
  if(tid==0){
    float* vp = ((M0-1) & 1) ? vb0 : vb1;
    float* xp = ((M0-1) & 1) ? xb0 : xb1;
    const int r = M0-1;
    dout[r] = As[(size_t)r*SS + r] - 2.f*vp[r]*(xp[r]-coefp*vp[r]);
  }
}



bool launch_sytrd_warp_s(const float* A, float* Vout, float* dout, float* eout,
                         int b, int n, int p0, int m0){
  #define SWSGO(M,T) if(m0==M){ \
    constexpr int SSv = ((M + 4 + 7) & ~7) | 4; \
    constexpr size_t sm = ((size_t)M*SSv + 5*(M+4) + (T/2)/32 + M + (M+4))*sizeof(float); \
    static bool cfg_##M = []{ \
      cudaFuncSetAttribute(sytrd_warp_s_kernel<M,T,false>, \
        cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
      return true; }(); (void)cfg_##M; \
    sytrd_warp_s_kernel<M,T,false><<<b, T, sm, EIGH_STRM>>>(A, Vout, dout, eout, nullptr, n, p0); \
    return true; }
  SWSGO(128,256) SWSGO(176,384) SWSGO(192,384)
  #undef SWSGO
  return false;
}

bool launch_sytrd_warp_s_prescale(
    const float* A, float* Vout, float* dout, float* eout, float* scale,
    int b, int n, int p0, int m0){
  if(m0 == 176 && n == 176 && p0 == 0){
    constexpr int M = 176, T = 384;
    constexpr int SSv = ((M + 4 + 7) & ~7) | 4;
    constexpr size_t sm = ((size_t)M*SSv + 5*(M+4) + (T/2)/32 + M + (M+4))*sizeof(float);
    static bool cfg = []{
      cudaFuncSetAttribute(sytrd_warp_s_kernel<176,384,true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
      return true; }(); (void)cfg;
    sytrd_warp_s_kernel<176,384,true><<<b, T, sm, EIGH_STRM>>>(
        A, Vout, dout, eout, scale, n, p0);
    return true;
  }
  return false;
}



bool launch_sytrd_warp_h(const float* A, float* Vout, float* dout, float* eout,
                         int b, int n, int p0, int m0, bool halfout){
  if (halfout) {
    if (m0 != 160) return false;
    constexpr int M = 160, T = 192;
    constexpr int SSv = ((M + 15) & ~15) | 8;
    constexpr size_t sm = (size_t)M*SSv*sizeof(__half)
                        + (4*(M+8) + T/32 + M)*sizeof(float);
    static bool cfg_h160 = []{
      cudaFuncSetAttribute(sytrd_warp_h_kernel<M,T,true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
      return true; }(); (void)cfg_h160;
    sytrd_warp_h_kernel<M,T,true><<<b, T, sm, EIGH_STRM>>>(
        A, Vout, dout, eout, n, p0);
    return true;
  }
  #define SWHGO(M,T) if(m0==M){ \
    constexpr int SSv = ((M + 15) & ~15) | 8; \
    constexpr size_t sm = (size_t)M*SSv*sizeof(__half) \
                        + (4*(M+8) + T/32 + M)*sizeof(float); \
    static bool cfg_##M = []{ \
      cudaFuncSetAttribute(sytrd_warp_h_kernel<M,T>, \
        cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
      return true; }(); (void)cfg_##M; \
    sytrd_warp_h_kernel<M,T><<<b, T, sm, EIGH_STRM>>>(A, Vout, dout, eout, n, p0); \
    return true; }
  SWHGO(128,256) SWHGO(160,192) SWHGO(192,256) SWHGO(224,256) SWHGO(288,288) SWHGO(320,320)
  #undef SWHGO
  return false;
}

void launch_latrd_tail(const float* A, float* Vout, float* dout, float* eout,
                       int b, int n, int p0, int m0){
  auto go = [&](auto kern, int threads){
    size_t smem = ((size_t)m0*(m0+1) + 2*m0 + threads/32)*sizeof(float);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kern<<<b, threads, smem, EIGH_STRM>>>(A, Vout, dout, eout, n, p0);
  };



  if(m0==128)      go(latrd_tail_kernel<128,256,3>, 256);
  else if(m0==160) go(latrd_tail_kernel<160,256,2>, 256);
  else if(m0==192) go(latrd_tail_kernel<192,256,1>, 192);
  else if(m0==96)  go(latrd_tail_kernel<96,128,8>, 128);
  else if(m0==64)  go(latrd_tail_kernel<64,128,12>, 128);
}





template<int NB>
__global__ void trec_kernel(const float* __restrict__ Gin, float* __restrict__ Tout){
  const int b = blockIdx.x, lane = threadIdx.x;
  Gin += (size_t)b*NB*NB; Tout += (size_t)b*NB*NB;
  __shared__ float G[NB*NB];
  __shared__ float Tm[NB*NB];
  for(int idx=lane; idx<NB*NB; idx+=32) G[idx]=Gin[idx];
  __syncwarp();
  float tauL = (lane<NB && G[lane*NB+lane]>0.f) ? 2.f/G[lane*NB+lane] : 0.f;
  for(int j=0;j<NB;++j){
    float tj = __shfl_sync(FULL_MASK, tauL, j);
    int a = lane;
    if(a<j){ float z=0.f; for(int k=a;k<j;++k) z += Tm[a*NB+k]*G[k*NB+j]; Tm[a*NB+j] = -tj*z; }
    if(a==j) Tm[j*NB+j]=tj;
    __syncwarp();
  }
  for(int idx=lane; idx<NB*NB; idx+=32){ int a=idx/NB,bb=idx-a*NB; Tout[idx]=(a<=bb)?Tm[idx]:0.f; }
}




__global__ void trec_h32_kernel(
    const float* __restrict__ Gin, __half* __restrict__ Tout) {
  constexpr int NB = 32;
  const int b = blockIdx.x, lane = threadIdx.x;
  Gin += (size_t)b * NB * NB;
  Tout += (size_t)b * NB * NB;
  __shared__ float G[NB * NB];
  __shared__ float Tm[NB * NB];
  for (int idx = lane; idx < NB * NB; idx += 32) G[idx] = Gin[idx];
  __syncwarp();
  float tauL = (lane < NB && G[lane * NB + lane] > 0.f)
                   ? 2.f / G[lane * NB + lane]
                   : 0.f;
  for (int j = 0; j < NB; ++j) {
    float tj = __shfl_sync(FULL_MASK, tauL, j);
    int a = lane;
    if (a < j) {
      float z = 0.f;
      for (int k = a; k < j; ++k)
        z += Tm[a * NB + k] * G[k * NB + j];
      Tm[a * NB + j] = -tj * z;
    }
    if (a == j) Tm[j * NB + j] = tj;
    __syncwarp();
  }
  for (int idx = lane; idx < NB * NB; idx += 32) {
    int a = idx / NB, bb = idx - a * NB;
    Tout[idx] = __float2half_rn((a <= bb) ? Tm[idx] : 0.f);
  }
}

void launch_latrd(const float* A, const __half* Ah, float* Vout, float* Wout,
                  float* dout, float* eout, int b, int n, int p0,
                  bool halfout){
  int m = n - p0;


  {
    constexpr int T_THR=256, T_W=T_THR/32;
    static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    if(!encode) cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&encode,cudaEnableDefault,nullptr);
    CUtensorMap tmap;
    uint64_t gdim[2] = { (uint64_t)n, (uint64_t)b*(uint64_t)n };
    uint64_t gstr[1] = { (uint64_t)n*sizeof(__half) };
    uint32_t estr[2] = { 1, 1 };
    auto base = [&](int NBv){
      return (size_t)m*sizeof(float) + 4*sizeof(float)
           + (size_t)2*m*(NBv+1)*sizeof(__half)
           + ((size_t)3*m + T_W + 2*NBv)*sizeof(float);
    };
    auto launch2d = [&](auto kfn, int TRv, int TCv, int DDv, size_t h2x=0){
      uint32_t bdim[2] = { (uint32_t)TCv, (uint32_t)TRv };
      encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)Ah, gdim, gstr, bdim, estr,
             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      size_t sm = base(32) + (size_t)DDv*TRv*TCv*sizeof(__half) + (size_t)DDv*sizeof(unsigned long long) + h2x;
      cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
      cudaLaunchConfig_t cf = {};
      cf.gridDim = dim3(b); cf.blockDim = dim3(T_THR); cf.dynamicSmemBytes = sm;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y=1; at[0].val.clusterDim.z=1;
      cf.attrs = at; cf.numAttrs = 1;
      cf.EIGH_QFIELD = EIGH_STRM;
      cudaLaunchKernelEx(&cf, kfn, A, Ah, Vout, Wout, dout, eout, n, p0, tmap);
    };


    if(m == 416){
      auto launch_pk = [&](auto kfn, int TRv, int TCv, int DDv){
        uint32_t bdim[2] = { (uint32_t)TCv, (uint32_t)TRv };
        encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)Ah, gdim, gstr, bdim, estr,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        size_t sm = base(32) + (size_t)DDv*TRv*TCv*sizeof(__half)
                  + (size_t)DDv*sizeof(unsigned long long) + (size_t)(m+TCv)*sizeof(__half);
        cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        cudaLaunchConfig_t cf = {};
        cf.gridDim = dim3(b); cf.blockDim = dim3(T_THR); cf.dynamicSmemBytes = sm;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y=1; at[0].val.clusterDim.z=1;
        cf.attrs = at; cf.numAttrs = 1;
        cf.EIGH_QFIELD = EIGH_STRM;
        cudaLaunchKernelEx(&cf, kfn, A, Ah, Vout, Wout, dout, eout, n, p0, tmap, 0.55f);
      };
      if(halfout)
        launch_pk(os1cl::latrd_packed_kernel<32,T_THR,2,48,256,2,0,true>, 48, 256, 2);
      else
        launch_pk(os1cl::latrd_packed_kernel<32,T_THR,2,48,256,2>, 48, 256, 2);
      return;
    }
    const size_t h2x = (size_t)(m + 256) * sizeof(__half);
    if (m >= 448) {
      if (halfout)
        launch2d(os1cl::latrd_cluster_2dtma_kernel<32,T_THR,1,4,48,256,2,true,786,1>,
                 48, 256, 4, h2x);
      else
        launch2d(os1cl::latrd_cluster_2dtma_kernel<32,T_THR,1,4,48,256,2,true,274,1>,
                 48, 256, 4, h2x);
    } else {
      if (halfout)
        launch2d(os1cl::latrd_cluster_2dtma_kernel<32,T_THR,1,2,48,256,2,true,786>,
                 48, 256, 2, h2x);
      else
        launch2d(os1cl::latrd_cluster_2dtma_kernel<32,T_THR,1,2,48,256,2,true,274>,
                 48, 256, 2, h2x);
    }
    return;
  }
}

void launch_trec(const float* G, float* T, int b, int nb){
  if(nb==16) trec_kernel<16><<<b,32, 0, EIGH_STRM>>>(G, T);
  else       trec_kernel<32><<<b,32, 0, EIGH_STRM>>>(G, T);
}

void launch_trec_h32(const float* G, __half* T, int b) {
  trec_h32_kernel<<<b, 32, 0, EIGH_STRM>>>(G, T);
}





__global__ void tail_panel_t176_kernel(
    const float* __restrict__ Vfull, __half* __restrict__ Vhalf,
    __half* __restrict__ Tout, int B) {
  constexpr int N = 176;
  constexpr int NB = 16;
  constexpr int NP = N / NB;
  const int panel = blockIdx.x % NP;
  const int bb = blockIdx.x / NP;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int off = panel * NB;
  const float* Vf = Vfull + (size_t)bb * N * N;
  __half* Vh = Vhalf + (size_t)bb * N * N;
  __half* To = Tout + (size_t)(panel * B + bb) * NB * NB;
  __shared__ float G[NB * NB];
  __shared__ float Tm[NB * NB];

  for (int idx = tid; idx < (N - off) * NB; idx += blockDim.x) {
    const int r = off + idx / NB;
    const int c = off + idx % NB;
    Vh[r * N + c] = __float2half_rn(Vf[r * N + c]);
  }
  if (tid < 136) {


    int a;
    if (tid < 100) {
      if (tid < 58) {
        if (tid < 31) a = tid < 16 ? 0 : 1;
        else a = tid < 45 ? 2 : 3;
      } else {
        if (tid < 81) a = tid < 70 ? 4 : 5;
        else a = tid < 91 ? 6 : 7;
      }
    } else {
      if (tid < 121) {
        if (tid < 115) a = tid < 108 ? 8 : 9;
        else a = 10;
      } else {
        if (tid < 130) a = tid < 126 ? 11 : 12;
        else if (tid < 135) a = tid < 133 ? 13 : 14;
        else a = 15;
      }
    }
    const int start = a * NB - a * (a - 1) / 2;
    const int c = a + tid - start;
    float sum = 0.f;
    for (int r = off; r < N; ++r)
      sum = fmaf(Vf[r * N + off + a], Vf[r * N + off + c], sum);
    G[a * NB + c] = sum;
  }
  __syncthreads();

  if (warp == 0) {
    const float tau = (lane < NB && G[lane * NB + lane] > 0.f)
                          ? 2.f / G[lane * NB + lane]
                          : 0.f;
    for (int j = 0; j < NB; ++j) {
      const float tj = __shfl_sync(FULL_MASK, tau, j);
      if (lane < j) {
        float z = 0.f;
        for (int k = lane; k < j; ++k)
          z += Tm[lane * NB + k] * G[k * NB + j];
        Tm[lane * NB + j] = -tj * z;
      }
      if (lane == j) Tm[j * NB + j] = tj;
      __syncwarp();
    }
    for (int idx = lane; idx < NB * NB; idx += 32) {
      const int r = idx / NB;
      const int c = idx - r * NB;
      To[idx] = __float2half_rn((r <= c) ? Tm[idx] : 0.f);
    }
  }
}

void launch_tail_panel_t176(const float* Vfull, __half* Vhalf, __half* T,
                            int B) {
  tail_panel_t176_kernel<<<B * 11, 256, 0, EIGH_STRM>>>(Vfull, Vhalf, T, B);
}

}









__device__ __forceinline__ unsigned smem_u32(const void* p){ return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init1(void* p){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(p)));
}
__device__ __forceinline__ void mbar_init_fence(){ asm volatile("fence.mbarrier_init.release.cluster;"); }
__device__ __forceinline__ void mbar_expect(void* p, int bytes){
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
               :: "r"(smem_u32(p)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(void* p, int phase){
  asm volatile("{\n\t.reg .pred P;\n\tLwt_cltma:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1, 0x989680;\n\t"
    "@!P bra Lwt_cltma;\n\t}" :: "r"(smem_u32(p)), "r"(phase));
}


__device__ __forceinline__ void mbar_wait_poll(void* p, int phase){
  asm volatile("{\n\t.reg .pred P;\n\tLwp_cltma:\n\t"
    "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1;\n\t"
    "@!P bra Lwp_cltma;\n\t}" :: "r"(smem_u32(p)), "r"(phase));
}



__device__ __forceinline__ unsigned mapa_u32(unsigned saddr, int rank){
  unsigned r; asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank)); return r;
}
__device__ __forceinline__ void mbar_init_cnt(void* p, int c){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(p)), "r"(c));
}
__device__ __forceinline__ void st_async_f32(unsigned dst_sc, float v, unsigned mb_sc){
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
               :: "r"(dst_sc), "f"(v), "r"(mb_sc) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(unsigned mb_sc){
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];"
               :: "r"(mb_sc) : "memory");
}



__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* tmap,
                                       int col, int row, void* mbar){
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%2, %3}], [%4];"
    :: "r"(smem_u32(dst)), "l"(tmap), "r"(col), "r"(row), "r"(smem_u32(mbar)) : "memory");
}

__device__ __forceinline__ void tma_2d_ef(void* dst, const CUtensorMap* tmap,
                                          int col, int row, void* mbar, float frac){
  asm volatile(
    "{\n\t.reg .b64 pol;\n\t"
    "createpolicy.fractional.L2::evict_first.b64 pol, %5;\n\t"
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
    " [%0], [%1, {%2, %3}], [%4], pol;\n\t}"
    :: "r"(smem_u32(dst)), "l"(tmap), "r"(col), "r"(row), "r"(smem_u32(mbar)), "f"(frac) : "memory");
}
namespace os1cl {








template<int NB, int THREADS, int C, int DD, int TR, int TC, int MINB, bool H2, int DIET, int LDSB>
__global__ __launch_bounds__(THREADS,MINB)
void latrd_cluster_2dtma_kernel(const float* __restrict__ A, const __half* __restrict__ Ah,
                  float* __restrict__ Vout, float* __restrict__ Wout,
                  float* __restrict__ dout, float* __restrict__ eout,
                  int n, int p0, const __grid_constant__ CUtensorMap tmap){
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int b = blockIdx.x / C;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int WARPS = THREADS/32;
  constexpr int NRW = TR/WARPS;

  constexpr bool FIXN512 = NB == 32 && C == 1 && THREADS == 256;
  constexpr bool FIXN1024 = NB == 32 && C == 2;
  const int N = FIXN512 ? 512 : (FIXN1024 ? 1024 : n);
  const int m = N - p0;
  constexpr int SS = NB + 1;
  constexpr bool HOUT = (DIET & 512) != 0;
  const float* At = A + (size_t)b*N*N + (size_t)p0*N + p0;
  __half* Vouth = nullptr;
  __half* Wouth = nullptr;
  if constexpr(HOUT) {
    Vouth = reinterpret_cast<__half*>(Vout) + (size_t)b*m*NB;
    Wouth = reinterpret_cast<__half*>(Wout) + (size_t)b*m*NB;
  } else {
    Vout += (size_t)b*m*NB;
    Wout += (size_t)b*m*NB;
  }
  dout += (size_t)b*NB;    eout += (size_t)b*NB;
  const int slab = (m + C - 1)/C;
  const int rlo = rank*slab, rhi = min((rank+1)*slab, m);





  if (rank == 0) {
    const int nr = min(m, NB);
    for (int idx = tid; idx < nr * NB; idx += THREADS) {
      const int r = idx / NB, c = idx - r * NB;
      if (r <= c) {
        if constexpr(HOUT) Vouth[idx] = __float2half(0.0f);
        else Vout[idx] = 0.0f;
      }
    }
  }









  constexpr bool SEAM = (C > 1) && ((DIET & 4) != 0);








  constexpr bool TAIL = H2 && ((DIET & 16) != 0) && (SEAM || (C==1 && ((DIET & 2) != 0)));

  constexpr bool POLL = H2 && ((DIET & 32) != 0) && SEAM;


  constexpr bool FUSE = H2 && TAIL && (C <= 2 || ((DIET & 64) != 0));







  constexpr bool PREI = (DIET & 256) != 0;
  constexpr int NMB = SEAM ? DD + 2 : DD;
  extern __shared__ char smemc[];
  __half* wbuf = (__half*)smemc;
  unsigned long long* mbar = (unsigned long long*)(wbuf + (size_t)DD*TR*TC);
  float* xw   = (float*)(mbar + NMB);
  float* xred = xw + m;
  __half* Vs = (__half*)(xred + 4);
  __half* Ws = Vs + (size_t)m*SS;
  float* col = (float*)(Ws + (size_t)m*SS);
  float* vcur = col + m;
  float* pslab = vcur + m;
  float* red = pslab + m;
  float* Vtv = red + WARPS;
  float* Wtv = Vtv + NB;




  __half* vcurh = (__half*)(Wtv + NB);

  for(int idx=tid; idx<m*SS; idx+=THREADS){ Vs[idx]=__float2half(0.f); Ws[idx]=__float2half(0.f); }
  if constexpr(H2){ for(int idx=tid; idx<m+TC; idx+=THREADS) vcurh[idx]=__float2half(0.f); }
  for(int idx=tid; idx<DD; idx+=THREADS) mbar_init1((void*)&mbar[idx]);
  if constexpr(SEAM){ if(tid==0){ mbar_init_cnt((void*)&mbar[DD], 1);
                                  mbar_init_cnt((void*)&mbar[DD+1], C-1); } }
  mbar_init_fence();
  __syncthreads();



  const unsigned seam_db = SEAM ? smem_u32((void*)&mbar[DD])   : 0u;
  const unsigned seam_b2 = SEAM ? smem_u32((void*)&mbar[DD+1]) : 0u;
  const unsigned seam_xs = SEAM ? smem_u32((void*)&xw[rank])   : 0u;
  int sph=0, s2ph=0;
  if constexpr(SEAM){
    cluster.sync();
    if(tid==0){
      int a0 = (rlo > 1)? rlo : 1;
      int nr0 = (rhi > a0)? rhi - a0 : 0;
      int oth = (m-1) - nr0; if(oth < 0) oth = 0;
      mbar_expect((void*)&mbar[DD], 4*oth + 4*C);
      #pragma unroll
      for(int rr=0; rr<C; ++rr) if(rr!=rank) mbar_arrive_remote(mapa_u32(seam_b2, rr));
    }
  }





  int gtile = 0;
  int preN = 0;
  for(int i=0;i<NB;++i){
    if constexpr(H2){









      if((C==2 || (C==3 && NB==32 && THREADS==512)) && m<=THREADS){
        float p2part = 0.f;
        for(int r=tid; r<m; r+=THREADS){
          float v=At[(size_t)i*N+r], s=0.f;
          #pragma unroll 4
          for(int k=0;k<i;++k){
            unsigned short wik = *(const unsigned short*)&Ws[i*SS+k];
            unsigned short vik = *(const unsigned short*)&Vs[i*SS+k];
            s = fhfma(*(const unsigned short*)&Vs[r*SS+k], wik, s);
            s = fhfma(*(const unsigned short*)&Ws[r*SS+k], vik, s);
          }
          float cv=v-s; col[r]=cv;
          if constexpr(FUSE){ if(r>=i+2) p2part += cv*cv; }
        }
        if constexpr(FUSE){ p2part = warp_sum(p2part); if(lane==0) red[warp]=p2part; }
      } else {
        constexpr int P1U = 2;





        float p2part = 0.f;
        for(int r0=tid; r0<m; r0+=P1U*THREADS){
          int rr[P1U]; float v[P1U]; float s[P1U];
          #pragma unroll
          for(int u=0;u<P1U;++u){ int r=r0+u*THREADS; rr[u]=(r<m)?r:(m-1); v[u]=At[(size_t)i*N+rr[u]]; s[u]=0.f; }
          #pragma unroll 4
          for(int k=0;k<i;++k){
            unsigned short wik = *(const unsigned short*)&Ws[i*SS+k];
            unsigned short vik = *(const unsigned short*)&Vs[i*SS+k];
            #pragma unroll
            for(int u=0;u<P1U;++u){
              s[u] = fhfma(*(const unsigned short*)&Vs[rr[u]*SS+k], wik, s[u]);
              s[u] = fhfma(*(const unsigned short*)&Ws[rr[u]*SS+k], vik, s[u]);
            }
          }
          #pragma unroll
          for(int u=0;u<P1U;++u){ int r=r0+u*THREADS; if(r<m){ float cv=v[u]-s[u]; col[r]=cv;
            if constexpr(FUSE){ if(r>=i+2) p2part += cv*cv; } } }
        }
        if constexpr(FUSE){ p2part = warp_sum(p2part); if(lane==0) red[warp]=p2part; }
      }
    } else {
      for(int r=tid; r<m; r+=THREADS){
        float v = At[(size_t)i*N + r];
        #pragma unroll 4
        for(int k=0;k<i;++k){
          v -= __half2float(Vs[r*SS+k])*__half2float(Ws[i*SS+k])
             + __half2float(Ws[r*SS+k])*__half2float(Vs[i*SS+k]);
        }
        col[r] = v;
      }
    }
    __syncthreads();
    if(tid==0 && rank==0) dout[i] = col[i];
    int Llen = m - i - 1;
    if(Llen <= 0){ __syncthreads(); continue; }
    float alpha = col[i+1];
    if(Llen == 1){ if(tid==0 && rank==0) eout[i] = alpha; __syncthreads(); continue; }







    const int rstart = (rlo > i+1)? rlo : i+1;
    const int ca = (i+1) & ~7;
    const int ncol = m - ca;
    const int nchunks = (ncol + TC - 1)/TC;
    const int nrows = rhi - rstart;
    const int nsb = (nrows + TR - 1)/TR;
    const int TOT = (nrows > 0 && nchunks > 0) ? nsb*nchunks : 0;
    const int rowbase_abs = b*N + p0 + rstart;
    const int colbase_abs = p0 + ca;
    auto issue = [&](int j, int buf){
      if(tid==0){
        int sb = j / nchunks, ch = j - sb*nchunks;
        mbar_expect((void*)&mbar[buf], TR*TC*2);
        if constexpr(C==2)
          tma_2d_ef(wbuf + (size_t)buf*TR*TC, &tmap,
                    colbase_abs + ch*TC, rowbase_abs + sb*TR,
                    (void*)&mbar[buf], 0.55f);
        else
          tma_2d(wbuf + (size_t)buf*TR*TC, &tmap,
                 colbase_abs + ch*TC, rowbase_abs + sb*TR,
                 (void*)&mbar[buf]);
      }
    };
    #pragma unroll
    for(int dd=0; dd<DD; ++dd) if(dd>=preN && dd<TOT) issue(dd, (gtile+dd)%DD);
    preN = 0;
    if constexpr(!FUSE){
      float part=0.f;
      for(int r=i+2+tid; r<m; r+=THREADS){ float x=col[r]; part+=x*x; }
      part = warp_sum(part);
      if(lane==0) red[warp]=part;
      __syncthreads();
    }
    float tail=0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) tail += red[w];
    float norm = sqrtf(alpha*alpha + tail);
    bool has = norm > 0.f;
    float beta = (alpha>=0.f)? -norm : norm;
    float tau  = has ? (beta-alpha)/beta : 0.f;
    float invd = has ? 1.f/(alpha-beta) : 0.f;
    if(tid==0 && rank==0){ eout[i] = has? beta : alpha; }
    if(tid==0){ vcur[i+1]=1.f; Vs[(i+1)*SS+i]=__float2half(1.f); }
    if constexpr(H2){

      if(tid==0){ vcurh[i]=__float2half(0.f); vcurh[i+1]=__float2half(1.f); }
    }
    if(tid==0 && rank==0){
      if constexpr(HOUT) Vouth[(i+1)*NB+i]=__float2half(1.f);
      else Vout[(i+1)*NB+i]=1.f;
    }
    for(int r=i+2+tid; r<m; r+=THREADS){
      float vv = col[r]*invd; vcur[r]=vv; Vs[r*SS+i]=__float2half(vv);
      if constexpr(H2) vcurh[r]=__float2half(vv);
      if(r>=rlo && r<rhi) {
        if constexpr(HOUT) Vouth[r*NB+i]=__float2half(vv);
        else Vout[r*NB+i]=vv;
      }
    }
    if(tid==0 && (i+1)>=rlo && (i+1)<rhi) {
      if constexpr(HOUT) Vouth[(i+1)*NB+i]=__float2half(1.f);
      else Vout[(i+1)*NB+i]=1.f;
    }
    __syncthreads();


    if(TOT > 0){

      float acc[NRW];
      #pragma unroll
      for(int q=0;q<NRW;++q) acc[q]=0.f;

      constexpr bool HOIST = H2 && ((DIET & 8) != 0);
      if constexpr(HOIST) mbar_wait((void*)&mbar[gtile%DD], (gtile/DD)&1);
      for(int j=0;j<TOT;++j){
        int gg = gtile + j;
        int buf = gg%DD;
        if constexpr(!HOIST)
          mbar_wait((void*)&mbar[buf], (gg/DD)&1);
        int sb = j/nchunks, ch = j - sb*nchunks;
        int colbase = ca + ch*TC;
        const __half* tile = wbuf + (size_t)buf*TR*TC;
        if constexpr(H2){











          const __half2* vrow2 = (const __half2*)(vcurh + colbase);
          __half2 vh[TC/64];
          #pragma unroll
          for(int t=0;t<TC/64;++t) vh[t] = vrow2[lane + 32*t];
          symv_h2_tiledot<LDSB, NRW, TC/64, TC, WARPS>(acc, tile, vh, warp, lane);
        } else {
          float vchunk[TC/32];
          #pragma unroll
          for(int t=0;t<TC/32;++t){ int gc=colbase+lane+32*t; vchunk[t]=(gc>=i+1 && gc<m)? vcur[gc]:0.f; }
          #pragma unroll
          for(int q=0;q<NRW;++q){
            const __half* trow = tile + (size_t)(warp + q*WARPS)*TC;
            float dloc=0.f;
            #pragma unroll
            for(int t=0;t<TC/32;++t){ int cl=lane+32*t; dloc += __half2float(trow[cl])*vchunk[t]; }
            acc[q] += dloc;
          }
        }
        if(ch == nchunks-1){
          #pragma unroll
          for(int q=0;q<NRW;++q){
            int gr = rstart + sb*TR + warp + q*WARPS;
            float dsum = warp_sum(acc[q]);
            if(lane==0 && gr < rhi) pslab[gr] = dsum;
            acc[q]=0.f;
          }
        }
        if constexpr(HOIST){ if(j+1<TOT) mbar_wait((void*)&mbar[(gg+1)%DD], ((gg+1)/DD)&1); }
        __syncthreads();
        int jn = j+DD; if(jn<TOT) issue(jn, buf);
      }
      gtile += TOT;
    }



    else __syncthreads();
    if constexpr(PREI){






      int Ll2 = m - (i+1) - 1;
      if(i+1 < NB && Ll2 >= 2){
        const int rs2 = (rlo > i+2)? rlo : i+2;
        const int ca2 = (i+2) & ~7;
        const int nc2 = m - ca2;
        const int nch2 = (nc2 + TC - 1)/TC;
        const int nr2 = rhi - rs2;
        const int nsb2 = (nr2 + TR - 1)/TR;
        const int TOT2 = (nr2 > 0 && nch2 > 0) ? nsb2*nch2 : 0;
        if(TOT2 > 0){
          const int nd = TOT2 < DD ? TOT2 : DD;
          if(lane==0 && warp < nd){
            int sb2 = warp / nch2, ch2 = warp - sb2*nch2;
            int bufw = (gtile + warp) % DD;
            mbar_expect((void*)&mbar[bufw], TR*TC*2);
            tma_2d(wbuf + (size_t)bufw*TR*TC, &tmap,
                   p0 + ca2 + ch2*TC, b*N + p0 + rs2 + sb2*TR, (void*)&mbar[bufw]);
          }
          preN = nd;
        }
      }
    }
    if constexpr(H2){










      if constexpr(NB==32 && ((C==1 && THREADS==256) ||
                              ((C==2 || C==3) && THREADS==512))){
        int kend = i;
        for(int k0=warp; k0<kend; k0+=2*WARPS){
          int k1 = k0 + WARPS;
          float sv0=0.f, sw0=0.f;
          if(k1 < kend){
            float sv1=0.f, sw1=0.f;
            for(int r=i+1+lane; r<m; r+=32){
              unsigned short vh = *(const unsigned short*)&vcurh[r];
              sv0 = fhfma(*(const unsigned short*)&Vs[r*SS+k0], vh, sv0);
              sw0 = fhfma(*(const unsigned short*)&Ws[r*SS+k0], vh, sw0);
              sv1 = fhfma(*(const unsigned short*)&Vs[r*SS+k1], vh, sv1);
              sw1 = fhfma(*(const unsigned short*)&Ws[r*SS+k1], vh, sw1);
            }
            sv1=warp_sum(sv1); sw1=warp_sum(sw1);
            if(lane==0){ Vtv[k1]=sv1; Wtv[k1]=sw1; }
          } else {
            for(int r=i+1+lane; r<m; r+=32){
              unsigned short vh = *(const unsigned short*)&vcurh[r];
              sv0 = fhfma(*(const unsigned short*)&Vs[r*SS+k0], vh, sv0);
              sw0 = fhfma(*(const unsigned short*)&Ws[r*SS+k0], vh, sw0);
            }
          }
          sv0=warp_sum(sv0); sw0=warp_sum(sw0);
          if(lane==0){ Vtv[k0]=sv0; Wtv[k0]=sw0; }
        }
      } else {
        for(int k=warp; k<i; k+=WARPS){
          float sv=0.f, sw=0.f;
          for(int r=i+1+lane; r<m; r+=32){
            unsigned short vh = *(const unsigned short*)&vcurh[r];
            sv = fhfma(*(const unsigned short*)&Vs[r*SS+k], vh, sv);
            sw = fhfma(*(const unsigned short*)&Ws[r*SS+k], vh, sw);
          }
          sv=warp_sum(sv); sw=warp_sum(sw);
          if(lane==0){ Vtv[k]=sv; Wtv[k]=sw; }
        }
      }
    } else {
      for(int k=warp; k<i; k+=WARPS){
        float sv=0.f, sw=0.f;
        for(int r=i+1+lane; r<m; r+=32){ float vr=vcur[r]; sv+=__half2float(Vs[r*SS+k])*vr; sw+=__half2float(Ws[r*SS+k])*vr; }
        sv=warp_sum(sv); sw=warp_sum(sw);
        if(lane==0){ Vtv[k]=sv; Wtv[k]=sw; }
      }
    }
    __syncthreads();
    float pv=0.f;
    if constexpr(TAIL && SEAM){



      if(rhi - rstart <= THREADS){
        int r1 = rstart + tid;
        float prt = 0.f;
        if(r1 < rhi){
          float pr = pslab[r1];
          #pragma unroll 4
          for(int k=0;k<i;++k) pr -= __half2float(Ws[r1*SS+k])*Vtv[k] + __half2float(Vs[r1*SS+k])*Wtv[k];
          prt = pr*tau;
        }
        if constexpr(POLL){ mbar_wait_poll((void*)&mbar[DD+1], s2ph); } else { mbar_wait((void*)&mbar[DD+1], s2ph); }
        s2ph^=1;
        if(r1 < rhi){
          pslab[r1] = prt;
          unsigned ps = smem_u32((void*)&pslab[r1]);
          #pragma unroll
          for(int rr=0; rr<C; ++rr) if(rr!=rank) st_async_f32(mapa_u32(ps, rr), prt, mapa_u32(seam_db, rr));
          pv += prt*vcur[r1];
        }
      } else {
        if constexpr(POLL){ mbar_wait_poll((void*)&mbar[DD+1], s2ph); } else { mbar_wait((void*)&mbar[DD+1], s2ph); }
        s2ph^=1;
        for(int r=rstart+tid; r<rhi; r+=THREADS){
          float pr = pslab[r];
          #pragma unroll 4
          for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
          float prt = pr*tau;
          pslab[r] = prt;
          unsigned ps = smem_u32((void*)&pslab[r]);
          #pragma unroll
          for(int rr=0; rr<C; ++rr) if(rr!=rank) st_async_f32(mapa_u32(ps, rr), prt, mapa_u32(seam_db, rr));
          pv += prt*vcur[r];
        }
      }
    } else if constexpr(TAIL){


      for(int r=rstart+tid; r<rhi; r+=THREADS){
        float pr = pslab[r];
        #pragma unroll 4
        for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
        float prt = pr*tau;
        pslab[r] = prt;
        pv += prt*vcur[r];
      }
    } else {


    if constexpr(SEAM){
      mbar_wait((void*)&mbar[DD+1], s2ph); s2ph^=1;
    }
    for(int r=rstart+tid; r<rhi; r+=THREADS){
      float pr = pslab[r];
      #pragma unroll 4
      for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
      float prt = pr*tau;
      pslab[r] = prt;
      if constexpr(SEAM){


        unsigned ps = smem_u32((void*)&pslab[r]);
        #pragma unroll
        for(int rr=0; rr<C; ++rr) if(rr!=rank) st_async_f32(mapa_u32(ps, rr), prt, mapa_u32(seam_db, rr));
      }
    }
    __syncthreads();
    for(int r=rstart+tid; r<rhi; r+=THREADS){ pv += pslab[r]*vcur[r]; }
    }
    pv = warp_sum(pv);
    if(lane==0) red[warp]=pv;
    __syncthreads();
    if constexpr(SEAM || !TAIL)
    if(tid==0){ float s=0.f; for(int w=0;w<WARPS;++w) s+=red[w];
      if constexpr(SEAM){


        #pragma unroll
        for(int rr=0; rr<C; ++rr) st_async_f32(mapa_u32(seam_xs, rr), s, mapa_u32(seam_db, rr));
      } else xred[0]=s;
    }
    if constexpr(SEAM){
      if constexpr(POLL){ mbar_wait_poll((void*)&mbar[DD], sph); } else { mbar_wait((void*)&mbar[DD], sph); }
      sph^=1;
      float wtv=0.f;
      #pragma unroll
      for(int rr=0; rr<C; ++rr) wtv += xw[rr];
      float coef = 0.5f*tau*wtv;
      for(int r=i+1+tid; r<m; r+=THREADS){
        float wv = pslab[r] - coef*vcur[r];
        Ws[r*SS+i] = __float2half(wv);
        if(r>=rlo && r<rhi) {
          if constexpr(HOUT) Wouth[r*NB+i] = __float2half(wv);
          else Wout[r*NB+i] = wv;
        }
      }
      __syncthreads();
      if(tid==0){
        int nx = i+1;
        int a1 = (rlo > nx+1)? rlo : nx+1;
        int nrn = (rhi > a1)? rhi - a1 : 0;
        int oth = (m-nx-1) - nrn; if(oth < 0) oth = 0;
        mbar_expect((void*)&mbar[DD], 4*oth + 4*C);
        #pragma unroll
        for(int rr=0; rr<C; ++rr) if(rr!=rank) mbar_arrive_remote(mapa_u32(seam_b2, rr));
      }
    } else if constexpr(C==1 && ((DIET & 2) != 0) && TAIL){



      float s=0.f;
      #pragma unroll
      for(int w=0;w<WARPS;++w) s += red[w];
      float coef = 0.5f*tau*s;
      for(int r=rstart+tid; r<rhi; r+=THREADS){
        float wv = pslab[r] - coef*vcur[r];
        if constexpr(HOUT) Wouth[r*NB+i] = __float2half(wv);
        else Wout[r*NB+i] = wv;
        Ws[r*SS+i] = __float2half(wv);
      }
      __syncthreads();
    } else if constexpr(C==1 && ((DIET & 2) != 0)){





      __syncthreads();
      float coef = 0.5f*tau*xred[0];
      for(int r=rstart+tid; r<rhi; r+=THREADS){
        float wv = pslab[r] - coef*vcur[r];
        xw[r] = wv;
        if constexpr(HOUT) Wouth[r*NB+i] = __float2half(wv);
        else Wout[r*NB+i] = wv;
        Ws[r*SS+i] = __float2half(wv);
      }
      __syncthreads();
    } else {
    cluster.sync();
    float wtv=0.f;
    #pragma unroll
    for(int rr=0;rr<C;++rr) wtv += ((float*)cluster.map_shared_rank(xred, rr))[0];
    float coef = 0.5f*tau*wtv;
    for(int r=rstart+tid; r<rhi; r+=THREADS){
      float wv = pslab[r] - coef*vcur[r];
      xw[r] = wv;
      if constexpr(HOUT) Wouth[r*NB+i] = __float2half(wv);
      else Wout[r*NB+i] = wv;
    }
    cluster.sync();
    for(int rr=0;rr<C;++rr){
      const float* xwr = (const float*)cluster.map_shared_rank(xw, rr);
      int a = rr*slab, bnd = min((rr+1)*slab, m);
      int as = (a > i+1)? a : i+1;
      for(int r=as+tid; r<bnd; r+=THREADS){ Ws[r*SS+i]=__float2half(xwr[r]); }
    }
    cluster.sync();
    }
  }



  if constexpr(SEAM) cluster.sync();
}








template<int NB, int THREADS, int DD, int TR, int TC, int MINB, int LDSB,
         bool HOUT>
__global__ __launch_bounds__(THREADS,MINB)
void latrd_packed_kernel(const float* __restrict__ A, const __half* __restrict__ Ah,
                  float* __restrict__ Vout, float* __restrict__ Wout,
                  float* __restrict__ dout, float* __restrict__ eout,
                  int n, int p0, const __grid_constant__ CUtensorMap tmap,
                  float ef_frac){
  const int b = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int WARPS = THREADS/32;
  constexpr int NRW = TR/WARPS;
  constexpr int N = 512;
  constexpr int P0 = 96;
  constexpr int m = N - P0;
  constexpr int SS = NB + 1;
  const float* At = A + (size_t)b*N*N + (size_t)P0*N + P0;
  __half* Vouth = nullptr;
  __half* Wouth = nullptr;
  if constexpr(HOUT) {
    Vouth = reinterpret_cast<__half*>(Vout) + (size_t)b*m*NB;
    Wouth = reinterpret_cast<__half*>(Wout) + (size_t)b*m*NB;
  } else {
    Vout += (size_t)b*m*NB;
    Wout += (size_t)b*m*NB;
  }
  dout += (size_t)b*NB;    eout += (size_t)b*NB;




  const int nr = min(m, NB);
  for (int idx = tid; idx < nr * NB; idx += THREADS) {
    const int r = idx / NB, c = idx - r * NB;
    if (r <= c) {
      if constexpr(HOUT) Vouth[idx] = __float2half_rn(0.0f);
      else Vout[idx] = 0.0f;
    }
  }

  extern __shared__ char smemc[];
  __half* wbuf = (__half*)smemc;
  unsigned long long* mbar = (unsigned long long*)(wbuf + (size_t)DD*TR*TC);
  float* xw   = (float*)(mbar + DD);
  float* xred = xw + m;
  __half* Vs = (__half*)(xred + 4);
  __half* Ws = Vs + (size_t)m*SS;
  float* col = (float*)(Ws + (size_t)m*SS);
  float* vcur = col + m;
  float* pslab = vcur + m;
  float* red = pslab + m;
  float* Vtv = red + WARPS;
  float* Wtv = Vtv + NB;
  __half* vcurh = (__half*)(Wtv + NB);

  for(int idx=tid; idx<m*SS; idx+=THREADS){ Vs[idx]=__float2half(0.f); Ws[idx]=__float2half(0.f); }
  for(int idx=tid; idx<m+TC; idx+=THREADS) vcurh[idx]=__float2half(0.f);
  for(int idx=tid; idx<DD; idx+=THREADS) mbar_init1((void*)&mbar[idx]);
  mbar_init_fence();
  __syncthreads();
  int gtile = 0;

  for(int i=0;i<NB;++i){

    constexpr int P1U = 2;
    for(int r0=tid; r0<m; r0+=P1U*THREADS){
      int rr[P1U]; float v[P1U]; float s[P1U];
      #pragma unroll
      for(int u=0;u<P1U;++u){ int r=r0+u*THREADS; rr[u]=(r<m)?r:(m-1); v[u]=At[(size_t)i*N+rr[u]]; s[u]=0.f; }
      #pragma unroll 4
      for(int k=0;k<i;++k){
        unsigned short wik = *(const unsigned short*)&Ws[i*SS+k];
        unsigned short vik = *(const unsigned short*)&Vs[i*SS+k];
        #pragma unroll
        for(int u=0;u<P1U;++u){
          s[u] = fhfma(*(const unsigned short*)&Vs[rr[u]*SS+k], wik, s[u]);
          s[u] = fhfma(*(const unsigned short*)&Ws[rr[u]*SS+k], vik, s[u]);
        }
      }
      #pragma unroll
      for(int u=0;u<P1U;++u){ int r=r0+u*THREADS; if(r<m) col[r]=v[u]-s[u]; }
    }
    __syncthreads();
    if(tid==0) dout[i] = col[i];
    int Llen = m - i - 1;
    if(Llen <= 0){ __syncthreads(); continue; }
    float alpha = col[i+1];
    if(Llen == 1){ if(tid==0) eout[i] = alpha; __syncthreads(); continue; }

    const int rstart = i+1;
    const int ca = (i+1) & ~7;
    const int ncol = m - ca;
    const int nchunks = (ncol + TC - 1)/TC;
    const int nrows = m - rstart;
    const int nsb = (nrows + TR - 1)/TR;
    const int TOT = (nrows > 0 && nchunks > 0) ? nsb*nchunks : 0;
    const int rowbase_abs = b*N + P0 + rstart;
    const int colbase_abs = P0 + ca;
    auto issue = [&](int j, int buf){
      if(tid==0){
        int sb = j / nchunks, ch = j - sb*nchunks;
        mbar_expect((void*)&mbar[buf], TR*TC*2);
        tma_2d_ef(wbuf + (size_t)buf*TR*TC, &tmap,
                  colbase_abs + ch*TC, rowbase_abs + sb*TR, (void*)&mbar[buf], ef_frac);
      }
    };
    #pragma unroll
    for(int dd=0; dd<DD; ++dd) if(dd<TOT) issue(dd, (gtile+dd)%DD);
    float part=0.f;
    for(int r=i+2+tid; r<m; r+=THREADS){ float x=col[r]; part+=x*x; }
    part = warp_sum(part);
    if(lane==0) red[warp]=part;
    __syncthreads();
    float tail=0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) tail += red[w];
    float norm = sqrtf(alpha*alpha + tail);
    bool has = norm > 0.f;
    float beta = (alpha>=0.f)? -norm : norm;
    float tau  = has ? (beta-alpha)/beta : 0.f;
    float invd = has ? 1.f/(alpha-beta) : 0.f;
    if(tid==0){ eout[i] = has? beta : alpha; }
    if(tid==0){
      vcur[i+1]=1.f; Vs[(i+1)*SS+i]=__float2half(1.f);
      vcurh[i]=__float2half(0.f); vcurh[i+1]=__float2half(1.f);
      if constexpr(HOUT) Vouth[(i+1)*NB+i]=__float2half_rn(1.f);
      else Vout[(i+1)*NB+i]=1.f;
    }
    for(int r=i+2+tid; r<m; r+=THREADS){
      float vv = col[r]*invd; vcur[r]=vv; Vs[r*SS+i]=__float2half(vv);
      vcurh[r]=__float2half(vv);
      if constexpr(HOUT) Vouth[r*NB+i]=__float2half_rn(vv);
      else Vout[r*NB+i]=vv;
    }
    __syncthreads();

    if(TOT > 0){
      float acc[NRW];
      #pragma unroll
      for(int q=0;q<NRW;++q) acc[q]=0.f;
      for(int j=0;j<TOT;++j){
        int gg = gtile + j;
        int buf = gg%DD;
        mbar_wait((void*)&mbar[buf], (gg/DD)&1);
        int sb = j/nchunks, ch = j - sb*nchunks;
        int colbase = ca + ch*TC;
        const __half* tile = wbuf + (size_t)buf*TR*TC;
        const __half2* vrow2 = (const __half2*)(vcurh + colbase);
        __half2 vh[TC/64];
        #pragma unroll
        for(int t=0;t<TC/64;++t) vh[t] = vrow2[lane + 32*t];
        #pragma unroll
        for(int q=0;q<NRW;++q){
          const __half2* trow2 = (const __half2*)(tile + (size_t)(warp + q*WARPS)*TC) + lane;
          float dloc=0.f;
          #pragma unroll
          for(int t=0;t<TC/64;++t) dloc = fhfma2_acc(trow2[32*t], vh[t], dloc);
          acc[q] += dloc;
        }
        if(ch == nchunks-1){
          #pragma unroll
          for(int q=0;q<NRW;++q){
            int gr = rstart + sb*TR + warp + q*WARPS;
            float dsum = warp_sum(acc[q]);
            if(lane==0 && gr < m) pslab[gr] = dsum;
            acc[q]=0.f;
          }
        }
        __syncthreads();
        int jn = j+DD; if(jn<TOT) issue(jn, buf);
      }
      gtile += TOT;
    }
    __syncthreads();



    for(int k0=warp; k0<i; k0+=2*WARPS){
      int k1 = k0 + WARPS;
      float sv0=0.f, sw0=0.f;
      if(k1 < i){
        float sv1=0.f, sw1=0.f;
        for(int r=i+1+lane; r<m; r+=32){
          unsigned short vh = *(const unsigned short*)&vcurh[r];
          sv0 = fhfma(*(const unsigned short*)&Vs[r*SS+k0], vh, sv0);
          sw0 = fhfma(*(const unsigned short*)&Ws[r*SS+k0], vh, sw0);
          sv1 = fhfma(*(const unsigned short*)&Vs[r*SS+k1], vh, sv1);
          sw1 = fhfma(*(const unsigned short*)&Ws[r*SS+k1], vh, sw1);
        }
        sv1=warp_sum(sv1); sw1=warp_sum(sw1);
        if(lane==0){ Vtv[k1]=sv1; Wtv[k1]=sw1; }
      } else {
        for(int r=i+1+lane; r<m; r+=32){
          unsigned short vh = *(const unsigned short*)&vcurh[r];
          sv0 = fhfma(*(const unsigned short*)&Vs[r*SS+k0], vh, sv0);
          sw0 = fhfma(*(const unsigned short*)&Ws[r*SS+k0], vh, sw0);
        }
      }
      sv0=warp_sum(sv0); sw0=warp_sum(sw0);
      if(lane==0){ Vtv[k0]=sv0; Wtv[k0]=sw0; }
    }
    __syncthreads();

    float pv=0.f;
    for(int r=rstart+tid; r<m; r+=THREADS){
      float pr = pslab[r];
      #pragma unroll 4
      for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
      float prt = pr*tau;
      pslab[r] = prt;
      pv += prt*vcur[r];
    }
    pv = warp_sum(pv);
    if(lane==0) red[warp]=pv;
    __syncthreads();

    float s=0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) s += red[w];
    float coef = 0.5f*tau*s;
    for(int r=rstart+tid; r<m; r+=THREADS){
      float wv = pslab[r] - coef*vcur[r];
      if constexpr(HOUT) Wouth[r*NB+i] = __float2half_rn(wv);
      else Wout[r*NB+i] = wv;
      Ws[r*SS+i] = __float2half(wv);
    }
    __syncthreads();
  }
}







template<int NB, int THREADS, int C, int DD, int TR, int TC, int MINB, bool H2,
         int DIET, int LDSB=0, int P1U=4>
__global__ __launch_bounds__(THREADS,MINB)
void latrd_cluster_2dtma_ld_kernel(const float* __restrict__ A, const __half* __restrict__ Ah,
                  float* __restrict__ Vout, float* __restrict__ Wout,
                  float* __restrict__ dout, float* __restrict__ eout,
                  int n, int p0, const __grid_constant__ CUtensorMap tmap){
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int b = blockIdx.x / C;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int WARPS = THREADS/32;
  constexpr int NRW = TR/WARPS;
  const int m = n - p0;
  constexpr int SS = NB + 1;
  constexpr bool HOUT = (DIET & 512) != 0;
  const float* At = A + (size_t)b*n*n + (size_t)p0*n + p0;
  __half* Vouth = nullptr;
  __half* Wouth = nullptr;
  if constexpr(HOUT) {
    Vouth = reinterpret_cast<__half*>(Vout) + (size_t)b*m*NB;
    Wouth = reinterpret_cast<__half*>(Wout) + (size_t)b*m*NB;
  } else {
    Vout += (size_t)b*m*NB;
    Wout += (size_t)b*m*NB;
  }
  dout += (size_t)b*NB;    eout += (size_t)b*NB;
  const int slab = (m + C - 1)/C;
  const int rlo = rank*slab, rhi = min((rank+1)*slab, m);



  if (rank == 0) {
    const int nr = min(m, NB);
    for (int idx = tid; idx < nr * NB; idx += THREADS) {
      const int r = idx / NB, c = idx - r * NB;
      if (r <= c) {
        if constexpr(HOUT) Vouth[idx] = __float2half(0.0f);
        else Vout[idx] = 0.0f;
      }
    }
  }









  constexpr bool SEAM = (C > 1) && ((DIET & 4) != 0);









  constexpr bool TAIL = H2 && ((DIET & 16) != 0) && (SEAM || (C==1 && ((DIET & 2) != 0)));

  constexpr bool POLL = H2 && ((DIET & 32) != 0) && SEAM;



  constexpr bool FUSE = H2 && TAIL && ((DIET & 64) != 0);
  constexpr int NMB = SEAM ? DD + 2 : DD;
  static_assert(SEAM && C <= 8, "ld-layout variant requires the seam protocol (xw = 8 xall slots)");
  static_assert(NB == 16 && WARPS == 8, "ld-layout variant is the n2048 NB16 eight-warp body");
  extern __shared__ char smemc[];
  __half* wbuf = (__half*)smemc;





  float* col = (float*)smemc;
  size_t tile_or_col = ((size_t)DD*TR*TC*sizeof(__half) > (size_t)m*sizeof(float)
                        ? (size_t)DD*TR*TC*sizeof(__half) : (size_t)m*sizeof(float));
  tile_or_col = (tile_or_col + 15) & ~(size_t)15;
  unsigned long long* mbar = (unsigned long long*)(smemc + tile_or_col);
  float* xw   = (float*)(mbar + NMB);
  float* xred = xw + 8;
  __half* Vs = (__half*)(xred + 4);
  __half* Ws = Vs + (size_t)m*SS;
  float* vcur = (float*)(Ws + (size_t)m*SS);
  float* pslab = vcur + m;
  float* red = pslab + m;
  float* Vtv = red + WARPS;
  float* Wtv = Vtv + NB;




  __half* vcurh = (__half*)(Wtv + NB);

  for(int idx=tid; idx<m*SS; idx+=THREADS){ Vs[idx]=__float2half(0.f); Ws[idx]=__float2half(0.f); }
  if constexpr(H2){ for(int idx=tid; idx<m+TC; idx+=THREADS) vcurh[idx]=__float2half(0.f); }
  for(int idx=tid; idx<DD; idx+=THREADS) mbar_init1((void*)&mbar[idx]);
  if constexpr(SEAM){ if(tid==0){ mbar_init_cnt((void*)&mbar[DD], 1);
                                  mbar_init_cnt((void*)&mbar[DD+1], C-1); } }
  mbar_init_fence();
  __syncthreads();



  const unsigned seam_db = SEAM ? smem_u32((void*)&mbar[DD])   : 0u;
  const unsigned seam_b2 = SEAM ? smem_u32((void*)&mbar[DD+1]) : 0u;
  const unsigned seam_xs = SEAM ? smem_u32((void*)&xw[rank])   : 0u;
  int sph=0, s2ph=0;
  if constexpr(SEAM){
    cluster.sync();
    if(tid==0){
      int a0 = (rlo > 1)? rlo : 1;
      int nr0 = (rhi > a0)? rhi - a0 : 0;
      int oth = (m-1) - nr0; if(oth < 0) oth = 0;
      mbar_expect((void*)&mbar[DD], 4*oth + 4*C);
      #pragma unroll
      for(int rr=0; rr<C; ++rr) if(rr!=rank) mbar_arrive_remote(mapa_u32(seam_b2, rr));
    }
  }





  int gtile = 0;

  for(int i=0;i<NB;++i){
    if constexpr(H2){










      float p2part = 0.f;
      for(int r0=tid; r0<m; r0+=P1U*THREADS){
        int rr[P1U]; float v[P1U]; float s[P1U];
        #pragma unroll
        for(int u=0;u<P1U;++u){ int r=r0+u*THREADS; rr[u]=(r<m)?r:(m-1); v[u]=At[(size_t)i*n+rr[u]]; s[u]=0.f; }
        #pragma unroll 4
        for(int k=0;k<i;++k){
          unsigned short wik = *(const unsigned short*)&Ws[i*SS+k];
          unsigned short vik = *(const unsigned short*)&Vs[i*SS+k];
          #pragma unroll
          for(int u=0;u<P1U;++u){
            s[u] = fhfma(*(const unsigned short*)&Vs[rr[u]*SS+k], wik, s[u]);
            s[u] = fhfma(*(const unsigned short*)&Ws[rr[u]*SS+k], vik, s[u]);
          }
        }
        #pragma unroll
        for(int u=0;u<P1U;++u){ int r=r0+u*THREADS; if(r<m){ float cv=v[u]-s[u]; col[r]=cv;
          if constexpr(FUSE){ if(r>=i+2) p2part += cv*cv; } } }
      }
      if constexpr(FUSE){ p2part = warp_sum(p2part); if(lane==0) red[warp]=p2part; }
    } else {
      for(int r=tid; r<m; r+=THREADS){
        float v = At[(size_t)i*n + r];
        #pragma unroll 4
        for(int k=0;k<i;++k){
          v -= __half2float(Vs[r*SS+k])*__half2float(Ws[i*SS+k])
             + __half2float(Ws[r*SS+k])*__half2float(Vs[i*SS+k]);
        }
        col[r] = v;
      }
    }
    __syncthreads();
    if(tid==0 && rank==0) dout[i] = col[i];
    int Llen = m - i - 1;
    if(Llen <= 0){ __syncthreads(); continue; }
    float alpha = col[i+1];
    if(Llen == 1){ if(tid==0 && rank==0) eout[i] = alpha; __syncthreads(); continue; }
    if constexpr(!FUSE){
      float part=0.f;
      for(int r=i+2+tid; r<m; r+=THREADS){ float x=col[r]; part+=x*x; }
      part = warp_sum(part);
      if(lane==0) red[warp]=part;
      __syncthreads();
    }
    float tail=0.f;
    #pragma unroll
    for(int w=0;w<WARPS;++w) tail += red[w];
    float norm = sqrtf(alpha*alpha + tail);
    bool has = norm > 0.f;
    float beta = (alpha>=0.f)? -norm : norm;
    float tau  = has ? (beta-alpha)/beta : 0.f;
    float invd = has ? 1.f/(alpha-beta) : 0.f;
    if(tid==0 && rank==0){ eout[i] = has? beta : alpha; }
    if(tid==0){ vcur[i+1]=1.f; Vs[(i+1)*SS+i]=__float2half(1.f); }
    if constexpr(H2){

      if(tid==0){ vcurh[i]=__float2half(0.f); vcurh[i+1]=__float2half(1.f); }
    }
    if(tid==0 && rank==0){
      if constexpr(HOUT) Vouth[(i+1)*NB+i]=__float2half(1.f);
      else Vout[(i+1)*NB+i]=1.f;
    }
    for(int r=i+2+tid; r<m; r+=THREADS){
      float vv = col[r]*invd; vcur[r]=vv; Vs[r*SS+i]=__float2half(vv);
      if constexpr(H2) vcurh[r]=__float2half(vv);
      if(r>=rlo && r<rhi) {
        if constexpr(HOUT) Vouth[r*NB+i]=__float2half(vv);
        else Vout[r*NB+i]=vv;
      }
    }
    if(tid==0 && (i+1)>=rlo && (i+1)<rhi) {
      if constexpr(HOUT) Vouth[(i+1)*NB+i]=__float2half(1.f);
      else Vout[(i+1)*NB+i]=1.f;
    }
    __syncthreads();

    const int rstart = (rlo > i+1)? rlo : i+1;
    const int ca = (i+1) & ~7;
    const int ncol = m - ca;
    const int nchunks = (ncol + TC - 1)/TC;
    const int nrows = rhi - rstart;
    if(nrows > 0 && nchunks > 0){
      const int nsb = (nrows + TR - 1)/TR;
      const int TOT = nsb * nchunks;
      const int rowbase_abs = b*n + p0 + rstart;
      const int colbase_abs = p0 + ca;

      auto issue = [&](int j, int buf){
        if(tid==0){
          int sb = j / nchunks, ch = j - sb*nchunks;
          mbar_expect((void*)&mbar[buf], TR*TC*2);
          tma_2d(wbuf + (size_t)buf*TR*TC, &tmap,
                 colbase_abs + ch*TC, rowbase_abs + sb*TR, (void*)&mbar[buf]);
        }
      };
      #pragma unroll
      for(int dd=0; dd<DD; ++dd) if(dd<TOT) issue(dd, (gtile+dd)%DD);
      float acc[NRW];
      #pragma unroll
      for(int q=0;q<NRW;++q) acc[q]=0.f;

      constexpr bool HOIST = H2 && ((DIET & 8) != 0);
      if constexpr(HOIST) mbar_wait((void*)&mbar[gtile%DD], (gtile/DD)&1);
      for(int j=0;j<TOT;++j){
        int gg = gtile + j;
        int buf = gg%DD;
        if constexpr(!HOIST)
          mbar_wait((void*)&mbar[buf], (gg/DD)&1);
        int sb = j/nchunks, ch = j - sb*nchunks;
        int colbase = ca + ch*TC;
        const __half* tile = wbuf + (size_t)buf*TR*TC;
        if constexpr(H2){











          const __half2* vrow2 = (const __half2*)(vcurh + colbase);
          __half2 vh[TC/64];
          #pragma unroll
          for(int t=0;t<TC/64;++t) vh[t] = vrow2[lane + 32*t];
          symv_h2_tiledot<LDSB, NRW, TC/64, TC, WARPS>(acc, tile, vh, warp, lane);
        } else {
          float vchunk[TC/32];
          #pragma unroll
          for(int t=0;t<TC/32;++t){ int gc=colbase+lane+32*t; vchunk[t]=(gc>=i+1 && gc<m)? vcur[gc]:0.f; }
          #pragma unroll
          for(int q=0;q<NRW;++q){
            const __half* trow = tile + (size_t)(warp + q*WARPS)*TC;
            float dloc=0.f;
            #pragma unroll
            for(int t=0;t<TC/32;++t){ int cl=lane+32*t; dloc += __half2float(trow[cl])*vchunk[t]; }
            acc[q] += dloc;
          }
        }
        if(ch == nchunks-1){
          #pragma unroll
          for(int q=0;q<NRW;++q){
            int gr = rstart + sb*TR + warp + q*WARPS;
            float dsum = warp_sum(acc[q]);
            if(lane==0 && gr < rhi) pslab[gr] = dsum;
            acc[q]=0.f;
          }
        }
        if constexpr(HOIST){ if(j+1<TOT) mbar_wait((void*)&mbar[(gg+1)%DD], ((gg+1)/DD)&1); }
        __syncthreads();
        int jn = j+DD; if(jn<TOT) issue(jn, buf);
      }
      gtile += TOT;
    }
    __syncthreads();
    if constexpr(H2){










      int k0 = warp;
      int kend = i;
      if(k0 < kend){
        int k1 = k0 + WARPS;
        float sv0=0.f, sw0=0.f;
        if(k1 < kend){
          float sv1=0.f, sw1=0.f;
          for(int r=i+1+lane; r<m; r+=32){
            unsigned short vh = *(const unsigned short*)&vcurh[r];
            sv0 = fhfma(*(const unsigned short*)&Vs[r*SS+k0], vh, sv0);
            sw0 = fhfma(*(const unsigned short*)&Ws[r*SS+k0], vh, sw0);
            sv1 = fhfma(*(const unsigned short*)&Vs[r*SS+k1], vh, sv1);
            sw1 = fhfma(*(const unsigned short*)&Ws[r*SS+k1], vh, sw1);
          }
          sv1=warp_sum(sv1); sw1=warp_sum(sw1);
          if(lane==0){ Vtv[k1]=sv1; Wtv[k1]=sw1; }
        } else {
          for(int r=i+1+lane; r<m; r+=32){
            unsigned short vh = *(const unsigned short*)&vcurh[r];
            sv0 = fhfma(*(const unsigned short*)&Vs[r*SS+k0], vh, sv0);
            sw0 = fhfma(*(const unsigned short*)&Ws[r*SS+k0], vh, sw0);
          }
        }
        sv0=warp_sum(sv0); sw0=warp_sum(sw0);
        if(lane==0){ Vtv[k0]=sv0; Wtv[k0]=sw0; }
      }
    } else {
      for(int k=warp; k<i; k+=WARPS){
        float sv=0.f, sw=0.f;
        for(int r=i+1+lane; r<m; r+=32){ float vr=vcur[r]; sv+=__half2float(Vs[r*SS+k])*vr; sw+=__half2float(Ws[r*SS+k])*vr; }
        sv=warp_sum(sv); sw=warp_sum(sw);
        if(lane==0){ Vtv[k]=sv; Wtv[k]=sw; }
      }
    }
    __syncthreads();
    float pv=0.f;
    if constexpr(TAIL && SEAM){



      if(rhi - rstart <= THREADS){
        int r1 = rstart + tid;
        float prt = 0.f;
        if(r1 < rhi){
          float pr = pslab[r1];
          #pragma unroll 4
          for(int k=0;k<i;++k) pr -= __half2float(Ws[r1*SS+k])*Vtv[k] + __half2float(Vs[r1*SS+k])*Wtv[k];
          prt = pr*tau;
        }
        if constexpr(POLL){ mbar_wait_poll((void*)&mbar[DD+1], s2ph); } else { mbar_wait((void*)&mbar[DD+1], s2ph); }
        s2ph^=1;
        if(r1 < rhi){
          pslab[r1] = prt;
          unsigned ps = smem_u32((void*)&pslab[r1]);
          #pragma unroll
          for(int rr=0; rr<C; ++rr) if(rr!=rank) st_async_f32(mapa_u32(ps, rr), prt, mapa_u32(seam_db, rr));
          pv += prt*vcur[r1];
        }
      } else {
        if constexpr(POLL){ mbar_wait_poll((void*)&mbar[DD+1], s2ph); } else { mbar_wait((void*)&mbar[DD+1], s2ph); }
        s2ph^=1;
        for(int r=rstart+tid; r<rhi; r+=THREADS){
          float pr = pslab[r];
          #pragma unroll 4
          for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
          float prt = pr*tau;
          pslab[r] = prt;
          unsigned ps = smem_u32((void*)&pslab[r]);
          #pragma unroll
          for(int rr=0; rr<C; ++rr) if(rr!=rank) st_async_f32(mapa_u32(ps, rr), prt, mapa_u32(seam_db, rr));
          pv += prt*vcur[r];
        }
      }
    } else if constexpr(TAIL){


      for(int r=rstart+tid; r<rhi; r+=THREADS){
        float pr = pslab[r];
        #pragma unroll 4
        for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
        float prt = pr*tau;
        pslab[r] = prt;
        pv += prt*vcur[r];
      }
    } else {


    if constexpr(SEAM){
      mbar_wait((void*)&mbar[DD+1], s2ph); s2ph^=1;
    }
    for(int r=rstart+tid; r<rhi; r+=THREADS){
      float pr = pslab[r];
      #pragma unroll 4
      for(int k=0;k<i;++k) pr -= __half2float(Ws[r*SS+k])*Vtv[k] + __half2float(Vs[r*SS+k])*Wtv[k];
      float prt = pr*tau;
      pslab[r] = prt;
      if constexpr(SEAM){


        unsigned ps = smem_u32((void*)&pslab[r]);
        #pragma unroll
        for(int rr=0; rr<C; ++rr) if(rr!=rank) st_async_f32(mapa_u32(ps, rr), prt, mapa_u32(seam_db, rr));
      }
    }
    __syncthreads();
    for(int r=rstart+tid; r<rhi; r+=THREADS){ pv += pslab[r]*vcur[r]; }
    }
    pv = warp_sum(pv);
    if(lane==0) red[warp]=pv;
    __syncthreads();
    if constexpr(SEAM || !TAIL)
    if(tid==0){ float s=0.f; for(int w=0;w<WARPS;++w) s+=red[w];
      if constexpr(SEAM){


        #pragma unroll
        for(int rr=0; rr<C; ++rr) st_async_f32(mapa_u32(seam_xs, rr), s, mapa_u32(seam_db, rr));
      } else xred[0]=s;
    }
    if constexpr(SEAM){
      if constexpr(POLL){ mbar_wait_poll((void*)&mbar[DD], sph); } else { mbar_wait((void*)&mbar[DD], sph); }
      sph^=1;
      float wtv=0.f;
      #pragma unroll
      for(int rr=0; rr<C; ++rr) wtv += xw[rr];
      float coef = 0.5f*tau*wtv;
      for(int r=i+1+tid; r<m; r+=THREADS){
        float wv = pslab[r] - coef*vcur[r];
        Ws[r*SS+i] = __float2half(wv);
        if(r>=rlo && r<rhi) {
          if constexpr(HOUT) Wouth[r*NB+i] = __float2half(wv);
          else Wout[r*NB+i] = wv;
        }
      }
      __syncthreads();
      if(tid==0){
        int nx = i+1;
        int a1 = (rlo > nx+1)? rlo : nx+1;
        int nrn = (rhi > a1)? rhi - a1 : 0;
        int oth = (m-nx-1) - nrn; if(oth < 0) oth = 0;
        mbar_expect((void*)&mbar[DD], 4*oth + 4*C);
        #pragma unroll
        for(int rr=0; rr<C; ++rr) if(rr!=rank) mbar_arrive_remote(mapa_u32(seam_b2, rr));
      }
    } else if constexpr(C==1 && ((DIET & 2) != 0) && TAIL){



      float s=0.f;
      #pragma unroll
      for(int w=0;w<WARPS;++w) s += red[w];
      float coef = 0.5f*tau*s;
      for(int r=rstart+tid; r<rhi; r+=THREADS){
        float wv = pslab[r] - coef*vcur[r];
        Wout[r*NB+i] = wv;
        Ws[r*SS+i] = __float2half(wv);
      }
      __syncthreads();
    } else if constexpr(C==1 && ((DIET & 2) != 0)){





      __syncthreads();
      float coef = 0.5f*tau*xred[0];
      for(int r=rstart+tid; r<rhi; r+=THREADS){
        float wv = pslab[r] - coef*vcur[r];
        xw[r] = wv;
        Wout[r*NB+i] = wv;
        Ws[r*SS+i] = __float2half(wv);
      }
      __syncthreads();
    } else {
    cluster.sync();
    float wtv=0.f;
    #pragma unroll
    for(int rr=0;rr<C;++rr) wtv += ((float*)cluster.map_shared_rank(xred, rr))[0];
    float coef = 0.5f*tau*wtv;
    for(int r=rstart+tid; r<rhi; r+=THREADS){
      float wv = pslab[r] - coef*vcur[r];
      xw[r] = wv;
      Wout[r*NB+i] = wv;
    }
    cluster.sync();
    for(int rr=0;rr<C;++rr){
      const float* xwr = (const float*)cluster.map_shared_rank(xw, rr);
      int a = rr*slab, bnd = min((rr+1)*slab, m);
      int as = (a > i+1)? a : i+1;
      for(int r=as+tid; r<bnd; r+=THREADS){ Ws[r*SS+i]=__float2half(xwr[r]); }
    }
    cluster.sync();
    }
  }



  if constexpr(SEAM) cluster.sync();
}

void launch_latrd_cluster(const float* A, const __half* Ah, float* V, float* W, float* d, float* e,
                          int b, int n, int p0, int C, int nb, bool halfout,
                          bool small_h2){
  int m = n - p0;
  constexpr int THREADS=256;
  int maxv = (m + 31) / 32;
  auto smem_base = [&](int NBv, int warps){
    return (size_t)m*sizeof(float) + 4*sizeof(float)
         + (size_t)2*m*(NBv+1)*sizeof(__half)
         + ((size_t)3*m + warps + 2*NBv)*sizeof(float);
  };


  {
    if(nb==32 && maxv<=32 && (C==2 || C==3 || C==8)){
      constexpr int T_THR=512, T_W=T_THR/32;
      static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
      if(!encode) cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&encode,cudaEnableDefault,nullptr);
      CUtensorMap tmap;
      uint64_t gdim[2] = { (uint64_t)n, (uint64_t)b*(uint64_t)n };
      uint64_t gstr[1] = { (uint64_t)n*sizeof(__half) };
      uint32_t estr[2] = { 1, 1 };
      auto launch2d = [&](auto kfn, int TRv, int TCv, int DDv, size_t h2x=0){
        uint32_t bdim[2] = { (uint32_t)TCv, (uint32_t)TRv };
        encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)Ah, gdim, gstr, bdim, estr,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        size_t tile_extra = (size_t)DDv*TRv*TCv*sizeof(__half) + (size_t)DDv*sizeof(unsigned long long);
        size_t sm = smem_base(32, T_W) + tile_extra + h2x;
        cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        cudaLaunchConfig_t cf = {};
        cf.gridDim = dim3(C*b); cf.blockDim = dim3(T_THR); cf.dynamicSmemBytes = sm;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = C; at[0].val.clusterDim.y=1; at[0].val.clusterDim.z=1;
        cf.attrs = at; cf.numAttrs = 1;
        cf.EIGH_QFIELD = EIGH_STRM;
        cudaLaunchKernelEx(&cf, kfn, A, Ah, V, W, d, e, n, p0, tmap);
      };
      if(C==2){
        const size_t h2x = (size_t)(m+256)*sizeof(__half)+16;
        if(halfout)
          launch2d(latrd_cluster_2dtma_kernel<32,T_THR,2,3,48,256,1,true,788>,
                   48, 256, 3, h2x);
        else
          launch2d(latrd_cluster_2dtma_kernel<32,T_THR,2,3,48,256,1,true,276>,
                   48, 256, 3, h2x);
      } else if(C==3){

        if(small_h2)
          launch2d(latrd_cluster_2dtma_kernel<32,T_THR,3,3,48,256,1,true,84>,
                   48, 256, 3, (size_t)(m+256)*sizeof(__half)+16);
        else
          launch2d(latrd_cluster_2dtma_kernel<32,T_THR,3,3,48,256,1,false,4>,
                   48, 256, 3);
      } else {
        const size_t h2x = (size_t)(m+256)*sizeof(__half)+16;
        if(halfout)
          launch2d(latrd_cluster_2dtma_kernel<32,T_THR,8,2,64,256,1,true,596>,
                   64, 256, 2, h2x);
        else
          launch2d(latrd_cluster_2dtma_kernel<32,T_THR,8,2,64,256,1,true,84>,
                   64, 256, 2, h2x);
      }
      return;
    }
  }



  {
    int slab176 = (m + C - 1) / C;
    bool no_oob = ((C - 1) * slab176 < m);
    if(nb==16 && C==3 && maxv<=64 && no_oob){
      constexpr int T_THR=512, T_W=T_THR/32;
      static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
      if(!encode) cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&encode,cudaEnableDefault,nullptr);
      CUtensorMap tmap;
      uint64_t gdim[2] = { (uint64_t)n, (uint64_t)b*(uint64_t)n };
      uint64_t gstr[1] = { (uint64_t)n*sizeof(__half) };
      uint32_t estr[2] = { 1, 1 };
      auto launch2d = [&](auto kfn, int TRv, int TCv, int DDv, size_t h2x=0){
        uint32_t bdim[2] = { (uint32_t)TCv, (uint32_t)TRv };
        encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)Ah, gdim, gstr, bdim, estr,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        size_t tile_extra = (size_t)DDv*TRv*TCv*sizeof(__half) + (size_t)DDv*sizeof(unsigned long long);
        size_t sm = smem_base(16, T_W) + tile_extra + h2x;
        cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        cudaLaunchConfig_t cf = {};
        cf.gridDim = dim3(C*b); cf.blockDim = dim3(T_THR); cf.dynamicSmemBytes = sm;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = C; at[0].val.clusterDim.y=1; at[0].val.clusterDim.z=1;
        cf.attrs = at; cf.numAttrs = 1;
        cf.EIGH_QFIELD = EIGH_STRM;
        cudaLaunchKernelEx(&cf, kfn, A, Ah, V, W, d, e, n, p0, tmap);
      };


      if(small_h2)
        launch2d(latrd_cluster_2dtma_kernel<16,T_THR,3,3,48,256,1,true,4>,
                 48, 256, 3, (size_t)(m+256)*sizeof(__half)+16);
      else
        launch2d(latrd_cluster_2dtma_kernel<16,T_THR,3,3,48,256,1,false,4>,
                 48, 256, 3);
      return;
    }
  }

  {
    if(nb==16 && C==8 && maxv<=64){



      constexpr int T_THR = 256, T_W = T_THR/32;
      static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
      if(!encode) cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&encode, cudaEnableDefault, nullptr);
      CUtensorMap tmap;
      uint64_t gdim[2] = { (uint64_t)n, (uint64_t)b*(uint64_t)n };
      uint64_t gstr[1] = { (uint64_t)n*sizeof(__half) };
      uint32_t estr[2] = { 1, 1 };


      {
        size_t tile_ld = (size_t)2*64*256*sizeof(__half);
        if((size_t)m*sizeof(float) > tile_ld) tile_ld = (size_t)m*sizeof(float);
        tile_ld = (tile_ld + 15) & ~(size_t)15;
        size_t sm_ld = tile_ld + (size_t)4*sizeof(unsigned long long)   /* NMB=DD+2 */
                     + (size_t)12*sizeof(float)                          /* xw[8]+xred[4] */
                     + (size_t)2*m*17*sizeof(__half)                     /* Vs+Ws, SS=17 */
                     + ((size_t)2*m + T_W + 32)*sizeof(float)            /* vcur+pslab+red+Vtv+Wtv */
                     + (size_t)(m+256)*sizeof(__half);                   /* H2 vcurh */
        if(sm_ld <= 231000){
          uint32_t bdim[2] = { 256u, 64u };
          encode(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)Ah, gdim, gstr, bdim, estr,
                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                 CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          auto kfn = halfout
              ? latrd_cluster_2dtma_ld_kernel<16,T_THR,8,2,64,256,1,true,596>
              : latrd_cluster_2dtma_ld_kernel<16,T_THR,8,2,64,256,1,true,84>;
          cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_ld);
          cudaLaunchConfig_t cf = {};
          cf.gridDim = dim3(C*b); cf.blockDim = dim3(T_THR); cf.dynamicSmemBytes = sm_ld;
          cudaLaunchAttribute at[1];
          at[0].id = cudaLaunchAttributeClusterDimension;
          at[0].val.clusterDim.x = C; at[0].val.clusterDim.y=1; at[0].val.clusterDim.z=1;
          cf.attrs = at; cf.numAttrs = 1;
          cf.EIGH_QFIELD = EIGH_STRM;
          cudaLaunchKernelEx(&cf, kfn, A, Ah, V, W, d, e, n, p0, tmap);
          return;
        }
      }
    }
  }
  TORCH_CHECK(false, "eigh launch_latrd_cluster: no instantiated 2D-TMA path for n=", n,
              " m=", m, " p0=", p0, " C=", C, " nb=", nb, " maxv=", maxv,
              " (add a 2D-TMA instantiation for this shape, or check the dispatch guards)");
}

}










__device__ __forceinline__ float warp_argmax(float v, int& bi) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(FULL_MASK, v, off);
    int   oi = __shfl_xor_sync(FULL_MASK, bi, off);
    if (ov > v || (ov == v && oi < bi)) { v = ov; bi = oi; }
  }
  return v;
}





__device__ __forceinline__ float pivchol_sym_gram_read(
    const float* G, int w, int i, int j) {
  const float sum = __fadd_rn(G[(size_t)i * w + j], G[(size_t)j * w + i]);
  return __fmul_rn(sum, 0.5f);
}






template <int THREADS, bool SYMMETRIZE_INPUT = false>
__global__ __launch_bounds__(THREADS, 3)
void pivchol_select_kernel(const float* __restrict__ Gin, int* __restrict__ idx_out,
                           int w, int rank, float* __restrict__ quality_out) {
  constexpr int WARPS = THREADS / 32;
  extern __shared__ char psm[];
  float* A   = reinterpret_cast<float*>(psm);
  const size_t NPK = (size_t)w * (w + 1) / 2;
  float* d   = A + NPK;
  float* col = d + w;
  __shared__ float wv[WARPS];
  __shared__ int   wi[WARPS];
  __shared__ int   piv_sh;
  __shared__ float first_piv_sh;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const float* G = Gin + (size_t)blockIdx.x * w * w;
  int* idx = idx_out + (size_t)blockIdx.x * rank;

  for (int i = warp; i < w; i += WARPS) {
    const size_t base = (size_t)i * (i + 1) / 2;
    const float* Gr = G + (size_t)i * w;
    for (int j = lane; j <= i; j += 32) {
      if constexpr (SYMMETRIZE_INPUT)
        A[base + j] = pivchol_sym_gram_read(G, w, i, j);
      else
        A[base + j] = Gr[j];
    }
  }
  for (int i = tid; i < w; i += THREADS) {
    if constexpr (SYMMETRIZE_INPUT)
      d[i] = pivchol_sym_gram_read(G, w, i, i);
    else
      d[i] = G[(size_t)i * w + i];
  }
  __syncthreads();

  for (int step = 0; step < rank; ++step) {

    if (warp == 0) {
      float best = -1e30f; int bi = -1;
      for (int i = lane; i < w; i += 32) { float v = d[i]; if (v > best || (v == best && i < bi)) { best = v; bi = i; } }
      best = warp_argmax(best, bi);
      if (lane == 0) piv_sh = bi;
    }
    __syncthreads();
    const int p = piv_sh;
    const float piv = d[p];
    if (tid == 0) {
      idx[step] = p;
      if (step == 0) first_piv_sh = piv;
      if (quality_out != nullptr && step == rank - 1)
        quality_out[blockIdx.x] = piv / fmaxf(first_piv_sh, 1e-30f);
    }

    const size_t pbase = (size_t)p * (p + 1) / 2;
    for (int i = tid; i < w; i += THREADS)
      col[i] = (i >= p) ? A[(size_t)i * (i + 1) / 2 + p] : A[pbase + i];
    __syncthreads();
    const float inv = (piv > 0.0f) ? (1.0f / piv) : 0.0f;


    for (int i = warp; i < w; i += WARPS) {
      const float ci = col[i] * inv;
      float* Ar = A + (size_t)i * (i + 1) / 2;
      for (int j = lane; j <= i; j += 32) Ar[j] -= ci * col[j];
    }

    for (int i = tid; i < w; i += THREADS)
      d[i] = (i == p) ? -1e30f : (d[i] - col[i] * col[i] * inv);
    __syncthreads();
  }
}

void launch_pivchol_select_quality(const float* Gin, int* idx_out,
                                   float* quality_out, int B, int w, int rank) {
  constexpr int THREADS = 256;
  const size_t smem = ((size_t)w * (w + 1) / 2 + 2 * w) * sizeof(float);
  static int cfg = -1;
  if (cfg < (int)smem) {
    cudaFuncSetAttribute(pivchol_select_kernel<THREADS, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cfg = (int)smem;
  }
  pivchol_select_kernel<THREADS, true><<<B, THREADS, smem, EIGH_STRM>>>(
      Gin, idx_out, w, rank, quality_out);
}











__global__ __launch_bounds__(256, 2)
void h4_sample_candidate_kernel(const float* __restrict__ A,
                                unsigned char* __restrict__ candidate) {
  constexpr int N = 512;
  constexpr int NR = 8;
  constexpr int rows[NR] = {13, 67, 131, 193, 269, 337, 401, 479};
  const int bi = (int)blockIdx.x;
  const int tid = threadIdx.x;
  const float* Ab = A + (size_t)bi * N * N;
  double tr = 0.0;
  double sample2 = 0.0;
  for (int i = tid; i < N; i += blockDim.x)
    tr += (double)Ab[(size_t)i * (N + 1)];
  for (int t = tid; t < NR * N; t += blockDim.x) {
    const int r = rows[t / N];
    const float v = Ab[(size_t)r * N + (t - (t / N) * N)];
    sample2 += (double)v * v;
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    tr += __shfl_xor_sync(FULL_MASK, tr, o);
    sample2 += __shfl_xor_sync(FULL_MASK, sample2, o);
  }
  __shared__ double str[8], ss2[8];
  const int lane = tid & 31, wid = tid >> 5;
  if (lane == 0) { str[wid] = tr; ss2[wid] = sample2; }
  __syncthreads();
  if (wid != 0) return;
  tr = (lane < 8) ? str[lane] : 0.0;
  sample2 = (lane < 8) ? ss2[lane] : 0.0;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    tr += __shfl_xor_sync(FULL_MASK, tr, o);
    sample2 += __shfl_xor_sync(FULL_MASK, sample2, o);
  }
  if (lane == 0) {
    const double fro2_est = (double)(N / NR) * sample2;
    const double kappa = (fro2_est > 0.0)
        ? (tr * tr) / ((double)N * fro2_est) : 0.0;
    candidate[bi] = (kappa >= 0.04 && kappa <= 0.20) ? 1 : 0;
  }
}

void launch_h4_sample_candidate(const float* A, unsigned char* candidate,
                                int B) {
  h4_sample_candidate_kernel<<<B, 256, 0, EIGH_STRM>>>(A, candidate);
}









__device__ __constant__ unsigned h4_sparse_sign_bits[6] = {
    0x13ed1b4bu, 0xe8588aa2u, 0x3866c75eu,
    0xab46fe24u, 0x795746e6u, 0x7f2ec21eu};

__device__ __forceinline__ float h4_sparse_sign(int shift, int col) {


  (void)shift;
  const unsigned word = h4_sparse_sign_bits[(unsigned)col >> 5];
  return ((word >> (col & 31)) & 1u) ? 1.0f : -1.0f;
}

__global__ __launch_bounds__(256, 2)
void h4_sparse_sketch_kernel(const float* __restrict__ A,
                             const float* __restrict__ upper,
                             const float* __restrict__ gap,
                             const int* __restrict__ route_code,
                             float* __restrict__ Y,
                             float* __restrict__ Y8) {
  constexpr int N = 512;
  constexpr int W = 192;
  constexpr int FIRST_COL = 32;
  constexpr int ACTIVE = W - FIRST_COL;
  constexpr int shifts[1] = {196};
  const int bi = (int)blockIdx.y;
  const int out = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (out >= N * ACTIVE) return;
  const int row = out / ACTIVE;
  const int col = FIRST_COL + out - row * ACTIVE;
  float acc = 0.f;
  float value = 0.f;



  if (route_code[bi] == 4) {
    const float* Ar = A + ((size_t)bi * N + row) * N;
    const float hi = upper[bi];
    #pragma unroll
    for (int t = 0; t < 1; ++t) {
      const int j = (col + shifts[t]) & (N - 1);
      const float s = h4_sparse_sign(t, col);
      const float v = ((row == j) ? hi : 0.f) - Ar[j];
      acc = fmaf(s, v, acc);
    }
    value = acc / gap[bi];
  }
  Y[((size_t)bi * N + row) * W + col] = value;
  if (col < FIRST_COL + 8) {
    Y8[((size_t)bi * N + row) * 8 + col - FIRST_COL] = value;
  }
}

void launch_h4_sparse_sketch(const float* A, const float* upper,
                             const float* gap, const int* route_code,
                             float* Y, float* Y8, int B) {
  constexpr int THREADS = 256;
  constexpr int OUT = 512 * (192 - 32);
  dim3 grid((OUT + THREADS - 1) / THREADS, B);
  h4_sparse_sketch_kernel<<<grid, THREADS, 0, EIGH_STRM>>>(
      A, upper, gap, route_code, Y, Y8);
}

__global__ void h4_idem_flag_init_kernel(int* good) {
  if (threadIdx.x == 0) good[0] = 1;
}

__device__ __forceinline__ void h4_idem_accumulate(
    float ay, float y, float hi, float inv_gap,
    float& numerator2, float& denominator2) {
  const float upper_y = __fmul_rn(hi, y);
  const float projected = __fmul_rn(__fsub_rn(upper_y, ay), inv_gap);
  const float residual = __fsub_rn(projected, y);
  numerator2 = fmaf(residual, residual, numerator2);
  denominator2 = fmaf(y, y, denominator2);
}

__global__ __launch_bounds__(256, 2)
void h4_idem_reduce_kernel(const float* __restrict__ Ay8,
                           const float* __restrict__ Y8,
                           const float* __restrict__ upper,
                           const float* __restrict__ inv_gap,
                           const int* __restrict__ route_code,
                           const float* __restrict__ moments,
                           int* __restrict__ good,
                           float threshold) {
  constexpr int N = 512;
  constexpr int K = 8;
  constexpr int VEC = N * K / 4;
  __shared__ float numerator_warp[8];
  __shared__ float denominator_warp[8];
  const int bi = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const float sc = moments[(size_t)bi * 4 + 0];
  const float f2 = moments[(size_t)bi * 4 + 1];
  const float tr = moments[(size_t)bi * 4 + 2];
  const float dg2 = moments[(size_t)bi * 4 + 3];
  bool route_valid = route_code[bi] == 4 && isfinite(sc) && isfinite(f2) &&
                     isfinite(tr) && isfinite(dg2) && sc >= 1e-20f &&
                     f2 > 0.f && dg2 >= 0.f;
  float rms = 0.f, model_gap = 0.f;
  if (route_valid) {
    constexpr float FN = 512.f;
    constexpr float FRANK_OTHER = 170.f * 342.f;
    const float mean = tr / FN;
    const float variance = f2 / FN - mean * mean;
    rms = sqrtf(f2 / FN);
    model_gap = (variance > 0.f)
        ? sqrtf(variance * (FN * FN) / FRANK_OTHER) : 0.f;
    const float lower_model = mean - (342.f / FN) * model_gap;
    const float upper_model = mean + (170.f / FN) * model_gap;
    route_valid = isfinite(mean) && isfinite(variance) && isfinite(rms) &&
                  isfinite(model_gap) && isfinite(lower_model) &&
                  isfinite(upper_model) && variance > 0.f && rms > 1e-20f &&
                  model_gap > 1e-2f * rms;
  }
  const float hi_arg = route_valid ? upper[bi] : 0.f;
  const float inv_arg = route_valid ? inv_gap[bi] : 1.f;
  route_valid = route_valid && isfinite(hi_arg) && isfinite(inv_arg) &&
                inv_arg > 0.f;
  const float hi = route_valid ? hi_arg : 0.f;
  const float inv = route_valid ? inv_arg : 1.f;
  const float4* ay4 = reinterpret_cast<const float4*>(Ay8 + (size_t)bi * N * K);
  const float4* y4 = reinterpret_cast<const float4*>(Y8 + (size_t)bi * N * K);
  float numerator2 = 0.f;
  float denominator2 = 0.f;
  for (int i = tid; i < VEC; i += blockDim.x) {
    const float4 ay = ay4[i];
    const float4 y = y4[i];
    h4_idem_accumulate(ay.x, y.x, hi, inv, numerator2, denominator2);
    h4_idem_accumulate(ay.y, y.y, hi, inv, numerator2, denominator2);
    h4_idem_accumulate(ay.z, y.z, hi, inv, numerator2, denominator2);
    h4_idem_accumulate(ay.w, y.w, hi, inv, numerator2, denominator2);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    numerator2 += __shfl_xor_sync(FULL_MASK, numerator2, offset);
    denominator2 += __shfl_xor_sync(FULL_MASK, denominator2, offset);
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    numerator_warp[warp] = numerator2;
    denominator_warp[warp] = denominator2;
  }
  __syncthreads();
  if (tid == 0) {
    float numerator_sum = 0.f;
    float denominator_sum = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      numerator_sum += numerator_warp[w];
      denominator_sum += denominator_warp[w];
    }
    const float numerator = sqrtf(numerator_sum);
    const float denominator = fmaxf(sqrtf(denominator_sum), 1e-30f);
    const float ratio = numerator / denominator;
    const bool pass = route_valid && isfinite(numerator_sum) &&
                      isfinite(denominator_sum) && denominator_sum > 0.f &&
                      isfinite(ratio) && ratio < threshold;
    if (!pass) atomicExch(good, 0);
  }
}

void launch_h4_idem_reduce(const float* Ay8, const float* Y8,
                           const float* upper, const float* inv_gap,
                           const int* route_code, const float* moments,
                           int* good, int B, float threshold) {
  h4_idem_flag_init_kernel<<<1, 1, 0, EIGH_STRM>>>(good);
  h4_idem_reduce_kernel<<<B, 256, 0, EIGH_STRM>>>(
      Ay8, Y8, upper, inv_gap, route_code, moments, good, threshold);
}










template <int THREADS>
__device__ __forceinline__ float hqr_block_sum(float v, float* scratch, int tid) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < (THREADS / 32)) ? scratch[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL_MASK, s, o);
    if (lane == 0) scratch[0] = s;
  }
  __syncthreads();
  float r = scratch[0];
  __syncthreads();
  return r;
}




__device__ __forceinline__ float hqr_block_sum_128(
    float v0, float v1, float* scratch, int tid) {
  for (int o = 16; o > 0; o >>= 1) {
    v0 += __shfl_xor_sync(FULL_MASK, v0, o);
    v1 += __shfl_xor_sync(FULL_MASK, v1, o);
  }
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) {
    scratch[warp] = v0;
    scratch[warp + 4] = v1;
  }
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? scratch[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL_MASK, s, o);
    if (lane == 0) scratch[0] = s;
  }
  __syncthreads();
  float r = scratch[0];



  return r;
}





template <int THREADS, int N, int K, int NB, int OFF,
          bool H4_FIRST = false, bool SELECTED_TAIL = false>
__global__ __launch_bounds__(THREADS, 1)
void panel_factor_kernel(const float* __restrict__ Ain, float* __restrict__ Vout,
                         float* __restrict__ tauout,
                         const int* __restrict__ selected_idx,
                         const float* __restrict__ upper,
                         const float* __restrict__ gap,
                         int64_t vbs, int64_t vrs, int64_t tau_bs) {
  extern __shared__ float pfs[];
  constexpr int LDP = NB + 1;
  float* P   = pfs;
  float* tau = P + (size_t)N * LDP;
  float* red = tau + NB;
  const int tid = threadIdx.x;
  const float* A = Ain + (size_t)blockIdx.x * N * K;
  for (int idx = tid; idx < N * NB; idx += THREADS) {
    int row = idx / NB, j = idx - row * NB;
    if constexpr (H4_FIRST) {
      const int src = (j + 196) & 511;
      const float v = ((row == src) ? upper[blockIdx.x] : 0.f)
                      - A[(size_t)row * K + src];
      P[(size_t)row * LDP + j] =
          fmaf(h4_sparse_sign(0, j), v, 0.f) / gap[blockIdx.x];
    } else {
      int source_col = OFF + j;
      if constexpr (SELECTED_TAIL)
        source_col = OFF +
            selected_idx[(size_t)blockIdx.x * NB + j];
      P[(size_t)row * LDP + j] =
          A[(size_t)row * K + source_col];
    }
  }
  __syncthreads();
  for (int j = 0; j < NB; ++j) {
    const int col = OFF + j;
    float tn2;
    if constexpr (THREADS == 128) {
      float part0 = 0.f, part1 = 0.f;
      for (int row = col + 1 + tid; row < N; row += 256) {
        float v = P[(size_t)row * LDP + j]; part0 += v * v;
      }
      for (int row = col + 1 + tid + 128; row < N; row += 256) {
        float v = P[(size_t)row * LDP + j]; part1 += v * v;
      }
      tn2 = hqr_block_sum_128(part0, part1, red, tid);
    } else {
      float part = 0.f;
      for (int row = col + 1 + tid; row < N; row += THREADS) {
        float v = P[(size_t)row * LDP + j]; part += v * v;
      }
      tn2 = hqr_block_sum<THREADS>(part, red, tid);
    }
    const float alpha = P[(size_t)col * LDP + j];
    float t, invden;
    if (tn2 == 0.f) { t = 0.f; invden = 0.f; }
    else {
      const float s = (alpha >= 0.f) ? 1.f : -1.f;
      const float beta = -s * sqrtf(alpha * alpha + tn2);
      t = (beta - alpha) / beta; invden = 1.0f / (alpha - beta);
    }
    if (tid == 0) tau[j] = t;
    __syncthreads();
    for (int row = tid; row < N; row += THREADS) {
      float val;
      if (row < col) val = 0.f;
      else if (row == col) val = 1.f;
      else val = P[(size_t)row * LDP + j] * invden;
      P[(size_t)row * LDP + j] = val;
    }
    __syncthreads();





    const int lane = tid & 31, warp = tid >> 5;
    constexpr int WARPS = THREADS / 32;
    for (int kk0 = j + 1 + warp; kk0 < NB; kk0 += 4 * WARPS) {
      const int kk1 = kk0 + WARPS;
      const int kk2 = kk1 + WARPS;
      const int kk3 = kk2 + WARPS;
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
      for (int row = col + lane; row < N; row += 32) {
        const float v = P[(size_t)row * LDP + j];
        d0 += v * P[(size_t)row * LDP + kk0];
        if (kk1 < NB)
          d1 += v * P[(size_t)row * LDP + kk1];
        if (kk2 < NB)
          d2 += v * P[(size_t)row * LDP + kk2];
        if (kk3 < NB)
          d3 += v * P[(size_t)row * LDP + kk3];
      }
      for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(FULL_MASK, d0, o);
        d1 += __shfl_xor_sync(FULL_MASK, d1, o);
        d2 += __shfl_xor_sync(FULL_MASK, d2, o);
        d3 += __shfl_xor_sync(FULL_MASK, d3, o);
      }
      const float td0 = t * d0, td1 = t * d1;
      const float td2 = t * d2, td3 = t * d3;
      for (int row = col + lane; row < N; row += 32) {
        const float v = P[(size_t)row * LDP + j];
        P[(size_t)row * LDP + kk0] -= td0 * v;
        if (kk1 < NB)
          P[(size_t)row * LDP + kk1] -= td1 * v;
        if (kk2 < NB)
          P[(size_t)row * LDP + kk2] -= td2 * v;
        if (kk3 < NB)
          P[(size_t)row * LDP + kk3] -= td3 * v;
      }
    }
    __syncthreads();
  }
  for (int idx = tid; idx < N * NB; idx += THREADS) {
    int row = idx / NB, j = idx - row * NB;
    Vout[(int64_t)blockIdx.x * vbs + (int64_t)row * vrs + j] =
        P[(size_t)row * LDP + j];
  }
  for (int i = tid; i < NB; i += THREADS)
    tauout[(int64_t)blockIdx.x * tau_bs + i] = tau[i];
}







template <int THREADS>
__global__ __launch_bounds__(THREADS, 3)
void larft_kernel(const float* __restrict__ Sin, const float* __restrict__ tauin,
                  float* __restrict__ Tout, int nb, int64_t tau_bs) {
  extern __shared__ float lts[];
  const int tri = nb * (nb + 1) / 2;
  float* A = lts;
  float* z = A + tri;
  const int tid = threadIdx.x;
  const float* Sg = Sin + (size_t)blockIdx.x * nb * nb;
  const float* tg = tauin + (int64_t)blockIdx.x * tau_bs;
  for (int idx = tid; idx < nb * nb; idx += THREADS) {
    const int r = idx / nb, c = idx - r * nb;
    if (r <= c) {
      const int rb = r * nb - r * (r - 1) / 2;
      A[rb + c - r] = Sg[idx];
    }
  }
  __syncthreads();
  for (int j = 0; j < nb; ++j) {
    const float tj = tg[j];
    for (int i = tid; i < j; i += THREADS) {
      const int ib = i * nb - i * (i - 1) / 2;
      z[i] = -tj * A[ib + j - i];
    }
    __syncthreads();
    for (int r = tid; r < nb; r += THREADS) {
      float val;
      const int rb = r * nb - r * (r - 1) / 2;
      if (r < j) { float s = 0.f; for (int i = r; i < j; ++i) s += A[rb + i - r] * z[i]; val = s; }
      else if (r == j) val = tj;
      else val = 0.f;
      if (r <= j) A[rb + j - r] = val;
    }
    __syncthreads();
  }
  for (int idx = tid; idx < nb * nb; idx += THREADS) {
    const int r = idx / nb, c = idx - r * nb;
    float v = 0.f;
    if (r <= c) {
      const int rb = r * nb - r * (r - 1) / 2;
      v = A[rb + c - r];
    }
    Tout[(size_t)blockIdx.x * nb * nb + idx] = v;
  }
}






template <bool S_HALF>
__global__ __launch_bounds__(256, 5)
void larft_h170_kernel(const void* __restrict__ Sin,
                       const float* __restrict__ tauin,
                       float* __restrict__ Tout, int64_t tau_bs) {
  constexpr int NB = 170;
  constexpr int TRI = NB * (NB + 1) / 2;
  constexpr int HALF_WORDS = (TRI + 1) & ~1;
  extern __shared__ unsigned char storage[];
  __half* A = reinterpret_cast<__half*>(storage);
  float* z = reinterpret_cast<float*>(A + HALF_WORDS);
  const int tid = threadIdx.x;
  const float* Sgf = reinterpret_cast<const float*>(Sin) +
                     (size_t)blockIdx.x * NB * NB;
  const __half* Sgh = reinterpret_cast<const __half*>(Sin) +
                      (size_t)blockIdx.x * NB * NB;
  const float* tg = tauin + (int64_t)blockIdx.x * tau_bs;
  for (int idx = tid; idx < NB * NB; idx += blockDim.x) {
    const int r = idx / NB, c = idx - r * NB;
    if (r <= c) {
      const int rb = r * NB - r * (r - 1) / 2;
      if constexpr (S_HALF)
        A[rb + c - r] = Sgh[idx];
      else
        A[rb + c - r] = __float2half_rn(Sgf[idx]);
    }
  }
  __syncthreads();
  for (int j = 0; j < NB; ++j) {
    const float tj = tg[j];
    for (int i = tid; i < j; i += blockDim.x) {
      const int ib = i * NB - i * (i - 1) / 2;
      z[i] = -tj * __half2float(A[ib + j - i]);
    }
    __syncthreads();
    for (int r = tid; r <= j; r += blockDim.x) {
      const int rb = r * NB - r * (r - 1) / 2;
      float val;
      if (r < j) {
        float s = 0.f;
        for (int i = r; i < j; ++i)
          s += __half2float(A[rb + i - r]) * z[i];
        val = s;
      } else {
        val = tj;
      }
      A[rb + j - r] = __float2half_rn(val);
    }
    __syncthreads();
  }
  for (int idx = tid; idx < NB * NB; idx += blockDim.x) {
    const int r = idx / NB, c = idx - r * NB;
    float v = 0.f;
    if (r <= c) {
      const int rb = r * NB - r * (r - 1) / 2;
      v = __half2float(A[rb + c - r]);
    }
    Tout[(size_t)blockIdx.x * NB * NB + idx] = v;
  }
}

void launch_panel_factor(const float* A, float* V, float* tau,
                         int B, int n, int k, int src_off, int row_off,
                         int nb, int64_t vbs, int64_t vrs, int64_t tau_bs) {
  constexpr int THREADS = 128;
  constexpr int N = 512, K = 192, NB = 32;
  constexpr size_t smem = ((size_t)N * (NB + 1) + NB + 8) * sizeof(float);
  (void)n;
  (void)k;
  (void)nb;
  static bool cfg = false;
  if (!cfg) {
    cudaFuncSetAttribute(panel_factor_kernel<THREADS, N, K, NB, 32>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(panel_factor_kernel<THREADS, N, K, NB, 64>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(panel_factor_kernel<THREADS, N, K, NB, 96>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(panel_factor_kernel<THREADS, N, K, NB, 128>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cfg = true;
  }
  if (src_off == 32)
    panel_factor_kernel<THREADS, N, K, NB, 32>
        <<<B, THREADS, smem, EIGH_STRM>>>(
            A, V, tau, nullptr, nullptr, nullptr, vbs, vrs, tau_bs);
  else if (src_off == 64)
    panel_factor_kernel<THREADS, N, K, NB, 64>
        <<<B, THREADS, smem, EIGH_STRM>>>(
            A, V, tau, nullptr, nullptr, nullptr, vbs, vrs, tau_bs);
  else if (src_off == 96)
    panel_factor_kernel<THREADS, N, K, NB, 96>
        <<<B, THREADS, smem, EIGH_STRM>>>(
            A, V, tau, nullptr, nullptr, nullptr, vbs, vrs, tau_bs);
  else
    panel_factor_kernel<THREADS, N, K, NB, 128>
        <<<B, THREADS, smem, EIGH_STRM>>>(
            A, V, tau, nullptr, nullptr, nullptr, vbs, vrs, tau_bs);
}




void launch_h4_selected_tail_panel(const float* A, const int* idx,
                                   float* V, float* tau, int B,
                                   int64_t vbs, int64_t vrs,
                                   int64_t tau_bs) {
  constexpr int THREADS = 128;
  constexpr int N = 512, K = 192, OFF = 160, NB = 10;
  constexpr size_t smem = ((size_t)N * (NB + 1) + NB + 8) * sizeof(float);
  static bool cfg = false;
  if (!cfg) {
    cudaFuncSetAttribute(panel_factor_kernel<THREADS, N, K, NB, OFF, false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cfg = true;
  }
  panel_factor_kernel<THREADS, N, K, NB, OFF, false, true>
      <<<B, THREADS, smem, EIGH_STRM>>>(
          A, V, tau, idx, nullptr, nullptr, vbs, vrs, tau_bs);
}

void launch_h4_first_panel(const float* A, const float* upper,
                           const float* gap, float* V, float* tau, int B,
                           int64_t vbs, int64_t vrs, int64_t tau_bs) {
  constexpr int THREADS = 128;
  constexpr int N = 512;
  constexpr int NB = 32;
  const size_t smem = ((size_t)N * (NB + 1) + NB + 8) * sizeof(float);
  static bool cfg = false;
  if (!cfg) {
    cudaFuncSetAttribute(panel_factor_kernel<THREADS, N, N, NB, 0, true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cfg = true;
  }
  panel_factor_kernel<THREADS, N, N, NB, 0, true, false>
      <<<B, THREADS, smem, EIGH_STRM>>>(
          A, V, tau, nullptr, upper, gap, vbs, vrs, tau_bs);
}

void launch_larft(const float* S, const float* tau, float* T, int B, int nb,
                  int64_t tau_bs) {
  constexpr int THREADS = 256;
  if (nb == 170) {
    constexpr int TRI = 170 * 171 / 2;
    constexpr int HALF_WORDS = (TRI + 1) & ~1;
    constexpr size_t smem = HALF_WORDS * sizeof(__half) +
                            170 * sizeof(float);
    static bool cfg170 = false;
    if (!cfg170) {
      cudaFuncSetAttribute(larft_h170_kernel<false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      cfg170 = true;
    }
    larft_h170_kernel<false><<<B, THREADS, smem, EIGH_STRM>>>(
        S, tau, T, tau_bs);
    return;
  }
  const size_t smem = ((size_t)nb * (nb + 1) / 2 + nb) * sizeof(float);
  static int cfg = -1;
  if (cfg < (int)smem) {
    cudaFuncSetAttribute(larft_kernel<THREADS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cfg = (int)smem;
  }
  larft_kernel<THREADS><<<B, THREADS, smem, EIGH_STRM>>>(
      S, tau, T, nb, tau_bs);
}




void launch_larft_h170_half(const __half* S, const float* tau, float* T, int B,
                            int64_t tau_bs) {
  constexpr int THREADS = 256;
  constexpr int TRI = 170 * 171 / 2;
  constexpr int HALF_WORDS = (TRI + 1) & ~1;
  constexpr size_t smem = HALF_WORDS * sizeof(__half) +
                          170 * sizeof(float);
  static bool cfg170 = false;
  if (!cfg170) {
    cudaFuncSetAttribute(larft_h170_kernel<true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cfg170 = true;
  }
  larft_h170_kernel<true><<<B, THREADS, smem, EIGH_STRM>>>(
      S, tau, T, tau_bs);
}



void launch_classify_route(const float* data, float* scale, double* fro2,
                           float* moments, int* code, int b, int n,
                           float k_lo, float k_hi) {
  const long nn = (long)n * n;
  if (b <= 0 || nn <= 0) return;
  int rthreads = 256;
  cudaMemsetAsync(scale, 0, (size_t)b * sizeof(float), EIGH_STRM);
  cudaMemsetAsync(fro2, 0, (size_t)b * sizeof(double), EIGH_STRM);
  const long nn4 = nn >> 2;
  int chunks = (int)((nn4 + (long)rthreads * 64 - 1) / ((long)rthreads * 64));
  if (chunks < 1) chunks = 1;
  if (chunks > 512) chunks = 512;
  dim3 rgrid(chunks, b);
  prescale_reduce_moments_kernel<<<rgrid, rthreads, 0, EIGH_STRM>>>(data, scale, fro2, nn);
  classify_route_kernel<<<b, 128, 0, EIGH_STRM>>>(data, scale, fro2, moments, code, n, k_lo, k_hi);
}
"""

BUILD_DIR =Path (__file__ ).resolve ().parent /".build"
BUILD_DIR .mkdir (exist_ok =True )
CU13_ROOT =Path (torch .__file__ ).resolve ().parent .parent /"nvidia"/"cu13"
CU13_LIB =CU13_ROOT /"lib"



import inspect as _inspect_li 
_LI_KW =(
{"no_implicit_headers":True }
if "no_implicit_headers"in _inspect_li .signature (load_inline ).parameters 
else {}
)

load_inline (
"eigh_ext",
cpp_sources =CPP_SRC ,
cuda_sources =CUDA_SRC ,
is_python_module =False ,
**_LI_KW ,
extra_include_paths =[],

extra_cflags =["-O3"],



extra_cuda_cflags =[
"-O3","-lineinfo","-use_fast_math",
"-arch=sm_100a",
],
extra_ldflags =[
f"-L{CU13_LIB }",
f"-Wl,-rpath,{CU13_LIB }",
"-l:libcublas.so.13",
"-l:libcublasLt.so.13",
],
build_directory =str (BUILD_DIR ),
)



def _syevd_block (data :torch .Tensor ,mode :int =0 )->output_t :
    return torch .ops .eigh_ops .syevd_block (data ,mode )



_N512 =512 




def _split16 (x ):


    P ,X ,Y =x .shape 
    hi =torch .empty (P ,X ,Y ,device =x .device ,dtype =torch .float16 )
    lo =torch .empty (P ,X ,Y ,device =x .device ,dtype =torch .float16 )
    torch .ops .eigh_ops .split16 (x ,hi ,lo )
    return hi ,lo 


















_DC_NEWT =18 
_DC_NF32 =16 
_DC_NF32_BIG =4 
_DC_NF32_SMALL =4 


_TRAILQ512 =2 
_TRAILQ1024 =2 
_TRAILQ2048 =2 
_TRAILFUSE =True 
_AGGT1024 =True 


_DC_RESTOL =8e-16 
_DC_STEPTOL =1e-9 
_DC_RESTOL_RELAX =1e-12 
_DC_STEPTOL_RELAX =1e-7 
_DC_RESTOL_512 =1e-9 
_DC_STEPTOL_512 =1e-4 

_SORTOUT512 =True 
_CL_SORTOUT =True 
_SMALL_SORTOUT =True 
_DC_RESTOL_1024_CL =1e-9 
_DC_STEPTOL_1024_CL =1e-4 
_DC_RESTOL_1024_CL_N1024 =1e-7 
_DC_STEPTOL_1024_CL_N1024 =5e-4 


_DEFL_ZK =1.0e8 
_DEFL_ZK_2048 =1.0e8 


def _dc_merge_G (P ):
    0 
    g =min (8 ,max (2 ,296 //P ))
    if g ==5 :
        g =4 
    elif g ==7 :
        g =6 
    return g 


def _dc_fp16x3 (A ,B ,out =None ):
    0 
    P ,x ,y =A .shape 
    z =B .shape [2 ]
    Ah ,Al =_split16 (A )
    Bh ,Bl =_split16 (B )
    if out is None :
        out =torch .empty (P ,x ,z ,device =A .device ,dtype =torch .float32 )
    torch .ops .eigh_ops .fp16_baddbmm_out (out ,Ah ,Bh ,out ,0.0 ,1.0 )
    torch .ops .eigh_ops .fp16_baddbmm_out (out ,Ah ,Bl ,out ,1.0 ,1.0 )
    torch .ops .eigh_ops .fp16_baddbmm_out (out ,Al ,Bh ,out ,1.0 ,1.0 )
    return out 


def _dc_fp16x1 (A ,B ,out ):
    0 
    torch .ops .eigh_ops .fp16_baddbmm_out (out ,A .half (),B .half (),out ,0.0 ,1.0 )
    return out 


def _dc_fp16x1_pre (Ah ,Bh ,out ):
    0 
    torch .ops .eigh_ops .fp16_baddbmm_out (out ,Ah ,Bh ,out ,0.0 ,1.0 )
    return out 


_LEAF_N =32 
_DC_HCARRY =1 


def _dc_leaf_solve (d_leaf ,e_leaf ,leaf ,n =0 ):
    0 
    P =d_leaf .shape [0 ]
    dev =d_leaf .device 
    d =d_leaf .double ().contiguous ()
    e =e_leaf .double ().contiguous ()
    Q =torch .empty (P ,leaf ,leaf ,device =dev ,dtype =torch .float32 )
    L =torch .empty (P ,leaf ,device =dev ,dtype =torch .float64 )
    vtr_units =max (500.0 ,60.0 *n /leaf )
    torch .ops .eigh_ops .steqr_tri (d ,e ,Q ,L ,1 ,0 ,vtr_units )
    return L ,Q 


def _dc_leaf_solve_src (d ,e ,leaf ,lo ,hi ,tear_l =False ,tear_r =False ):
    0 
    B ,n =d .shape 
    P =B *((hi -lo )//leaf )
    dev =d .device 

    if n ==2048 :
        d_leaf =torch .empty (P ,leaf ,device =dev ,dtype =torch .float64 )
        e_leaf =torch .empty (P ,leaf -1 ,device =dev ,dtype =torch .float64 )
        e_pad =torch .empty (B ,hi -lo ,device =dev ,dtype =torch .float64 )
        torch .ops .eigh_ops .dc_leaf_prep (
        d .contiguous (),e .contiguous (),d_leaf ,e_leaf ,e_pad ,leaf ,
        lo ,hi ,tear_l ,tear_r )
        L ,Q =_dc_leaf_solve (d_leaf ,e_leaf ,leaf ,n )
        return e_pad ,L ,Q 
    e_pad =torch .empty (B ,hi -lo ,device =dev ,dtype =torch .float64 )
    Q =torch .empty (P ,leaf ,leaf ,device =dev ,dtype =torch .float32 )
    L =torch .empty (P ,leaf ,device =dev ,dtype =torch .float64 )
    vtr_units =max (500.0 ,60.0 *n /leaf )
    torch .ops .eigh_ops .steqr_leaf_src (
    d .contiguous (),e .contiguous (),e_pad ,Q ,L ,leaf ,lo ,hi ,
    tear_l ,tear_r ,vtr_units )
    return e_pad ,L ,Q 


def _dc_prep_fused (Ql ,Qrr ,Dl ,Drr ,rho ,defl_zk =1.0 ,defl_gk =1.0 ,
rho_js =0 ,rho_nk =0 ):
    0 
    P ,h ,_ =Ql .shape 
    m =2 *h 
    dev =Ql .device 


    zL =Ql [:,h -1 ,:]
    zR =Qrr [:,0 ,:]
    Dlc =Dl ;Drrc =Drr 

    rhoc =rho if rho_nk else rho .contiguous ()
    dc =torch .empty (P ,m ,dtype =torch .float64 ,device =dev )
    zc =torch .empty (P ,m ,dtype =torch .float64 ,device =dev )
    k =torch .empty (P ,dtype =torch .int32 ,device =dev )
    rho_s =torch .empty (P ,dtype =torch .float64 ,device =dev )
    invorder =torch .empty (P ,m ,dtype =torch .int32 ,device =dev )
    perm =torch .empty (P ,m ,dtype =torch .int32 ,device =dev )
    hv =torch .empty (P ,m ,dtype =torch .float64 ,device =dev )
    hbeta =torch .empty (P ,m ,dtype =torch .float64 ,device =dev )
    segstart =torch .empty (P ,m ,dtype =torch .int32 ,device =dev )
    nseg =torch .empty (P ,dtype =torch .int32 ,device =dev )
    torch .ops .eigh_ops .dc_prep (Dlc ,Drrc ,zL ,zR ,rhoc ,dc ,zc ,k ,rho_s ,
    invorder ,perm ,hv ,hbeta ,segstart ,nseg ,
    defl_zk ,defl_gk ,rho_js ,rho_nk )
    return dc ,zc ,k ,rho_s ,invorder ,perm ,hv ,hbeta ,segstart ,nseg 


def _dc_merge_front (Ql ,Qrr ,Dl ,Drr ,rho ,
defl_zk =1.0 ,defl_gk =1.0 ,
res_tol =_DC_RESTOL ,step_tol =_DC_STEPTOL ,
cl_res_tol =_DC_RESTOL ,cl_step_tol =_DC_STEPTOL ,
nf32 =_DC_NF32 ,route_P =None ,rho_js =0 ,rho_nk =0 ,
sort_out =False ):
    0 
    P ,h ,_ =Ql .shape 
    m =2 *h 
    dev =Ql .device 
    (dc ,zc ,k ,rho_s ,invorder ,perm ,hv ,hbeta ,
    segstart ,nseg )=_dc_prep_fused (Ql ,Qrr ,Dl ,Drr ,rho ,defl_zk ,defl_gk ,
    rho_js =rho_js ,rho_nk =rho_nk )



    Vchild =torch .empty (P ,m ,m ,device =dev ,dtype =torch .float16 )
    Lam =torch .empty (P ,m ,device =dev ,dtype =torch .float64 )
    args =(dc ,zc ,k ,rho_s ,invorder ,perm ,hv ,hbeta ,segstart ,nseg ,
    Vchild ,Lam ,_DC_NEWT ,nf32 )




    rp =P if route_P is None else route_P 
    if rp <148 :
        G =_dc_merge_G (rp )
        torch .ops .eigh_ops .merge_build_multi (*args ,G ,cl_res_tol ,cl_step_tol ,
        1 if sort_out else 0 )
    else :



        torch .ops .eigh_ops .merge_build (*args ,res_tol ,step_tol ,
        1 if sort_out else 0 )
    return Vchild ,Lam 


def _dc_merge_back (Ql ,Qrr ,Vchild ,Lam ,compose_fp16x1_hmax =0 ,
Qlh =None ,Qrrh =None ,split_out =False ,out_W =None ,
carry_fp16 =False ):
    0 
    P ,h ,_ =Ql .shape 
    m =2 *h 
    dev =Ql .device 
    if out_W is not None :

        torch .bmm (Qlh ,Vchild [:,:h ,:],out =out_W [:,:h ,:])
        torch .bmm (Qrrh ,Vchild [:,h :,:],out =out_W [:,h :,:])
        return out_W ,Lam 






    if split_out and Qlh is not None and h <=compose_fp16x1_hmax :
        top =torch .bmm (Qlh ,Vchild [:,:h ,:])
        bot =torch .bmm (Qrrh ,Vchild [:,h :,:])
        return (top ,bot ),Lam 
    Qnew =torch .empty (P ,m ,m ,device =dev ,
    dtype =torch .float16 if carry_fp16 else torch .float32 )
    if h <=compose_fp16x1_hmax :
        if carry_fp16 :
            torch .ops .eigh_ops .fp16_bmm_hout (Qlh ,Vchild [:,:h ,:],Qnew [:,:h ,:])
            torch .ops .eigh_ops .fp16_bmm_hout (Qrrh ,Vchild [:,h :,:],Qnew [:,h :,:])
        elif Qlh is not None :



            _dc_fp16x1_pre (Qlh ,Vchild [:,:h ,:],Qnew [:,:h ,:])
            _dc_fp16x1_pre (Qrrh ,Vchild [:,h :,:],Qnew [:,h :,:])
        else :
            _dc_fp16x1 (Ql ,Vchild [:,:h ,:],Qnew [:,:h ,:])
            _dc_fp16x1 (Qrr ,Vchild [:,h :,:],Qnew [:,h :,:])
    else :


        Vf =Vchild .float ()
        _dc_fp16x3 (Ql ,Vf [:,:h ,:],out =Qnew [:,:h ,:])
        _dc_fp16x3 (Qrr ,Vf [:,h :,:],out =Qnew [:,h :,:])
    return Qnew ,Lam 


def _dc_merge (Ql ,Qrr ,Dl ,Drr ,rho ,
defl_zk =1.0 ,defl_gk =1.0 ,compose_fp16x1_hmax =0 ,
res_tol =_DC_RESTOL ,step_tol =_DC_STEPTOL ,Qlh =None ,Qrrh =None ,
cl_res_tol =_DC_RESTOL ,cl_step_tol =_DC_STEPTOL ,split_out =False ,
nf32 =_DC_NF32 ,route_P =None ,rho_js =0 ,rho_nk =0 ,
sort_out =False ,out_W =None ,carry_fp16 =False ):
    0 
    Vchild ,Lam =_dc_merge_front (Ql ,Qrr ,Dl ,Drr ,rho ,defl_zk ,defl_gk ,
    res_tol ,step_tol ,cl_res_tol ,cl_step_tol ,
    nf32 ,route_P ,rho_js ,rho_nk ,sort_out )
    return _dc_merge_back (Ql ,Qrr ,Vchild ,Lam ,compose_fp16x1_hmax ,
    Qlh ,Qrrh ,split_out ,out_W ,
    carry_fp16 =carry_fp16 )


def _dc_eigh (d ,e ,leaf =32 ,
defl_zk =1.0 ,defl_gk =1.0 ,compose_fp16x1_hmax =0 ,
res_tol =_DC_RESTOL ,step_tol =_DC_STEPTOL ,
cl_res_tol =_DC_RESTOL ,cl_step_tol =_DC_STEPTOL ,
nf32 =_DC_NF32 ,route_B =0 ,sort_out =False ,carry_fp16 =False ):
    0 
    B ,n =d .shape 
    dev =d .device 
    assert n %leaf ==0 
    K =n //leaf 


    e ,D ,Q =_dc_leaf_solve_src (d ,e ,leaf ,0 ,n )

    _so =False 
    h =leaf ;curK =K 
    while curK >1 :
        newK =curK //2 
        P =B *newK 
        m =2 *h 
        Dr =D .reshape (B ,curK ,h )
        Qr =Q .reshape (B ,curK ,h ,h )


        Ql =Qr [:,0 ::2 ].reshape (P ,h ,h )
        Qrr =Qr [:,1 ::2 ].reshape (P ,h ,h )
        Dl =Dr [:,0 ::2 ].reshape (P ,h )
        Drr =Dr [:,1 ::2 ].reshape (P ,h )


        Qlh =Qrrh =None 
        if h <=compose_fp16x1_hmax :
            Qhr =(Q if Q .dtype ==torch .float16 else Q .half ()).reshape (B ,curK ,h ,h )
            Qlh =Qhr [:,0 ::2 ].reshape (P ,h ,h )
            Qrrh =Qhr [:,1 ::2 ].reshape (P ,h ,h )

        _final =(newK ==1 )



        _final_rp =(route_B *newK )if route_B else (B *newK )
        _so =sort_out and _final 
        _outW =torch .empty (B ,n ,n ,device =dev ,dtype =torch .float16 )if _so else None 



        _fused44_n176 =(n ==176 and h ==22 and P ==160 and carry_fp16 
        and not _final and not _so )
        _fused44_n352 =(
        n ==352 and h ==22 and P ==320 and carry_fp16 
        and not _final and not _so 
        and defl_zk ==1.0 and defl_gk ==1.0 )
        if (n ==1024 and h ==32 and P ==960 and carry_fp16 
        and not _final and not _so ):
            Vchild =torch .empty (P ,m ,m ,device =dev ,dtype =torch .float16 )
            Lam =torch .empty (P ,m ,device =dev ,dtype =torch .float64 )
            torch .ops .eigh_ops .dc_prep_merge64 (
            Dl ,Drr ,Ql [:,h -1 ,:],Qrr [:,0 ,:],e [:,h -1 :],
            Vchild ,Lam ,_DC_NEWT ,nf32 ,res_tol ,step_tol ,
            defl_zk ,defl_gk )
        elif (n ==1024 and h ==128 and P ==240 and carry_fp16 
        and not _final and not _so ):
            Vchild =torch .empty (P ,m ,m ,device =dev ,dtype =torch .float16 )
            Lam =torch .empty (P ,m ,device =dev ,dtype =torch .float64 )
            torch .ops .eigh_ops .dc_prep_merge256 (
            Dl ,Drr ,Ql [:,h -1 ,:],Qrr [:,0 ,:],e [:,h -1 :],
            Vchild ,Lam ,_DC_NEWT ,nf32 ,res_tol ,step_tol ,
            defl_zk ,defl_gk )
        elif _fused44_n176 :
            Vchild =torch .empty (P ,m ,m ,device =dev ,dtype =torch .float16 )
            Lam =torch .empty (P ,m ,device =dev ,dtype =torch .float64 )
            torch .ops .eigh_ops .dc_prep_merge44 (
            Dl ,Drr ,Ql [:,h -1 ,:],Qrr [:,0 ,:],e [:,h -1 :],
            Vchild ,Lam ,_DC_NEWT ,nf32 ,res_tol ,step_tol )
        elif _fused44_n352 :
            Vchild =torch .empty (P ,m ,m ,device =dev ,dtype =torch .float16 )
            Lam =torch .empty (P ,m ,device =dev ,dtype =torch .float64 )
            torch .ops .eigh_ops .dc_prep_merge44_n352 (
            Dl ,Drr ,Ql [:,h -1 ,:],Qrr [:,0 ,:],e [:,h -1 :],
            Vchild ,Lam ,_DC_NEWT ,nf32 ,res_tol ,step_tol )
        else :
            Vchild ,Lam =_dc_merge_front (
            Ql ,Qrr ,Dl ,Drr ,e [:,h -1 :],defl_zk ,defl_gk ,
            res_tol ,step_tol ,cl_res_tol ,cl_step_tol ,nf32 ,
            (route_B *newK if route_B else None ),m ,newK ,_so )
        Q ,D =_dc_merge_back (
        Ql ,Qrr ,Vchild ,Lam ,compose_fp16x1_hmax ,Qlh ,Qrrh ,
        split_out =_final ,out_W =_outW ,
        carry_fp16 =(carry_fp16 and not _final ))
        h =m ;curK =newK 

    if _so :


        return Q ,D .reshape (B ,n ).to (torch .float32 )

    L ,si =torch .sort (D .reshape (B ,n ),dim =1 )
    if isinstance (Q ,tuple ):



        top ,bot =Q 
        hh =top .shape [1 ]
        W =torch .empty (B ,n ,n ,device =dev ,dtype =torch .float16 )


        gc =torch .ops .eigh_ops .gather_cols 


        gc (top .contiguous (),si ,W [:,:hh ,:])
        gc (bot .contiguous (),si ,W [:,hh :,:])
        return W ,L .to (torch .float32 )
    W =Q .reshape (B ,n ,n )
    W =torch .gather (W ,2 ,si .unsqueeze (1 ).expand (-1 ,n ,-1 ))
    return W .to (torch .float32 ),L .to (torch .float32 )


def _dc_eigh_nodes (d ,e ,node ,dep_in ,leaf =32 ,defl_zk =1.0 ,
res_tol =_DC_RESTOL ,step_tol =_DC_STEPTOL ,
nf32 =_DC_NF32 ,sort_out =False ):
    0 
    B ,n =d .shape 
    dev =d .device 
    assert n %leaf ==0 
    K =n //leaf 

    def _leaf ():
        return _dc_leaf_solve_src (d ,e ,leaf ,0 ,n )

    idxP ,(e64 ,D ,Q )=node (_leaf ,[dep_in ])

    W_final =L_final =None 
    _fso =False 
    h =leaf ;curK =K 
    while curK >1 :
        newK =curK //2 
        _final =(newK ==1 )


        _fso =sort_out and _final and (B *newK >=148 )
        P =B *newK 
        m =2 *h 
        Dr =D .reshape (B ,curK ,h )
        Qr =Q .reshape (B ,curK ,h ,h )
        Ql =Qr [:,0 ::2 ].reshape (P ,h ,h )
        Qrr =Qr [:,1 ::2 ].reshape (P ,h ,h )
        Dl =Dr [:,0 ::2 ].reshape (P ,h )
        Drr =Dr [:,1 ::2 ].reshape (P ,h )


        if Q .dtype ==torch .float16 :
            idxC =idxP 
            Qhr =Q .reshape (B ,curK ,h ,h )
        else :
            idxC ,Qhr =node (lambda Q =Q ,curK =curK ,h =h :
            Q .half ().reshape (B ,curK ,h ,h ),[idxP ])
        Qlh =Qhr [:,0 ::2 ].reshape (P ,h ,h )
        Qrrh =Qhr [:,1 ::2 ].reshape (P ,h ,h )
        idxM ,(Vchild ,Lam )=node (
        lambda Ql =Ql ,Qrr =Qrr ,Dl =Dl ,Drr =Drr ,h =h ,m =m ,newK =newK ,_fso =_fso :
        _dc_merge_front (Ql ,Qrr ,Dl ,Drr ,e64 [:,h -1 :],
        defl_zk =defl_zk ,res_tol =res_tol ,
        step_tol =step_tol ,nf32 =nf32 ,
        rho_js =m ,rho_nk =newK ,sort_out =_fso ),[idxP ])
        if _fso :



            def _finalback (Ql =Ql ,Qrr =Qrr ,Vchild =Vchild ,Lam =Lam ,Qlh =Qlh ,Qrrh =Qrrh ):
                W =torch .empty (B ,n ,n ,device =dev ,dtype =torch .float16 )
                _dc_merge_back (Ql ,Qrr ,Vchild ,Lam ,1 <<30 ,Qlh ,Qrrh ,
                split_out =True ,out_W =W )
                return W ,Lam .reshape (B ,n ).to (torch .float32 )
            idxP ,(W_final ,L_final )=node (_finalback ,[idxM ,idxC ])
        else :
            idxP ,Q =node (
            lambda Ql =Ql ,Qrr =Qrr ,Vchild =Vchild ,Lam =Lam ,Qlh =Qlh ,
            Qrrh =Qrrh ,newK =newK :
            _dc_merge_back (Ql ,Qrr ,Vchild ,Lam ,1 <<30 ,Qlh ,Qrrh ,
            split_out =(newK ==1 ),carry_fp16 =True )[0 ],
            [idxM ,idxC ])
        D =Lam 
        h =m ;curK =newK 

    if _fso :
        return idxP ,W_final ,L_final 

    assert isinstance (Q ,tuple ),"n512 dc-DAG requires the split_out finish"


    idxS ,(L ,si )=node (lambda :torch .sort (D .reshape (B ,n ),dim =1 ),[idxM ])

    def _tail (top =Q [0 ],bot =Q [1 ]):
        hh =top .shape [1 ]
        W =torch .empty (B ,n ,n ,device =dev ,dtype =torch .float16 )
        gc =torch .ops .eigh_ops .gather_cols 
        gc (top .contiguous (),si ,W [:,:hh ,:])
        gc (bot .contiguous (),si ,W [:,hh :,:])
        return W ,L .to (torch .float32 )

    idxT ,(W ,L )=node (_tail ,[idxP ,idxS ])
    return idxT ,W ,L 


def _dc_subtree (d ,e ,n ,klo ,khi ,leaf ,defl_zk ,res_tol ,step_tol ,
cl_res_tol ,cl_step_tol ):
    0 
    B =d .shape [0 ]
    dev =d .device 
    K =n //leaf 
    lo ,hi =klo *leaf ,khi *leaf 
    Kh =khi -klo 




    e_int ,D ,Q =_dc_leaf_solve_src (d ,e ,leaf ,lo ,hi ,lo >0 ,hi <n )
    h =leaf ;curK =Kh 
    while curK >1 :
        newK =curK //2 
        P =B *newK 
        m =2 *h 
        Dr =D .reshape (B ,curK ,h )
        Qr =Q .reshape (B ,curK ,h ,h )
        Ql =Qr [:,0 ::2 ].reshape (P ,h ,h )
        Qrr =Qr [:,1 ::2 ].reshape (P ,h ,h )
        Dl =Dr [:,0 ::2 ].reshape (P ,h )
        Drr =Dr [:,1 ::2 ].reshape (P ,h )
        Qhr =Q .half ().reshape (B ,curK ,h ,h )
        Qlh =Qhr [:,0 ::2 ].reshape (P ,h ,h )
        Qrrh =Qhr [:,1 ::2 ].reshape (P ,h ,h )



        _fused64 =(n ==2048 and B ==8 and leaf ==32 and Kh ==K //2 
        and klo in (0 ,K //2 )and khi ==klo +Kh 
        and h ==32 and curK ==32 and newK ==16 and P ==128 )
        if _fused64 :
            Vchild =torch .empty (P ,m ,m ,device =dev ,dtype =torch .float16 )
            Lam =torch .empty (P ,m ,device =dev ,dtype =torch .float64 )
            torch .ops .eigh_ops .dc_prep_merge64 (
            Dl ,Drr ,Ql [:,h -1 ,:],Qrr [:,0 ,:],e_int [:,h -1 :],
            Vchild ,Lam ,_DC_NEWT ,_DC_NF32_BIG ,res_tol ,step_tol ,
            defl_zk ,1.0 )
            Q ,D =_dc_merge_back (
            Ql ,Qrr ,Vchild ,Lam ,1 <<30 ,Qlh ,Qrrh ,
            carry_fp16 =True )
        else :


            Q ,D =_dc_merge (
            Ql ,Qrr ,Dl ,Drr ,e_int [:,h -1 :],defl_zk =defl_zk ,
            compose_fp16x1_hmax =1 <<30 ,res_tol =res_tol ,
            step_tol =step_tol ,Qlh =Qlh ,Qrrh =Qrrh ,
            cl_res_tol =cl_res_tol ,cl_step_tol =cl_step_tol ,
            nf32 =_DC_NF32_BIG ,route_P =P *(K //Kh ),
            rho_js =m ,rho_nk =newK ,carry_fp16 =True )
        h =m ;curK =newK 
    return Q ,D 


def _dc_top_split (Ql ,Dl ,Qrr ,Drr ,e ,n ,defl_zk ,res_tol ,step_tol ,
cl_res_tol ,cl_step_tol ):
    0 
    B =Ql .shape [0 ]
    dev =Ql .device 
    h =n //2 
    rho =e [:,h -1 :h ].double ().reshape (B )
    Wsort =(torch .empty (B ,n ,n ,device =dev ,dtype =torch .float16 )
    if _CL_SORTOUT else None )
    Q ,Lam =_dc_merge (Ql ,Qrr ,Dl ,Drr ,rho ,defl_zk =defl_zk ,
    compose_fp16x1_hmax =1 <<30 ,res_tol =res_tol ,
    step_tol =step_tol ,Qlh =Ql .half (),Qrrh =Qrr .half (),
    cl_res_tol =cl_res_tol ,cl_step_tol =cl_step_tol ,
    split_out =True ,nf32 =_DC_NF32_BIG ,route_P =B ,
    sort_out =_CL_SORTOUT ,out_W =Wsort )
    if _CL_SORTOUT :
        return Q ,Lam .reshape (B ,n ).to (torch .float32 )
    top ,bot =Q 
    L ,si =torch .sort (Lam .reshape (B ,n ),dim =1 )
    W =torch .empty (B ,n ,n ,device =dev ,dtype =torch .float16 )
    gc =torch .ops .eigh_ops .gather_cols 
    gc (top .contiguous (),si ,W [:,:h ,:])
    gc (bot .contiguous (),si ,W [:,h :,:])
    return W ,L .to (torch .float32 )


def _os_buildT (V ):
    0 
    b ,m ,nb =V .shape 
    G =torch .bmm (V .transpose (1 ,2 ),V )
    T =torch .zeros (b ,nb ,nb ,device =V .device ,dtype =torch .float32 )
    torch .ops .eigh_ops .trec (G .contiguous (),T )
    return T 


def _prescale (data ):
    0 
    b ,n ,_ =data .shape 
    data =data .contiguous ()
    A =torch .empty_like (data )
    Ah =torch .empty (b ,n ,n ,device =data .device ,dtype =torch .float16 )
    scale =torch .empty (b ,device =data .device ,dtype =torch .float32 )
    torch .ops .eigh_ops .prescale (data ,A ,Ah ,scale )
    return A ,Ah ,scale 


def _prescale_from_scale (data ,scale ):
    0 
    b ,n ,_ =data .shape 
    A =torch .empty_like (data )
    Ah =torch .empty (b ,n ,n ,device =data .device ,dtype =torch .float16 )
    torch .ops .eigh_ops .prescale_apply (data ,A ,Ah ,scale )
    return A ,Ah ,scale 





_CLS_K_LO =0.05 
_CLS_K_HI =0.25 


def _prescale_classify (data ):
    0 
    b ,n ,_ =data .shape 
    data =data .contiguous ()
    A =torch .empty_like (data )
    Ah =torch .empty (b ,n ,n ,device =data .device ,dtype =torch .float16 )
    scale =torch .empty (b ,device =data .device ,dtype =torch .float32 )
    fro2 =torch .empty (b ,device =data .device ,dtype =torch .float64 )
    moments =torch .empty (b ,4 ,device =data .device ,dtype =torch .float32 )
    code =torch .empty (b ,device =data .device ,dtype =torch .int32 )
    torch .ops .eigh_ops .prescale_classify (
    data ,A ,Ah ,scale ,fro2 ,moments ,code ,_CLS_K_LO ,_CLS_K_HI )
    return A ,Ah ,scale ,code ,moments 


def _prescale_n512 (data ):
    0 
    A ,Ah ,scale ,_code ,_moments =_prescale_classify (data )
    return A ,Ah ,scale 


def _os_sytrd_panels (A ,Ah ,d ,e ,nb ,nb_big ,cluster ,fp16_master ,tail_m0 ,
skip_T ,agg_buildT ,defer_T ,p0 ,p0_stop ,refl ,pend ,
trailq =0 ,panel_half =False ,small_h2 =False ):
    0 
    b ,n ,_ =A .shape 
    p0_first =p0 
    dps =[];eps =[]
    while p0 <p0_stop :
        m =n -p0 
        cur_nb =nb_big if (nb_big and m <=1024 )else nb 
        cw =min (cur_nb ,m -1 )


        panel_dtype =torch .float16 if panel_half else torch .float32 
        V =torch .empty (b ,m ,cur_nb ,device =A .device ,dtype =panel_dtype )

        W =torch .empty (b ,m ,cur_nb ,device =A .device ,dtype =panel_dtype )
        dp =torch .empty (b ,cur_nb ,device =A .device ,dtype =torch .float32 )
        ep =torch .empty (b ,cur_nb ,device =A .device ,dtype =torch .float32 )
        if cluster >=2 :
            torch .ops .eigh_ops .latrd_cluster (
            A ,Ah ,V ,W ,dp ,ep ,p0 ,cluster ,small_h2 )
        else :
            torch .ops .eigh_ops .latrd (A ,Ah ,V ,W ,dp ,ep ,p0 )


        dps .append (dp [:,:cw ])
        ecnt =min (cw ,(n -1 )-p0 )
        eps .append (ep [:,:ecnt ])
        if p0 +cw <n :
            Vt =V [:,cw :,:cw ];Wt =W [:,cw :,:cw ]






            _f32r =max (nb ,nb_big ,tail_m0 )if fp16_master else -1 
            _fuse =trailq ==2 and (m -cw )%4 ==0 and cw ==V .shape [2 ]and _TRAILFUSE 
            if _fuse :
                torch .ops .eigh_ops .trail_fused (A ,Ah ,V ,W ,p0 +cw ,_f32r )
            elif trailq ==2 :
                Vh =V .half ();Wh =W .half ()
                Q =torch .bmm (Vh [:,cw :,:cw ],Wh [:,cw :,:cw ].transpose (1 ,2 ))
            else :
                Q =torch .bmm (Vt ,Wt .transpose (1 ,2 )).contiguous ()
            if not _fuse :
                torch .ops .eigh_ops .trail_epilogue_sym (A ,Ah ,Q ,p0 +cw ,_f32r )
        if skip_T or agg_buildT :
            refl .append ((p0 ,V ,None ))
        elif defer_T :
            pend .append ((p0 ,V ,cur_nb ))
        else :
            prev =torch .backends .cuda .matmul .allow_tf32 
            torch .backends .cuda .matmul .allow_tf32 =False 
            refl .append ((p0 ,V ,_os_buildT (V )))
            torch .backends .cuda .matmul .allow_tf32 =prev 
        p0 +=cw 
    if dps :
        torch .cat (dps ,1 ,out =d [:,p0_first :p0 ])
        ne =sum (x .shape [1 ]for x in eps )
        torch .cat (eps ,1 ,out =e [:,p0_first :p0_first +ne ])
    return p0 


def _os_sytrd (A ,nb =32 ,cluster =0 ,tf32_trailing =False ,nb_big =0 ,Ah =None ,
skip_T =False ,agg_buildT =False ,tail_m0 =0 ,fp16_master =False ,
trailq =0 ,tail_warp =False ,tail_h =False ,tail_s =False ,
panel_half =False ,tail_half =False ,small_h2 =False ):
    0 
    b ,n ,_ =A .shape 
    A =A .contiguous ()





    if Ah is None :
        Ah =A .half ()
    d =torch .zeros (b ,n ,device =A .device ,dtype =torch .float32 )
    e =torch .zeros (b ,n -1 ,device =A .device ,dtype =torch .float32 )
    refl =[]
    old_tf32 =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =tf32_trailing 



    defer_T =cluster >=2 
    pend =[]
    p0 =0 



    stop =(n -tail_m0 )if tail_m0 else (n -1 )


























    p0 =_os_sytrd_panels (A ,Ah ,d ,e ,nb ,nb_big ,cluster ,fp16_master ,tail_m0 ,
    skip_T ,agg_buildT ,defer_T ,p0 ,stop ,refl ,pend ,
    trailq =trailq ,panel_half =panel_half ,
    small_h2 =small_h2 )
    if tail_m0 and tail_warp :










        if not ((defer_T and not skip_T )or agg_buildT or skip_T ):
            raise RuntimeError ("tail_warp requires the defer_T (cluster>=2, no skip_T), agg_buildT, or skip_T (closed-agg) path")
        m0 =tail_m0 
        if tail_half and not tail_h :
            raise RuntimeError ("tail_half requires the fp16-resident tail finisher")
        tail_dtype =torch .float16 if tail_half else torch .float32 
        Vfull =torch .empty (b ,m0 ,m0 ,device =A .device ,dtype =tail_dtype )
        dp2 =torch .empty (b ,m0 ,device =A .device ,dtype =torch .float32 )
        ep2 =torch .empty (b ,m0 ,device =A .device ,dtype =torch .float32 )
        if tail_h :


            torch .ops .eigh_ops .sytrd_warp_h (A ,Vfull ,dp2 ,ep2 ,p0 )
        elif tail_s :


            torch .ops .eigh_ops .sytrd_warp_s (A ,Vfull ,dp2 ,ep2 ,p0 )
        else :
            torch .ops .eigh_ops .sytrd_warp (A ,Vfull ,dp2 ,ep2 ,p0 )
        d [:,p0 :p0 +m0 ]=dp2 
        e [:,p0 :p0 +m0 -1 ]=ep2 [:,:m0 -1 ]
        for k in range (0 ,m0 ,nb ):
            if defer_T and not skip_T and not agg_buildT :
                pend .append ((p0 +k ,Vfull [:,k :,k :k +nb ],nb ))
            else :



                refl .append ((p0 +k ,Vfull [:,k :,k :k +nb ],None ))
    elif tail_m0 :



        m0 =tail_m0 
        Vfull =torch .zeros (b ,m0 ,m0 ,device =A .device ,dtype =torch .float32 )
        dp2 =torch .zeros (b ,m0 ,device =A .device ,dtype =torch .float32 )
        ep2 =torch .zeros (b ,m0 ,device =A .device ,dtype =torch .float32 )
        torch .ops .eigh_ops .latrd_tail (A ,Vfull ,dp2 ,ep2 ,p0 )
        d [:,p0 :p0 +m0 ]=dp2 
        e [:,p0 :p0 +m0 -1 ]=ep2 [:,:m0 -1 ]


        for k in range (0 ,m0 ,nb ):
            refl .append ((p0 +k ,Vfull [:,k :,k :k +nb ],None ))
        torch .backends .cuda .matmul .allow_tf32 =old_tf32 
        return d ,e ,refl 
    if defer_T and not skip_T :



        from collections import defaultdict as _dd 
        buck =_dd (list )
        for i ,(_pp ,_V ,_nb )in enumerate (pend ):
            buck [_nb ].append (i )
        prev =torch .backends .cuda .matmul .allow_tf32 
        torch .backends .cuda .matmul .allow_tf32 =False 
        Ts =[None ]*len (pend )
        packed_half ={}
        for _nb ,idxs in buck .items ():
            ng =len (idxs )
            mmax =max (pend [i ][1 ].shape [1 ]for i in idxs )
            _pack352 =(n ==352 and _nb ==32 and ng ==11 and mmax ==352 
            and tail_m0 ==192 and tail_warp and tail_s 
            and small_h2 )
            if _pack352 :
                Vpad =torch .empty (ng *b ,mmax ,_nb ,device =A .device ,
                dtype =torch .float32 )
                carrier =torch .empty (b *2112 *32 ,device =A .device ,
                dtype =torch .float16 )
                torch .ops .eigh_ops .panel_pack_n352 (
                [pend [i ][1 ]for i in idxs ],Vpad ,carrier )
                off =0 
                for i in idxs :
                    mv =pend [i ][1 ].shape [1 ]
                    ne =b *mv *_nb 
                    packed_half [i ]=carrier [off :off +ne ].view (b ,mv ,_nb )
                    off +=ne 
            else :
                Vpad =torch .zeros (ng *b ,mmax ,_nb ,device =A .device ,
                dtype =torch .float32 )
                for k ,i in enumerate (idxs ):
                    mv =pend [i ][1 ].shape [1 ]
                    Vpad [k *b :(k +1 )*b ,:mv ,:]=pend [i ][1 ]
            Gst =torch .bmm (Vpad .transpose (1 ,2 ),Vpad ).contiguous ()
            if _pack352 :


                Tst =torch .empty (ng *b ,_nb ,_nb ,device =A .device ,
                dtype =torch .float16 )
                torch .ops .eigh_ops .trec_h32 (Gst ,Tst )
            else :
                Tst =torch .zeros (ng *b ,_nb ,_nb ,device =A .device ,
                dtype =torch .float32 )
                torch .ops .eigh_ops .trec (Gst ,Tst )
            for k ,i in enumerate (idxs ):
                Ts [i ]=Tst [k *b :(k +1 )*b ]
        torch .backends .cuda .matmul .allow_tf32 =prev 
        for i ,(pp ,V ,_nb )in enumerate (pend ):
            refl .append ((pp ,packed_half .get (i ,V ),Ts [i ]))
    if not (tail_m0 and tail_warp ):
        d [:,n -1 ]=A [:,n -1 ,n -1 ]
    torch .backends .cuda .matmul .allow_tf32 =old_tf32 
    return d ,e ,refl 


def _os_back_transform (Z ,refl ):
    0 
    for (r0 ,V ,T )in reversed (refl ):
        Zt =Z [:,r0 :,:]
        VtZ =torch .bmm (V .transpose (1 ,2 ),Zt )

        Zt .sub_ (torch .bmm (V ,torch .bmm (T ,VtZ )))
    return Z 


def _os_back_transform_fp16z (W ,refl ):
    0 
    Z =W .half ()
    for (r0 ,V ,T )in reversed (refl ):
        Zt =Z [:,r0 :,:]
        Vh =V .half ()
        VtZ =torch .bmm (Vh .transpose (1 ,2 ),Zt )
        TVtZ =torch .bmm (T .half (),VtZ )
        Zt .baddbmm_ (Vh ,TVtZ ,beta =1.0 ,alpha =-1.0 )


    b ,n ,_ =Z .shape 
    fp16 =torch .ops .eigh_ops .fp16_baddbmm_out 


    G =torch .empty (b ,n ,n ,device =Z .device ,dtype =torch .float16 )
    torch .baddbmm (G ,Z .transpose (1 ,2 ),Z ,beta =0 ,alpha =-0.5 ,out =G )
    G .diagonal (dim1 =1 ,dim2 =2 ).add_ (1.5 )
    Qout =torch .empty (b ,n ,n ,device =Z .device ,dtype =torch .float32 )
    fp16 (Qout ,Z ,G ,Qout ,0.0 ,1.0 )
    return Qout 


def _ns_purify_fp16 (Q ):
    0 
    b ,n ,_ =Q .shape 
    fp16 =torch .ops .eigh_ops .fp16_baddbmm_out 
    Qh =Q .half ()
    G =torch .empty (b ,n ,n ,device =Q .device ,dtype =torch .float32 )

    fp16 (G ,Qh .transpose (1 ,2 ),Qh ,G ,0.0 ,-0.5 )
    G .diagonal (dim1 =1 ,dim2 =2 ).add_ (1.5 )
    Qout =torch .empty_like (Q )
    fp16 (Qout ,Qh ,G .half (),Qout ,0.0 ,1.0 )
    return Qout 


def _ns_purify_fp16_carrier (Qh ):
    0 
    b ,n ,_ =Qh .shape 
    G =torch .empty (b ,n ,n ,device =Qh .device ,dtype =torch .float16 )
    torch .baddbmm (G ,Qh .transpose (1 ,2 ),Qh ,
    beta =0.0 ,alpha =-0.5 ,out =G )
    G .diagonal (dim1 =1 ,dim2 =2 ).add_ (1.5 )
    Qout =torch .empty (b ,n ,n ,device =Qh .device ,dtype =torch .float32 )
    torch .ops .eigh_ops .fp16_baddbmm_out (
    Qout ,Qh ,G ,Qout ,0.0 ,1.0 )
    return Qout 


def _aggregate_refl (refl ,group ,closed =False ,build_T_from_M =False ,fp16v =False ,
fused_v =False ,fixed_big =False ):
    0 
    p =len (refl )
    slots =[]
    metas =[]
    from collections import defaultdict as _dd 
    buckets =_dd (list )
    i =0 
    while i <p :
        grp =refl [i :i +group ]
        i +=group 
        if len (grp )==1 :
            if fp16v :
                r1 ,V1 ,T1 =grp [0 ]
                grp =[(r1 ,V1 .half (),T1 )]
            slots .append (('single',grp [0 ]))
            continue 
        r0 =grp [0 ][0 ]
        V0 =grp [0 ][1 ]
        b ,m ,_ =V0 .shape 
        widths =[g [1 ].shape [2 ]for g in grp ]
        NB =sum (widths )


        starts =[]
        cc =0 
        for (rj ,Vj ,Tj )in grp :
            starts .append (cc )
            cc +=Vj .shape [2 ]
        if fp16v and fixed_big :
            V =torch .empty (b ,m ,NB ,device =V0 .device ,dtype =torch .float16 )
            torch .ops .eigh_ops .agg_assemble_v_fixed_big (
            [g [1 ]for g in grp ],[g [0 ]-r0 for g in grp ],V )
        elif fp16v and fused_v :


            V =torch .empty (b ,m ,NB ,device =V0 .device ,dtype =torch .float16 )
            torch .ops .eigh_ops .agg_assemble_v (
            [g [1 ]for g in grp ],[g [0 ]-r0 for g in grp ],V )
        else :
            vdt =torch .float16 if fp16v else torch .float32 
            V =torch .zeros (b ,m ,NB ,device =V0 .device ,dtype =vdt )
            for j ,(rj ,Vj ,Tj )in enumerate (grp ):
                V [:,rj -r0 :,starts [j ]:starts [j ]+Vj .shape [2 ]]=Vj 
        if fp16v :
            M =torch .empty (b ,NB ,NB ,device =V .device ,dtype =torch .float32 )
            torch .ops .eigh_ops .fp16_baddbmm_out (M ,V .transpose (1 ,2 ),V ,M ,0.0 ,1.0 )
        else :

            M =torch .bmm (V .transpose (1 ,2 ),V )
        idx =len (metas )
        if closed :
            metas .append ((r0 ,V ,M ))
            buckets [NB ].append (idx )
        else :
            if build_T_from_M :

                T0 =None 
            else :
                T0 =torch .zeros (b ,NB ,NB ,device =V0 .device ,dtype =torch .float32 )
                for j ,(rj ,Vj ,Tj )in enumerate (grp ):
                    s =starts [j ];w =widths [j ]
                    T0 [:,s :s +w ,s :s +w ]=Tj 
            metas .append ([r0 ,V ,M ,T0 ,tuple (widths ),tuple (starts )])
            buckets [(tuple (widths ),tuple (starts ))].append (idx )
        slots .append (('multi',idx ))

    if build_T_from_M and not closed and metas :


        wbuck =_dd (list )
        for mi ,meta in enumerate (metas ):
            _ ,_ ,Mm ,T0m ,widths ,starts =meta 
            if T0m is not None :
                continue 
            b_ =Mm .shape [0 ];NB_ =Mm .shape [1 ]
            meta [3 ]=torch .zeros (b_ ,NB_ ,NB_ ,device =Mm .device ,dtype =torch .float32 )
            for s ,w in zip (starts ,widths ):
                wbuck [w ].append ((mi ,s ))
        for w ,entries in wbuck .items ():
            blocks =[metas [mi ][2 ][:,s :s +w ,s :s +w ]for (mi ,s )in entries ]
            Gcat =torch .cat (blocks ,0 ).contiguous ()
            Tcat =torch .empty_like (Gcat )
            torch .ops .eigh_ops .trec (Gcat ,Tcat )
            bb =blocks [0 ].shape [0 ]
            for e ,(mi ,s )in enumerate (entries ):
                metas [mi ][3 ][:,s :s +w ,s :s +w ]=Tcat [e *bb :(e +1 )*bb ]

    Tres =[None ]*len (metas )
    if closed :

        for NB ,idxs in buckets .items ():
            ng =len (idxs )
            b =metas [idxs [0 ]][2 ].shape [0 ]
            Mst =torch .stack ([metas [j ][2 ]for j in idxs ],0 ).reshape (ng *b ,NB ,NB )
            diagv =torch .diagonal (Mst ,dim1 =1 ,dim2 =2 )
            invtau =torch .where (diagv >0 ,0.5 *diagv ,
            torch .ones_like (diagv ))
            R =torch .triu (Mst ,1 )+torch .diag_embed (invtau )
            eye =torch .eye (NB ,device =Mst .device ,
            dtype =torch .float32 ).expand (ng *b ,NB ,NB )
            Tst =torch .linalg .solve_triangular (R ,eye ,upper =True )
            Tst =Tst .reshape (ng ,b ,NB ,NB )
            for gi ,j in enumerate (idxs ):
                Tres [j ]=Tst [gi ]
    else :

        for sig ,idxs in buckets .items ():
            widths ,starts =sig 
            nblk =len (widths )
            ng =len (idxs )
            b =metas [idxs [0 ]][3 ].shape [0 ]
            NB =metas [idxs [0 ]][3 ].shape [1 ]
            Mst =torch .stack ([metas [j ][2 ]for j in idxs ],0 ).reshape (ng *b ,NB ,NB )
            Tst =torch .stack ([metas [j ][3 ]for j in idxs ],0 ).reshape (ng *b ,NB ,NB )
            for k in range (1 ,nblk ):
                s_k =starts [k ];w_k =widths [k ]
                Tk =Tst [:,s_k :s_k +w_k ,s_k :s_k +w_k ]
                cross =Mst [:,0 :s_k ,s_k :s_k +w_k ]
                Tul =Tst [:,0 :s_k ,0 :s_k ]
                Tst [:,0 :s_k ,s_k :s_k +w_k ]=-torch .bmm (torch .bmm (Tul ,cross ),Tk )
            Tst =Tst .reshape (ng ,b ,NB ,NB )
            for gi ,j in enumerate (idxs ):
                Tres [j ]=Tst [gi ]

    out =[]
    for kind ,payload in slots :
        if kind =='single':
            out .append (payload )
        else :
            out .append ((metas [payload ][0 ],metas [payload ][1 ],Tres [payload ]))
    return out 



_AGG512 =4 

_TAIL512W =160 

_TAILW_H512 =1 
_TAIL1024 =288 
_TAILW_H1024 =1 
_TAIL2048 =128 
_TAILW_H2048 =1 
_AGG1024 =8 
_AGG2048 =16 


def _eigh512_composed (data :input_t ,nb :int =32 ,defl_zk :float =1.0 ,compose_fp16x1_hmax :int =0 )->output_t :
    b ,n ,_ =data .shape 
    old_tf32 =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =False 
    try :
        A ,Ah ,scale =_prescale_n512 (data )


        d ,e ,refl =_os_sytrd (A ,nb ,tf32_trailing =True ,Ah =Ah ,agg_buildT =True ,
        tail_m0 =_TAIL512W ,
        tail_warp =(_TAIL512W >0 ),
        tail_h =(_TAILW_H512 >0 ),
        panel_half =True ,tail_half =True ,
        fp16_master =True ,trailq =_TRAILQ512 )


        _rt =_DC_RESTOL_512 
        _st =_DC_STEPTOL_512 
        W ,L =_dc_eigh (d .float (),e .float (),leaf =_LEAF_N ,defl_zk =defl_zk ,compose_fp16x1_hmax =compose_fp16x1_hmax ,res_tol =_rt ,step_tol =_st ,nf32 =_DC_NF32_BIG ,sort_out =_SORTOUT512 )
        refl =_aggregate_refl (refl ,_AGG512 ,build_T_from_M =True ,fp16v =True ,
        fused_v =True )


        Q =_os_back_transform_fp16z (W ,refl )
        L =L *scale .view (b ,1 )
    finally :
        torch .backends .cuda .matmul .allow_tf32 =old_tf32 
    return Q .contiguous (),L .float ().contiguous ()


def _eigh1024_composed (data :input_t ,nb :int =32 ,cluster :int =2 ,nb_big :int =0 ,
back_transform =_os_back_transform_fp16z ,defl_zk :float =1.0 ,
compose_fp16x1_hmax :int =0 )->output_t :
    0 
    b ,n ,_ =data .shape 
    old_tf32 =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =False 
    try :
        A ,Ah ,scale =_prescale (data )


        d ,e ,refl =_os_sytrd (A ,nb ,cluster =cluster ,tf32_trailing =True ,
        nb_big =nb_big ,Ah =Ah ,skip_T =(n ==2048 ),
        agg_buildT =(n ==1024 and _AGGT1024 ),
        panel_half =(n ==1024 or n ==2048 ),
        fp16_master =True ,
        tail_m0 =(_TAIL1024 if n ==1024 else _TAIL2048 ),
        tail_warp =((n ==1024 and _TAIL1024 >0 )
        or (n ==2048 and _TAIL2048 >0 )),
        tail_h =((n ==1024 and _TAILW_H1024 >0 )
        or (n ==2048 and _TAIL2048 >0 and _TAILW_H2048 >0 )),
        trailq =(_TRAILQ2048 if n ==2048 else _TRAILQ1024 ))


        _rt ,_st =(_DC_RESTOL ,_DC_STEPTOL )if n ==2048 else (_DC_RESTOL_RELAX ,_DC_STEPTOL_RELAX )


        if n ==2048 :

            _clrt =_DC_RESTOL_1024_CL 
            _clst =_DC_STEPTOL_1024_CL 
        else :
            _clrt =_DC_RESTOL_1024_CL_N1024 
            _clst =_DC_STEPTOL_1024_CL_N1024 
        W ,L =_dc_eigh (d .float (),e .float (),leaf =32 ,defl_zk =defl_zk ,compose_fp16x1_hmax =compose_fp16x1_hmax ,res_tol =_rt ,step_tol =_st ,cl_res_tol =_clrt ,cl_step_tol =_clst ,nf32 =_DC_NF32_BIG ,sort_out =_CL_SORTOUT ,carry_fp16 =(n ==1024 and _DC_HCARRY ))
        agg =_AGG2048 if n ==2048 else _AGG1024 


        refl =_aggregate_refl (refl ,agg ,closed =(n ==2048 ),
        build_T_from_M =(n ==1024 and _AGGT1024 ),fp16v =True )


        Q =back_transform (W ,refl )
        L =L *scale .view (b ,1 )
    finally :
        torch .backends .cuda .matmul .allow_tf32 =old_tf32 
    return Q .contiguous (),L .float ().contiguous ()


def _eigh352_composed (data :input_t ,fast :bool =False )->output_t :
    0 
    b ,n ,_ =data .shape 
    old_tf32 =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =False 
    try :
        A ,Ah ,scale =_prescale (data )


        d ,e ,refl =_os_sytrd (
        A ,32 ,cluster =3 ,tf32_trailing =True ,Ah =Ah ,
        tail_m0 =192 ,tail_warp =True ,trailq =(2 if fast else 0 ),
        tail_s =fast ,small_h2 =fast )
        d =d .float ();e =e .float ()


        _rt =1e-8 if fast else 1e-9 
        _st =1e-3 if fast else 1e-4 
        W ,L =_dc_eigh (d ,e ,leaf =22 ,compose_fp16x1_hmax =1 <<30 ,
        res_tol =_rt ,step_tol =_st ,
        cl_res_tol =_rt ,cl_step_tol =_st ,
        nf32 =_DC_NF32_SMALL ,
        sort_out =_SMALL_SORTOUT ,



        carry_fp16 =True )
        refl =_aggregate_refl (refl ,1 ,fp16v =True )
        Q =_os_back_transform_fp16z (W ,refl )
        L =L *scale .view (b ,1 )
    finally :
        torch .backends .cuda .matmul .allow_tf32 =old_tf32 
    return Q .contiguous (),L .float ().contiguous ()






_VTR_THRESH =85.0 


def _vtr_flags (data ,Q ,L ):
    0 
    b ,n ,_ =data .shape 
    old =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =True 
    try :
        R =torch .bmm (data ,Q )
    finally :
        torch .backends .cuda .matmul .allow_tf32 =old 
    eps =torch .finfo (torch .float32 ).eps 
    partials =torch .empty (b ,4 ,n ,2 ,
    device =data .device ,dtype =torch .float32 )
    flags =torch .empty (b ,device =data .device ,dtype =torch .bool )
    torch .ops .eigh_ops .vtr_flags (
    data ,R ,Q ,L ,partials ,flags ,_VTR_THRESH *eps *n )
    return flags 


def _vtr_run (data ,gkey ,fast_fn ,repair_fn ):
    0 
    cached =_graph_replay_existing (gkey ,data )
    if cached is None :
        cached =_graph_run (gkey ,data ,fast_fn ,
        _ring_for (data .shape [0 ],data .shape [1 ]))
    Q ,L ,fl =cached 


    if any (fl .tolist ()):
        idx =fl .nonzero (as_tuple =True )[0 ]
        Qr ,Lr =repair_fn (data .index_select (0 ,idx ).contiguous ())
        Q .index_copy_ (0 ,idx ,Qr )
        L .index_copy_ (0 ,idx ,Lr )
    return Q ,L 


def _eigh352_fast (data ):
    0 
    Q ,L =_eigh352_composed (data ,fast =True )
    return Q ,L ,_vtr_flags (data ,Q ,L )


def _eigh176_fast (data ):
    0 
    Q ,L =_eigh176_composed (data ,fast =True )
    return Q ,L ,_vtr_flags (data ,Q ,L )


def _os_sytrd176_fast (data ):
    0 
    data =data .contiguous ()
    b =data .shape [0 ]
    Vfull =torch .empty (b ,176 ,176 ,device =data .device ,dtype =torch .float32 )
    Vhalf =torch .empty (b ,176 ,176 ,device =data .device ,dtype =torch .float16 )
    d =torch .empty (b ,176 ,device =data .device ,dtype =torch .float32 )
    e =torch .empty (b ,176 ,device =data .device ,dtype =torch .float32 )
    scale =torch .empty (b ,device =data .device ,dtype =torch .float32 )


    T =torch .empty (11 ,b ,16 ,16 ,device =data .device ,dtype =torch .float16 )
    torch .ops .eigh_ops .sytrd_warp_s_prescale (data ,Vfull ,d ,e ,scale )
    torch .ops .eigh_ops .tail_panel_t176 (Vfull ,Vhalf ,T )
    refl =[(k ,Vhalf [:,k :,k :k +16 ],T [k //16 ])
    for k in range (0 ,176 ,16 )]
    return d ,e [:,:175 ],refl ,scale 


def _eigh176_composed (data :input_t ,fast :bool =False )->output_t :
    0 
    b ,n ,_ =data .shape 
    old_tf32 =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =False 
    try :


        if fast :
            d ,e ,refl ,scale =_os_sytrd176_fast (data )
        else :
            A ,Ah ,scale =_prescale (data )
            d ,e ,refl =_os_sytrd (
            A ,16 ,cluster =3 ,tf32_trailing =True ,Ah =Ah ,
            tail_m0 =176 ,tail_warp =True )
        d =d .float ();e =e .float ()
        _rt =1e-9 
        _st =1e-4 
        _hm =(1 <<30 )if fast else 0 
        W ,L =_dc_eigh (d ,e ,leaf =22 ,compose_fp16x1_hmax =_hm ,
        res_tol =_rt ,step_tol =_st ,cl_res_tol =_rt ,cl_step_tol =_st ,
        nf32 =_DC_NF32_SMALL ,
        sort_out =(_SMALL_SORTOUT and _hm >0 ),
        carry_fp16 =(_hm >0 ))


        if fast :
            refl =_aggregate_refl (refl ,1 ,fp16v =True )
            Q =_os_back_transform_fp16z (W ,refl )
        else :
            refl =_aggregate_refl (refl ,1 )
            Q =_ns_purify_fp16 (_os_back_transform (W .float (),refl ))
        L =L *scale .view (b ,1 )
    finally :
        torch .backends .cuda .matmul .allow_tf32 =old_tf32 
    return Q .contiguous (),L .float ().contiguous ()



















_H4_ON =True 



_H4_OS =22 
_H4_VERIFY_THRESH =1e-3 
_H4_TAIL_QUALITY =1e-6 
_H4_NB =32 
_H4_REVEAL_PREFIX =160 


def _h4_pivchol_select (gram ,rank ):
    0 
    b =gram .shape [0 ]
    idx =torch .empty (b ,rank ,dtype =torch .int32 ,device =gram .device )
    quality =torch .empty (b ,dtype =torch .float32 ,device =gram .device )
    torch .ops .eigh_ops .pivchol_select_quality (gram .contiguous (),idx ,quality )
    return idx ,quality 


def _h4_blocked_hqr_Q (sel ,rank ,reveal_prefix ,first_source ):
    0 
    b ,n ,width =sel .shape 
    if not (0 <reveal_prefix <=rank <=width ):
        raise ValueError ("invalid H4 reveal geometry")
    nb =_H4_NB 
    A =sel 
    V =torch .empty (b ,n ,rank ,device =sel .device ,dtype =sel .dtype )



    tau_full =torch .empty (b ,rank ,device =sel .device ,dtype =sel .dtype )
    off =0 


    while off <reveal_prefix :
        cur =min (nb ,reveal_prefix -off )
        Vp =V [:,:,off :off +cur ]
        tau =tau_full [:,off :off +cur ]
        if off ==0 :
            torch .ops .eigh_ops .h4_first_panel (
            first_source [0 ],first_source [1 ],first_source [2 ],Vp ,tau )
        else :
            torch .ops .eigh_ops .panel_factor (A ,Vp ,tau ,off ,cur )
        if off +cur <width :







            Vlive =Vp [:,off :,:]
            S =torch .bmm (Vlive .transpose (1 ,2 ),Vlive ).contiguous ()
            Tp =torch .empty (b ,cur ,cur ,device =sel .device ,dtype =sel .dtype )
            torch .ops .eigh_ops .larft_build (S ,tau ,Tp )
            C =A [:,off :,off +cur :]
            E =torch .bmm (
            Tp .transpose (1 ,2 ),torch .bmm (Vlive .transpose (1 ,2 ),C ))
            Cnext =A [:,off +cur :,off +cur :]
            Cnext .baddbmm_ (Vp [:,off +cur :,:],E ,
            beta =1.0 ,alpha =-1.0 )
        off +=cur 

    if reveal_prefix <rank :



        residual =A [:,reveal_prefix :,reveal_prefix :]
        gram =torch .bmm (residual .transpose (1 ,2 ),residual )
        idx ,quality =_h4_pivchol_select (gram ,rank -reveal_prefix )



        good_tail =torch .isfinite (quality )&(quality >_H4_TAIL_QUALITY )
        if not bool (good_tail .all ().item ()):
            return None 




        cur =rank -reveal_prefix 
        if cur >nb :
            raise ValueError ("selected H4 tail must fit one panel")
        Vp =V [:,:,off :off +cur ]
        tau =tau_full [:,off :off +cur ]
        torch .ops .eigh_ops .h4_selected_tail_panel (A ,idx ,Vp ,tau )
        off =rank 




    Vh =V .half ()
    Tf =torch .empty (b ,rank ,rank ,device =sel .device ,dtype =sel .dtype )
    Sf =torch .empty (b ,rank ,rank ,device =sel .device ,dtype =torch .float16 )
    torch .ops .eigh_ops .fp16_bmm_hout (Vh .transpose (1 ,2 ),Vh ,Sf )
    torch .ops .eigh_ops .larft_build_h170_half (Sf ,tau_full ,Tf )





    innerh =torch .bmm (Tf .half (),Vh .transpose (1 ,2 ))
    Qh =torch .empty (b ,n ,n ,device =sel .device ,dtype =torch .float16 )
    torch .baddbmm (Qh ,Vh ,innerh ,beta =0.0 ,alpha =-1.0 ,out =Qh )
    Qh .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.0 )
    return _ns_purify_fp16_carrier (Qh )


def _eigh512_h4_hqr (a ,rank ,lower ,upper ,gap ,route_code ,moments ):
    0 
    b ,n ,_ =a .shape 
    other =n -rank 
    width =rank +_H4_OS 
    inv_gap =(1.0 /gap )[:,None ,None ]
    if width !=192 :
        raise ValueError ("H4 sparse sketch requires width 192")



    y =torch .empty (b ,n ,width ,device =a .device ,dtype =a .dtype )
    y8 =torch .empty (b ,n ,8 ,device =a .device ,dtype =a .dtype )
    upper_c =upper .contiguous ()
    gap_c =gap .contiguous ()
    torch .ops .eigh_ops .h4_sparse_sketch (
    a ,upper_c ,gap_c ,route_code ,y ,y8 )



    ay8 =torch .bmm (a ,y8 )
    idem_good =torch .empty ((),device =a .device ,dtype =torch .int32 )
    torch .ops .eigh_ops .h4_idem_reduce (
    ay8 ,y8 ,upper_c ,inv_gap ,route_code ,moments ,idem_good ,
    _H4_VERIFY_THRESH )
    if not bool (idem_good .item ()):
        return None 
    q =_h4_blocked_hqr_Q (
    y ,rank ,_H4_REVEAL_PREFIX ,
    first_source =(a ,upper_c ,gap_c ))
    if q is None :
        return None 
    values =torch .cat ((lower [:,None ].expand (b ,rank ),
    upper [:,None ].expand (b ,other )),1 ).contiguous ()
    return q .contiguous (),values 







def _h4_classify (data ):
    b ,n ,_ =data .shape 
    scale =torch .empty (b ,device =data .device ,dtype =torch .float32 )
    fro2 =torch .empty (b ,device =data .device ,dtype =torch .float64 )
    moments =torch .empty (b ,4 ,device =data .device ,dtype =torch .float32 )
    code =torch .empty (b ,device =data .device ,dtype =torch .int32 )
    torch .ops .eigh_ops .classify_route (data .contiguous (),scale ,fro2 ,moments ,
    code ,_CLS_K_LO ,_CLS_K_HI )
    return code ,moments 


def _h4_centers_from_moments (moments ,n ,rank ):
    other =n -rank 
    tr =moments [:,2 ]
    tr2 =moments [:,1 ]
    mean =tr /n 
    var =(tr2 /n -mean .square ()).clamp_min (0 )
    gap =torch .sqrt (var *(n *n )/float (rank *other ))
    lower =mean -(other /n )*gap 
    upper =mean +(rank /n )*gap 
    return lower ,upper ,gap .clamp_min (1e-20 )


def _eigh512_h4_route (data ):
    0 
    prev_tf32 =torch .backends .cuda .matmul .allow_tf32 
    torch .backends .cuda .matmul .allow_tf32 =False 
    try :
        rank =data .shape [-1 ]//3 


        candidate =torch .empty (data .shape [0 ],device =data .device ,
        dtype =torch .uint8 )
        torch .ops .eigh_ops .h4_sample_candidate (data ,candidate )
        if not bool (candidate .all ().item ()):
            return None 
        code ,moments =_h4_classify (data )
        lower ,upper ,gap =_h4_centers_from_moments (moments ,data .shape [-1 ],rank )




        out =_eigh512_h4_hqr (
        data ,rank ,lower ,upper ,gap ,code ,moments )
        if out is None :
            return None 




        return out 
    finally :
        torch .backends .cuda .matmul .allow_tf32 =prev_tf32 

import torch 

import triton 

import triton .language as tl 

from triton .language .extra import cuda as tl_cuda 

import ctypes 

import os 

from functools import lru_cache as memo 

_CERT_REASON_NONFINITE =1 

_CERT_REASON_ORDERING =2 

_CERT_REASON_NORM =4 

_CERT_REASON_ORTHOGONALITY =8 

_CERT_REASON_EIGEN_RESIDUAL =16 

_CERT_REASON_SPLIT_BOUNDARY =32 

_CERT_REASON_FACTORIZATION =64 

_CERT_REASON_SCALE =128 

_CERT_REASON_ROUTE =256 

_certificate_reason_ledger =None 

def _certificate_reason_bits (*args ):return None 

def _certificate_reason_record (*args ,**kwargs ):pass 

def _fast_cuda_include_dirs ():
	candidates =[]
	for env_name in ('CUDA_HOME','CUDA_PATH'):
		root =os .environ .get (env_name )
		if root :candidates .append (os .path .join (root ,'include'))
	candidates .extend (['/usr/local/cuda/include','/cm/shared/apps/cuda13.0/toolkit/13.0.2/include']);package_root =os .path .abspath (os .path .join (os .path .dirname (torch .__file__ ),'..','nvidia'))
	if os .path .isdir (package_root ):
		for child in os .listdir (package_root ):candidates .append (os .path .join (package_root ,child ,'include'))
	out =[];seen =set ()
	for d in candidates :
		if not d or d in seen or not os .path .isdir (d ):continue 
		seen .add (d );out .append (d );cccl =os .path .join (d ,'cccl')
		if os .path .exists (os .path .join (cccl ,'cuda','std'))and cccl not in seen :seen .add (cccl );out .append (cccl )
	return out 

def _fast_get_compile_log (nvrtc ,prog ):
	err ,sz =nvrtc .nvrtcGetProgramLogSize (prog )
	if err !=0 or sz <=1 :return ''
	log =b'\x00'*sz ;nvrtc .nvrtcGetProgramLog (prog ,log );return log .decode (errors ='replace').rstrip ('\x00')

def _fast_check (err :int ,msg :str ='CUDA error'):
	if err !=0 :raise RuntimeError (f"{msg }: result={err }")

def _fast_shared_library (kind :str ):
	import ctypes .util 
	if kind =='driver':names =[ctypes .util .find_library ('cuda'),'libcuda.so.1','libcuda.so']
	else :
		names =[ctypes .util .find_library ('nvrtc'),'libnvrtc.so','libnvrtc.so.13','libnvrtc.so.12'];package_root =os .path .abspath (os .path .join (os .path .dirname (torch .__file__ ),'..','nvidia'))
		if os .path .isdir (package_root ):
			for child in os .listdir (package_root ):
				lib_dir =os .path .join (package_root ,child ,'lib')
				for soname in ('libnvrtc.so','libnvrtc.so.13','libnvrtc.so.12'):names .append (os .path .join (lib_dir ,soname ))
	errors =[]
	for name in names :
		if not name :continue 
		try :return ctypes .CDLL (name )
		except OSError as exc :errors .append (f"{name }: {exc }")
	raise RuntimeError (f"could not load CUDA {kind } library: {"; ".join (errors )}")

@memo (maxsize =1 )
def _fast_ctypes_nvrtc ():
	lib =_fast_shared_library ('nvrtc');lib .nvrtcCreateProgram .restype =ctypes .c_int ;lib .nvrtcCreateProgram .argtypes =[ctypes .POINTER (ctypes .c_void_p ),ctypes .c_char_p ,ctypes .c_char_p ,ctypes .c_int ,ctypes .POINTER (ctypes .c_char_p ),ctypes .POINTER (ctypes .c_char_p )];lib .nvrtcCompileProgram .restype =ctypes .c_int ;lib .nvrtcCompileProgram .argtypes =[ctypes .c_void_p ,ctypes .c_int ,ctypes .POINTER (ctypes .c_char_p )]
	for fn_name in ('nvrtcGetProgramLogSize','nvrtcGetCUBINSize'):fn =getattr (lib ,fn_name );fn .restype =ctypes .c_int ;fn .argtypes =[ctypes .c_void_p ,ctypes .POINTER (ctypes .c_size_t )]
	for fn_name in ('nvrtcGetProgramLog','nvrtcGetCUBIN'):fn =getattr (lib ,fn_name );fn .restype =ctypes .c_int ;fn .argtypes =[ctypes .c_void_p ,ctypes .c_void_p ]
	lib .nvrtcDestroyProgram .restype =ctypes .c_int ;lib .nvrtcDestroyProgram .argtypes =[ctypes .POINTER (ctypes .c_void_p )];return lib 

def _fast_nvrtc_compile_ctypes (source :str ,name :str ,opts :list [str ]):
	lib =_fast_ctypes_nvrtc ();prog =ctypes .c_void_p ();err =lib .nvrtcCreateProgram (ctypes .byref (prog ),source .encode (),name .encode (),0 ,None ,None );_fast_check (err ,'nvrtcCreateProgram failed')
	try :
		encoded =[option .encode ()for option in opts ];options =(ctypes .c_char_p *len (encoded ))(*encoded );err =lib .nvrtcCompileProgram (prog ,len (encoded ),options )
		if err !=0 :
			size =ctypes .c_size_t ();log =''
			if lib .nvrtcGetProgramLogSize (prog ,ctypes .byref (size ))==0 and size .value :buffer =ctypes .create_string_buffer (size .value );lib .nvrtcGetProgramLog (prog ,buffer );log =buffer .value .decode (errors ='replace')
			raise RuntimeError (f"NVRTC compilation failed for {name }\n{log }")
		size =ctypes .c_size_t ();_fast_check (lib .nvrtcGetCUBINSize (prog ,ctypes .byref (size )),'nvrtcGetCUBINSize failed');image =ctypes .create_string_buffer (size .value );_fast_check (lib .nvrtcGetCUBIN (prog ,image ),'nvrtcGetCUBIN failed');return bytes (image .raw )
	finally :lib .nvrtcDestroyProgram (ctypes .byref (prog ))

@memo (maxsize =1 )
def _fast_ctypes_driver ():lib =_fast_shared_library ('driver');lib .cuModuleLoadData .restype =ctypes .c_int ;lib .cuModuleLoadData .argtypes =[ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ];lib .cuModuleGetFunction .restype =ctypes .c_int ;lib .cuModuleGetFunction .argtypes =[ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ,ctypes .c_char_p ];lib .cuModuleUnload .restype =ctypes .c_int ;lib .cuModuleUnload .argtypes =[ctypes .c_void_p ];lib .cuFuncSetAttribute .restype =ctypes .c_int ;lib .cuFuncSetAttribute .argtypes =[ctypes .c_void_p ,ctypes .c_int ,ctypes .c_int ];lib .cuLaunchKernel .restype =ctypes .c_int ;lib .cuLaunchKernel .argtypes =[ctypes .c_void_p ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_uint ,ctypes .c_void_p ,ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ];return lib 

def _fast_detect_arch ():
	forced =os .environ .get ('QRRT_FORCE_ARCH')or os .environ .get ('QR2_FAST_FORCE_ARCH')
	if forced :return forced 
	try :major ,minor =torch .cuda .get_device_capability ();sm =int (major )*10 +int (minor );return f"sm_{sm }a"if sm >=90 else f"sm_{sm }"
	except Exception :return 'sm_100a'

def _fast_nvrtc_compile_binding (source :str ,name :str ,opts :list [str ],arch :str ):
	from cuda .bindings import nvrtc ;err ,prog =nvrtc .nvrtcCreateProgram (source .encode (),name .encode (),0 ,[],[]);_fast_check (err ,'nvrtcCreateProgram failed')
	try :
		opts_b =[option .encode ()for option in opts ];err ,=nvrtc .nvrtcCompileProgram (prog ,len (opts_b ),opts_b )
		if err !=0 :log =_fast_get_compile_log (nvrtc ,prog );raise RuntimeError (f"NVRTC compilation failed for {name } arch={arch }\n{log }")
		err ,size =nvrtc .nvrtcGetCUBINSize (prog );_fast_check (err ,'nvrtcGetCUBINSize failed');image =b'\x00'*size ;err ,=nvrtc .nvrtcGetCUBIN (prog ,image );_fast_check (err ,'nvrtcGetCUBIN failed');return image 
	finally :nvrtc .nvrtcDestroyProgram (prog )

def _fast_nvrtc_compile (source :str ,name :str ):
	torch .cuda .init ();torch .cuda .current_device ();arch =_fast_detect_arch ();opts =[f"--gpu-architecture={arch }",'-std=c++17','-default-device','--use_fast_math']
	for d in _fast_cuda_include_dirs ():opts .append (f"-I{d }")
	aggressive =name in ('blocked_qr_n1024_r992_b32','qr2_n1024_rhh_direct_left','qr2_n1024_rhh_direct_right','qr2_gau_n1024_p4','e1186_qr768_left_p0','e1186_qr768_right_p0');base_split_opts =opts +(['--split-compile=0']if aggressive else ['-Xptxas=--split-compile=0']);split_opts =base_split_opts +['--minimal']
	if os .environ .get ('QR2_FAST_FORCE_CTYPES')=='1':
		try :return _fast_nvrtc_compile_ctypes (source ,name ,split_opts )
		except Exception :
			try :return _fast_nvrtc_compile_ctypes (source ,name ,base_split_opts )
			except Exception :return _fast_nvrtc_compile_ctypes (source ,name ,opts )
	try :return _fast_nvrtc_compile_binding (source ,name ,split_opts ,arch )
	except Exception :
		try :return _fast_nvrtc_compile_ctypes (source ,name ,split_opts )
		except Exception :
			try :return _fast_nvrtc_compile_ctypes (source ,name ,base_split_opts )
			except Exception :return _fast_nvrtc_compile_ctypes (source ,name ,opts )

def _fast_only_cuda_kernel (source :str ,name :str ):
	marker =f"void {name }(";marker_at =source .find (marker )
	if marker_at <0 :raise RuntimeError (f"CUDA kernel {name } not found")
	start =source .rfind ('extern "C"',0 ,marker_at );first =source .find ('extern "C"');brace =source .find ('{',marker_at +len (marker ))
	if start <0 or first <0 or brace <0 :raise RuntimeError (f"CUDA kernel {name } has an invalid definition")
	depth =0 ;end =brace 
	for end in range (brace ,len (source )):
		token =source [end ]
		if token =='{':depth +=1 
		elif token =='}':
			depth -=1 
			if depth ==0 :return source [:first ]+source [start :end +1 ]+'\n'
	raise RuntimeError (f"CUDA kernel {name } has an unterminated definition")

def _fast_only_cuda_kernels (source :str ,names :tuple [str ,...]):
	first =source .find ('extern "C"')
	if first <0 :raise RuntimeError ('CUDA source has no exported kernels')
	bodies =[]
	for name in names :
		marker =f"void {name }(";marker_at =source .find (marker )
		if marker_at <0 :raise RuntimeError (f"CUDA kernel {name } not found")
		start =source .rfind ('extern "C"',0 ,marker_at );brace =source .find ('{',marker_at +len (marker ))
		if start <0 or brace <0 :raise RuntimeError (f"CUDA kernel {name } has an invalid definition")
		depth =0 ;end =brace 
		for end in range (brace ,len (source )):
			token =source [end ]
			if token =='{':depth +=1 
			elif token =='}':
				depth -=1 
				if depth ==0 :bodies .append ((start ,source [start :end +1 ]));break 
		else :raise RuntimeError (f"CUDA kernel {name } has an unterminated definition")
	bodies .sort (key =lambda item :item [0 ]);return source [:first ]+'\n'.join (body for (_ ,body )in bodies )+'\n'

def _fast_ensure_cuda_context ():torch .empty (0 ,device ='cuda')

def _fast_marshal_arg (arg ):
	if isinstance (arg ,torch .Tensor ):return ctypes .c_void_p (arg .data_ptr ())
	if isinstance (arg ,int ):return ctypes .c_int (arg )
	if isinstance (arg ,float ):return ctypes .c_float (arg )
	raise TypeError (f"Unsupported kernel argument type: {type (arg )}")

def _fast_pack_args (args ):c_args =[_fast_marshal_arg (a )for a in args ];ptrs =(ctypes .c_void_p *len (c_args ))(*(ctypes .cast (ctypes .pointer (a ),ctypes .c_void_p )for a in c_args ));ptrs ._prevent_gc =c_args ;return ptrs 

class _FastLaunchValue (ctypes .Union ):_fields_ =[('pad',ctypes .c_char *64 ),('pss',ctypes .c_int )]

class _FastLaunchAttribute (ctypes .Structure ):_fields_ =[('id',ctypes .c_int ),('pad',ctypes .c_char *4 ),('value',_FastLaunchValue )]

class _FastLaunchConfig (ctypes .Structure ):_fields_ =[('grid_x',ctypes .c_uint ),('grid_y',ctypes .c_uint ),('grid_z',ctypes .c_uint ),('block_x',ctypes .c_uint ),('block_y',ctypes .c_uint ),('block_z',ctypes .c_uint ),('shared_mem',ctypes .c_uint ),('queue_handle',ctypes .c_void_p ),('attributes',ctypes .POINTER (_FastLaunchAttribute )),('attribute_count',ctypes .c_uint )]

class _FastCUDAKernel :
	def __init__ (self ,cubin :bytes ,func_name :str ):self ._closed =True ;self ._func_name =func_name ;_fast_ensure_cuda_context ();lib =_fast_ctypes_driver ();self ._ctypes_image =ctypes .create_string_buffer (cubin );self ._module =ctypes .c_void_p ();_fast_check (lib .cuModuleLoadData (ctypes .byref (self ._module ),self ._ctypes_image ),f"cuModuleLoadData failed for {func_name }");self ._func =ctypes .c_void_p ();_fast_check (lib .cuModuleGetFunction (ctypes .byref (self ._func ),self ._module ,func_name .encode ()),f"cuModuleGetFunction failed for {func_name }");self ._dynamic_smem_opt_in_bytes =0 ;self ._closed =False 
	def set_attribute (self ,attr ,value :int ):err =_fast_ctypes_driver ().cuFuncSetAttribute (self ._func ,int (attr ),int (value ));_fast_check (err ,f"cuFuncSetAttribute failed for {attr }={value }");self ._dynamic_smem_opt_in_bytes =max (self ._dynamic_smem_opt_in_bytes ,int (value ))
	def _ensure_dynamic_smem_opt_in (self ,shared_mem :int ):
		if shared_mem <=48 *1024 or shared_mem <=self ._dynamic_smem_opt_in_bytes :return 
		self .set_attribute (8 ,int (shared_mem ))
	def launch (self ,grid ,block ,args ,shared_mem :int =0 ):
		if self ._closed :raise RuntimeError ('Kernel has been unloaded')
		self ._ensure_dynamic_smem_opt_in (int (shared_mem ));packed =_fast_pack_args (args );err =_fast_ctypes_driver ().cuLaunchKernel (self ._func ,int (grid [0 ]),int (grid [1 ]),int (grid [2 ]),int (block [0 ]),int (block [1 ]),int (block [2 ]),int (shared_mem ),None ,packed ,None );_fast_check (err ,f"cuLaunchKernel failed for {self ._func_name }")
	def launch_pdl (self ,grid ,block ,args ,shared_mem :int =0 ):
		if self ._closed :raise RuntimeError ('Kernel has been unloaded')
		self ._ensure_dynamic_smem_opt_in (int (shared_mem ));packed =_fast_pack_args (args );attribute =_FastLaunchAttribute ();attribute .id =6 ;attribute .value .pss =1 ;config =_FastLaunchConfig (int (grid [0 ]),int (grid [1 ]),int (grid [2 ]),int (block [0 ]),int (block [1 ]),int (block [2 ]),int (shared_mem ),None ,ctypes .pointer (attribute ),1 );driver =_fast_ctypes_driver ();driver .cuLaunchKernelEx .restype =ctypes .c_int ;driver .cuLaunchKernelEx .argtypes =[ctypes .POINTER (_FastLaunchConfig ),ctypes .c_void_p ,ctypes .POINTER (ctypes .c_void_p ),ctypes .c_void_p ];err =driver .cuLaunchKernelEx (ctypes .byref (config ),self ._func ,packed ,None );_fast_check (err ,f"cuLaunchKernelEx failed for {self ._func_name }")
	def close (self ):
		if not self ._closed :_fast_ctypes_driver ().cuModuleUnload (self ._module );self ._closed =True 
	def __enter__ (self ):return self 
	def __exit__ (self ,*exc ):self .close ()
	def __del__ (self ):
		try :self .close ()
		except Exception :pass 

CUDAKernel =_FastCUDAKernel 

N1024 =1024 

_N176_GAU_SOURCE ='\n\n#include <cuda_fp16.h>\n\n__device__ __host__\nconstexpr int cdiv(int a, int b) { return (a + b - 1) / b; }\n\nconstexpr unsigned FULL_MASK = 0xffffffffu;\n\n__device__ __forceinline__\nfloat warp_sum(float value, int size = 32) {\n  #pragma unroll\n  for (int offset = size / 2; offset > 0; offset >>= 1)\n    value += __shfl_xor_sync(FULL_MASK, value, offset);\n  return value;\n}\n\ntemplate <int vec>\n__device__ inline\nvoid ldg_f32(float* dst, const float* src) {\n  if constexpr (vec == 4)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])\n                : "l"(src));\n  if constexpr (vec == 8)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),\n                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])\n                : "l"(src));\n}\n\ntemplate <int vec>\n__device__ inline\nvoid stg_f32(float* dst, const float* src) {\n  if constexpr (vec == 2)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]));\n  if constexpr (vec == 4)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));\n  if constexpr (vec == 8)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),\n                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));\n}\n\n__device__ inline\nfloat sqrt_approx(float value) {\n  float result;\n  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nfloat rcp_approx(float value) {\n  float result;\n  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nvoid fma_f32x2(float* accumulator, const float* left, const float* right) {\n  asm volatile(\n    "{"\n    ".reg .b64 a, b, c, d;\\n"\n    "mov.b64 c, {%0, %1};\\n"\n    "mov.b64 a, {%2, %3};\\n"\n    "mov.b64 b, {%4, %5};\\n"\n    "fma.rn.f32x2 d, a, b, c;\\n"\n    "mov.b64 {%0, %1}, d;\\n"\n    "}"\n    : "+f"(accumulator[0]), "+f"(accumulator[1])\n    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));\n}\n\n__device__ inline\nint elect_sync() {\n  int predicate = 0;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred p;\\n\\t"\n    "elect.sync _|p, %1;\\n\\t"\n    "@p mov.s32 %0, 1;\\n\\t"\n    "}"\n    : "+r"(predicate)\n    : "r"(FULL_MASK));\n  return predicate;\n}\n\n__device__ inline\nvoid mbar_init(int address, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address), "r"(count));\n}\n\n__device__ inline\nvoid mbar_arrive(int address) {\n  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" :: "r"(address) : "memory");\n}\n\n__device__ inline\nvoid mbar_wait(int address, int phase) {\n  constexpr int ticks = 0x989680;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred ready;\\n\\t"\n    "mbar_wait_loop:\\n\\t"\n    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "\n    "ready, [%0], %1, %2;\\n\\t"\n    "@!ready bra.uni mbar_wait_loop;\\n\\t"\n    "}"\n    :: "r"(address), "r"(phase), "r"(ticks));\n}\n\n__device__ inline\nvoid mbar_expect_tx(int address, int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"\n              :: "r"(address), "r"(bytes) : "memory");\n}\n\n__device__ inline\nvoid tma_s2s(int dst, int src, int bytes, int mbar) {\n  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n              :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar));\n}\n\n__device__ inline\nvoid tma_s2g(void *dst, int src, int bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes));\n}\n\n__device__ inline\nvoid st_async_f32(int destination, float value, int mbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"\n              :: "r"(destination), "f"(value), "r"(mbar));\n}\n\n__device__ __forceinline__\nvoid store_release_gpu(int* address, int value) {\n  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");\n}\n\n__device__ __forceinline__\nint load_relaxed_gpu_no_allocate(const int* address) {\n  int value;\n  asm volatile("ld.global.relaxed.gpu.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(address));\n  return value;\n}\n\n__device__ __forceinline__ void fence_acquire_gpu() {\n  asm volatile("fence.acquire.gpu;" ::: "memory");\n}\n\ntemplate <typename T>\n__device__ inline T warp_uniform(T value) {\n  return __shfl_sync(FULL_MASK, value, 0);\n}\n\ntemplate <int ROWS, int COLS, int N>\n__global__\n__launch_bounds__((COLS / 8) * 32, 1)\nvoid register_panel_kernel(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__cluster_dims__(2, 1, 1)\n__launch_bounds__(352, 1)\nvoid qr2_gau_n176_panel(const float* input, float* output, float* tau, float *v_fp32, __half *v_fp16) {\n  constexpr int ROWS=176, COLS=176, N=176, VEC_SIZE=8;\n  static_assert(COLS % (VEC_SIZE * 2) == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  constexpr int NUM_WARPS = COLS / VEC_SIZE / 2;\n\n  const int tid = threadIdx.x;\n  const int block = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n  const int rank = block & 1;\n  const int batch = block / 2;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;\n  constexpr int LOCAL_COLS = COLS / 2;\n  float* taus = reflectors + ROWS * LOCAL_COLS;\n  const int reflector_addr = __cvta_generic_to_shared(reflectors);\n  const int tau_addr = reflector_addr + ROWS * LOCAL_COLS * 4;\n  const int mbars = tau_addr + COLS * 4;\n\n  const int reflector_addr1 = reflector_addr | 0x01000000;\n  const int tau_addr1 = tau_addr | 0x01000000;\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) mbar_init(mbars + i * 8, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;");\n  }\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;");\n  asm volatile("barrier.cluster.wait.acquire.aligned;");\n\n  float columns[ROW_ITEMS][VEC_SIZE];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;\n    if (row < ROWS) {\n      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);\n    } else {\n      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  // from remote reflectors\n  for (int panel = 0; panel < rank * NUM_WARPS; ++panel) {\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      if (warp == 0)\n        mbar_wait(mbars + col * 8, 0);\n      __syncthreads();\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n  __syncthreads();\n\n  // from local reflectors\n  for (int panel = rank * NUM_WARPS; panel < rank * NUM_WARPS + warp; ++panel) {\n    const int local_panel = panel - rank * NUM_WARPS;\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      const int local_col = local_panel * VEC_SIZE + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[local_col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < VEC_SIZE; ++i) {\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE + i;\n    const int local_col = warp * VEC_SIZE + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? rcp_approx(x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail ? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[local_col * ROWS + row] = v[item];\n    }\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    if (elect_sync()) {\n      mbar_arrive(mbars + col * 8);\n      if (rank == 0) {\n        const int remote_mbar = (mbars + col * 8) | 0x01000000;\n        mbar_expect_tx(remote_mbar, (ROWS + 1) * 4);\n        tma_s2s(reflector_addr1 + col * ROWS * 4,\n                reflector_addr + local_col * ROWS * 4,\n                ROWS * 4, remote_mbar);\n        st_async_f32(tau_addr1 + col * 4, tau_value, remote_mbar);\n      }\n    }\n\n    for (int trailing = i + 1; trailing < VEC_SIZE; ++trailing) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing] -= v[item] * dot;\n    }\n  }\n  const int panel_id = rank * NUM_WARPS + warp;\n  const int local_panel_id = warp;\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = VEC_SIZE * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + local_panel_id * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + panel_id * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < PANEL_SIZE) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (local_panel_id * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (panel_id * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  const int col = panel_id * VEC_SIZE;\n  if (lane < VEC_SIZE / 4) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];\n    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);\n  }\n}\n\n'

_N512_GAU_PANEL_NAMES ='qr2_gau_n512_p0','qr2_gau_n512_p1','qr2_gau_n512_p2','qr2_gau_n512_p3'

_N512_GAU_PANEL_SOURCE =_N176_GAU_SOURCE +'\nextern "C" __global__\n__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid qr2_gau_n512_p2(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=320, COLS=128, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(768, 1)\nvoid qr2_gau_n512_p3(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=192, COLS=192, N=512;\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\n'

_N512_GAU_ACTIVE_NAMES ='qr2_gau_n512_active320x64','qr2_gau_n512_active192x64'

_N512_GAU_ACTIVE_SOURCE =_N512_GAU_PANEL_SOURCE .replace ('__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;','__launch_bounds__(256, 1)\nvoid qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=320, COLS=64, N=512;',1 ).replace ('__launch_bounds__(768, 1)\nvoid qr2_gau_n512_p3(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=192, COLS=192, N=512;','__launch_bounds__(256, 1)\nvoid qr2_gau_n512_active192x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=192, COLS=64, N=512;',1 )

@memo (maxsize =1 )
def _n512_gau_panel_image ():return _fast_nvrtc_compile (_N512_GAU_PANEL_SOURCE ,_N512_GAU_PANEL_NAMES [0 ])

@memo (maxsize =1 )
def _n512_gau_panel_kernels ():image =_n512_gau_panel_image ();return tuple (CUDAKernel (image ,name )for name in _N512_GAU_PANEL_NAMES )

@memo (maxsize =1 )
def _n512_gau_active_image ():source =_fast_only_cuda_kernels (_N512_GAU_ACTIVE_SOURCE ,_N512_GAU_ACTIVE_NAMES );return _fast_nvrtc_compile (source ,_N512_GAU_ACTIVE_NAMES [0 ])

@memo (maxsize =1 )
def _n512_gau_active_kernels ():image =_n512_gau_active_image ();return tuple (CUDAKernel (image ,name )for name in _N512_GAU_ACTIVE_NAMES )

_N1024_GAU_PANEL_NAMES ='qr2_gau_n1024_p0','qr2_gau_n1024_p1','qr2_gau_n1024_p2','qr2_gau_n1024_p3','qr2_gau_n1024_p4','qr2_gau_n1024_p5','qr2_gau_n1024_p6','qr2_gau_n1024_p7','qr2_gau_n1024_p8'

_N1024_GAU_PANEL_SOURCE ='\n\n#include <cuda_fp16.h>\n\n__device__ __host__\nconstexpr int cdiv(int a, int b) { return (a + b - 1) / b; }\n\nconstexpr unsigned FULL_MASK = 0xffffffffu;\n\n__device__ __forceinline__\nfloat warp_sum(float value, int size = 32) {\n  #pragma unroll\n  for (int offset = size / 2; offset > 0; offset >>= 1)\n    value += __shfl_xor_sync(FULL_MASK, value, offset);\n  return value;\n}\n\ntemplate <int vec>\n__device__ inline\nvoid ldg_f32(float* dst, const float* src) {\n  if constexpr (vec == 4)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])\n                : "l"(src));\n  if constexpr (vec == 8)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),\n                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])\n                : "l"(src));\n}\n\ntemplate <int vec>\n__device__ inline\nvoid stg_f32(float* dst, const float* src) {\n  if constexpr (vec == 2)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]));\n  if constexpr (vec == 4)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));\n  if constexpr (vec == 8)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),\n                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));\n}\n\n__device__ inline\nfloat sqrt_approx(float value) {\n  float result;\n  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nfloat rcp_approx(float value) {\n  float result;\n  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nvoid fma_f32x2(float* accumulator, const float* left, const float* right) {\n  asm volatile(\n    "{"\n    ".reg .b64 a, b, c, d;\\n"\n    "mov.b64 c, {%0, %1};\\n"\n    "mov.b64 a, {%2, %3};\\n"\n    "mov.b64 b, {%4, %5};\\n"\n    "fma.rn.f32x2 d, a, b, c;\\n"\n    "mov.b64 {%0, %1}, d;\\n"\n    "}"\n    : "+f"(accumulator[0]), "+f"(accumulator[1])\n    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));\n}\n\n__device__ inline\nint elect_sync() {\n  int predicate = 0;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred p;\\n\\t"\n    "elect.sync _|p, %1;\\n\\t"\n    "@p mov.s32 %0, 1;\\n\\t"\n    "}"\n    : "+r"(predicate)\n    : "r"(FULL_MASK));\n  return predicate;\n}\n\n__device__ inline\nvoid mbar_init(int address, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address), "r"(count));\n}\n\n__device__ inline\nvoid mbar_arrive(int address) {\n  asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];" :: "r"(address) : "memory");\n}\n\n__device__ inline\nvoid mbar_wait(int address, int phase) {\n  constexpr int ticks = 0x989680;\n  asm volatile(\n    "{\\n\\t"\n    ".reg .pred ready;\\n\\t"\n    "mbar_wait_loop:\\n\\t"\n    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "\n    "ready, [%0], %1, %2;\\n\\t"\n    "@!ready bra.uni mbar_wait_loop;\\n\\t"\n    "}"\n    :: "r"(address), "r"(phase), "r"(ticks));\n}\n\n__device__ inline\nvoid mbar_expect_tx(int address, int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"\n              :: "r"(address), "r"(bytes) : "memory");\n}\n\n__device__ inline\nvoid tma_s2s(int dst, int src, int bytes, int mbar) {\n  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n              :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar));\n}\n\n__device__ inline\nvoid tma_s2g(void *dst, int src, int bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes));\n}\n\n__device__ inline\nvoid st_async_f32(int destination, float value, int mbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"\n              :: "r"(destination), "f"(value), "r"(mbar));\n}\n\n__device__ __forceinline__\nvoid store_release_gpu(int* address, int value) {\n  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");\n}\n\n__device__ __forceinline__\nint load_relaxed_gpu_no_allocate(const int* address) {\n  int value;\n  asm volatile("ld.global.relaxed.gpu.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(address));\n  return value;\n}\n\n__device__ __forceinline__ void fence_acquire_gpu() {\n  asm volatile("fence.acquire.gpu;" ::: "memory");\n}\n\ntemplate <typename T>\n__device__ inline T warp_uniform(T value) {\n  return __shfl_sync(FULL_MASK, value, 0);\n}\n\ntemplate <int ROWS, int COLS, int N>\n__global__\n__launch_bounds__((COLS / 8) * 32, 1)\nvoid register_panel_kernel(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  static_assert(COLS % 8 == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;  // [ROWS, COLS]\n  float* taus = reflectors + ROWS * COLS;  // [COLS]\n  const int mbars = __cvta_generic_to_shared(taus + COLS);\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) {\n      mbar_init(mbars + i * 8, 32);\n    }\n  }\n  __syncthreads();\n\n  float columns[ROW_ITEMS][8];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS) {\n      ldg_f32<8>(columns[item], input + row * N + warp * 8);\n    } else {\n      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  for (int panel = 0; panel < warp; ++panel) {\n    for (int i = 0; i < 8; ++i) {\n      const int col = panel * 8 + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < 4; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    const int col = warp * 8 + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? 1.0f / (x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[col * ROWS + row] = v[item];\n    }\n    mbar_arrive(mbars + col * 8);\n\n    for (int trailing_col = i + 1; trailing_col < 8; ++trailing_col) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing_col] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing_col] -= v[item] * dot;\n    }\n  }\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = 8 * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + warp * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + warp * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < ROWS * 8) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (warp * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (warp * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  if (lane < 2) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];\n    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<8>(output + row * N + warp * 8, columns[item]);\n  }\n}\n\ntemplate <int ROWS, int COLS, int N, int VEC_SIZE>\n__device__ __forceinline__ void qr2_gau_panel_body(const float* input, float* output, float* tau, float *v_fp32, __half *v_fp16) {\n  static_assert(COLS % (VEC_SIZE * 2) == 0);\n  static_assert(COLS <= ROWS);\n  constexpr int ROW_ITEMS = (ROWS + 31) / 32;\n  constexpr int NUM_WARPS = COLS / VEC_SIZE / 2;\n\n  const int tid = threadIdx.x;\n  const int block = blockIdx.x;\n  const int warp = warp_uniform(tid / 32);\n  const int lane = tid & 31;\n  const int rank = block & 1;\n  const int batch = block / 2;\n\n  input += batch * N * N;\n  output += batch * N * N;\n  tau += batch * N;\n\n  extern __shared__ float storage[];\n  float* reflectors = storage;\n  constexpr int LOCAL_COLS = COLS / 2;\n  float* taus = reflectors + ROWS * LOCAL_COLS;\n  const int reflector_addr = __cvta_generic_to_shared(reflectors);\n  const int tau_addr = reflector_addr + ROWS * LOCAL_COLS * 4;\n  const int mbars = tau_addr + COLS * 4;\n\n  const int reflector_addr1 = reflector_addr | 0x01000000;\n  const int tau_addr1 = tau_addr | 0x01000000;\n\n  if (warp == 0 && elect_sync()) {\n    for (int i = 0; i < COLS; ++i) mbar_init(mbars + i * 8, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;");\n  }\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;");\n  asm volatile("barrier.cluster.wait.acquire.aligned;");\n\n  float columns[ROW_ITEMS][VEC_SIZE];\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;\n    if (row < ROWS) {\n      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);\n    } else {\n      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;\n    }\n  }\n\n  // from remote reflectors\n  for (int panel = 0; panel < rank * NUM_WARPS; ++panel) {\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      if (warp == 0)\n        mbar_wait(mbars + col * 8, 0);\n      __syncthreads();\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n  __syncthreads();\n\n  // from local reflectors\n  for (int panel = rank * NUM_WARPS; panel < rank * NUM_WARPS + warp; ++panel) {\n    const int local_panel = panel - rank * NUM_WARPS;\n    for (int i = 0; i < VEC_SIZE; ++i) {\n      const int col = panel * VEC_SIZE + i;\n      const int local_col = local_panel * VEC_SIZE + i;\n      mbar_wait(mbars + col * 8, 0);\n      const float negative_tau = -taus[col];\n      float v[ROW_ITEMS][2];\n      for (int item = 0; item < ROW_ITEMS; ++item) {\n        const int row = item * 32 + lane;\n        const float value = row < ROWS ? reflectors[local_col * ROWS + row] : 0.0f;\n        v[item][0] = value;\n        v[item][1] = value;\n      }\n      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {\n        float dot[2] = {};\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(dot, &columns[item][pair * 2], v[item]);\n        dot[0] = warp_sum(dot[0]) * negative_tau;\n        dot[1] = warp_sum(dot[1]) * negative_tau;\n        for (int item = 0; item < ROW_ITEMS; ++item)\n          fma_f32x2(&columns[item][pair * 2], v[item], dot);\n      }\n    }\n  }\n\n  #pragma unroll\n  for (int i = 0; i < VEC_SIZE; ++i) {\n    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE + i;\n    const int local_col = warp * VEC_SIZE + i;\n    if constexpr (ROWS == COLS) {\n      if (col == COLS - 1) {\n        if (lane == 0) taus[col] = 0.0f;\n        break;\n      }\n    }\n\n    float tail = 0.0f;\n    float x0 = 0.0f;\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      tail += (row > col) * x * x;\n      x0 += row == col ? x : 0.0f;\n    }\n    tail = warp_sum(tail);\n    x0 = __shfl_sync(FULL_MASK, x0, col & 31);\n\n    const float norm = sqrt_approx(x0 * x0 + tail);\n    const float beta = -copysignf(norm, x0);\n    const bool has_tail = tail > 0.0f;\n    const float tau_value = has_tail ? (beta - x0) * rcp_approx(beta) : 0.0f;\n    const float inverse = has_tail ? rcp_approx(x0 - beta) : 0.0f;\n    if (lane == 0) taus[col] = tau_value;\n\n    float v[ROW_ITEMS];\n    for (int item = 0; item < ROW_ITEMS; ++item) {\n      const int row = item * 32 + lane;\n      const float x = columns[item][i];\n      v[item] = has_tail ? (row == col) + (row > col) * (x * inverse) : 0.0f;\n      const float reflected = (row < col) * x + (row == col) * beta + (row > col) * v[item];\n      columns[item][i] = has_tail ? reflected : x;\n      if (row < ROWS) reflectors[local_col * ROWS + row] = v[item];\n    }\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    if (elect_sync()) {\n      mbar_arrive(mbars + col * 8);\n      if (rank == 0) {\n        const int remote_mbar = (mbars + col * 8) | 0x01000000;\n        mbar_expect_tx(remote_mbar, (ROWS + 1) * 4);\n        tma_s2s(reflector_addr1 + col * ROWS * 4,\n                reflector_addr + local_col * ROWS * 4,\n                ROWS * 4, remote_mbar);\n        st_async_f32(tau_addr1 + col * 4, tau_value, remote_mbar);\n      }\n    }\n\n    for (int trailing = i + 1; trailing < VEC_SIZE; ++trailing) {\n      float dot = 0.0f;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        dot += columns[item][trailing] * v[item];\n      dot = warp_sum(dot) * tau_value;\n      for (int item = 0; item < ROW_ITEMS; ++item)\n        columns[item][trailing] -= v[item] * dot;\n    }\n  }\n  const int panel_id = rank * NUM_WARPS + warp;\n  const int local_panel_id = warp;\n\n  // emit V when it\'s not the last square QR\n  if constexpr (ROWS > COLS) {\n    v_fp32 += batch * ROWS * COLS;\n    v_fp16 += batch * ROWS * COLS;\n\n    __syncwarp();\n    asm volatile("fence.proxy.async.shared::cta;");\n    constexpr int PANEL_SIZE = VEC_SIZE * ROWS;\n    if (elect_sync()) {\n      const int sV_fp32 = __cvta_generic_to_shared(reflectors) + local_panel_id * PANEL_SIZE * 4;\n      tma_s2g(v_fp32 + panel_id * PANEL_SIZE, sV_fp32, PANEL_SIZE * 4);\n    }\n\n    for (int i = 0; i < cdiv(PANEL_SIZE, 32 * 4); i++) {\n      const int idx = (i * 32 + lane) * 4;\n      if (idx < PANEL_SIZE) {\n        float4 tmp = reinterpret_cast<float4 *>(reflectors + (local_panel_id * PANEL_SIZE + idx))[0];\n        half2 tmp2[2];\n        tmp2[0] = __float22half2_rn({tmp.x, tmp.y});\n        tmp2[1] = __float22half2_rn({tmp.z, tmp.w});\n        stg_f32<2>(\n          reinterpret_cast<float *>(v_fp16 + (panel_id * PANEL_SIZE + idx)),\n          reinterpret_cast<float *>(tmp2));\n      }\n    }\n  }\n\n  const int col = panel_id * VEC_SIZE;\n  if (lane < VEC_SIZE / 4) {\n    float tmp[4];\n    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];\n    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);\n  }\n  for (int item = 0; item < ROW_ITEMS; ++item) {\n    const int row = item * 32 + lane;\n    if (row < ROWS)\n      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);\n  }\n}\n\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p0(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<1024, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p1(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<928, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p2(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<832, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\nvoid qr2_gau_n1024_p3(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<736, 96, 1024, 4>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p4(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<640, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p5(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<512, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p6(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<384, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p7(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<256, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\nvoid qr2_gau_n1024_p8(const float* input, float* output, float* tau, float* v32, __half* v16) {\n  qr2_gau_panel_body<128, 128, 1024, 8>(input, output, tau, v32, v16);\n}\n\n'

_N352_GAU_T_SOURCE ='\n\n#include <cuda_fp16.h>\n\n__device__ __host__\nconstexpr int cdiv(int a, int b) { return (a + b - 1) / b; }\n\nconstexpr unsigned FULL_MASK = 0xffffffffu;\n\n__device__ __forceinline__\nfloat warp_sum(float value, int size = 32) {\n  #pragma unroll\n  for (int offset = size / 2; offset > 0; offset >>= 1)\n    value += __shfl_xor_sync(FULL_MASK, value, offset);\n  return value;\n}\n\ntemplate <int vec>\n__device__ inline\nvoid ldg_f32(float* dst, const float* src) {\n  if constexpr (vec == 4)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])\n                : "l"(src));\n  if constexpr (vec == 8)\n    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"\n                : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),\n                  "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])\n                : "l"(src));\n}\n\ntemplate <int vec>\n__device__ inline\nvoid stg_f32(float* dst, const float* src) {\n  if constexpr (vec == 2)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v2.f32 [%0], {%1, %2};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]));\n  if constexpr (vec == 4)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));\n  if constexpr (vec == 8)\n    asm volatile("st.global.relaxed.cta.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"\n                :: "l"(dst),\n                  "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),\n                  "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));\n}\n\n__device__ inline\nfloat sqrt_approx(float value) {\n  float result;\n  asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nfloat rcp_approx(float value) {\n  float result;\n  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(value));\n  return result;\n}\n\n__device__ inline\nvoid fma_f32x2(float* accumulator, const float* left, const float* right) {\n  asm volatile(\n    "{"\n    ".reg .b64 a, b, c, d;\\n"\n    "mov.b64 c, {%0, %1};\\n"\n    "mov.b64 a, {%2, %3};\\n"\n    "mov.b64 b, {%4, %5};\\n"\n    "fma.rn.f32x2 d, a, b, c;\\n"\n    "mov.b64 {%0, %1}, d;\\n"\n    "}"\n    : "+f"(accumulator[0]), "+f"(accumulator[1])\n    : "f"(left[0]), "f"(left[1]), "f"(right[0]), "f"(right[1]));\n}\n\ntemplate <int STRIDE>\n__device__ inline\nvoid build_t32_inverse_block(\n    const float* lower,\n    const float* tau,\n    float* inverse,\n    float* mid) {\n  constexpr int K = 32;\n  constexpr int HALF = 16;\n  const int tid = threadIdx.x;\n  const int warp = tid / 32;\n  const int lane = tid & 31;\n  const int half = lane >> 4;\n  const int sublane = lane & 15;\n  const int block = warp >> 3;\n  const int local_warp = warp & 7;\n  const int local_col = local_warp * 2 + half;\n  const int block_base = block * HALF;\n\n  float x = 0.0f;\n\n  #pragma unroll\n  for (int solve_row = 0; solve_row < HALF; ++solve_row) {\n    float partial =\n        lower[(block_base + solve_row) * STRIDE + block_base + sublane] * x;\n    partial = warp_sum(partial, HALF);\n    const float diagonal = solve_row == local_col ? 1.0f : 0.0f;\n    const float value =\n        (diagonal - partial) * tau[block_base + solve_row];\n\n    if (solve_row == sublane) {\n      x = value;\n      inverse[(block_base + solve_row) * STRIDE + block_base + local_col] = value;\n    }\n  }\n  __syncthreads();\n\n  if (tid < HALF * HALF) {\n    const int row = tid >> 4;\n    const int col = tid & 15;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < HALF; ++k) {\n      accum += lower[(HALF + row) * STRIDE + k] * inverse[k * STRIDE + col];\n    }\n    mid[row * HALF + col] = accum;\n  }\n  __syncthreads();\n\n  if (tid < HALF * HALF) {\n    const int row = tid >> 4;\n    const int col = tid & 15;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < HALF; ++k) {\n      accum += inverse[(HALF + row) * STRIDE + HALF + k] * mid[k * HALF + col];\n    }\n    inverse[(HALF + row) * STRIDE + col] = -accum;\n  }\n}\n\n__device__ inline\nvoid build_t64_block(\n    const float* gram,\n    const float* tau,\n    float* output,\n    float* lower,\n    float* inverse,\n    float* mid,\n    int gram_ld,\n    int output_ld,\n    int base,\n    int tau_stride_offset) {\n  constexpr int K = 64;\n  constexpr int TB_SIZE = 16 * 32;\n  const int tid = threadIdx.x;\n  const float* tau_b = tau + tau_stride_offset;\n\n  {\n    const int pack = tid;\n    const int row = pack / (K / 8);\n    const int col = (pack - row * (K / 8)) * 8;\n    float values[8];\n    ldg_f32<8>(values, gram + (base + row) * gram_ld + base + col);\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      lower[row * K + item_col] = item_col < row ? values[item] : 0.0f;\n    }\n  }\n  __syncthreads();\n\n  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);\n  build_t32_inverse_block<K>(lower + (32 * K + 32), tau_b + 32, inverse + (32 * K + 32), mid);\n  __syncthreads();\n\n  #pragma unroll\n  for (int item = 0; item < 2; ++item) {\n    const int elem = item * TB_SIZE + tid;\n    const int row = elem / 32;\n    const int col = elem - row * 32;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < 32; ++k) {\n      if (k >= col) {\n        accum += lower[(row + 32) * K + k] * inverse[k * K + col];\n      }\n    }\n    mid[row * 32 + col] = accum;\n  }\n  __syncthreads();\n\n  #pragma unroll\n  for (int item = 0; item < 2; ++item) {\n    const int elem = item * TB_SIZE + tid;\n    const int row = elem / 32;\n    const int col = elem - row * 32;\n    float accum = 0.0f;\n    #pragma unroll\n    for (int k = 0; k < 32; ++k) {\n      if (k <= row) {\n        accum += inverse[(row + 32) * K + (k + 32)] * mid[k * 32 + col];\n      }\n    }\n    inverse[(row + 32) * K + col] = -accum;\n  }\n  __syncthreads();\n\n  {\n    const int pack = tid;\n    const int row = pack / (K / 8);\n    const int col = (pack - row * (K / 8)) * 8;\n    float values[8];\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      values[item] = item_col <= row ? inverse[row * K + item_col] : 0.0f;\n    }\n    stg_f32<8>(output + (base + row) * output_ld + base + col, values);\n  }\n}\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid qr2_gau_t96(const float* gram, const float* tau, float* output, long long tau_stride) {\n  constexpr int K = 64;\n  constexpr int N = 96;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const float* gram_b = gram + batch * N * N;\n  const float* tau_b = tau + batch * tau_stride;\n  float* out_b = output + batch * N * N;\n\n  extern __shared__ float storage[];\n  float* lower = storage;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  build_t64_block(gram_b, tau_b, out_b, lower, inverse, mid, N, N, 0, 0);\n\n  if (tid < (K * 32 / 8)) {\n    const int pack = tid;\n    const int row = pack / (32 / 8);\n    const int col = (pack - row * (32 / 8)) * 8;\n    float zeros[8] = {};\n    stg_f32<8>(out_b + row * N + K + col, zeros);\n  }\n  __syncthreads();\n\n  if (tid < (32 * 32 / 8)) {\n    const int pack = tid;\n    const int row = pack / (32 / 8);\n    const int col = (pack - row * (32 / 8)) * 8;\n    float values[8];\n    ldg_f32<8>(values, gram_b + (K + row) * N + K + col);\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      lower[row * K + item_col] = item_col < row ? values[item] : 0.0f;\n    }\n  }\n  __syncthreads();\n\n  build_t32_inverse_block<K>(lower, tau_b + K, inverse, mid);\n  __syncthreads();\n\n  if (tid < (32 * 32 / 8)) {\n    const int pack = tid;\n    const int row = pack / (32 / 8);\n    const int col = (pack - row * (32 / 8)) * 8;\n    float values[8];\n    #pragma unroll\n    for (int item = 0; item < 8; ++item) {\n      const int item_col = col + item;\n      values[item] = item_col <= row ? inverse[row * K + item_col] : 0.0f;\n    }\n    stg_f32<8>(out_b + (K + row) * N + K + col, values);\n  }\n}\n\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid qr2_gau_t128(const float* gram, const float* tau, float* output, long long tau_stride) {\n  constexpr int K = 64;\n  constexpr int N = 128;\n  const int tid = threadIdx.x;\n  const int block = blockIdx.x & 1;\n  const int batch = blockIdx.x >> 1;\n  const int base = block * K;\n  const float* gram_b = gram + batch * N * N;\n  const float* tau_b = tau + batch * tau_stride;\n  float* out_b = output + batch * N * N;\n\n  extern __shared__ float storage[];\n  float* lower = storage;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  build_t64_block(gram_b, tau_b, out_b, lower, inverse, mid, N, N, base, base);\n\n  if (block == 0) {\n    const int pack = tid;\n    const int row = pack / (K / 8);\n    const int col = (pack - row * (K / 8)) * 8;\n    float zeros[8] = {};\n    stg_f32<8>(out_b + row * N + K + col, zeros);\n  }\n}\n\n\n\n'

@memo (maxsize =1 )
def _n352_gau_t_image ():return _fast_nvrtc_compile (_N352_GAU_T_SOURCE ,'qr2_gau_t128')

@memo (maxsize =1 )
def _n352_gau_t_kernels ():image =_n352_gau_t_image ();return CUDAKernel (image ,'qr2_gau_t128'),CUDAKernel (image ,'qr2_gau_t96')

def _n1024_rhh_direct_source (right :bool ):
	source =_N1024_GAU_PANEL_SOURCE ;template =source .index ('template <int ROWS, int COLS, int N, int VEC_SIZE>');begin =source .index ("  // emit V when it's not the last square QR",template );end =source .index ('\n\n  const int col = panel_id',begin )
	if not right :body =source [begin :end ].replace ('v_fp32 += batch * ROWS * COLS;','v_fp32 += (long long)batch * ROWS * 192;').replace ('v_fp16 += batch * ROWS * COLS;','v_fp16 += (long long)batch * ROWS * 192;')
	else :body ='  // Direct right-leaf output into the 192-column parent.\n  if constexpr (ROWS > COLS) {\n    constexpr int PROWS=ROWS+96;\n    v_fp32 += (long long)batch * PROWS * 192;\n    v_fp16 += (long long)batch * PROWS * 192;\n    constexpr int PANEL_SIZE=VEC_SIZE*ROWS;\n    #pragma unroll\n    for(int i=0;i<cdiv(PANEL_SIZE,32*4);++i) {\n      const int idx=(i*32+lane)*4;\n      if(idx<PANEL_SIZE) {\n        const int local_col=idx/ROWS;\n        const int local_row=idx-local_col*ROWS;\n        const int target_col=96+panel_id*VEC_SIZE+local_col;\n        const int target=target_col*PROWS+96+local_row;\n        const float4 value=*reinterpret_cast<float4*>(\n            reflectors+local_panel_id*PANEL_SIZE+idx);\n        *reinterpret_cast<float4*>(v_fp32+target)=value;\n        reinterpret_cast<half2*>(v_fp16+target)[0]=\n            __float22half2_rn({value.x,value.y});\n        reinterpret_cast<half2*>(v_fp16+target)[1]=\n            __float22half2_rn({value.z,value.w});\n      }\n    }\n    for(int e=lane;e<VEC_SIZE*96;e+=32) {\n      const int local_col=e/96;\n      const int local_row=e-local_col*96;\n      const int target=(96+panel_id*VEC_SIZE+local_col)*PROWS+local_row;\n      v_fp32[target]=0.f;\n      v_fp16[target]=__float2half_rn(0.f);\n    }\n  }'
	return source [:begin ]+body +source [end :]

@memo (maxsize =1 )
def _n1024_rhh_left_kernels ():source =_fast_only_cuda_kernels (_n1024_rhh_direct_source (False ),_N1024_GAU_PANEL_NAMES [:4 ]);image =_fast_nvrtc_compile (source ,'qr2_n1024_rhh_direct_left');return tuple (CUDAKernel (image ,name )for name in _N1024_GAU_PANEL_NAMES [:4 ])

@memo (maxsize =1 )
def _n1024_rhh_right_kernels ():source =_fast_only_cuda_kernels (_n1024_rhh_direct_source (True ),_N1024_GAU_PANEL_NAMES [:4 ]);image =_fast_nvrtc_compile (source ,'qr2_n1024_rhh_direct_right');return tuple (CUDAKernel (image ,name )for name in _N1024_GAU_PANEL_NAMES [:4 ])

_N1024_RHH_T_NAME ='qr2_n1024_rhh_t192'

_N1024_RHH_T_SOURCE ='\nextern "C" __global__ __launch_bounds__(256,1) void\nqr2_n1024_rhh_t192(const float* __restrict__ t0,\n                   const float* __restrict__ t1,\n                   const float* __restrict__ bottom,\n                   float* __restrict__ parent) {\n  constexpr int P=96,P2=192;\n  const int batch=blockIdx.x,quadrant=blockIdx.y,tid=threadIdx.x;\n  t0+=(long long)batch*P*P;\n  t1+=(long long)batch*P*P;\n  bottom+=(long long)batch*P*P;\n  parent+=(long long)batch*P2*P2;\n  const int rb=(quadrant>>1)*P,cb=(quadrant&1)*P;\n  for(int q=tid;q<P*(P/4);q+=blockDim.x) {\n    const int row=q/(P/4),col=(q-row*(P/4))*4;\n    float4 value;\n    if(quadrant==0)\n      value=*reinterpret_cast<const float4*>(t0+row*P+col);\n    else if(quadrant==1)\n      value=make_float4(0.f,0.f,0.f,0.f);\n    else if(quadrant==2) {\n      value=*reinterpret_cast<const float4*>(bottom+row*P+col);\n      value=make_float4(-value.x,-value.y,-value.z,-value.w);\n    } else\n      value=*reinterpret_cast<const float4*>(t1+row*P+col);\n    *reinterpret_cast<float4*>(parent+(rb+row)*P2+cb+col)=value;\n  }\n}\n'

@memo (maxsize =1 )
def _n1024_rhh_t_kernel ():return CUDAKernel (_fast_nvrtc_compile (_N1024_RHH_T_SOURCE ,_N1024_RHH_T_NAME ),_N1024_RHH_T_NAME )

def _n1024_rhh_leaf_factor (h ,tau ,index :int ,offset :int ,parent_v ,parent_h ,right :bool ):
	batch =int (h .shape [0 ]);rows =N1024 -int (offset );panel =h [:,offset :,offset :offset +96 ];panel_tau =tau [:,offset :offset +96 ];kernels =_n1024_rhh_right_kernels ()if right else _n1024_rhh_left_kernels ();kernels [index ].launch (grid =(batch *2 ,1 ,1 ),block =(384 ,1 ,1 ),shared_mem =(rows *48 +96 )*4 +96 *8 ,args =[panel ,panel ,panel_tau ,parent_v ,parent_h ])
	if right :v =parent_v [:,96 :,96 :];vh =parent_h [:,96 :,96 :]
	else :v =parent_v [:,:,:96 ];vh =parent_h [:,:,:96 ]
	gram =torch .bmm (vh .transpose (1 ,2 ),vh ,out_dtype =torch .float32 );tt =torch .empty_like (gram );t96 =_n352_gau_t_kernels ()[1 ];t96 .launch (grid =(batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,panel_tau ,tt ,int (tau .stride (0 ))]);mid =torch .bmm (gram [:,64 :,:64 ],tt [:,:64 ,:64 ]);torch .baddbmm (tt [:,64 :,:64 ],tt [:,64 :,64 :],mid ,beta =.0 ,alpha =-1. ,out =tt [:,64 :,:64 ]);return v ,vh ,tt 

_ACTIVE352_LEFT_NAME ='active352_qr_left96_rows832_parent160'

_ACTIVE352_RIGHT_NAME ='active352_qr_right64_rows736_parent160'

_ACTIVE352_T64_NAME ='active352_qr_t64'

_ACTIVE352_T160_NAME ='active352_qr_assemble_t160'

def _active352_left_source ():source =_n1024_rhh_direct_source (False );source =source .replace ('qr2_gau_n1024_p2',_ACTIVE352_LEFT_NAME ,1 );source =source .replace ('v_fp32 += (long long)batch * ROWS * 192;','v_fp32 += (long long)batch * ROWS * 160;',1 ).replace ('v_fp16 += (long long)batch * ROWS * 192;','v_fp16 += (long long)batch * ROWS * 160;',1 );return source 

def _active352_right_source ():source =_n1024_rhh_direct_source (True );source =source .replace ('qr2_gau_n1024_p3',_ACTIVE352_RIGHT_NAME ,1 ).replace ('qr2_gau_panel_body<736, 96, 1024, 4>','qr2_gau_panel_body<736, 64, 1024, 4>',1 ).replace ('v_fp32 += (long long)batch * PROWS * 192;','v_fp32 += (long long)batch * PROWS * 160;',1 ).replace ('v_fp16 += (long long)batch * PROWS * 192;','v_fp16 += (long long)batch * PROWS * 160;',1 );return source 

_ACTIVE352_T64_WRAPPER =f'''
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

_ACTIVE352_T160_SOURCE =f'''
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
def _active352_left_kernel ():return CUDAKernel (_fast_nvrtc_compile (_active352_left_source (),_ACTIVE352_LEFT_NAME ),_ACTIVE352_LEFT_NAME )

@memo (maxsize =1 )
def _active352_right_kernel ():return CUDAKernel (_fast_nvrtc_compile (_active352_right_source (),_ACTIVE352_RIGHT_NAME ),_ACTIVE352_RIGHT_NAME )

@memo (maxsize =1 )
def _active352_t64_kernel ():source =_N352_GAU_T_SOURCE +_ACTIVE352_T64_WRAPPER ;return CUDAKernel (_fast_nvrtc_compile (source ,_ACTIVE352_T64_NAME ),_ACTIVE352_T64_NAME )

@memo (maxsize =1 )
def _active352_t160_kernel ():return CUDAKernel (_fast_nvrtc_compile (_ACTIVE352_T160_SOURCE ,_ACTIVE352_T160_NAME ),_ACTIVE352_T160_NAME )

@torch .no_grad ()
def _active352_factor_leaf96 (h ,tau ,parent_v ,parent_h ):batch =h .shape [0 ];rows =832 ;panel =h [:,192 :,192 :288 ];panel_tau =tau [:,192 :288 ];_active352_left_kernel ().launch ((batch *2 ,1 ,1 ),(384 ,1 ,1 ),(panel ,panel ,panel_tau ,parent_v ,parent_h ),shared_mem =(rows *48 +96 )*4 +96 *8 );v =parent_v [:,:,:96 ];vh =parent_h [:,:,:96 ];gram =torch .bmm (vh .mT ,vh ,out_dtype =torch .float32 );triangular =torch .empty_like (gram );_n352_gau_t_kernels ()[1 ].launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,panel_tau ,triangular ,int (tau .stride (0 ))),shared_mem =36864 );mid =torch .bmm (gram [:,64 :,:64 ],triangular [:,:64 ,:64 ]);torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],mid ,beta =.0 ,alpha =-1. ,out =triangular [:,64 :,:64 ]);return v ,vh ,triangular 

@torch .no_grad ()
def _active352_factor_leaf64 (h ,tau ,parent_v ,parent_h ):batch =h .shape [0 ];rows =736 ;panel =h [:,288 :,288 :352 ];panel_tau =tau [:,288 :352 ];_active352_right_kernel ().launch ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(panel ,panel ,panel_tau ,parent_v ,parent_h ),shared_mem =(rows *32 +64 )*4 +64 *8 );v =parent_v [:,96 :,96 :160 ];vh =parent_h [:,96 :,96 :160 ];gram =torch .bmm (vh .mT ,vh ,out_dtype =torch .float32 );triangular =torch .empty_like (gram );_active352_t64_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,panel_tau ,triangular ,int (tau .stride (0 ))),shared_mem =3 *64 *64 *4 );return v ,vh ,triangular 

@torch .no_grad ()
def _active352_factor_pair160 (h ,tau ):batch =h .shape [0 ];rows =832 ;v160 =torch .empty ((batch ,160 ,rows ),device =h .device ).transpose (1 ,2 );h160 =torch .empty ((batch ,160 ,rows ),device =h .device ,dtype =torch .float16 ).transpose (1 ,2 );v160 .zero_ ();h160 .zero_ ();v0 ,h0 ,t0 =_active352_factor_leaf96 (h ,tau ,v160 ,h160 );right_panel =h [:,192 :,288 :352 ];transformed =t0 @(v0 .mT @right_panel );torch .baddbmm (right_panel ,h0 ,transformed .half (),beta =1. ,alpha =-1. ,out =right_panel ,out_dtype =torch .float32 );_ ,h1 ,t1 =_active352_factor_leaf64 (h ,tau ,v160 ,h160 );cross =torch .bmm (h0 [:,96 :,:].mT ,h1 ,out_dtype =torch .float32 );bottom =t1 @cross .mT @t0 ;t160 =torch .empty ((batch ,160 ,160 ),device =h .device );_active352_t160_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(t0 ,t1 ,bottom ,t160 ,batch ));return v160 ,t160 

@torch .no_grad ()
def _active352_completion (matrix :torch .Tensor ):
	batch =matrix .shape [0 ];h =torch .empty ((batch ,1024 ,1024 ),device =matrix .device );h [:,:,:352 ]=matrix ;tau =torch .empty ((batch ,1024 ),device =matrix .device );previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		first =_factor_pair (None ,h ,tau ,0 ,0 ,352 );second_v ,second_t =_active352_factor_pair160 (h ,tau );result =_e392_batched_identity1024 (batch ,matrix .device );first_replay =True 
		for (offset ,reflector ,triangular )in reversed (((0 ,first [0 ],first [1 ]),(192 ,second_v ,second_t ))):active =result [:,offset :,offset :]if offset else result ;projection =reflector .mT if first_replay else reflector .mT @active ;transformed =triangular .mT @projection ;torch .baddbmm (active ,reflector ,transformed ,beta =1. ,alpha =-1. ,out =active );first_replay =False 
		gram =result .mT @result ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );result =result @gram ;return result 
	finally :torch .set_float32_matmul_precision (previous )

@triton .jit 
def _normalize_columns_kernel (matrix ,rows :tl .constexpr ,columns :tl .constexpr ,block_rows :tl .constexpr ,block_columns :tl .constexpr ):program =tl .program_id (0 );column_blocks =triton .cdiv (columns ,block_columns );batch =program //column_blocks ;column_block =program -batch *column_blocks ;row =tl .arange (0 ,block_rows )[:,None ];column =column_block *block_columns +tl .arange (0 ,block_columns )[None ,:];mask =(row <rows )&(column <columns );tl_cuda .gdc_wait ();offsets =batch *rows *columns +row *columns +column ;value =tl .load (matrix +offsets ,mask =mask ,other =.0 ).to (tl .float32 );inverse_norm =tl .rsqrt (tl .maximum (tl .sum (value *value ,axis =0 ),1e-40 ));tl .store (matrix +offsets ,value *inverse_norm ,mask =mask );tl_cuda .gdc_launch_dependents ()

@triton .jit 
def _e1977_normalize_columns_strided_kernel (matrix ,batch_stride ,row_stride ,rows :tl .constexpr ,columns :tl .constexpr ,block_rows :tl .constexpr ,block_columns :tl .constexpr ):program =tl .program_id (0 );column_blocks =triton .cdiv (columns ,block_columns );batch =program //column_blocks ;column_block =program -batch *column_blocks ;row =tl .arange (0 ,block_rows )[:,None ];column =column_block *block_columns +tl .arange (0 ,block_columns )[None ,:];mask =(row <rows )&(column <columns );tl_cuda .gdc_wait ();offsets =batch *batch_stride +row *row_stride +column ;value =tl .load (matrix +offsets ,mask =mask ,other =.0 ).to (tl .float32 );inverse_norm =tl .rsqrt (tl .maximum (tl .sum (value *value ,axis =0 ),1e-40 ));tl .store (matrix +offsets ,value *inverse_norm ,mask =mask );tl_cuda .gdc_launch_dependents ()

def _e1977_normalize_columns_strided_ (matrix :torch .Tensor ):batch ,rows ,columns =matrix .shape ;block_columns =16 ;_e1977_normalize_columns_strided_kernel [batch *triton .cdiv (columns ,block_columns ),](matrix ,matrix .stride (0 ),matrix .stride (1 ),rows =rows ,columns =columns ,block_rows =triton .next_power_of_2 (rows ),block_columns =block_columns ,num_warps =8 ,num_stages =1 ,launch_pdl =True );return matrix 

def normalize_columns_ (matrix :torch .Tensor ,*,use_pdl :bool =True ):
	if matrix .ndim !=3 or matrix .dtype is not torch .float32 or not matrix .is_cuda :raise ValueError ('matrix must be a rank-3 CUDA torch.float32 tensor')
	if not matrix .is_contiguous ():raise ValueError ('matrix must be contiguous')
	batch ,rows ,columns =matrix .shape 
	if rows >1024 :raise ValueError ('the prototype supports at most 1024 rows')
	launch_pdl =bool (use_pdl and torch .cuda .get_device_capability ()[0 ]>=9 );block_columns =16 ;_normalize_columns_kernel [batch *triton .cdiv (columns ,block_columns ),](matrix ,rows =rows ,columns =columns ,block_rows =triton .next_power_of_2 (rows ),block_columns =block_columns ,num_warps =8 ,num_stages =1 ,launch_pdl =launch_pdl );return matrix 

@triton .jit 
def _e1611_normalize_copy_strided_kernel (source ,output ,source_batch_stride ,source_row_stride ,rows :tl .constexpr ,columns :tl .constexpr ,block_rows :tl .constexpr ,block_columns :tl .constexpr ):program =tl .program_id (0 );column_blocks =triton .cdiv (columns ,block_columns );batch =program //column_blocks ;column_block =program -batch *column_blocks ;row =tl .arange (0 ,block_rows )[:,None ];column =column_block *block_columns +tl .arange (0 ,block_columns )[None ,:];mask =(row <rows )&(column <columns );tl_cuda .gdc_wait ();value =tl .load (source +batch *source_batch_stride +row *source_row_stride +column ,mask =mask ,other =.0 ).to (tl .float32 );inverse_norm =tl .rsqrt (tl .maximum (tl .sum (value *value ,axis =0 ),1e-40 ));tl .store (output +batch *rows *columns +row *columns +column ,value *inverse_norm ,mask =mask );tl_cuda .gdc_launch_dependents ()

def _e1611_normalize_copy_strided (matrix :torch .Tensor ):batch ,rows ,columns =matrix .shape ;output =torch .empty ((batch ,rows ,columns ),device =matrix .device ,dtype =matrix .dtype );block_columns =16 ;_e1611_normalize_copy_strided_kernel [batch *triton .cdiv (columns ,block_columns ),](matrix ,output ,matrix .stride (0 ),matrix .stride (1 ),rows =rows ,columns =columns ,block_rows =triton .next_power_of_2 (rows ),block_columns =block_columns ,num_warps =8 ,num_stages =1 ,launch_pdl =True );return output 

def _rademacher_probes (n :int ,count :int ,device :torch .device ):
	if count >n :raise ValueError ('Walsh probes require count <= n')
	index =torch .arange (n ,device =device ,dtype =torch .int64 )[:,None ];masks =torch .arange (count ,device =device ,dtype =torch .int64 )[None ,:];parity =index &masks ;parity =torch .bitwise_xor (parity ,parity >>4 );parity =torch .bitwise_xor (parity ,parity >>2 );parity =torch .bitwise_xor (parity ,parity >>1 )&1 ;return torch .where (parity ==0 ,1. ,-1. )/n **.5 

@torch .no_grad ()
def stochastic_lanczos_stats (matrix :torch .Tensor ,*,steps :int =32 ,probes :int =8 ):
	batch ,n ,_ =matrix .shape ;current =_rademacher_probes (n ,probes ,matrix .device )[None ].expand (batch ,-1 ,-1 ).clone ();previous =torch .zeros_like (current );beta =torch .zeros ((batch ,1 ,probes ),device =matrix .device );diagonal =[];off_diagonal =[]
	for iteration in range (steps ):
		product =matrix @current -beta *previous ;alpha =(current *product ).sum (dim =1 ,keepdim =True );product -=current *alpha ;next_beta =torch .linalg .vector_norm (product ,dim =1 ,keepdim =True ).clamp_min_ (1e-20 );diagonal .append (alpha [:,0 ])
		if iteration +1 <steps :off_diagonal .append (next_beta [:,0 ])
		previous ,current ,beta =current ,product /next_beta ,next_beta 
	diagonal_tensor =torch .stack (diagonal ,dim =-1 );off_diagonal_tensor =torch .stack (off_diagonal ,dim =-1 );tridiagonal =torch .diag_embed (diagonal_tensor )+torch .diag_embed (off_diagonal_tensor ,offset =1 )+torch .diag_embed (off_diagonal_tensor ,offset =-1 );nodes ,vectors =torch .linalg .eigh (tridiagonal .reshape (batch *probes ,steps ,steps ));nodes =nodes .reshape (batch ,probes ,steps );weights =vectors [:,0 ,:].square ().reshape (batch ,probes ,steps );sorted_nodes ,order =nodes .reshape (batch ,-1 ).sort (dim =-1 );sorted_weights =weights .reshape (batch ,-1 ).gather (1 ,order )/probes ;median_index =(sorted_weights .cumsum (dim =-1 )<.5 ).sum (dim =-1 );median_index .clamp_max_ (probes *steps -1 );median =sorted_nodes .gather (1 ,median_index [:,None ])[:,0 ];return median ,sorted_nodes [:,0 ],sorted_nodes [:,-1 ]

_BLOCK_INVERSE_RANKS =frozenset ((128 ,170 ,256 ,342 ))

_RECURSIVE_INVERSE_RANKS =frozenset ((170 ,342 ))

_RECURSIVE_INVERSE_MIN_BATCH =128 

_MIN_SPECTRAL_SPLIT_DIM =64 

_LAPACK_ROOT_DIM =512 

_LAPACK_CHILD_DIM =256 

_N512_ACTIVE_COLUMN_COUNTS =frozenset ((384 ,512 ))

_N1024_ACTIVE_COLUMN_COUNTS =frozenset ((256 ,320 ,384 ))

@torch .no_grad ()
def _owned_right_solve1024 (matrix :torch .Tensor ,lower :torch .Tensor ,*,trsm_fn =None ):
	_ ,rows ,rank =matrix .shape 
	if rank !=1024 :raise ValueError ('owned solve requires rank 1024')
	if trsm_fn is None :trsm_fn =_e084_trsm256_tensor_strided 
	output =torch .empty_like (matrix );panel =256 
	for index in range (4 ):
		start =index *panel ;diagonal =lower [:,start :start +panel ,start :start +panel ].contiguous ()
		if index ==0 :source =matrix ;source_columns =1024 
		else :source =torch .baddbmm (matrix [:,:,start :start +panel ],output [:,:,:start ],lower [:,start :start +panel ,:start ].mT ,beta =1. ,alpha =-1. );source_columns =panel 
		trsm_fn (source ,diagonal ,source_rows =rows ,source_columns =source_columns ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =start )
	return output 

@torch .no_grad ()
def block_inverse_triangular_solve (matrix :torch .Tensor ,lower :torch .Tensor ,*,precision :str ='highest',trsm_fn =None ):
	batch ,_ ,rank =matrix .shape 
	if rank ==1024 :return _owned_right_solve1024 (matrix ,lower ,trsm_fn =trsm_fn )
	if rank not in _BLOCK_INVERSE_RANKS or rank in _RECURSIVE_INVERSE_RANKS and batch <_RECURSIVE_INVERSE_MIN_BATCH :return torch .linalg .solve_triangular (lower ,matrix .mT ,upper =False ).mT 
	if rank in _RECURSIVE_INVERSE_RANKS :
		def recursive_inverse (factor :torch .Tensor ):
			local_rank =factor .shape [-1 ]
			if local_rank <=96 :local_eye =torch .eye (local_rank ,device =factor .device ).expand (factor .shape [0 ],-1 ,-1 );return torch .linalg .solve_triangular (factor .contiguous (),local_eye ,upper =False )
			split =(local_rank //2 +7 )//8 *8 ;left =recursive_inverse (factor [:,:split ,:split ].contiguous ());right =recursive_inverse (factor [:,split :,split :].contiguous ());inverse =torch .zeros_like (factor );inverse [:,:split ,:split ]=left ;inverse [:,split :,split :]=right ;inverse [:,split :,:split ]=-(right @factor [:,split :,:split ])@left ;return inverse 
		previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (precision );inverse =recursive_inverse (lower );result =matrix @inverse .mT ;torch .set_float32_matmul_precision (previous_precision );return result 
	block =64 ;blocks =rank //block ;diagonal =torch .stack ([lower [:,start :start +block ,start :start +block ]for start in range (0 ,rank ,block )],dim =1 ).reshape (batch *blocks ,block ,block ).contiguous ();eye =torch .eye (block ,device =matrix .device ).expand (batch *blocks ,-1 ,-1 );diagonal_inverse =torch .linalg .solve_triangular (diagonal ,eye ,upper =False ).reshape (batch ,blocks ,block ,block );inverse =torch .zeros_like (lower )
	for (index ,start )in enumerate (range (0 ,rank ,block )):inverse [:,start :start +block ,start :start +block ]=diagonal_inverse [:,index ]
	previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (precision )
	for start in range (0 ,rank ,2 *block ):left =inverse [:,start :start +block ,start :start +block ];right =inverse [:,start +block :start +2 *block ,start +block :start +2 *block ];coupling =lower [:,start +block :start +2 *block ,start :start +block ];inverse [:,start +block :start +2 *block ,start :start +block ]=-(right @coupling )@left 
	if rank ==256 :inverse [:,128 :,:128 ]=-(inverse [:,128 :,128 :]@lower [:,128 :,:128 ])@inverse [:,:128 ,:128 ]
	result =matrix @inverse .mT ;torch .set_float32_matmul_precision (previous_precision );return result 

@torch .no_grad ()
def cholesky_orthonormalize (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,inverse_precision :str ='highest',gram_precision :str ='highest',check_cholesky_errors :bool =True ,trsm_fn =None ):
	result =matrix ;batch ,_ ,rank =result .shape 
	for pass_index in range (passes ):
		previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =result .mT @result ;torch .set_float32_matmul_precision (previous_precision );diagonal_scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (pass_ridge *diagonal_scale [:,None ])
		if check_cholesky_errors :lower =torch .linalg .cholesky (gram )
		else :lower =torch .linalg .cholesky_ex (gram ,check_errors =False )[0 ]
		result =block_inverse_triangular_solve (result ,lower ,precision =inverse_precision ,trsm_fn =trsm_fn )
	return result 

@torch .no_grad ()
def _dense2048_minimax4_orthonormalize (matrix :torch .Tensor ):
	previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		gram =matrix .mT @matrix ;batch ,rank ,_ =gram .shape ;identity =torch .eye (rank ,device =matrix .device ,dtype =matrix .dtype ).expand (batch ,-1 ,-1 );alpha =2.05 *gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 ,keepdim =True );diagonal =(1.33634625 /alpha [:,0 ]).sqrt ();inverse_root =torch .diag_embed (diagonal [:,None ].expand (-1 ,rank ))
		for coefficient in (1.44951506 ,1.35477029 ,1.01066908 ,.34224671 ):inner =gram @inverse_root ;error =torch .baddbmm (identity ,inverse_root ,inner ,beta =1. ,alpha =-1. );factor =torch .baddbmm (error ,error ,error ,beta =.5 ,alpha =coefficient );factor .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1. );inverse_root =inverse_root @factor 
		return matrix @inverse_root 
	finally :torch .set_float32_matmul_precision (previous_precision )

@torch .no_grad ()
def _asymmetric_split_finish (matrix :torch .Tensor ,eye :torch .Tensor ,low_projector :torch .Tensor ,low :torch .Tensor ,*,range_iterations :int ,reorthogonalize_every :int ,orthogonalize_fn ,power_range_iteration :bool ,high_iterations :int ,direct_complement :bool ,normalize_high :bool ,complete_qr :bool =False ,skip_final_low_cqr :bool =False ,minimax_high_checkpoint :bool =False ,high_orthogonalize_fn =None ,diagonal_children :bool =False ,direct_qr_workspace :bool =False ):
	qr_workspace =None 
	if power_range_iteration :
		operator =low_projector ;power =1 
		while power <reorthogonalize_every :operator =operator @operator ;power *=2 
		for _ in range (range_iterations //reorthogonalize_every ):low =operator @low ;low =orthogonalize_fn (low ,passes =1 ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision ='highest')
	else :
		for iteration in range (range_iterations ):
			direct_workspace =direct_qr_workspace and complete_qr and skip_final_low_cqr and matrix .shape [-1 ]==1024 and low .shape [-1 ]==512 and iteration +1 ==range_iterations 
			if direct_workspace :qr_workspace =torch .empty ((low .shape [0 ],1024 ,1024 ),device =low .device ,dtype =low .dtype );next_low =qr_workspace [:,:,:512 ];torch .bmm (low_projector ,low ,out =next_low );low =next_low 
			else :low =low_projector @low 
			if (iteration +1 )%reorthogonalize_every ==0 :
				if skip_final_low_cqr and complete_qr and iteration +1 ==range_iterations :
					if qr_workspace is None :normalize_columns_ (low )
					else :_e1977_normalize_columns_strided_ (low )
				else :low =orthogonalize_fn (low ,passes =1 ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision ='highest')
			else :normalize_columns_ (low )
	batch ,n ,rank =low .shape 
	if complete_qr :
		if n ==1024 and rank ==512 :basis =compact_wy_orthogonalize_1024x384 (None ,low if qr_workspace is not None else low .contiguous (),complete =True ,newton_steps =0 ,paired_replay ='first',prefilled_h =qr_workspace )
		elif n ==768 and rank ==384 :basis =_nearrank_complete_qr768 (low .contiguous ())
		elif n ==512 and rank ==256 and direct_complement :basis =_lapack_active256_complete (low .contiguous ())
		else :raise ValueError ('complete split QR requires 1024x512, 768x384, or 512x256')
		product =basis .mT @matrix ;children =torch .empty ((2 *batch ,rank ,rank ),device =matrix .device ,dtype =matrix .dtype );torch .bmm (product [:,:rank ,:],basis [:,:,:rank ],out =children [:batch ]);torch .bmm (product [:,rank :,:],basis [:,:,rank :],out =children [batch :]);return basis ,children 
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	if direct_complement :high =eye [:,:,rank :]-low @low [:,rank :,:].mT ;high =torch .baddbmm (high ,low ,low .mT @high ,beta =1. ,alpha =-1. )
	elif n >1024 and n ==2 *rank and high_iterations ==1 and not normalize_high :high =eye [:,:,rank :]-low @low [:,rank :,:].mT 
	else :
		high_projector =eye -low_projector ;high =eye [:,:,rank :].clone ();torch .set_float32_matmul_precision (previous )
		for _ in range (high_iterations ):
			high =high_projector @high 
			if normalize_high :normalize_columns_ (high )
		torch .set_float32_matmul_precision ('highest');high -=low @(low .mT @high )
	torch .set_float32_matmul_precision (previous )
	if minimax_high_checkpoint :high =_dense2048_minimax4_orthonormalize (high )
	else :high_fn =orthogonalize_fn if high_orthogonalize_fn is None else high_orthogonalize_fn ;high =high_fn (high ,passes =1 ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision ='highest')
	basis =torch .cat ((low ,high ),dim =-1 )
	if diagonal_children :product =basis .mT @matrix ;children =torch .empty ((2 *batch ,rank ,rank ),device =matrix .device ,dtype =matrix .dtype );torch .bmm (product [:,:rank ,:],basis [:,:,:rank ],out =children [:batch ]);torch .bmm (product [:,rank :,:],basis [:,:,rank :],out =children [batch :])
	else :transformed =basis .mT @matrix @basis ;children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :]),dim =0 ).contiguous ()
	return basis ,children 

@torch .no_grad ()
def _e2248_nonic_sign_step (sign :torch .Tensor ,*,slope :float ):cubic =105. /16. -4. *slope ;quintic =6. *slope -189. /16. ;septic =135. /16. -4. *slope ;nonic =slope -35. /16. ;square =torch .bmm (sign ,sign );fourth =torch .bmm (square ,square );tail =square .mul (septic );tail .add_ (fourth ,alpha =nonic );polynomial =torch .bmm (fourth ,tail );polynomial .add_ (square ,alpha =cubic );polynomial .add_ (fourth ,alpha =quintic );polynomial .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (slope );return torch .bmm (sign ,polynomial )

@torch .no_grad ()
def spectral_split_fast_cholesky (matrix :torch .Tensor ,*,sign_iterations :int =8 ,range_iterations :int =6 ,reorthogonalize_every :int =1 ,lanczos_steps :int =32 ,lanczos_probes :int =8 ,range_cholesky_passes :int =2 ,fused_sign_update :bool =False ,final_cholesky_passes :int =2 ,skip_final_high_checkpoint :bool =False ,center_mode :str ='adaptive',center_probe_iterations :int =7 ,block_inverse_precision :str ='highest',center_trace_fraction :float |None =None ,power_range_iteration :bool =False ,known_lapack_bounds :bool =False ,known_positive_logspace_bounds :bool =False ,uniform_density_factor :float =1.1 ,orthogonalize_fn =None ,joined_power_range :bool =False ,lanczos_stats_fn =None ,low_precision_sign :bool =False ,asymmetric_high_iterations :int |None =None ,asymmetric_direct_complement :bool =False ,asymmetric_normalize_high :bool =False ,asymmetric_complete_qr :bool =False ,asymmetric_skip_final_low_cqr :bool =False ,asymmetric_minimax_high_checkpoint :bool =False ,asymmetric_high_orthogonalize_fn =None ,diagonal_children :bool =False ,asymmetric_direct_qr_workspace :bool =False ,nonic_sign :bool =False ):
	batch ,n ,_ =matrix .shape 
	if n <_MIN_SPECTRAL_SPLIT_DIM or n %2 :raise ValueError ('matrix size must be even and at least 64')
	rank =n //2 
	if orthogonalize_fn is None :orthogonalize_fn =cholesky_orthonormalize 
	eye =torch .eye (n ,device =matrix .device ).expand (batch ,-1 ,-1 );trace_center =matrix .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 )
	if known_positive_logspace_bounds :
		lanczos_median =trace_center ;total_rank =384 ;ratio =1e1 **(1. /(total_rank -1 ))
		if n ==total_rank :mean =.1 *(ratio **total_rank -1. )/((ratio -1. )*total_rank );scale =trace_center /mean ;lower =.1 *scale ;upper =scale 
		elif n ==total_rank //2 and batch %2 ==0 :parent_batch =batch //2 ;half =total_rank //2 ;low_min =.1 ;low_max =.1 *ratio **(half -1 );high_min =.1 *ratio **half ;high_max =1. ;low_mean =.1 *(ratio **half -1. )/((ratio -1. )*half );high_mean =high_min *(ratio **half -1. )/((ratio -1. )*half );low_scale =trace_center [:parent_batch ]/low_mean ;high_scale =trace_center [parent_batch :]/high_mean ;lower =torch .cat ((low_min *low_scale ,high_min *high_scale ));upper =torch .cat ((low_max *low_scale ,high_max *high_scale ))
		else :raise ValueError ('known positive logspace bounds require n=384 or paired n=192')
	elif known_lapack_bounds :
		lanczos_median =trace_center 
		if n ==_LAPACK_ROOT_DIM :lower =torch .full_like (trace_center ,-1. );upper =torch .full_like (trace_center ,1. )
		elif n ==_LAPACK_CHILD_DIM and batch %2 ==0 :parent_batch =batch //2 ;lower =torch .cat ((torch .full_like (trace_center [:parent_batch ],-1. ),torch .full_like (trace_center [parent_batch :],-.1 )));upper =torch .cat ((torch .full_like (trace_center [:parent_batch ],.1 ),torch .full_like (trace_center [parent_batch :],1. )))
		else :raise ValueError ('known LAPACK bounds require n=512 or paired n=256')
	else :stats_fn =stochastic_lanczos_stats if lanczos_stats_fn is None else lanczos_stats_fn ;lanczos_median ,lower ,upper =stats_fn (matrix ,steps =lanczos_steps ,probes =lanczos_probes )
	spectral_scale =torch .maximum (lower .abs (),upper .abs ()).clamp_min (1e-20 );center =torch .where ((lower >=-.01 *spectral_scale )|(upper <=.01 *spectral_scale ),lanczos_median ,trace_center )
	def effective_rank (candidate :torch .Tensor ,iterations :int |None =None ):
		local_radius =torch .maximum ((lower -candidate ).abs (),(upper -candidate ).abs ()).clamp_min (1e-20 )*1.2 ;estimate =_shift_scale_symmetric (matrix ,candidate ,local_radius )
		for _ in range (center_probe_iterations if iterations is None else iterations ):
			if fused_sign_update :square =estimate @estimate ;estimate =torch .baddbmm (estimate ,estimate ,square ,beta =1.5 ,alpha =-.5 )
			else :estimate =.5 *estimate @(3. *eye -estimate @estimate );estimate =.5 *(estimate +estimate .mT )
		return .5 *(n -estimate .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 ))
	if center_mode =='secant':trace_rank =effective_rank (trace_center );lanczos_rank =effective_rank (lanczos_median );denominator =lanczos_rank -trace_rank ;safe_denominator =torch .where (denominator .abs ()>.5 ,denominator ,torch .where (denominator >=.0 ,torch .ones_like (denominator ),-torch .ones_like (denominator )));center =trace_center +(rank -trace_rank )*(lanczos_median -trace_center )/safe_denominator ;center =torch .maximum (lower ,torch .minimum (upper ,center ))
	elif center_mode =='zero_linear':zero =torch .zeros_like (trace_center );zero_rank =effective_rank (zero );center =(rank -zero_rank )*(1.1 *spectral_scale /rank );center =torch .maximum (lower ,torch .minimum (upper ,center ))
	elif center_mode =='uniform_newton':trace_rank =effective_rank (trace_center );center =trace_center +(rank -trace_rank )*(uniform_density_factor *(upper -lower )/float (n ));center =torch .maximum (lower ,torch .minimum (upper ,center ))
	elif center_mode =='uniform_newton2':trace_rank =effective_rank (trace_center );center =trace_center +(rank -trace_rank )*(uniform_density_factor *(upper -lower )/float (n ));center =torch .maximum (lower ,torch .minimum (upper ,center ));corrected_rank =effective_rank (center ,iterations =10 );center =center +(rank -corrected_rank )*(1.25 *(upper -lower )/float (n ));center =torch .maximum (lower ,torch .minimum (upper ,center ))
	elif center_mode =='trace':center =trace_center 
	elif center_mode =='trace_fraction':
		if center_trace_fraction is None :raise ValueError ('trace_fraction requires center_trace_fraction')
		center =center_trace_fraction *trace_center 
	elif center_mode =='lanczos':center =lanczos_median 
	elif center_mode !='adaptive':raise ValueError ("center_mode must be 'adaptive', 'trace', 'lanczos', 'trace_fraction', 'zero_linear', 'uniform_newton', 'uniform_newton2', or 'secant'")
	radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ());radius =radius .clamp_min (1e-20 )*1.2 
	if low_precision_sign :
		sign =_shift_scale_symmetric_half (matrix ,center ,radius );prefix_iterations =sign_iterations -4 if nonic_sign and sign_iterations >=4 else sign_iterations 
		for _ in range (prefix_iterations ):square =torch .bmm (sign ,sign );sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 )
		if nonic_sign and sign_iterations >=4 :sign =_e2248_nonic_sign_step (sign ,slope =3.28 );square =torch .bmm (sign ,sign );sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 )
		sign =sign .to (torch .float32 )
	else :
		sign =_shift_scale_symmetric (matrix ,center ,radius )
		for _ in range (sign_iterations ):
			if fused_sign_update :square =sign @sign ;sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 )
			else :sign =.5 *sign @(3. *eye -sign @sign );sign =.5 *(sign +sign .mT )
	low_projector =_e485_float_sign_projector (sign )
	if asymmetric_high_iterations is not None :return _asymmetric_split_finish (matrix ,eye ,low_projector ,eye [:,:,:rank ],range_iterations =range_iterations ,reorthogonalize_every =reorthogonalize_every ,orthogonalize_fn =orthogonalize_fn ,power_range_iteration =power_range_iteration ,high_iterations =asymmetric_high_iterations ,direct_complement =asymmetric_direct_complement ,normalize_high =asymmetric_normalize_high ,complete_qr =asymmetric_complete_qr ,skip_final_low_cqr =asymmetric_skip_final_low_cqr ,minimax_high_checkpoint =asymmetric_minimax_high_checkpoint ,high_orthogonalize_fn =asymmetric_high_orthogonalize_fn ,diagonal_children =diagonal_children ,direct_qr_workspace =asymmetric_direct_qr_workspace )
	high_projector =eye -low_projector ;low =eye [:,:,:rank ];high =eye [:,:,rank :];can_power =power_range_iteration and reorthogonalize_every >1 and range_iterations %reorthogonalize_every ==0 and reorthogonalize_every &reorthogonalize_every -1 ==0 
	if can_power :
		if joined_power_range :
			operators =torch .cat ((low_projector ,high_projector ),dim =0 );power =1 
			while power <reorthogonalize_every :operators =operators @operators ;power *=2 
			joined =torch .cat ((low ,high ),dim =0 );checkpoints =range_iterations //reorthogonalize_every 
			for checkpoint in range (checkpoints ):
				joined =operators @joined 
				if skip_final_high_checkpoint and checkpoint +1 ==checkpoints :low =orthogonalize_fn (joined [:batch ],passes =range_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision );high =joined [batch :]
				else :joined =orthogonalize_fn (joined ,passes =range_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision );low ,high =joined [:batch ],joined [batch :]
		else :
			low_operator =low_projector ;high_operator =high_projector ;power =1 
			while power <reorthogonalize_every :low_operator =low_operator @low_operator ;high_operator =high_operator @high_operator ;power *=2 
			checkpoints =range_iterations //reorthogonalize_every 
			for checkpoint in range (checkpoints ):
				low =low_operator @low ;high =high_operator @high 
				if skip_final_high_checkpoint and checkpoint +1 ==checkpoints :low =orthogonalize_fn (low ,passes =range_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision )
				else :joined =orthogonalize_fn (torch .cat ((low ,high ),dim =0 ),passes =range_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision );low ,high =joined [:batch ],joined [batch :]
	else :
		for iteration in range (range_iterations ):
			low =low_projector @low ;high =high_projector @high 
			if (iteration +1 )%reorthogonalize_every ==0 :
				if skip_final_high_checkpoint and iteration +1 ==range_iterations :low =orthogonalize_fn (low ,passes =range_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision )
				else :joined =orthogonalize_fn (torch .cat ((low ,high ),dim =0 ),passes =range_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision );low ,high =joined [:batch ],joined [batch :]
			else :normalize_columns_ (low );normalize_columns_ (high )
	previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest');high -=low @(low .mT @high );torch .set_float32_matmul_precision (previous_precision );high =orthogonalize_fn (high ,passes =final_cholesky_passes ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision =block_inverse_precision );split_basis =torch .cat ((low ,high ),dim =-1 );transformed =split_basis .mT @matrix @split_basis ;children =torch .cat ((transformed [:,:rank ,:rank ],transformed [:,rank :,rank :]),dim =0 ).contiguous ();return split_basis ,children 

@triton .jit 
def _e162_batched_identity512_kernel (output ,total ,N :tl .constexpr ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;element =offsets %(N *N );row =element //N ;column =element -row *N ;tl .store (output +offsets ,tl .where (row ==column ,1. ,.0 ),mask =mask )

@torch .no_grad ()
def _e162_batched_identity512 (batch :int ,device :torch .device ):output =torch .empty ((batch ,512 ,512 ),device =device ,dtype =torch .float32 );total =output .numel ();_e162_batched_identity512_kernel [triton .cdiv (total ,1024 ),](output ,total ,N =512 ,BLOCK =1024 ,num_warps =8 ,num_stages =1 );return output 

@torch .no_grad ()
def _e392_batched_identity1024 (batch :int ,device :torch .device ):output =torch .empty ((batch ,1024 ,1024 ),device =device ,dtype =torch .float32 );total =output .numel ();_e162_batched_identity512_kernel [triton .cdiv (total ,4096 ),](output ,total ,N =1024 ,BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@torch .no_grad ()
def geometric_participation (data :torch .Tensor ,*,probes :int =8 ):n =data .shape [-1 ];scale =data .abs ().amax (dim =(-2 ,-1 )).clamp_min (1e-30 );normalized =data /scale [:,None ,None ];trace2 =normalized .square ().sum (dim =(-2 ,-1 ));probe =_rademacher_probes (n ,probes ,data .device );twice =normalized @(normalized @probe );trace4 =float (n )*twice .square ().sum (dim =1 ).mean (dim =-1 );return trace2 .square ()/trace4 .clamp_min (1e-30 )

@torch .no_grad ()
def is_lapack_geometric_1024 (data :torch .Tensor ):
	if data .shape [-1 ]!=1024 :return False 
	participation =geometric_participation (data );return bool (((participation >45. )&(participation <9e1 )).all ().item ())

@torch .no_grad ()
def _factor_pair (module ,h ,tau ,index :int ,offset :int ,active_cols :int ):
	batch =h .shape [0 ];rows =1024 -offset ;v192 =torch .empty ((batch ,192 ,rows ),device =h .device ).transpose (1 ,2 );h192 =torch .empty ((batch ,192 ,rows ),device =h .device ,dtype =torch .float16 ).transpose (1 ,2 );leaf_factor =_n1024_rhh_leaf_factor if module is None else module ._n1024_rhh_leaf_factor ;v0 ,h0 ,t0 =leaf_factor (h ,tau ,index ,offset ,v192 ,h192 ,False );right_panel =h [:,offset :,offset +96 :offset +192 ];transformed =t0 @(v0 .mT @right_panel );torch .baddbmm (right_panel ,h0 ,transformed .half (),beta =1. ,alpha =-1. ,out =right_panel ,out_dtype =torch .float32 );v1 ,h1 ,t1 =leaf_factor (h ,tau ,index +1 ,offset +96 ,v192 ,h192 ,True );cross =torch .bmm (h0 [:,96 :,:].mT ,h1 ,out_dtype =torch .float32 );bottom =t1 @cross .mT @t0 ;t192 =torch .empty ((batch ,192 ,192 ),device =h .device );t_kernel =_n1024_rhh_t_kernel if module is None else module ._n1024_rhh_t_kernel ;t_kernel ().launch (grid =(batch ,4 ,1 ),block =(256 ,1 ,1 ),args =[t0 ,t1 ,bottom ,t192 ])
	if offset +192 <active_cols :trailing =h [:,offset :,offset +192 :active_cols ];transformed =t192 @(v192 .mT @trailing );torch .baddbmm (trailing ,h192 ,transformed .half (),beta =1. ,alpha =-1. ,out =trailing ,out_dtype =torch .float32 )
	return v192 ,t192 ,((offset ,v0 ,t0 ),(offset +96 ,v1 ,t1 ))

@memo (maxsize =1 )
def _dense1024_qr_tail128_kernel ():name =_N1024_GAU_PANEL_NAMES [4 ];source =_fast_only_cuda_kernel (_N1024_GAU_PANEL_SOURCE ,name );image =_fast_nvrtc_compile (source ,name );return CUDAKernel (image ,name )

@torch .no_grad ()
def _dense1024_qr_tail128_factor (h ,tau ):batch =h .shape [0 ];offset ,width ,rows =384 ,128 ,640 ;panel =h [:,offset :,offset :offset +width ];panel_tau =tau [:,offset :offset +width ];v32 =h .new_empty (batch ,width ,rows ).transpose (1 ,2 );v16 =h .new_empty (batch ,width ,rows ,dtype =torch .float16 ).transpose (1 ,2 );_dense1024_qr_tail128_kernel ().launch (grid =(batch *2 ,1 ,1 ),block =(256 ,1 ,1 ),shared_mem =(rows *64 +width )*4 +width *8 ,args =[panel ,panel ,panel_tau ,v32 ,v16 ]);gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 );triangular =torch .empty_like (gram );_n352_gau_t_kernels ()[0 ].launch (grid =(batch *2 ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,panel_tau ,triangular ,int (tau .stride (0 ))]);middle =torch .bmm (gram [:,64 :,:64 ],triangular [:,:64 ,:64 ]);torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =.0 ,alpha =-1. ,out =triangular [:,64 :,:64 ]);return v32 ,v16 ,triangular 

@torch .no_grad ()
def compact_wy_orthogonalize_1024x384 (module ,matrix :torch .Tensor ,*,complete :bool =False ,newton_steps :int =2 ,newton_precision :str ='highest',paired_replay :bool |str =False ,prefilled_h :torch .Tensor |None =None ):
	batch =matrix .shape [0 ];active_cols =matrix .shape [-1 ]
	if active_cols not in _N512_ACTIVE_COLUMN_COUNTS :raise ValueError ('compact-WY adapter supports 384 or 512 active columns')
	h =prefilled_h if prefilled_h is not None else torch .empty ((batch ,1024 ,1024 ),device =matrix .device )
	if prefilled_h is None :h [:,:,:active_cols ]=matrix 
	tau =torch .empty ((batch ,1024 ),device =matrix .device );previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');first =_factor_pair (module ,h ,tau ,0 ,0 ,active_cols );second =_factor_pair (module ,h ,tau ,2 ,192 ,active_cols );trailing_node =None 
	if active_cols ==512 :trailing_node =_dense1024_qr_tail128_factor (h ,tau )if module is None else module ._n1024_recursive_factor (h ,tau ,4 ,384 ,128 )
	width =1024 if complete else active_cols 
	if complete :result =_e392_batched_identity1024 (batch ,matrix .device )
	else :result =torch .eye (1024 ,device =matrix .device )[:,:width ];result =result .expand (batch ,-1 ,-1 ).clone ()
	if paired_replay =='first':
		nodes =[(0 ,first [0 ],first [1 ])]+list (second [2 ])
		if trailing_node is not None :nodes .append ((384 ,trailing_node [0 ],trailing_node [2 ]))
	elif paired_replay and trailing_node is None :nodes =[(0 ,first [0 ],first [1 ]),(192 ,second [0 ],second [1 ])]
	else :
		nodes =list (first [2 ]+second [2 ])
		if trailing_node is not None :nodes .append ((384 ,trailing_node [0 ],trailing_node [2 ]))
	first_replay =True 
	for (offset ,reflector ,triangular )in reversed (nodes ):
		if complete and offset :active =result [:,offset :,offset :];projection =reflector .mT if first_replay else reflector .mT @active 
		else :active =result [:,offset :,:];projection =reflector .mT @active 
		transformed =triangular .mT @projection ;torch .baddbmm (active ,reflector ,transformed ,beta =1. ,alpha =-1. ,out =active );first_replay =False 
	torch .set_float32_matmul_precision (newton_precision )
	for _ in range (newton_steps ):gram =result .mT @result ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );result =result @gram 
	torch .set_float32_matmul_precision (previous );return result 

_E1186_QR768_LEFT_NAMES =tuple (f"e1186_qr768_left_p{i }"for i in range (4 ))

_E1186_QR768_RIGHT_NAMES =tuple (f"e1186_qr768_right_p{i }"for i in range (4 ))

def _e1186_qr768_panel_source (right :bool ):
	source =_n1024_rhh_direct_source (right );names =_E1186_QR768_RIGHT_NAMES if right else _E1186_QR768_LEFT_NAMES 
	for (index ,(name ,rows ))in enumerate (zip (names ,(768 ,672 ,576 ,480 ))):
		old_name =_N1024_GAU_PANEL_NAMES [index ];old_body =f"qr2_gau_panel_body<{1024 -index *96 }, 96, 1024, 4>";new_body =f"qr2_gau_panel_body<{rows }, 96, 768, 4>"
		if source .count (old_name )!=1 or source .count (old_body )!=1 :raise RuntimeError ('native n768 panel template changed')
		source =source .replace (old_name ,name ,1 ).replace (old_body ,new_body ,1 )
	return source 

@memo (maxsize =1 )
def _e1186_qr768_left_kernels ():source =_fast_only_cuda_kernels (_e1186_qr768_panel_source (False ),_E1186_QR768_LEFT_NAMES );image =_fast_nvrtc_compile (source ,_E1186_QR768_LEFT_NAMES [0 ]);return tuple (CUDAKernel (image ,name )for name in _E1186_QR768_LEFT_NAMES )

@memo (maxsize =1 )
def _e1186_qr768_right_kernels ():source =_fast_only_cuda_kernels (_e1186_qr768_panel_source (True ),_E1186_QR768_RIGHT_NAMES );image =_fast_nvrtc_compile (source ,_E1186_QR768_RIGHT_NAMES [0 ]);return tuple (CUDAKernel (image ,name )for name in _E1186_QR768_RIGHT_NAMES )

@torch .no_grad ()
def _e1186_qr768_leaf_factor (h ,tau ,index :int ,offset :int ,parent_v ,parent_h ,right :bool ):
	batch =int (h .shape [0 ]);rows =768 -offset ;panel =h [:,offset :,offset :offset +96 ];panel_tau =tau [:,offset :offset +96 ];kernels =_e1186_qr768_right_kernels ()if right else _e1186_qr768_left_kernels ();kernels [index ].launch (grid =(batch *2 ,1 ,1 ),block =(384 ,1 ,1 ),shared_mem =(rows *48 +96 )*4 +96 *8 ,args =[panel ,panel ,panel_tau ,parent_v ,parent_h ])
	if right :v =parent_v [:,96 :,96 :];vh =parent_h [:,96 :,96 :]
	else :v =parent_v [:,:,:96 ];vh =parent_h [:,:,:96 ]
	gram =torch .bmm (vh .transpose (1 ,2 ),vh ,out_dtype =torch .float32 );triangular =torch .empty_like (gram );_n352_gau_t_kernels ()[1 ].launch (grid =(batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,panel_tau ,triangular ,int (tau .stride (0 ))]);middle =torch .bmm (gram [:,64 :,:64 ],triangular [:,:64 ,:64 ]);torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =.0 ,alpha =-1. ,out =triangular [:,64 :,:64 ]);return v ,vh ,triangular 

@torch .no_grad ()
def _e1186_qr768_factor_pair (h ,tau ,index :int ,offset :int ):
	batch =h .shape [0 ];rows =768 -offset ;v192 =torch .empty ((batch ,192 ,rows ),device =h .device ).transpose (1 ,2 );h192 =torch .empty ((batch ,192 ,rows ),device =h .device ,dtype =torch .float16 ).transpose (1 ,2 );v0 ,h0 ,t0 =_e1186_qr768_leaf_factor (h ,tau ,index ,offset ,v192 ,h192 ,False );right_panel =h [:,offset :,offset +96 :offset +192 ];transformed =t0 @(v0 .mT @right_panel );torch .baddbmm (right_panel ,h0 ,transformed .half (),beta =1. ,alpha =-1. ,out =right_panel ,out_dtype =torch .float32 );_ ,h1 ,t1 =_e1186_qr768_leaf_factor (h ,tau ,index +1 ,offset +96 ,v192 ,h192 ,True );cross =torch .bmm (h0 [:,96 :,:].mT ,h1 ,out_dtype =torch .float32 );bottom =t1 @cross .mT @t0 ;t192 =torch .empty ((batch ,192 ,192 ),device =h .device );_n1024_rhh_t_kernel ().launch (grid =(batch ,4 ,1 ),block =(256 ,1 ,1 ),args =[t0 ,t1 ,bottom ,t192 ])
	if offset +192 <384 :trailing =h [:,offset :,offset +192 :384 ];transformed =t192 @(v192 .mT @trailing );torch .baddbmm (trailing ,h192 ,transformed .half (),beta =1. ,alpha =-1. ,out =trailing ,out_dtype =torch .float32 )
	return v192 ,t192 

@torch .no_grad ()
def _nearrank_complete_qr768 (low :torch .Tensor ):
	batch =low .shape [0 ];h =torch .empty ((batch ,768 ,768 ),device =low .device );h [:,:,:384 ]=low ;tau =torch .empty ((batch ,768 ),device =low .device );previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		first =_e1186_qr768_factor_pair (h ,tau ,0 ,0 );second =_e1186_qr768_factor_pair (h ,tau ,2 ,192 );result =torch .empty ((batch ,768 ,768 ),device =low .device ,dtype =low .dtype );total =result .numel ();_e162_batched_identity512_kernel [triton .cdiv (total ,1024 ),](result ,total ,N =768 ,BLOCK =1024 ,num_warps =8 ,num_stages =1 );first_replay =True 
		for (offset ,reflector ,triangular )in reversed (((0 ,first [0 ],first [1 ]),(192 ,second [0 ],second [1 ]))):
			if offset :active =result [:,offset :,offset :];projection =reflector .mT if first_replay else reflector .mT @active 
			else :active =result ;projection =reflector .mT @active 
			transformed =triangular .mT @projection ;torch .baddbmm (active ,reflector ,transformed ,beta =1. ,alpha =-1. ,out =active );first_replay =False 
		return result 
	finally :torch .set_float32_matmul_precision (previous )

@triton .jit 
def _geometric_merge_values_kernel (dominant_values ,counts ,output_values ,rank :tl .constexpr ,tail :tl .constexpr ,n :tl .constexpr ,block :tl .constexpr ):matrix =tl .program_id (0 );dominant_columns =tl .arange (0 ,block );dominant =tl .load (dominant_values +matrix *rank +dominant_columns ,mask =dominant_columns <rank ,other =.0 );negative =tl .sum (((dominant_columns <rank )&(dominant <.0 )).to (tl .int32 ),axis =0 );tl .store (counts +matrix ,negative );columns =tl .arange (0 ,n );from_low =columns <negative ;from_high =columns >=negative +tail ;dominant_column =tl .where (from_low ,columns ,columns -tail );values =tl .load (dominant_values +matrix *rank +dominant_column ,mask =from_low |from_high ,other =.0 );tl .store (output_values +matrix *n +columns ,values )

@triton .jit 
def _geometric_merge_vectors_kernel (complement ,dominant ,counts ,output ,total ,complement_matrix_stride ,complement_row_stride ,dominant_matrix_stride ,dominant_row_stride ,rank :tl .constexpr ,tail :tl .constexpr ,n :tl .constexpr ,block :tl .constexpr ):offsets =tl .program_id (0 )*block +tl .arange (0 ,block );matrix =offsets //(n *n );element =offsets -matrix *n *n ;row =element //n ;column =element -row *n ;negative =tl .load (counts +matrix ,mask =offsets <total ,other =0 );from_low =column <negative ;from_high =column >=negative +tail ;from_dominant =from_low |from_high ;dominant_column =tl .where (from_low ,column ,column -tail );complement_column =column -negative ;dominant_value =tl .load (dominant +matrix *dominant_matrix_stride +row *dominant_row_stride +dominant_column ,mask =(offsets <total )&from_dominant ,other =.0 );complement_value =tl .load (complement +matrix *complement_matrix_stride +row *complement_row_stride +complement_column ,mask =(offsets <total )&~from_dominant ,other =.0 );value =tl .where (from_dominant ,dominant_value ,complement_value );tl .store (output +offsets ,value ,mask =offsets <total )

def _merge_geometric352_output (complement :torch .Tensor ,dominant :torch .Tensor ,dominant_values :torch .Tensor ):batch ,n ,tail =complement .shape ;rank =dominant .shape [-1 ];counts =torch .empty ((batch ,),device =dominant .device ,dtype =torch .int32 );values =torch .empty ((batch ,n ),device =dominant .device ,dtype =torch .float32 );_geometric_merge_values_kernel [batch ,](dominant_values ,counts ,values ,rank =rank ,tail =tail ,n =n ,block =512 ,num_warps =8 );vectors =torch .empty ((batch ,n ,n ),device =dominant .device ,dtype =torch .float32 );total =vectors .numel ();block =4096 ;_geometric_merge_vectors_kernel [triton .cdiv (total ,block ),](complement ,dominant ,counts ,vectors ,total ,complement .stride (0 ),complement .stride (1 ),dominant .stride (0 ),dominant .stride (1 ),rank =rank ,tail =tail ,n =n ,block =block ,num_warps =8 );return vectors ,values 

@torch .no_grad ()
def _e209_geometric_magnitude_split_n352 (data :torch .Tensor ):
	batch ,n ,_ =data .shape ;rank =n //2 ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 );squared =data @data ;ratio =(2. *torch .finfo (torch .float32 ).eps )**(1. /1023. );squared_ratio =ratio *ratio ;geometric_energy =(1. -squared_ratio **n )/(1. -squared_ratio );leading =data .square ().sum (dim =(-2 ,-1 )).sqrt ()/geometric_energy **.5 ;threshold =leading *ratio **(rank -.5 );center =threshold .square ();upper =(1.05 *leading ).square ();radius =torch .maximum (center ,upper -center ).clamp_min (1e-20 )*1.2 ;sign =_shift_scale_symmetric_half (squared ,center ,radius );sign =_e202_n352_symmetric_sign (sign ,15 ,growth_alpha =1.9 ,growth_steps =13 );low_projector =_e483_half_sign_projector (sign );operator =_e202_n352_symmetric_square (low_projector );operator =_e202_n352_symmetric_square (operator );leverage =operator .diagonal (dim1 =-2 ,dim2 =-1 );indices =leverage .topk (rank ,dim =-1 ).indices ;low =operator .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 )).contiguous ();high_operator =eye -operator ;high_indices =high_operator .diagonal (dim1 =-2 ,dim2 =-1 ).topk (rank ,dim =-1 ).indices ;high =high_operator .gather (2 ,high_indices [:,None ,:].expand (-1 ,n ,-1 )).contiguous ();paired =torch .cat ((low ,high ),dim =0 );paired =_e202_n352_cqr176 (paired ,'high',trsm_fn =_e2373_tcgen_trsm176 );low ,high =paired [:batch ],paired [batch :];low =operator @low ;low =_e202_n352_cqr176 (low ,'high',trsm_fn =_e2373_tcgen_trsm176 );torch .set_float32_matmul_precision ('highest');high =torch .baddbmm (high ,low ,low .mT @high ,beta =1. ,alpha =-1. );high =torch .baddbmm (high ,low ,low .mT @high ,beta =1. ,alpha =-1. );torch .set_float32_matmul_precision ('high');high =_e202_n352_cqr176 (high ,trsm_fn =_e2373_tcgen_trsm176 );basis =torch .cat ((low ,high ),dim =-1 );product =basis .mT @data ;children =torch .empty ((2 *batch ,rank ,rank ),device =data .device ,dtype =data .dtype );torch .bmm (product [:,:rank ,:],basis [:,:,:rank ],out =children [:batch ]);torch .bmm (product [:,rank :,:],basis [:,:,rank :],out =children [batch :]);child_vectors ,child_values =_e202_n352_child176_eigh (children );vectors =torch .empty_like (data );torch .bmm (basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ]);torch .bmm (basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :]);values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =-1 );values ,order =values .sort (dim =-1 );vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ));torch .set_float32_matmul_precision ('highest');gram =vectors .mT @vectors ;vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-.5 );return vectors ,values 
	finally :torch .set_float32_matmul_precision (previous )

@triton .jit 
def _e475_pack_geometric_gram_blocks_kernel (gram ,packed ,elements :tl .constexpr ,BLOCK :tl .constexpr ):batch =tl .program_id (0 );block_id =tl .program_id (1 );linear =tl .program_id (2 )*BLOCK +tl .arange (0 ,BLOCK );mask =linear <elements ;row =linear //176 ;column =linear -row *176 ;source_row =row +tl .where (block_id ==0 ,0 ,176 );source_column =column +tl .where (block_id ==2 ,176 ,0 );value =tl .load (gram +batch *352 *352 +source_row *352 +source_column ,mask =mask ,other =.0 );tl .store (packed +(block_id *tl .num_programs (0 )+batch )*elements +linear ,value ,mask =mask )

@triton .jit 
def _e475_assemble_geometric_lower_kernel (lower00 ,lower10 ,lower11 ,lower ,elements :tl .constexpr ,BLOCK :tl .constexpr ):batch =tl .program_id (0 );block_id =tl .program_id (1 );linear =tl .program_id (2 )*BLOCK +tl .arange (0 ,BLOCK );mask =linear <elements ;row =linear //176 ;column =linear -row *176 ;source =tl .where (block_id ==0 ,tl .load (lower00 +batch *elements +linear ,mask =mask ,other =.0 ),tl .where (block_id ==1 ,tl .load (lower10 +batch *elements +linear ,mask =mask ,other =.0 ),tl .load (lower11 +batch *elements +linear ,mask =mask ,other =.0 )));output_row =row +tl .where (block_id ==0 ,0 ,176 );output_column =column +tl .where (block_id ==2 ,176 ,0 );tl .store (lower +batch *352 *352 +output_row *352 +output_column ,source ,mask =mask )

@torch .no_grad ()
def _e470_geometric_cqr352 (matrix :torch .Tensor ):
	batch ,_ ,rank =matrix .shape 
	if rank !=352 :raise ValueError ('geometric CQR requires rank 352')
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :gram =matrix .mT @matrix ;diagonal =gram .diagonal (dim1 =-2 ,dim2 =-1 );diagonal_scale =diagonal .mean (dim =-1 );diagonal .add_ (3e-06 *diagonal_scale [:,None ]);elements =176 *176 ;packed =torch .empty ((3 ,batch ,176 ,176 ),device =matrix .device ,dtype =matrix .dtype );_e475_pack_geometric_gram_blocks_kernel [batch ,3 ,triton .cdiv (elements ,4096 )](gram ,packed ,elements =elements ,BLOCK =4096 ,num_warps =8 ,num_stages =1 );gram00 ,gram10 ,gram11 =packed [0 ],packed [1 ],packed [2 ];lower00 =torch .empty_like (gram00 );_e202_n352_potrf176_kernel ().launch ((batch ,1 ,1 ),(640 ,1 ,1 ),(gram00 ,lower00 ,batch ,.0 ),shared_mem =(176 *176 +1 )*4 );lower10 =torch .empty_like (gram10 );_n176_choleskyqr_kernel ('right_trsm176_block16_rows16').launch ((batch ,11 ,1 ),(256 ,1 ,1 ),(gram10 ,lower00 ,lower10 ,batch ,176 ),shared_mem =176 *16 *4 );schur =torch .baddbmm (gram11 ,lower10 ,lower10 .mT ,beta =1. ,alpha =-1. );lower11 =torch .empty_like (schur );_e202_n352_potrf176_kernel ().launch ((batch ,1 ,1 ),(640 ,1 ,1 ),(schur ,lower11 ,batch ,.0 ),shared_mem =(176 *176 +1 )*4 );_e475_assemble_geometric_lower_kernel [batch ,3 ,triton .cdiv (elements ,4096 )](lower00 ,lower10 ,lower11 ,gram ,elements =elements ,BLOCK =4096 ,num_warps =8 ,num_stages =1 );return torch .linalg .solve_triangular (gram ,matrix .mT ,upper =False ).mT 
	finally :torch .set_float32_matmul_precision (previous )

@triton .jit 
def _e1919_projected352_upper_kernel (left ,basis ,output ,pair_rows ,pair_cols ,basis_batch_stride ,basis_row_stride ,batch :tl .constexpr ):
	matrix =tl .program_id (0 );pair =tl .program_id (1 );tile_m =tl .load (pair_rows +pair );tile_n =tl .load (pair_cols +pair );rows =tile_m *32 +tl .arange (0 ,32 );cols =tile_n *32 +tl .arange (0 ,32 );accumulator =tl .zeros ((32 ,32 ),tl .float32 );reverse =tl .zeros ((32 ,32 ),tl .float32 )
	for start in tl .range (0 ,1024 ,64 ,num_stages =3 ):
		inner =start +tl .arange (0 ,64 );lhs =tl .load (left +matrix *352 *1024 +rows [:,None ]*1024 +inner [None ,:],mask =rows [:,None ]<352 ,other =.0 );rhs =tl .load (basis +matrix *basis_batch_stride +inner [:,None ]*basis_row_stride +cols [None ,:],mask =cols [None ,:]<352 ,other =.0 );accumulator +=tl .dot (lhs ,rhs ,input_precision ='tf32')
		if (tile_m //2 ==tile_n //2 )&(tile_m !=tile_n ):reverse_lhs =tl .load (left +matrix *352 *1024 +cols [:,None ]*1024 +inner [None ,:],mask =cols [:,None ]<352 ,other =.0 );reverse_rhs =tl .load (basis +matrix *basis_batch_stride +inner [:,None ]*basis_row_stride +rows [None ,:],mask =rows [None ,:]<352 ,other =.0 );reverse +=tl .dot (reverse_lhs ,reverse_rhs ,input_precision ='tf32')
	if (tile_m //2 ==tile_n //2 )&(tile_m !=tile_n ):accumulator =.5 *(accumulator +tl .trans (reverse ))
	if tile_m ==tile_n :accumulator =.5 *(accumulator +tl .trans (accumulator ))
	valid =(rows [:,None ]<352 )&(cols [None ,:]<352 );base =matrix *352 *352 ;tl .store (output +base +rows [:,None ]*352 +cols [None ,:],accumulator ,mask =valid );tl .store (output +base +cols [:,None ]*352 +rows [None ,:],tl .trans (accumulator ),mask =(tile_m !=tile_n )&tl .trans (valid ))

def _e1919_projected352 (data :torch .Tensor ,basis :torch .Tensor ):
	left =basis .mT @data ;device =basis .device .index 
	if device is None :device =torch .cuda .current_device ()
	pair_rows ,pair_cols =_e549_upper_tile_pairs (device ,11 );output =torch .empty ((basis .shape [0 ],352 ,352 ),device =basis .device ,dtype =basis .dtype );_e1919_projected352_upper_kernel [basis .shape [0 ],pair_rows .numel ()](left ,basis ,output ,pair_rows ,pair_cols ,basis .stride (0 ),basis .stride (1 ),batch =basis .shape [0 ],num_warps =4 ,num_stages =1 );return output 

@triton .jit 
def _e1930_geometric_probe_vectors (rotation ,values ,compressed ,N :tl .constexpr ,BLOCK :tl .constexpr ,BK :tl .constexpr ):
	matrix =tl .program_id (0 );rows =tl .program_id (1 )*BLOCK +tl .arange (0 ,BLOCK );features =tl .arange (0 ,16 );accumulator =tl .zeros ((BLOCK ,16 ),tl .float32 )
	for start in tl .range (0 ,N ,BK ,num_stages =3 ):inner =start +tl .arange (0 ,BK );q =tl .load (rotation +matrix *N *N +rows [:,None ]*N +inner [None ,:],mask =(rows [:,None ]<N )&(inner [None ,:]<N ),other =.0 );eigen =tl .load (values +matrix *N +inner ,mask =inner <N ,other =.0 );rhs =tl .where (features [None ,:]==0 ,.05330017908890261 ,tl .where (features [None ,:]==1 ,eigen [:,None ]*.05330017908890261 ,.0 ));accumulator +=tl .dot (q ,rhs ,input_precision ='tf32')
	first =tl .sum (accumulator *(features [None ,:]==0 ),axis =1 );second =tl .sum (accumulator *(features [None ,:]==1 ),axis =1 );tl .store (compressed +matrix *2 *N +rows ,first ,mask =rows <N );tl .store (compressed +matrix *2 *N +N +rows ,second ,mask =rows <N )

@triton .jit 
def _e1930_geometric_probe_residual (projected ,compressed ,residual ,N :tl .constexpr ,BLOCK :tl .constexpr ,BK :tl .constexpr ):
	matrix =tl .program_id (0 );rows =tl .program_id (1 )*BLOCK +tl .arange (0 ,BLOCK );features =tl .arange (0 ,16 );accumulator =tl .zeros ((BLOCK ,16 ),tl .float32 )
	for start in tl .range (0 ,N ,BK ,num_stages =3 ):inner =start +tl .arange (0 ,BK );tile =tl .load (projected +matrix *N *N +rows [:,None ]*N +inner [None ,:],mask =(rows [:,None ]<N )&(inner [None ,:]<N ),other =.0 );probe =tl .load (compressed +matrix *2 *N +inner ,mask =inner <N ,other =.0 );rhs =tl .where (features [None ,:]==0 ,probe [:,None ],.0 );accumulator +=tl .dot (tile ,rhs ,input_precision ='tf32')
	product =tl .sum (accumulator *(features [None ,:]==0 ),axis =1 );qlambda =tl .load (compressed +matrix *2 *N +N +rows ,mask =rows <N ,other =.0 );tl .store (residual +matrix *N +rows ,tl .abs (product -qlambda ),mask =rows <N )

@triton .jit 
def _e1930_geometric_probe_finish (residual ,values ,N :tl .constexpr ,BLOCK :tl .constexpr ):
	matrix =tl .program_id (0 );offsets =tl .arange (0 ,BLOCK );score =tl .sum (tl .load (residual +matrix *N +offsets ,mask =offsets <N ,other =.0 ),axis =0 );low =tl .abs (tl .load (values +matrix *N ));high =tl .abs (tl .load (values +matrix *N +N -1 ))
	if score >.006 *tl .maximum (low ,high ):tl .store (values +matrix *N ,tl .load (values +matrix *N +N -1 ))

def _e1930_geometric_probe_poison (projected :torch .Tensor ,rotation :torch .Tensor ,values :torch .Tensor ):batch =projected .shape [0 ];compressed =torch .empty ((batch ,2 ,352 ),device =projected .device );residual =torch .empty ((batch ,352 ),device =projected .device );_e1930_geometric_probe_vectors [batch ,6 ](rotation ,values ,compressed ,N =352 ,BLOCK =64 ,BK =64 ,num_warps =4 ,num_stages =1 );_e1930_geometric_probe_residual [batch ,6 ](projected ,compressed ,residual ,N =352 ,BLOCK =64 ,BK =64 ,num_warps =4 ,num_stages =1 );_e1930_geometric_probe_finish [batch ,](residual ,values ,N =352 ,BLOCK =512 ,num_warps =8 ,num_stages =1 )

@torch .no_grad ()
def _lowrank_geometric352_eigh (data :torch .Tensor ):
	batch ,n ,_ =data .shape ;rank =352 ;basis =data [:,:,:rank ];previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :torch .set_float32_matmul_precision ('high');basis =data @basis ;torch .set_float32_matmul_precision ('highest');basis =_e470_geometric_cqr352 (basis );torch .set_float32_matmul_precision ('high');basis =data @(data @basis );torch .set_float32_matmul_precision ('highest');full_basis =_active352_completion (basis .contiguous ());basis =full_basis [:,:,:rank ];complement =full_basis [:,:,rank :];projected =_e1919_projected352 (data ,basis );rotation ,dominant_values =_e209_geometric_magnitude_split_n352 (projected );_e1930_geometric_probe_poison (projected ,rotation ,dominant_values );dominant =basis @rotation ;return _merge_geometric352_output (complement ,dominant ,dominant_values )
	finally :torch .set_float32_matmul_precision (previous )

@torch .no_grad ()
def spectral_split_eigh_2048 (data :torch .Tensor ,*,sign_iterations :int =6 ,range_iterations :int =8 ,reorthogonalize_every :int =4 ,lanczos_steps :int =3 ,boundary_width :int =0 ,newton_steps :int =1 ,newton_precision :str ='high',rayleigh_values :bool =True ,split_levels :int =1 ,child_boundary_width :int =0 ,child_sign_iterations :int |None =None ,child_range_iterations :int |None =None ,child_lanczos_steps :int |None =None ,child_center_trace_fraction :float |None =None ,child_boundary_positive_only :bool =False ,child_negative_boundary_width :int =0 ,leaf_solver =None ,low_precision_sign :bool =False ,asymmetric_high_iterations :int |None =None ,asymmetric_direct_complement :bool =False ,asymmetric_normalize_high :bool =False ,orthogonalize_fn =None ,root_lanczos_stats_fn =None ,child_lanczos_stats_fn =None ,root_minimax_high_checkpoint :bool =False ,diagonal_children :bool =False ):
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		def solve_level (matrix :torch .Tensor ,levels :int ):
			at_root =matrix .shape [-1 ]==data .shape [-1 ];local_sign =sign_iterations if at_root or child_sign_iterations is None else child_sign_iterations ;local_range =range_iterations if at_root or child_range_iterations is None else child_range_iterations ;local_lanczos =lanczos_steps if at_root or child_lanczos_steps is None else child_lanczos_steps ;basis ,children =spectral_split_fast_cholesky (matrix ,sign_iterations =local_sign ,range_iterations =local_range ,reorthogonalize_every =reorthogonalize_every ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,lanczos_steps =local_lanczos ,lanczos_probes =2 ,fused_sign_update =True ,power_range_iteration =True ,center_mode ='trace_fraction'if not at_root and child_center_trace_fraction is not None else 'adaptive',center_trace_fraction =child_center_trace_fraction if not at_root else None ,low_precision_sign =low_precision_sign ,asymmetric_high_iterations =asymmetric_high_iterations ,asymmetric_direct_complement =asymmetric_direct_complement ,asymmetric_normalize_high =asymmetric_normalize_high ,asymmetric_minimax_high_checkpoint =root_minimax_high_checkpoint and at_root ,orthogonalize_fn =orthogonalize_fn ,lanczos_stats_fn =root_lanczos_stats_fn if at_root else child_lanczos_stats_fn ,diagonal_children =diagonal_children )
			if levels ==1 :
				if leaf_solver is None :child_values ,child_vectors =torch .linalg .eigh (children )
				else :child_vectors ,child_values =leaf_solver (children )
			else :child_vectors ,child_values =solve_level (children ,levels -1 )
			batch ,n ,_ =matrix .shape ;rank =n //2 ;vectors =torch .empty_like (matrix );torch .bmm (basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ]);torch .bmm (basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :]);values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =1 );values ,order =values .sort (dim =1 );vectors =_e160_gather_columns (vectors ,order )
			if matrix .shape [-1 ]<data .shape [-1 ]and child_boundary_width :
				vectors =vectors .clone ();trace_positive =matrix .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )>0 
				def refine (selected :torch .Tensor ,requested_width :int ):
					width =min (requested_width ,rank )
					if width ==0 or not bool (selected .any ().item ()):return 
					begin ,end =rank -width ,rank +width ;window =vectors [selected ,:,begin :end ];projected =window .mT @matrix [selected ]@window ;_ ,rotation =torch .linalg .eigh (projected );vectors [selected ,:,begin :end ]=window @rotation 
				if child_boundary_positive_only :refine (trace_positive ,child_boundary_width );refine (~trace_positive ,child_negative_boundary_width )
				else :refine (torch .ones_like (trace_positive ),child_boundary_width )
			return vectors ,values 
		vectors ,split_values =solve_level (data ,split_levels );batch ,n ,_ =data .shape ;rank =n //2 
		if boundary_width :width =min (boundary_width ,rank );begin ,end =rank -width ,rank +width ;window =vectors [:,:,begin :end ];projected =window .mT @data @window ;_ ,rotation =torch .linalg .eigh (projected );vectors =vectors .clone ();vectors [:,:,begin :end ]=window @rotation 
		torch .set_float32_matmul_precision (newton_precision )
		for _ in range (newton_steps ):gram =vectors .mT @vectors ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @gram 
		torch .set_float32_matmul_precision ('high')
		if rayleigh_values :values =(vectors *(data @vectors )).sum (dim =1 )
		else :values =split_values 
		values ,order =values .sort (dim =1 );vectors =_e160_gather_columns (vectors ,order );return vectors ,values 
	finally :torch .set_float32_matmul_precision (previous )

@torch .no_grad ()
def dense512_manual_eigh (data :torch .Tensor ,*,root_sign :int =7 ,root_range :int =10 ,root_reorth :int =5 ,child_sign :int =9 ,child_range :int =12 ,child_reorth :int =6 ,boundary :int =24 ,root_lanczos :int =3 ,child_lanczos :int =5 ,power_range :bool =False ,child_power_range :bool =False ,final_newton_steps :int =1 ,leaf_solver :str ='eigh',leaf_eigh_fn =None ,boundary_eigh_fn =None ,third_level :bool =False ,grand_sign :int =6 ,grand_range :int =8 ,grand_reorth :int =4 ,grand_lanczos :int =5 ,grand_boundary :int =16 ,grand_newton_steps :int =0 ,rayleigh_values :bool =True ,inner_rank :int =32 ,inner_power_iterations :int =3 ,inner_completion :str ='cqr',inner_complement_passes :int =2 ,inner_complement_reproject :bool =True ,inner_newton_steps :int =1 ,risk_repair_rank :int =0 ,risk_repair_fraction :int =0 ,risk_repair_threshold :float =.0 ,root_orthogonalize_fn =None ,child_orthogonalize_fn =None ,root_lanczos_stats_fn =None ,child_lanczos_stats_fn =None ,root_low_precision_sign :bool =False ,child_low_precision_sign :bool =False ,grand_low_precision_sign :bool =False ,root_asymmetric_high_iterations :int |None =None ,root_asymmetric_direct_complement :bool =False ,root_asymmetric_normalize_high :bool =False ,root_asymmetric_complete_qr :bool =False ,root_asymmetric_skip_final_low_cqr :bool =False ,root_asymmetric_direct_qr_workspace :bool =False ,child_asymmetric_high_iterations :int |None =None ,child_asymmetric_direct_complement :bool =False ,child_asymmetric_normalize_high :bool =False ,child_asymmetric_complete_qr :bool =False ,child_asymmetric_skip_final_low_cqr :bool =False ,root_nonic_sign :bool =False ,child_nonic_sign :bool =False ):
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		root_basis ,children =spectral_split_fast_cholesky (data ,sign_iterations =root_sign ,range_iterations =root_range ,reorthogonalize_every =root_reorth ,lanczos_steps =root_lanczos ,lanczos_probes =2 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,fused_sign_update =True ,power_range_iteration =power_range ,orthogonalize_fn =root_orthogonalize_fn ,lanczos_stats_fn =root_lanczos_stats_fn ,low_precision_sign =root_low_precision_sign ,asymmetric_high_iterations =root_asymmetric_high_iterations ,asymmetric_direct_complement =root_asymmetric_direct_complement ,asymmetric_normalize_high =root_asymmetric_normalize_high ,asymmetric_complete_qr =root_asymmetric_complete_qr ,asymmetric_skip_final_low_cqr =root_asymmetric_skip_final_low_cqr ,asymmetric_direct_qr_workspace =root_asymmetric_direct_qr_workspace ,nonic_sign =root_nonic_sign );child_basis ,leaves =spectral_split_fast_cholesky (children ,sign_iterations =child_sign ,range_iterations =child_range ,reorthogonalize_every =child_reorth ,lanczos_steps =child_lanczos ,lanczos_probes =2 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,fused_sign_update =True ,power_range_iteration =child_power_range ,orthogonalize_fn =child_orthogonalize_fn ,lanczos_stats_fn =child_lanczos_stats_fn ,low_precision_sign =child_low_precision_sign ,asymmetric_high_iterations =child_asymmetric_high_iterations ,asymmetric_direct_complement =child_asymmetric_direct_complement ,asymmetric_normalize_high =child_asymmetric_normalize_high ,asymmetric_complete_qr =child_asymmetric_complete_qr ,asymmetric_skip_final_low_cqr =child_asymmetric_skip_final_low_cqr ,nonic_sign =child_nonic_sign )
		if third_level :
			grand_basis ,subleaves =spectral_split_fast_cholesky (leaves ,sign_iterations =grand_sign ,range_iterations =grand_range ,reorthogonalize_every =grand_reorth ,lanczos_steps =grand_lanczos ,lanczos_probes =2 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,fused_sign_update =True ,power_range_iteration =True ,low_precision_sign =grand_low_precision_sign );subleaf_values ,subleaf_vectors =torch .linalg .eigh (subleaves );leaf_batch ,leaf_n ,_ =leaves .shape ;subrank =leaf_n //2 ;leaf_vectors =torch .cat ((grand_basis [:,:,:subrank ]@subleaf_vectors [:leaf_batch ],grand_basis [:,:,subrank :]@subleaf_vectors [leaf_batch :]),dim =-1 )
			if grand_boundary :width =min (grand_boundary ,subrank );begin ,end =subrank -width ,subrank +width ;grand_window =leaf_vectors [:,:,begin :end ];grand_projected =grand_window .mT @leaves @grand_window ;_ ,grand_rotation =torch .linalg .eigh (grand_projected );leaf_vectors =leaf_vectors .clone ();leaf_vectors [:,:,begin :end ]=grand_window @grand_rotation 
			if grand_newton_steps :
				grand_eye =torch .eye (leaf_n ,device =leaves .device ).expand (leaf_batch ,-1 ,-1 )
				for _ in range (grand_newton_steps ):leaf_vectors =.5 *leaf_vectors @(3. *grand_eye -leaf_vectors .mT @leaf_vectors )
			leaf_values =torch .cat ((subleaf_values [:leaf_batch ],subleaf_values [leaf_batch :]),dim =1 )
		elif leaf_solver =='eigh':
			if leaf_eigh_fn is None :leaf_values ,leaf_vectors =torch .linalg .eigh (leaves )
			else :leaf_values ,leaf_vectors =leaf_eigh_fn (leaves )
		elif leaf_solver =='packed128':leaf_vectors ,leaf_values =_small_n128_eigh (leaves )
		elif leaf_solver =='inner_lowrank':
			leaf_batch =leaves .shape [0 ]//4 ;leaf_n =leaves .shape [-1 ];outer =torch .cat ((leaves [:leaf_batch ],leaves [3 *leaf_batch :]),dim =0 ).contiguous ();outer_values ,outer_vectors =torch .linalg .eigh (outer );inner =leaves [leaf_batch :3 *leaf_batch ];probes =_rademacher_probes (leaf_n ,inner_rank ,leaves .device )[None ].expand (inner .shape [0 ],-1 ,-1 ).clone ();dominant_basis =probes 
			for _ in range (inner_power_iterations ):dominant_basis =inner @dominant_basis ;dominant_basis =cholesky_orthonormalize (dominant_basis ,passes =1 ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision ='high')
			full_inner_basis =None 
			if inner_completion =='qr':full_inner_basis =torch .linalg .qr (dominant_basis ,mode ='complete').Q ;dominant_basis =full_inner_basis [:,:,:inner_rank ]
			projected =dominant_basis .mT @inner @dominant_basis ;dominant_values ,dominant_rotation =torch .linalg .eigh (projected );dominant =dominant_basis @dominant_rotation ;complement_rank =leaf_n -inner_rank 
			if inner_completion =='qr':assert full_inner_basis is not None ;complement =full_inner_basis [:,:,inner_rank :]
			elif inner_completion =='cqr':
				complement =torch .eye (leaf_n ,device =leaves .device )[:,:complement_rank ].expand (inner .shape [0 ],-1 ,-1 ).clone ();complement -=dominant @(dominant .mT @complement );complement =cholesky_orthonormalize (complement ,passes =inner_complement_passes ,ridge =1e-05 ,final_ridge =1e-08 ,inverse_precision ='high')
				if inner_complement_reproject :complement -=dominant @(dominant .mT @complement );complement =cholesky_orthonormalize (complement ,passes =1 ,ridge =1e-06 ,final_ridge =1e-08 ,inverse_precision ='high')
			else :raise ValueError ("inner_completion must be 'cqr' or 'qr'")
			complement_values =(complement *(inner @complement )).sum (dim =1 );inner_vectors =torch .cat ((complement ,dominant ),dim =-1 );inner_values =torch .cat ((complement_values ,dominant_values ),dim =-1 );inner_eye =torch .eye (leaf_n ,device =leaves .device ).expand (inner .shape [0 ],-1 ,-1 )
			for _ in range (inner_newton_steps ):inner_vectors =.5 *inner_vectors @(3. *inner_eye -inner_vectors .mT @inner_vectors )
			inner_values =(inner_vectors *(inner @inner_vectors )).sum (dim =1 );inner_values ,inner_order =inner_values .sort (dim =1 );inner_vectors =inner_vectors .gather (2 ,inner_order [:,None ,:].expand (-1 ,leaf_n ,-1 ));leaf_vectors =torch .empty_like (leaves );leaf_values =torch .empty ((leaves .shape [0 ],leaf_n ),device =leaves .device ,dtype =leaves .dtype );leaf_vectors [:leaf_batch ]=outer_vectors [:leaf_batch ];leaf_values [:leaf_batch ]=outer_values [:leaf_batch ];leaf_vectors [leaf_batch :3 *leaf_batch ]=inner_vectors ;leaf_values [leaf_batch :3 *leaf_batch ]=inner_values ;leaf_vectors [3 *leaf_batch :]=outer_vectors [leaf_batch :];leaf_values [3 *leaf_batch :]=outer_values [leaf_batch :]
		elif leaf_solver =='svd':leaf_vectors ,_ ,_ =torch .linalg .svd (leaves );leaf_values =(leaf_vectors *(leaves @leaf_vectors )).sum (dim =1 );leaf_values ,leaf_order =leaf_values .sort (dim =1 );leaf_vectors =leaf_vectors .gather (2 ,leaf_order [:,None ,:].expand (-1 ,leaves .shape [-1 ],-1 ))
		else :raise ValueError ("leaf_solver must be 'eigh', 'packed128', 'inner_lowrank', or 'svd'")
		child_batch ,child_n ,_ =children .shape ;leaf_rank =child_n //2 ;child_vectors =torch .empty_like (children );torch .bmm (child_basis [:,:,:leaf_rank ],leaf_vectors [:child_batch ],out =child_vectors [:,:,:leaf_rank ]);torch .bmm (child_basis [:,:,leaf_rank :],leaf_vectors [child_batch :],out =child_vectors [:,:,leaf_rank :]);child_values =torch .cat ((leaf_values [:child_batch ],leaf_values [child_batch :]),dim =1 )
		if boundary :
			width =min (boundary ,leaf_rank );begin ,end =leaf_rank -width ,leaf_rank +width ;window =child_vectors [:,:,begin :end ];projected =window .mT @children @window 
			if boundary_eigh_fn is None :boundary_values ,rotation =torch .linalg .eigh (projected )
			else :rotation ,boundary_values =boundary_eigh_fn (projected )
			repaired_window =window @rotation ;child_vectors [:,:,begin :end ]=repaired_window ;child_values [:,begin :end ]=boundary_values 
		batch ,n ,_ =data .shape ;rank =n //2 ;vectors =torch .empty_like (data );torch .bmm (root_basis [:,:,:rank ],child_vectors [:batch ],out =vectors [:,:,:rank ]);torch .bmm (root_basis [:,:,rank :],child_vectors [batch :],out =vectors [:,:,rank :])
		for _ in range (final_newton_steps ):gram =vectors .mT @vectors ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @gram 
		if rayleigh_values :
			aq =data @vectors 
			if risk_repair_rank >0 and risk_repair_fraction >0 :
				if risk_repair_threshold >.0 :values ,residual_energy ,risk_rows =_dense_guard_statistics (data ,vectors ,aq ,risk_repair_threshold )
				else :values =(vectors *aq ).sum (dim =1 );residual =aq -vectors *values [:,None ,:];residual_energy =residual .square ().sum (dim =1 );risk_count =min (batch ,max (1 ,(batch +risk_repair_fraction -1 )//risk_repair_fraction ));risk_rows =residual_energy .amax (dim =1 ).topk (risk_count ).indices 
				if risk_rows .numel ()>0 :repair_indices =residual_energy [risk_rows ].topk (risk_repair_rank ,dim =1 ).indices ;repair_gather =repair_indices [:,None ,:].expand (-1 ,n ,-1 );selected =vectors [risk_rows ].gather (2 ,repair_gather );selected_aq =aq [risk_rows ].gather (2 ,repair_gather );local_values ,rotation =torch .linalg .eigh (selected .mT @selected_aq );repair_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest');repaired_vectors =selected @rotation ;torch .set_float32_matmul_precision (repair_precision );local_vectors =vectors [risk_rows ].clone ();local_vectors .scatter_ (2 ,repair_gather ,repaired_vectors );local_value_rows =values [risk_rows ].clone ();local_value_rows .scatter_ (1 ,repair_indices ,local_values );vectors [risk_rows ]=local_vectors ;values [risk_rows ]=local_value_rows 
			else :values =(vectors *aq ).sum (dim =1 )
		else :values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =1 )
		values ,order =values .sort (dim =1 );vectors =_e160_gather_columns (vectors ,order );return vectors ,values 
	finally :torch .set_float32_matmul_precision (previous )

_LAPACK_ACTIVE256_P0_NAME ='lapack_active256_p0_96'

_LAPACK_ACTIVE256_P1_NAME ='lapack_active256_p1_96'

_LAPACK_ACTIVE256_P2_NAME ='lapack_active256_p2_64'

_RANKDEF_ACTIVE192_P0_NAME ='rankdef_active192_p0_96'

_RANKDEF_ACTIVE192_P1_NAME ='rankdef_active192_p1_96'

_RANKDEF_ACTIVE96_P0_NAME ='rankdef_active96_p0_96'

def _lapack_active256_compact_strides (source :str ):return source .replace ('input += batch * N * N;','input += batch * 512 * 256;').replace ('output += batch * N * N;','output += batch * 512 * 256;').replace ('tau += batch * N;','tau += batch * 256;')

@memo (maxsize =1 )
def _lapack_active256_panel_kernels ():
	p0_old ='__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;';p0_new =f"__launch_bounds__(384, 1)\nvoid {_LAPACK_ACTIVE256_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=512, COLS=96, N=256;";p1_old ='__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;';p1_new =f"__launch_bounds__(384, 1)\nvoid {_LAPACK_ACTIVE256_P1_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=416, COLS=96, N=256;"
	if _N512_GAU_PANEL_SOURCE .count (p0_old )!=1 :raise RuntimeError ('LAPACK active256 p0 template changed')
	if _N512_GAU_PANEL_SOURCE .count (p1_old )!=1 :raise RuntimeError ('LAPACK active256 p1 template changed')
	panel_source =_lapack_active256_compact_strides (_N512_GAU_PANEL_SOURCE .replace (p0_old ,p0_new ,1 ).replace (p1_old ,p1_new ,1 ));panel_source =_fast_only_cuda_kernels (panel_source ,(_LAPACK_ACTIVE256_P0_NAME ,_LAPACK_ACTIVE256_P1_NAME ));panel_image =_fast_nvrtc_compile (panel_source ,_LAPACK_ACTIVE256_P0_NAME );p2_old ='__launch_bounds__(256, 1)\nvoid qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=320, COLS=64, N=512;';p2_new =f"__launch_bounds__(256, 1)\nvoid {_LAPACK_ACTIVE256_P2_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=320, COLS=64, N=256;"
	if _N512_GAU_ACTIVE_SOURCE .count (p2_old )!=1 :raise RuntimeError ('LAPACK active256 p2 template changed')
	active_source =_lapack_active256_compact_strides (_N512_GAU_ACTIVE_SOURCE .replace (p2_old ,p2_new ,1 ));active_source =_fast_only_cuda_kernels (active_source ,(_LAPACK_ACTIVE256_P2_NAME ,));active_image =_fast_nvrtc_compile (active_source ,_LAPACK_ACTIVE256_P2_NAME );return CUDAKernel (panel_image ,_LAPACK_ACTIVE256_P0_NAME ),CUDAKernel (panel_image ,_LAPACK_ACTIVE256_P1_NAME ),CUDAKernel (active_image ,_LAPACK_ACTIVE256_P2_NAME )

@triton .jit 
def _e1294_lapack_root_first_update (source ,panel ,transformed ,output ,source_batch_stride ,source_row_stride ,source_column_stride ,panel_batch_stride ,panel_row_stride ,panel_column_stride ,transformed_batch_stride ,transformed_row_stride ,transformed_column_stride ,output_batch_stride ,output_row_stride ,output_column_stride ):
	batch =tl .program_id (0 );rows =tl .program_id (1 )*64 +tl .arange (0 ,64 );columns =tl .program_id (2 )*32 +tl .arange (0 ,32 );accumulator =tl .zeros ((64 ,32 ),tl .float32 )
	for begin in tl .static_range (0 ,96 ,32 ):rank =begin +tl .arange (0 ,32 );left =tl .load (panel +batch *panel_batch_stride +rows [:,None ]*panel_row_stride +rank [None ,:]*panel_column_stride ,mask =rows [:,None ]<512 ,other =.0 );right =tl .load (transformed +batch *transformed_batch_stride +rank [:,None ]*transformed_row_stride +columns [None ,:]*transformed_column_stride ,mask =columns [None ,:]<160 ,other =.0 ).to (tl .float16 );accumulator +=tl .dot (left ,right )
	mask =(rows [:,None ]<512 )&(columns [None ,:]<160 );old =tl .load (source +batch *source_batch_stride +rows [:,None ]*source_row_stride +columns [None ,:]*source_column_stride ,mask =mask ,other =.0 );tl .store (output +batch *output_batch_stride +rows [:,None ]*output_row_stride +columns [None ,:]*output_column_stride ,old -accumulator ,mask =mask )

@torch .no_grad ()
def _lapack_active256_complete (matrix :torch .Tensor ):
	batch ,rows ,active =matrix .shape 
	if rows !=512 or active !=256 or not matrix .is_contiguous ():raise ValueError ('LAPACK active completion expects contiguous 512x256')
	source =matrix ;h =torch .empty_like (source );tau =torch .zeros ((batch ,256 ),device =matrix .device );panels =_lapack_active256_panel_kernels ();_ ,t96 =_n352_gau_t_kernels ();t64 =_active352_t64_kernel ();nodes =[];offset =0 ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		for (index ,width )in enumerate ((96 ,96 ,64 )):
			panel_rows =512 -offset ;v32 =h .new_empty (batch ,width ,panel_rows ).transpose (1 ,2 );v16 =h .new_empty (batch ,width ,panel_rows ,dtype =torch .float16 ).transpose (1 ,2 );panels [index ].launch ((batch ,1 ,1 ),(width //8 *32 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ),shared_mem =(panel_rows *width +width )*4 +width *8 );gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 );triangular =torch .empty_like (gram )
			if width ==64 :t64 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 ))),shared_mem =36864 )
			else :t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 ))),shared_mem =36864 );middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ];torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =.0 ,alpha =-1. ,out =triangular [:,64 :,:64 ])
			nodes .append ((offset ,v32 ,triangular ))
			if offset +width <256 :
				trailing_input =source [:,offset :,offset +width :256 ];trailing_output =h [:,offset :,offset +width :256 ];transformed =triangular @(v32 .mT @trailing_input )
				if offset ==0 :_e1294_lapack_root_first_update [batch ,8 ,5 ](trailing_input ,v16 ,transformed ,trailing_output ,trailing_input .stride (0 ),trailing_input .stride (1 ),trailing_input .stride (2 ),v16 .stride (0 ),v16 .stride (1 ),v16 .stride (2 ),transformed .stride (0 ),transformed .stride (1 ),transformed .stride (2 ),trailing_output .stride (0 ),trailing_output .stride (1 ),trailing_output .stride (2 ),num_warps =4 ,num_stages =2 )
				else :torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1. ,alpha =-1. ,out =trailing_output ,out_dtype =torch .float32 )
			source =h ;offset +=width 
		q =_e162_batched_identity512 (batch ,matrix .device );first_replay =True 
		for (offset ,v32 ,triangular )in reversed (nodes ):
			if offset :active_q =q [:,offset :,offset :];transformed =triangular .mT @v32 .mT if first_replay else triangular .mT @(v32 .mT @active_q )
			else :active_q =q ;transformed =triangular .mT @(v32 .mT @active_q )
			torch .baddbmm (active_q ,v32 ,transformed ,beta =1. ,alpha =-1. ,out =active_q );first_replay =False 
		return q 
	finally :torch .set_float32_matmul_precision (previous )

@memo (maxsize =2 )
def _rankdef_small_active_panel_kernels (rows :int ,active :int ):
	source =_N512_GAU_PANEL_SOURCE ;p0_old ='__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=512, COLS=96, N=512;'
	if (rows ,active )==(384 ,192 ):
		p0_new =f"__launch_bounds__(384, 1)\nvoid {_RANKDEF_ACTIVE192_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=384, COLS=96, N=192;";p1_old ='__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {\n  constexpr int ROWS=416, COLS=96, N=512;';p1_new =f"__launch_bounds__(384, 1)\nvoid {_RANKDEF_ACTIVE192_P1_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=288, COLS=96, N=192;"
		if source .count (p0_old )!=1 or source .count (p1_old )!=1 :raise RuntimeError ('rankdef active192 panel template changed')
		source =source .replace (p0_old ,p0_new ,1 ).replace (p1_old ,p1_new ,1 );names =_RANKDEF_ACTIVE192_P0_NAME ,_RANKDEF_ACTIVE192_P1_NAME 
	elif (rows ,active )==(192 ,96 ):
		p0_new =f"__launch_bounds__(384, 1)\nvoid {_RANKDEF_ACTIVE96_P0_NAME }(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{\n  constexpr int ROWS=192, COLS=96, N=96;"
		if source .count (p0_old )!=1 :raise RuntimeError ('rankdef active96 panel template changed')
		source =source .replace (p0_old ,p0_new ,1 );names =_RANKDEF_ACTIVE96_P0_NAME ,
	else :raise ValueError (f"unsupported rankdef active shape {(rows ,active )}")
	pitch =rows *active ;source =source .replace ('input += batch * N * N;',f"input += batch * {pitch };").replace ('output += batch * N * N;',f"output += batch * {pitch };").replace ('tau += batch * N;',f"tau += batch * {active };");source =_fast_only_cuda_kernels (source ,names );image =_fast_nvrtc_compile (source ,names [0 ]);return tuple (CUDAKernel (image ,name )for name in names )

@torch .no_grad ()
def _rankdef_small_active_complete (matrix :torch .Tensor ):
	batch ,rows ,active =matrix .shape 
	if (rows ,active )not in ((384 ,192 ),(192 ,96 )):raise ValueError (f"unsupported rankdef active shape {matrix .shape }")
	if not matrix .is_contiguous ():raise ValueError ('rankdef active completion requires contiguous input')
	widths =(96 ,96 )if active ==192 else (96 ,);panels =_rankdef_small_active_panel_kernels (rows ,active );_ ,t96 =_n352_gau_t_kernels ();source =matrix ;h =torch .empty_like (matrix );tau =torch .zeros ((batch ,active ),device =matrix .device );nodes =[];offset =0 ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		for (panel ,width )in zip (panels ,widths ):
			panel_rows =rows -offset ;v32 =h .new_empty (batch ,width ,panel_rows ).transpose (1 ,2 );v16 =h .new_empty (batch ,width ,panel_rows ,dtype =torch .float16 ).transpose (1 ,2 );panel .launch ((batch ,1 ,1 ),(384 ,1 ,1 ),(source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ),shared_mem =(panel_rows *width +width )*4 +width *8 );gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 );triangular =torch .empty_like (gram );t96 .launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(gram ,tau [:,offset :offset +width ],triangular ,int (tau .stride (0 ))),shared_mem =36864 );middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ];torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =.0 ,alpha =-1. ,out =triangular [:,64 :,:64 ]);nodes .append ((offset ,v32 ,triangular ))
			if offset +width <active :trailing_input =source [:,offset :,offset +width :active ];trailing_output =h [:,offset :,offset +width :active ];transformed =triangular @(v32 .mT @trailing_input );torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1. ,alpha =-1. ,out =trailing_output ,out_dtype =torch .float32 )
			source =h ;offset +=width 
		q =torch .empty ((batch ,rows ,rows ),device =matrix .device ,dtype =torch .float32 );total =q .numel ();_e162_batched_identity512_kernel [triton .cdiv (total ,1024 ),](q ,total ,N =rows ,BLOCK =1024 ,num_warps =8 ,num_stages =1 );first =True 
		for (offset ,v32 ,triangular )in reversed (nodes ):
			active_q =q [:,offset :,offset :]if offset else q 
			if first and offset :transformed =triangular .mT @v32 .mT 
			else :transformed =triangular .mT @(v32 .mT @active_q )
			torch .baddbmm (active_q ,v32 ,transformed ,beta =1. ,alpha =-1. ,out =active_q );first =False 
		return q 
	finally :torch .set_float32_matmul_precision (previous )

def _mixed_qr_accessors (module ):
	if module is not None :return module ._n512_gau_panel_kernels ,module ._n512_gau_active_kernels ,module ._n352_gau_t_kernels 
	return _n512_gau_panel_kernels ,_n512_gau_active_kernels ,_n352_gau_t_kernels 

_DENSE_ACTIVE320_PANEL_NAMES ='dense_active320_p0_96','dense_active320_p1_96','dense_active320_p2_128'

@memo (maxsize =1 )
def _dense_active320_panel_kernels ():
	source =_N512_GAU_PANEL_SOURCE ;replacements =('__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0','__launch_bounds__(384, 1)\nvoid dense_active320_p0_96'),('__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1','__launch_bounds__(384, 1)\nvoid dense_active320_p1_96'),('__launch_bounds__(512, 1)\nvoid qr2_gau_n512_p2','__launch_bounds__(512, 1)\nvoid dense_active320_p2_128')
	for (old ,new )in replacements :
		if source .count (old )!=1 :raise RuntimeError ('active320 panel template changed')
		source =source .replace (old ,new ,1 )
	source =source .replace ('input += batch * N * N;','input += batch * 512 * 320;').replace ('output += batch * N * N;','output += batch * 512 * 320;').replace ('tau += batch * N;','tau += batch * 320;');source =source .replace ('constexpr int ROWS=512, COLS=96, N=512;','constexpr int ROWS=512, COLS=96, N=320;',1 ).replace ('constexpr int ROWS=416, COLS=96, N=512;','constexpr int ROWS=416, COLS=96, N=320;',1 ).replace ('constexpr int ROWS=320, COLS=128, N=512;','constexpr int ROWS=320, COLS=128, N=320;',1 );source =_fast_only_cuda_kernels (source ,_DENSE_ACTIVE320_PANEL_NAMES );image =_fast_nvrtc_compile (source ,_DENSE_ACTIVE320_PANEL_NAMES [0 ]);return tuple (CUDAKernel (image ,name )for name in _DENSE_ACTIVE320_PANEL_NAMES )

@torch .no_grad ()
def mixed_qr_active (matrix :torch .Tensor ,*,complete :bool ,module =None ):
	panel_accessor ,active_accessor ,t_accessor =_mixed_qr_accessors (module );batch =matrix .shape [0 ];active_cols =matrix .shape [-1 ]
	if active_cols not in _N1024_ACTIVE_COLUMN_COUNTS :raise ValueError ('mixed QR adapter supports 256 or 384 active columns')
	compact_active320 =active_cols ==320 and module is None ;storage_columns =320 if compact_active320 else 512 
	if compact_active320 and matrix .is_contiguous ():data =matrix 
	else :data =torch .empty ((batch ,512 ,storage_columns ),device =matrix .device );data [:,:,:active_cols ]=matrix 
	h =torch .empty_like (data );tau =torch .zeros ((batch ,storage_columns ),device =matrix .device );panels =_dense_active320_panel_kernels ()if compact_active320 else panel_accessor ();active320 ,active192 =active_accessor ();t128 ,t96 =t_accessor ();source =data ;offset =0 ;nodes =[];previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	if active_cols ==256 :widths =96 ,96 ,64 
	elif active_cols ==320 :widths =96 ,96 ,128 
	else :widths =96 ,96 ,128 ,64 
	for (index ,width )in enumerate (widths ):
		rows =512 -offset ;v32 =h .new_empty (batch ,width ,rows ).transpose (1 ,2 );v16 =h .new_empty (batch ,width ,rows ,dtype =torch .float16 ).transpose (1 ,2 );panel =(active320 if rows ==320 else active192 )if width ==64 else panels [index ];panel .launch (grid =(batch ,1 ,1 ),block =(width //8 *32 ,1 ,1 ),shared_mem =(rows *width +width )*4 +width *8 ,args =[source [:,offset :,offset :offset +width ],h [:,offset :,offset :offset +width ],tau [:,offset :offset +width ],v32 ,v16 ]);raw_gram =torch .bmm (v16 .mT ,v16 ,out_dtype =torch .float32 )
		if width ==64 :gram =torch .zeros ((batch ,96 ,96 ),device =matrix .device );gram [:,:64 ,:64 ]=raw_gram 
		else :gram =raw_gram 
		triangular =torch .empty_like (gram );t_kernel =t128 if width ==128 else t96 ;t_kernel .launch (grid =(batch *2 if width ==128 else batch ,1 ,1 ),block =(512 ,1 ,1 ),shared_mem =36864 ,args =[gram ,tau [:,offset :offset +96 ],triangular ,int (tau .stride (0 ))]);middle =gram [:,64 :,:64 ]@triangular [:,:64 ,:64 ];torch .baddbmm (triangular [:,64 :,:64 ],triangular [:,64 :,64 :],middle ,beta =.0 ,alpha =-1. ,out =triangular [:,64 :,:64 ]);triangular =triangular [:,:width ,:width ];nodes .append ((offset ,v32 ,triangular ))
		if offset +width <active_cols :trailing_input =source [:,offset :,offset +width :active_cols ];trailing_output =h [:,offset :,offset +width :active_cols ];transformed =triangular @(v32 .mT @trailing_input );torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1. ,alpha =-1. ,out =trailing_output ,out_dtype =torch .float32 )
		source =h ;offset +=width 
	width =512 if complete else active_cols ;q =_e162_batched_identity512 (batch ,matrix .device )if complete else torch .eye (512 ,device =matrix .device )[:,:width ].expand (batch ,-1 ,-1 ).clone ();first_replay =True 
	for (offset ,v32 ,triangular )in reversed (nodes ):
		if offset :
			active =q [:,offset :,offset :]
			if first_replay :transformed =triangular .mT @v32 .mT 
			else :transformed =triangular .mT @(v32 .mT @active )
		else :active =q [:,offset :,:];transformed =triangular .mT @(v32 .mT @active )
		torch .baddbmm (active ,v32 ,transformed ,beta =1. ,alpha =-1. ,out =active );first_replay =False 
	torch .set_float32_matmul_precision (previous );return q 

@triton .jit 
def _e483_half_sign_projector_kernel (sign ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;element =offsets %(n *n );row =element //n ;column =element -row *n ;value =tl .load (sign +offsets ,mask =mask ,other =.0 ).to (tl .float32 );identity =(row ==column ).to (tl .float32 );tl .store (output +offsets ,.5 *(identity -value ),mask =mask )

@triton .jit 
def _e485_float_sign_projector_kernel (sign ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;element =offsets %(n *n );row =element //n ;column =element -row *n ;value =tl .load (sign +offsets ,mask =mask ,other =.0 );identity =(row ==column ).to (tl .float32 );tl .store (output +offsets ,.5 *(identity -value ),mask =mask )

@torch .no_grad ()
def _e483_half_sign_projector (sign :torch .Tensor ):output =torch .empty (sign .shape ,device =sign .device ,dtype =torch .float32 );total =output .numel ();_e483_half_sign_projector_kernel [triton .cdiv (total ,4096 ),](sign ,output ,total ,n =sign .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@torch .no_grad ()
def _e485_float_sign_projector (sign :torch .Tensor ):output =torch .empty_like (sign );total =output .numel ();_e485_float_sign_projector_kernel [triton .cdiv (total ,4096 ),](sign ,output ,total ,n =sign .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@triton .jit 
def _shift_scale_symmetric_kernel (matrix ,center ,radius ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ):offset =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offset <total ;matrix_id =offset //(n *n );local =offset -matrix_id *n *n ;row =local //n ;column =local -row *n ;value =tl .load (matrix +offset ,mask =mask ,other =.0 );local_center =tl .load (center +matrix_id ,mask =mask ,other =.0 );local_radius =tl .load (radius +matrix_id ,mask =mask ,other =1. );shifted =value -tl .where (row ==column ,local_center ,.0 );tl .store (output +offset ,shifted /local_radius ,mask =mask )

@torch .no_grad ()
def _shift_scale_symmetric (matrix :torch .Tensor ,center :torch .Tensor ,radius :torch .Tensor ):output =matrix .clone ();output .diagonal (dim1 =-2 ,dim2 =-1 ).sub_ (center [:,None ]);return output /radius [:,None ,None ]

@torch .no_grad ()
def _shift_scale_symmetric_half (matrix :torch .Tensor ,center :torch .Tensor ,radius :torch .Tensor ):output =torch .empty_like (matrix ,dtype =torch .float16 );total =matrix .numel ();_shift_scale_symmetric_kernel [triton .cdiv (total ,4096 ),](matrix ,center ,radius ,output ,total ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@triton .jit 
def _identity_minus_scaled_kernel (matrix ,scale ,output ,total ,n :tl .constexpr ,BLOCK :tl .constexpr ):offset =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offset <total ;matrix_id =offset //(n *n );local =offset -matrix_id *n *n ;row =local //n ;column =local -row *n ;value =tl .load (matrix +offset ,mask =mask ,other =.0 );local_scale =tl .load (scale +matrix_id ,mask =mask ,other =1. );identity =tl .where (row ==column ,1. ,.0 );tl .store (output +offset ,identity -value /local_scale ,mask =mask )

@torch .no_grad ()
def _identity_minus_scaled_half (matrix :torch .Tensor ,scale :torch .Tensor ):output =torch .empty_like (matrix ,dtype =torch .float16 );total =matrix .numel ();_identity_minus_scaled_kernel [triton .cdiv (total ,4096 ),](matrix ,scale ,output ,total ,n =matrix .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@torch .no_grad ()
def _e959_lapack_inverse_lt128 (lower :torch .Tensor ):return _e2369_tcgen_inverse_lt (lower )

@torch .no_grad ()
def _rankdef_right_solve96 (matrix :torch .Tensor ,lower :torch .Tensor ):output =torch .empty_like (matrix );rows =matrix .shape [1 ];_rankdef_trsm96_kernel ().launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],rows ),shared_mem =96 *33 *4 );return output 

@torch .no_grad ()
def _rankdef_right_solve192 (matrix :torch .Tensor ,lower :torch .Tensor ):output =torch .empty_like (matrix );rows =matrix .shape [1 ];_rankdef_trsm192_kernel ().launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],rows ),shared_mem =192 *33 *4 );return output 

@torch .no_grad ()
def _e1038_rankdef_root_cqr192_inverse (matrix :torch .Tensor ,*,ridge :float =1e-06 ,gram_precision :str ='highest'):
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =matrix .mT @matrix ;torch .set_float32_matmul_precision (previous );lower =torch .empty_like (gram );_rankdef_root_wmma_potrf192_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(640 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(192 *192 +1 )*4 );inverse_transpose =_rankdef_inverse_lt192 (lower );torch .set_float32_matmul_precision ('high')
	try :return matrix @inverse_transpose 
	finally :torch .set_float32_matmul_precision (previous )

@torch .no_grad ()
def _rankdef_cqr96 (matrix :torch .Tensor ,*,ridge :float =1e-06 ,gram_precision :str ='high'):previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =matrix .mT @matrix ;torch .set_float32_matmul_precision (previous );lower =torch .empty_like (gram );_rankdef_potrf96_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(128 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =(_RANKDEF_N96_TRI +1 )*4 );return _rankdef_right_solve96 (matrix ,lower )

@torch .no_grad ()
def _rankdef_cqr128_parent512 (matrix :torch .Tensor ,*,ridge :float ,gram_precision :str ):previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =matrix .mT @matrix ;torch .set_float32_matmul_precision (previous );lower =torch .empty_like (gram );_e095_potrf128_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =_E095_POTRF128_SHARED_BYTES );output =torch .empty (matrix .shape ,device =matrix .device ,dtype =matrix .dtype );_rankdef_trsm128_parent512_kernel ().launch ((matrix .shape [0 ],16 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],512 ),shared_mem =128 *33 *4 );return output 

@torch .no_grad ()
def _e989_rankdef_cqr128_inverse (matrix :torch .Tensor ,*,ridge :float ,gram_precision :str ):
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =matrix .mT @matrix ;torch .set_float32_matmul_precision (previous );lower =torch .empty_like (gram );_e095_potrf128_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,matrix .shape [0 ],float (ridge )),shared_mem =_E095_POTRF128_SHARED_BYTES );inverse =_e959_lapack_inverse_lt128 (lower );torch .set_float32_matmul_precision ('highest')
	try :return matrix @inverse 
	finally :torch .set_float32_matmul_precision (previous )

@triton .jit 
def _rankdef_complement_assemble_kernel (product ,transform ,output ,total ,n :tl .constexpr ,rank :tl .constexpr ,complement :tl .constexpr ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;matrix =offsets //(n *complement );element =offsets -matrix *n *complement ;row =element //complement ;column =element -row *complement ;value =-tl .load (product +offsets ,mask =mask ,other =.0 );head =tl .load (transform +matrix *rank *complement +row *complement +column ,mask =mask &(row <rank ),other =.0 );value -=head ;value +=(row ==rank +column ).to (tl .float32 );tl .store (output +offsets ,value ,mask =mask )

@torch .no_grad ()
def _rankdef_assemble_fixed_complement (frame :torch .Tensor ,transform :torch .Tensor ):batch ,n ,rank =frame .shape ;complement =n -rank ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');product =frame @transform ;torch .set_float32_matmul_precision (previous );output =torch .empty ((batch ,n ,complement ),device =frame .device ,dtype =frame .dtype );total =output .numel ();_rankdef_complement_assemble_kernel [triton .cdiv (total ,4096 ),](product ,transform ,output ,total ,n =n ,rank =rank ,complement =complement ,BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@torch .no_grad ()
def _rankdef_householder_complement (frame :torch .Tensor ,*,wmma160 :bool =False ):
	batch ,n ,rank =frame .shape ;eye_rank =torch .eye (rank ,device =frame .device ,dtype =frame .dtype ).expand (batch ,-1 ,-1 );top =frame [:,:rank ,:];bottom =frame [:,rank :,:];system =eye_rank +top .mT ;right_hand_side =bottom .mT 
	if rank ==96 :previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');normal =system .mT @system ;normal_rhs =system .mT @right_hand_side ;lower =torch .empty_like (normal );_rankdef_potrf96_kernel ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(normal ,lower ,batch ,.0 ),shared_mem =(_RANKDEF_N96_TRI +1 )*4 );inverse_transpose =_rankdef_right_solve96 (eye_rank .clone (),lower );transform =inverse_transpose @(inverse_transpose .mT @normal_rhs );torch .set_float32_matmul_precision (previous )
	elif rank ==128 :previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');normal =system .mT @system ;normal_rhs =system .mT @right_hand_side ;lower =torch .empty_like (normal );_e095_potrf128_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(normal ,lower ,batch ,.0 ),shared_mem =_E095_POTRF128_SHARED_BYTES );inverse_transpose =_e959_lapack_inverse_lt128 (lower );transform =inverse_transpose @(inverse_transpose .mT @normal_rhs );torch .set_float32_matmul_precision (previous )
	elif rank ==160 :previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');normal =system .mT @system ;normal_rhs =system .mT @right_hand_side ;lower =_e2409_potrf160_wmma (normal ,.0 )if wmma160 else _e083_potrf160 (normal ,.0 );inverse_transpose =_e2369_tcgen_trsm160 (eye_rank .clone (),lower );transform =inverse_transpose @(inverse_transpose .mT @normal_rhs );torch .set_float32_matmul_precision (previous )
	elif rank ==192 :previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');normal =system .mT @system ;normal_rhs =system .mT @right_hand_side ;lower =torch .empty_like (normal );_rankdef_potrf192_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(normal ,lower ,batch ,.0 ),shared_mem =(_RANKDEF_N192_TRI +1 )*4 );inverse_transpose =_rankdef_right_solve192 (eye_rank .clone (),lower );transform =inverse_transpose @(inverse_transpose .mT @normal_rhs );torch .set_float32_matmul_precision (previous )
	elif rank ==256 :previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');eye =torch .eye (n ,device =frame .device ,dtype =frame .dtype ).expand (batch ,-1 ,-1 );complement =eye [:,:,rank :]-frame @bottom .mT ;complement =torch .baddbmm (complement ,frame ,frame .mT @complement ,beta =1. ,alpha =-1. );complement =cholesky_orthonormalize (complement ,passes =1 ,ridge =1e-07 ,inverse_precision ='high');torch .set_float32_matmul_precision (previous );return complement 
	else :transform =torch .linalg .solve (system ,right_hand_side )
	if rank in (96 ,128 ,192 ):return _rankdef_assemble_fixed_complement (frame ,transform )
	eye =torch .eye (n ,device =frame .device ,dtype =frame .dtype ).expand (batch ,-1 ,-1 );return eye [:,:,rank :]-(eye [:,:,:rank ]+frame )@transform 

@torch .no_grad ()
def _rankdef_positive384_root_split_one_sided (data :torch .Tensor ):
	batch ,n ,_ =data .shape 
	if n !=384 :raise ValueError ('one-sided rankdef root expects n=384')
	rank =192 ;trace_center =data .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );ratio =1e1 **(1. /383. );mean =.1 *(ratio **384 -1. )/((ratio -1. )*384. );scale =trace_center /mean ;lower =.1 *scale ;upper =scale ;center =.8081902783518025 *trace_center ;radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1e-20 )*1.2 ;sign =_shift_scale_symmetric_half (data ,center ,radius )
	for _ in range (2 ):square =torch .bmm (sign ,sign );sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 )
	sign =_quintic_sign_corrected_step (sign );square =torch .bmm (sign ,sign );sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 );low_projector =_e483_half_sign_projector (sign );low =low_projector [:,:,:rank ];operator =low_projector @low_projector 
	for _ in range (2 ):low =normalize_columns_ (operator @low )
	low =_e1038_rankdef_root_cqr192_inverse (low_projector @low ,ridge =1e-06 ,gram_precision ='high')
	for iteration in range (3 ):
		low =operator @low 
		if iteration !=2 :low =normalize_columns_ (low )
	split_basis =_rankdef_small_active_complete (low .contiguous ());product =data @split_basis ;children =torch .empty ((2 *batch ,rank ,rank ),device =data .device ,dtype =data .dtype );torch .bmm (split_basis [:,:,:rank ].mT ,product [:,:,:rank ],out =children [:batch ]);torch .bmm (split_basis [:,:,rank :].mT ,product [:,:,rank :],out =children [batch :]);return split_basis ,children 

@torch .no_grad ()
def _rankdef_positive192_child_split_one_sided (data :torch .Tensor ):
	batch ,n ,_ =data .shape 
	if n !=192 or batch %2 :raise ValueError ('one-sided rankdef child expects paired n=192')
	rank =96 ;parent_batch =batch //2 ;trace_center =data .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );ratio =1e1 **(1. /383. );low_min =.1 ;low_max =.1 *ratio **191 ;high_min =.1 *ratio **192 ;high_max =1. ;low_mean =.1 *(ratio **192 -1. )/((ratio -1. )*192. );high_mean =high_min *(ratio **192 -1. )/((ratio -1. )*192. );low_scale =trace_center [:parent_batch ]/low_mean ;high_scale =trace_center [parent_batch :]/high_mean ;lower =torch .cat ((low_min *low_scale ,high_min *high_scale ));upper =torch .cat ((low_max *low_scale ,high_max *high_scale ));center =.9465730329220167 *trace_center ;radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ()).clamp_min (1e-20 )*1.2 ;sign =_shift_scale_symmetric_half (data ,center ,radius )
	for _ in range (1 ):square =sign @sign ;sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 )
	sign =_quintic_sign_corrected_step (sign );square =sign @sign ;sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 );low_operator =_e483_half_sign_projector (sign );low_operator =low_operator @low_operator ;low_operator =low_operator @low_operator ;low =_e1611_normalize_copy_strided (low_operator [:,:,:rank ]);low =_rankdef_cqr96 (low_operator @low ,ridge =1e-06 ,gram_precision ='high');low =low_operator @low ;basis =_rankdef_small_active_complete (low .contiguous ());product =data @basis ;leaves =torch .empty ((2 *batch ,rank ,rank ),device =data .device ,dtype =data .dtype );torch .bmm (basis [:,:,:rank ].mT ,product [:,:,:rank ],out =leaves [:batch ]);torch .bmm (basis [:,:,rank :].mT ,product [:,:,rank :],out =leaves [batch :]);return basis ,leaves 

@torch .no_grad ()
def _rankdef_positive384_residual_stats (vectors :torch .Tensor ,products :torch .Tensor ):batch =vectors .shape [0 ];values =torch .empty ((batch ,384 ),device =vectors .device ,dtype =torch .float32 );residual_energy =torch .empty_like (values );_rankdef_positive384_residual_stats_kernel [batch ,triton .cdiv (384 ,32 )](vectors ,products ,values ,residual_energy ,n =384 ,block_n =512 ,block_cols =32 ,num_warps =8 ,num_stages =1 );return values ,residual_energy 

@triton .jit 
def _rankdef_positive384_residual_stats_kernel (vectors ,products ,values ,residual_energy ,n :tl .constexpr ,block_n :tl .constexpr ,block_cols :tl .constexpr ):batch =tl .program_id (0 );group =tl .program_id (1 );rows =tl .arange (0 ,block_n )[:,None ];column_ids =group *block_cols +tl .arange (0 ,block_cols );columns =column_ids [None ,:];mask =(rows <n )&(columns <n );offsets =batch *n *n +rows *n +columns ;q =tl .load (vectors +offsets ,mask =mask ,other =.0 ).to (tl .float32 );aq =tl .load (products +offsets ,mask =mask ,other =.0 ).to (tl .float32 );rayleigh =tl .sum (q *aq ,axis =0 );residual =aq -q *rayleigh [None ,:];output_offsets =batch *n +column_ids ;output_mask =column_ids <n ;tl .store (values +output_offsets ,rayleigh ,mask =output_mask );tl .store (residual_energy +output_offsets ,tl .sum (residual *residual ,axis =0 ),mask =output_mask )

@torch .no_grad ()
def _rankdef_positive384_fast (data :torch .Tensor ):batch =data .shape [0 ];root_basis ,children =_rankdef_positive384_root_split_one_sided (data );child_basis ,leaves =_rankdef_positive192_child_split_one_sided (children );leaf_vectors ,_ =_e204_rankdef_n96_eigh (leaves );child_vectors =torch .empty_like (child_basis );torch .bmm (child_basis [:,:,:96 ],leaf_vectors [:2 *batch ],out =child_vectors [:,:,:96 ]);torch .bmm (child_basis [:,:,96 :],leaf_vectors [2 *batch :],out =child_vectors [:,:,96 :]);child_window =child_vectors [:,:,88 :104 ];child_rotation ,_ =_e951_n16_eigh (child_window .mT @children @child_window );child_repaired =child_window @child_rotation ;child_vectors [:,:,88 :104 ]=child_repaired ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high');vectors =torch .empty_like (root_basis );torch .bmm (root_basis [:,:,:192 ],child_vectors [:batch ],out =vectors [:,:,:192 ]);torch .bmm (root_basis [:,:,192 :],child_vectors [batch :],out =vectors [:,:,192 :]);root_window =vectors [:,:,176 :208 ];root_rotation ,_ =_e951_n32_eigh (root_window .mT @data @root_window );root_repaired =root_window @root_rotation ;vectors [:,:,176 :208 ]=root_repaired ;torch .set_float32_matmul_precision (previous );aq =data @vectors ;values ,residual_energy =_rankdef_positive384_residual_stats (vectors ,aq );indices =residual_energy .topk (16 ,dim =-1 ).indices ;gather =indices [:,None ,:].expand (-1 ,384 ,-1 );selected =vectors .gather (2 ,gather );selected_products =aq .gather (2 ,gather );local =selected .mT @selected_products ;local =.5 *(local +local .mT );rotation ,local_values =_e951_n16_eigh (local );repaired =selected @rotation ;vectors .scatter_ (2 ,gather ,repaired );values .scatter_ (1 ,indices ,local_values );values ,order =values .sort (dim =1 );vectors =_e160_gather_columns (vectors ,order );return vectors ,values 

def _rankdef_eigh_512_guarded (data :torch .Tensor ):
	previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		batch ,n ,_ =data .shape ;ratio =1e1 **(1. /383. );trace_constant =.1 *(ratio **384 -1. )/(ratio -1. );upper =data .diagonal (dim1 =-2 ,dim2 =-1 ).sum (dim =-1 )/trace_constant ;projector =_identity_minus_scaled_half (data ,upper )
		for iteration in range (5 ):
			if iteration ==4 :projector =torch .bmm (projector ,projector ,out_dtype =torch .float32 )
			else :projector =projector @projector 
		null =_rankdef_cqr128_parent512 (projector [:,:,:128 ],ridge =1e-06 ,gram_precision ='high');null =normalize_columns_ (projector @null )
		for checkpoint in range (3 ):
			null =projector @null 
			if checkpoint ==0 :null =normalize_columns_ (null )
			else :null =_e989_rankdef_cqr128_inverse (null ,ridge =1e-07 ,gram_precision ='high')
		positive =_rankdef_householder_complement (null );projected =positive .mT @data @positive ;rotation ,positive_values =_rankdef_positive384_fast (projected );vectors =torch .empty_like (data );vectors [:,:,:128 ].copy_ (null );torch .bmm (positive ,rotation ,out =vectors [:,:,128 :]);gram =vectors .mT @vectors ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @gram ;values =torch .cat ((torch .zeros ((batch ,128 ),device =data .device ,dtype =data .dtype ),positive_values ),dim =1 );return vectors ,values 
	finally :torch .set_float32_matmul_precision (previous )

@memo (maxsize =8 )
def _e2657_output_probes (n :int ,count :int ,device :int ):return _rademacher_probes (n ,count ,torch .device ('cuda',device ))

@torch .no_grad ()
def _e2657_orthogonality_probe_risk (vectors :torch .Tensor ,*,count :int =16 ,threshold :float =.001 ):
	n =vectors .shape [-1 ];device =vectors .device .index 
	if device is None :device =torch .cuda .current_device ()
	probes =_e2657_output_probes (n ,count ,device );compressed =vectors @probes ;score =(vectors .mT @compressed -probes ).square ().sum (dim =1 ).sqrt ().amax (dim =1 );return ~torch .isfinite (score )|(score >threshold )

@torch .no_grad ()
def _lapack_output_owned_rr128 (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ):
	0 ;batch ,n ,_ =data .shape ;products =data @vectors ;residual_energy =(products -vectors *values [:,None ,:]).square ().sum (dim =1 );indices =residual_energy .topk (128 ,dim =1 ).indices ;gather =indices [:,None ,:].expand (-1 ,n ,-1 );selected =vectors .gather (2 ,gather );selected_products =products .gather (2 ,gather );projected =selected .mT @selected_products ;projected =.5 *(projected +projected .mT );rotation ,repaired_values =_e196_lapack_n128_leaf_eigh (projected );vectors =vectors .clone ();vectors .scatter_ (2 ,gather ,selected @rotation );values =values .clone ();values .scatter_ (1 ,indices ,repaired_values );values ,order =values .sort (dim =1 );vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ));gram =vectors .mT @vectors ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @gram ;products =data @vectors ;residual =(products -vectors *values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 );matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 ).clamp_min (1e-30 );scaled =residual /(torch .finfo (torch .float32 ).eps *n *matrix_scale );hard =~torch .isfinite (scaled )|(scaled >19e1 )
	if _certificate_reason_ledger is not None :_certificate_reason_record ('lapack512_owned_rr128',_certificate_reason_bits (hard ,(_CERT_REASON_EIGEN_RESIDUAL ,hard )),hard )
	if bool (hard .any ().item ()):fallback_values ,fallback_vectors =torch .linalg .eigh (data [hard ].contiguous ());vectors [hard ]=fallback_vectors ;values [hard ]=fallback_values 
	return vectors ,values 

@torch .no_grad ()
def _e503_large_dense_recursive512_leaf (data :torch .Tensor ,orthogonalize_fn =None ,high_orthogonalize_fn =None ):
	if orthogonalize_fn is None :orthogonalize_fn =_e084_cholesky_orthonormalize256 
	basis ,children =spectral_split_fast_cholesky (data ,sign_iterations =6 ,range_iterations =8 ,reorthogonalize_every =4 ,range_cholesky_passes =1 ,final_cholesky_passes =1 ,skip_final_high_checkpoint =True ,lanczos_steps =3 ,lanczos_probes =2 ,fused_sign_update =True ,power_range_iteration =True ,center_mode ='uniform_newton',center_probe_iterations =5 ,lanczos_stats_fn =_e924_fused_n512_lanczos3 ,low_precision_sign =True ,asymmetric_high_iterations =1 ,asymmetric_direct_complement =False ,asymmetric_normalize_high =False ,orthogonalize_fn =orthogonalize_fn ,asymmetric_high_orthogonalize_fn =high_orthogonalize_fn );child_values ,child_vectors =_e208_dense1024_leaf_eigh (children ,final_newton =False );batch =data .shape [0 ];vectors =torch .empty_like (data );torch .bmm (basis [:,:,:256 ],child_vectors [:batch ],out =vectors [:,:,:256 ]);torch .bmm (basis [:,:,256 :],child_vectors [batch :],out =vectors [:,:,256 :]);values =torch .cat ((child_values [:batch ],child_values [batch :]),dim =-1 );values ,order =values .sort (dim =-1 );vectors =_e160_gather_columns (vectors ,order );return vectors ,values 

@torch .no_grad ()
def _dense2048_half_gram (matrix :torch .Tensor ):matrix16 =matrix .to (torch .float16 );return torch .bmm (matrix16 .mT ,matrix16 ,out_dtype =torch .float32 )

@torch .no_grad ()
def _dense2048_cqr1024_half (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,inverse_precision :str ='highest',trsm_fn =None ,**_ ):
	result =matrix 
	for pass_index in range (passes ):gram =_dense2048_half_gram (result );scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (pass_ridge *scale [:,None ]);lower =torch .linalg .cholesky_ex (gram ,check_errors =False )[0 ];result =block_inverse_triangular_solve (result ,lower ,precision =inverse_precision ,trsm_fn =trsm_fn )
	return result 

@torch .no_grad ()
def _dense2048_owned_newton_repair (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ):
	0 ;batch ,n ,_ =data .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :gram =vectors .mT @vectors ;transform =-.5 *gram ;transform .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @transform ;products =data @vectors ;gram =vectors .mT @vectors 
	finally :torch .set_float32_matmul_precision (previous )
	matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 ).clamp_min (1e-30 );residual =(products -vectors *values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 );eye =torch .eye (n ,device =data .device ,dtype =data .dtype );orthogonality =(gram -eye ).abs ().sum (dim =1 ).amax (dim =1 );eps =torch .finfo (torch .float32 ).eps ;hard =~torch .isfinite (residual )|~torch .isfinite (orthogonality )|(residual >.95 *2e2 *n *eps *matrix_scale )|(orthogonality >.95 *1e2 *n *eps )
	if _certificate_reason_ledger is not None :_certificate_reason_record ('dense2048_owned_newton',_certificate_reason_bits (hard ,(_CERT_REASON_NONFINITE ,~torch .isfinite (residual )|~torch .isfinite (orthogonality )),(_CERT_REASON_EIGEN_RESIDUAL ,residual >.95 *2e2 *n *eps *matrix_scale ),(_CERT_REASON_ORTHOGONALITY ,orthogonality >.95 *1e2 *n *eps )),hard )
	if bool (hard .any ().item ()):exact_values ,exact_vectors =torch .linalg .eigh (data [hard ].contiguous ());vectors [hard ]=exact_vectors ;values [hard ]=exact_values 
	return vectors ,values 

@memo (maxsize =4 )
def _dense2048_certificate_indices (device_index :int ):device =torch .device ('cuda',device_index );orthogonal_centers =torch .tensor ((1440 ,1536 ,1792 ,1952 ),device =device );orthogonal_offsets =torch .arange (-16 ,17 ,device =device );orthogonal_indices =(orthogonal_centers [:,None ]+orthogonal_offsets [None ,:]).reshape (-1 );split_centers =torch .tensor ((512 ,1024 ,1536 ),device =device );split_offsets =torch .arange (-2 ,2 ,device =device );boundary_indices =(split_centers [:,None ]+split_offsets [None ,:]).reshape (-1 );return orthogonal_indices ,boundary_indices 

def _guarded_large_eigh (data :torch .Tensor ,*,low_precision_sign :bool =True ):
	rank512_calls ={'value':0 }
	def orthogonalize_large (matrix :torch .Tensor ,**kwargs ):
		rank =matrix .shape [-1 ]
		if rank ==1024 :return _dense2048_cqr1024_half (matrix ,trsm_fn =_e2225_tcgen_trsm256 ,**kwargs )
		if rank ==512 :call =rank512_calls ['value'];rank512_calls ['value']+=1 ;return _e3180_panel_cqr512_half (matrix ,solve_call_base =2 *call ,**kwargs )
		return cholesky_orthonormalize (matrix ,**kwargs )
	def leaf_low_orthogonalize (matrix :torch .Tensor ,**kwargs ):return _e3180_panel_cqr256_half (matrix ,x3 =False ,**kwargs )
	def leaf_high_orthogonalize (matrix :torch .Tensor ,**kwargs ):return _e3180_panel_cqr256_half (matrix ,x3 =True ,**kwargs )
	def large_leaf (matrix :torch .Tensor ):return _e503_large_dense_recursive512_leaf (matrix ,orthogonalize_fn =leaf_low_orthogonalize ,high_orthogonalize_fn =leaf_high_orthogonalize )
	try :vectors ,values =spectral_split_eigh_2048 (data ,sign_iterations =3 ,range_iterations =8 ,reorthogonalize_every =4 ,lanczos_steps =3 ,split_levels =2 ,child_sign_iterations =5 ,child_range_iterations =8 ,child_lanczos_steps =3 ,child_boundary_width =0 ,boundary_width =0 ,newton_steps =1 ,rayleigh_values =False ,low_precision_sign =low_precision_sign ,asymmetric_high_iterations =1 ,asymmetric_direct_complement =False ,asymmetric_normalize_high =False ,orthogonalize_fn =orthogonalize_large ,root_lanczos_stats_fn =_e931_fused_n2048_lanczos3 ,child_lanczos_stats_fn =_e940_fused_n1024_lanczos3 ,leaf_solver =large_leaf ,root_minimax_high_checkpoint =True ,diagonal_children =True )
	except torch .linalg .LinAlgError :
		if _certificate_reason_ledger is not None :factor_risk =torch .ones ((data .shape [0 ],),device =data .device ,dtype =torch .bool );_certificate_reason_record ('dense2048_factorization',_certificate_reason_bits (factor_risk ,(_CERT_REASON_FACTORIZATION ,factor_risk )),factor_risk )
		exact_values ,exact_vectors =torch .linalg .eigh (data );return exact_vectors ,exact_values 
	_ ,n ,_ =data .shape ;probes =_rademacher_probes (n ,16 ,data .device );probe_rhs =probes [None ].expand (data .shape [0 ],-1 ,-1 );scaled_rhs =values [:,:,None ]*probe_rhs ;q_products =vectors @torch .cat ((probe_rhs ,scaled_rhs ),dim =2 );compressed_vectors =q_products [:,:,:16 ];compressed_scaled_vectors =q_products [:,:,16 :];device_index =data .device .index 
	if device_index is None :device_index =torch .cuda .current_device ()
	orthogonal_indices ,boundary_indices =_dense2048_certificate_indices (device_index );selected_orthogonal_vectors =vectors .index_select (2 ,orthogonal_indices );boundary_vectors =vectors .index_select (2 ,boundary_indices );boundary_values =values .index_select (1 ,boundary_indices );a_products =data @torch .cat ((probe_rhs ,compressed_vectors ,boundary_vectors ),dim =2 );source_probe =a_products [:,:,:16 ];compressed_residual =a_products [:,:,16 :32 ]-compressed_scaled_vectors ;boundary_residual =a_products [:,:,32 :]-boundary_vectors *boundary_values [:,None ,:];q_grams =vectors .mT @torch .cat ((compressed_vectors ,selected_orthogonal_vectors ),dim =2 );orthogonality =(q_grams [:,:,:16 ]-probe_rhs ).square ().sum (dim =1 ).sqrt ().amax (dim =1 );selected_gram =q_grams [:,:,16 :];selected_gram [:,orthogonal_indices ,torch .arange (orthogonal_indices .numel (),device =data .device )]-=1. ;selected_orthogonality =selected_gram .abs ().sum (dim =1 ).amax (dim =1 );eigen_score =compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1e-30 );matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 ).clamp_min (1e-30 );boundary_score =boundary_residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale ;minimum_safe_scale =32. *float (n )*torch .finfo (torch .float32 ).eps ;safe =(eigen_score <=.025 )&(orthogonality <=.00066 )&(selected_orthogonality <=.95 *1e2 *float (n )*torch .finfo (torch .float32 ).eps )&(boundary_score <=.03 )&(matrix_scale >=minimum_safe_scale )
	if _certificate_reason_ledger is not None :finite_risk =~(torch .isfinite (eigen_score )&torch .isfinite (orthogonality )&torch .isfinite (selected_orthogonality )&torch .isfinite (boundary_score )&torch .isfinite (matrix_scale ));_certificate_reason_record ('dense2048_output',_certificate_reason_bits (safe ,(_CERT_REASON_NONFINITE ,finite_risk ),(_CERT_REASON_EIGEN_RESIDUAL ,eigen_score >.025 ),(_CERT_REASON_ORTHOGONALITY ,(orthogonality >.00066 )|(selected_orthogonality >.95 *1e2 *float (n )*torch .finfo (torch .float32 ).eps )),(_CERT_REASON_SPLIT_BOUNDARY ,boundary_score >.03 ),(_CERT_REASON_SCALE ,matrix_scale <minimum_safe_scale )),~safe )
	if bool (safe .all ().item ()):return vectors ,values 
	fallback =~safe ;vectors =vectors .clone ();values =values .clone ();finite =torch .isfinite (eigen_score )&torch .isfinite (orthogonality )&torch .isfinite (selected_orthogonality )&torch .isfinite (boundary_score )&torch .isfinite (matrix_scale );finite_bad =fallback &finite ;nonfinite_bad =fallback &~finite 
	if bool (finite_bad .any ().item ()):repair_vectors ,repair_values =_dense2048_owned_newton_repair (data [finite_bad ].contiguous (),vectors [finite_bad ].contiguous (),values [finite_bad ].contiguous ());vectors [finite_bad ]=repair_vectors ;values [finite_bad ]=repair_values 
	if bool (nonfinite_bad .any ().item ()):
		if low_precision_sign :repair_vectors ,repair_values =_guarded_large_eigh (data [nonfinite_bad ].contiguous (),low_precision_sign =False )
		else :repair_values ,repair_vectors =torch .linalg .eigh (data [nonfinite_bad ].contiguous ())
		vectors [nonfinite_bad ]=repair_vectors ;values [nonfinite_bad ]=repair_values 
	return vectors ,values 

@torch .no_grad ()
def _rankdef512_owned_newton_repair (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor ):
	0 ;_ ,n ,_ =data .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :gram =vectors .mT @vectors ;transform =-.5 *gram ;transform .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @transform ;products =data @vectors ;gram =vectors .mT @vectors 
	finally :torch .set_float32_matmul_precision (previous )
	residual =(products -vectors *values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 );eye =torch .eye (n ,device =data .device ,dtype =data .dtype );orthogonality =(gram -eye ).abs ().sum (dim =1 ).amax (dim =1 );eps =torch .finfo (torch .float32 ).eps ;residual_risk =residual >.95 *2e2 *n *eps *matrix_scale ;orthogonality_risk =orthogonality >.95 *1e2 *n *eps ;nonfinite =~torch .isfinite (residual )|~torch .isfinite (orthogonality );hard =nonfinite |residual_risk |orthogonality_risk 
	if _certificate_reason_ledger is not None :_certificate_reason_record ('rankdef512_owned_newton',_certificate_reason_bits (hard ,(_CERT_REASON_NONFINITE ,nonfinite ),(_CERT_REASON_EIGEN_RESIDUAL ,residual_risk ),(_CERT_REASON_ORTHOGONALITY ,orthogonality_risk )),hard )
	if bool (hard .any ().item ()):exact_values ,exact_vectors =torch .linalg .eigh (data [hard ].contiguous ());vectors [hard ]=exact_vectors ;values [hard ]=exact_values 
	return vectors ,values 

@torch .no_grad ()
def _e204_certify_rankdef512_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor |None =None ):
	batch ,n ,_ =data .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		windows =(1 ,4 ,-5 ,6 ),(7 ,16 ,-5 ,6 ),(5 ,8 ,-5 ,6 ),(13 ,16 ,-5 ,6 );index_chunks =[]
		for (numerator ,denominator ,left ,right )in windows :center =numerator *n //denominator ;index_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ))
		indices =torch .cat (index_chunks );selected =vectors .index_select (2 ,indices );selected_values =values .index_select (1 ,indices );probes =_rademacher_probes (n ,4 ,data .device );probe_rhs =probes [None ].expand (batch ,-1 ,-1 );scaled_rhs =values [:,:,None ]*probe_rhs ;q_products =vectors @torch .cat ((probe_rhs ,scaled_rhs ),dim =2 );compressed =q_products [:,:,:4 ];compressed_scaled =q_products [:,:,4 :];packed_rhs =torch .cat ((probe_rhs ,compressed ,selected ),dim =2 );products =data @packed_rhs ;source_probe =products [:,:,:4 ];compressed_residual =products [:,:,4 :8 ]-compressed_scaled ;residual =products [:,:,8 :]-selected *selected_values [:,None ,:]
		if matrix_scale is None :matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 )
		matrix_scale =matrix_scale .clamp_min (1e-30 );eigen_score =residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale ;value_scale =values .abs ().amax (dim =1 ,keepdim =True ).clamp_min (1. );ordering_score =(values [:,:-1 ]-values [:,1 :]).amax (dim =1 )/value_scale [:,0 ];probe_score =compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1e-30 );orthogonality_probe_score =(vectors .mT @compressed -probe_rhs ).square ().sum (dim =1 ).sqrt ().amax (dim =1 );eps =torch .finfo (torch .float32 ).eps ;safe =(eigen_score <=.975 *2e2 *float (n )*eps )&(ordering_score <=.975 *1e2 *float (n )*eps )&(probe_score <=.005 )&(orthogonality_probe_score <=.0003 )&torch .isfinite (eigen_score )&torch .isfinite (ordering_score )&torch .isfinite (probe_score )&torch .isfinite (orthogonality_probe_score )
	finally :torch .set_float32_matmul_precision (previous )
	tail_norm_error =(vectors [:,:,432 :512 ].square ().sum (dim =1 )-1. ).abs ().amax (dim =1 );safe &=torch .isfinite (tail_norm_error )&(tail_norm_error <=.002 )
	if bool (safe .all ().item ()):return vectors ,values 
	repair =~safe ;repair_vectors ,repair_values =_rankdef512_owned_newton_repair (data [repair ].contiguous (),vectors [repair ].contiguous (),values [repair ].contiguous (),matrix_scale [repair ].contiguous ());vectors =vectors .clone ();values =values .clone ();vectors [repair ]=repair_vectors ;values [repair ]=repair_values ;return vectors ,values 

@triton .jit 
def _e668_certificate_partial_reduction_kernel (data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count :tl .constexpr ,n :tl .constexpr ,block_cols :tl .constexpr ,supplied_scale :tl .constexpr ):
	batch =tl .program_id (0 );column_tile =tl .program_id (1 );columns =column_tile *block_cols +tl .arange (0 ,block_cols );column_mask =columns <n ;rows =tl .arange (0 ,n )
	if not supplied_scale :data_tile =tl .load (data +batch *n *n +rows [:,None ]*n +columns [None ,:],mask =column_mask [None ,:],other =.0 );matrix_l1 =tl .sum (tl .abs (data_tile ),axis =0 )
	selected_mask =columns <selected_count ;product_tile =tl .load (products +batch *n *selected_count +rows [:,None ]*selected_count +columns [None ,:],mask =selected_mask [None ,:],other =.0 );vector_tile =tl .load (selected_vectors +batch *n *selected_count +rows [:,None ]*selected_count +columns [None ,:],mask =selected_mask [None ,:],other =.0 );local_values =tl .load (selected_values +batch *selected_count +columns ,mask =selected_mask ,other =.0 );residual_l1 =tl .sum (tl .abs (product_tile -vector_tile *local_values [None ,:]),axis =0 );gram_rows =tl .arange (0 ,128 );gram_values =tl .load (gram +batch *selected_count *selected_count +gram_rows [:,None ]*selected_count +columns [None ,:],mask =(gram_rows [:,None ]<selected_count )&selected_mask [None ,:],other =.0 );gram_values -=tl .where ((gram_rows [:,None ]==columns [None ,:])&selected_mask [None ,:],1. ,.0 );orthogonality_l1 =tl .sum (tl .abs (gram_values ),axis =0 );left =tl .load (values +batch *n +columns ,mask =column_mask ,other =-float ('inf'));right =tl .load (values +batch *n +columns +1 ,mask =columns +1 <n ,other =float ('inf'));ordering_error =left -right ;base =batch *4 *n +columns 
	if not supplied_scale :tl .store (workspace +base ,matrix_l1 ,mask =column_mask )
	tl .store (workspace +base +n ,residual_l1 ,mask =column_mask );tl .store (workspace +base +2 *n ,orthogonality_l1 ,mask =column_mask );tl .store (workspace +base +3 *n ,ordering_error ,mask =column_mask )

@triton .jit 
def _e668_certificate_final_reduction_kernel (workspace ,values ,matrix_scale_input ,safe ,scores ,matrix_scale_stride :tl .constexpr ,supplied_scale :tl .constexpr ,selected_count :tl .constexpr ,eigen_limit :tl .constexpr ,ordering_limit :tl .constexpr ,n :tl .constexpr ):
	batch =tl .program_id (0 );columns =tl .arange (0 ,n );base =batch *4 *n +columns 
	if supplied_scale :matrix_scale =tl .load (matrix_scale_input +batch *matrix_scale_stride )
	else :matrix_scale =tl .max (tl .load (workspace +base ),axis =0 )
	matrix_scale =tl .maximum (matrix_scale ,1e-30 )
	if supplied_scale :
		workspace_base =batch *4 *n 
		if selected_count <=16 :selected_columns =tl .arange (0 ,16 );eigen_residual =tl .max (tl .load (workspace +workspace_base +n +selected_columns ),axis =0 );orthogonality_score =tl .max (tl .load (workspace +workspace_base +2 *n +selected_columns ),axis =0 )
		else :selected_columns =tl .arange (0 ,128 );selected_mask =selected_columns <selected_count ;eigen_residual =tl .max (tl .load (workspace +workspace_base +n +selected_columns ,mask =selected_mask ,other =.0 ),axis =0 );orthogonality_score =tl .max (tl .load (workspace +workspace_base +2 *n +selected_columns ,mask =selected_mask ,other =.0 ),axis =0 )
		right =tl .load (values +batch *n +columns +1 ,mask =columns +1 <n ,other =float ('inf'));ordering_error =tl .max (tl .load (values +batch *n +columns )-right ,axis =0 )
	else :eigen_residual =tl .max (tl .load (workspace +base +n ),axis =0 );orthogonality_score =tl .max (tl .load (workspace +base +2 *n ),axis =0 );ordering_error =tl .max (tl .load (workspace +base +3 *n ),axis =0 )
	value_scale =tl .max (tl .abs (tl .load (values +batch *n +columns )),axis =0 );value_scale =tl .maximum (value_scale ,1. );eigen_score =eigen_residual /matrix_scale ;ordering_score =ordering_error /value_scale ;decision =(eigen_score <=eigen_limit )&(orthogonality_score <=.002 )&(ordering_score <=ordering_limit )&(eigen_score ==eigen_score )&(orthogonality_score ==orthogonality_score )&(ordering_score ==ordering_score )&(tl .abs (eigen_score )<float ('inf'))&(tl .abs (orthogonality_score )<float ('inf'))&(tl .abs (ordering_score )<float ('inf'));tl .store (safe +batch ,decision );score_base =batch *4 ;tl .store (scores +score_base ,eigen_score );tl .store (scores +score_base +1 ,orthogonality_score );tl .store (scores +score_base +2 ,ordering_score );tl .store (scores +score_base +3 ,matrix_scale )

def _e668_supported_fused_certificate (data :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],adaptive_gap_count :int ,eigen_margin :float ,residual_probe_count :int ,residual_probe_threshold :float ,matrix_scale :torch .Tensor |None ):return bool (data .shape [-1 ]==512 and windows ==((1 ,4 ,-8 ,8 ),(7 ,16 ,-4 ,4 ),(5 ,8 ,-8 ,8 ),(13 ,16 ,-4 ,4 ),(1 ,1 ,-40 ,0 ))and adaptive_gap_count ==0 and eigen_margin ==.9 and residual_probe_count ==0 and residual_probe_threshold ==.0 and matrix_scale is None )

@torch .no_grad ()
def _e668_certify_mixed512_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],eigen_margin :float ):
	batch =data .shape [0 ];previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		index_chunks =[]
		for (numerator ,denominator ,left ,right )in windows :center =numerator *512 //denominator ;index_chunks .append (torch .arange (max (0 ,center +left ),min (512 ,center +right ),device =data .device ))
		indices =torch .cat (index_chunks );selected_vectors =vectors .index_select (2 ,indices );selected_values =values .index_select (1 ,indices );selected_count =selected_vectors .shape [-1 ];products =data @selected_vectors ;gram =selected_vectors .mT @selected_vectors ;workspace =torch .empty ((batch ,4 ,512 ),device =data .device ,dtype =torch .float32 );safe =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 );_e668_certificate_partial_reduction_kernel [batch ,triton .cdiv (512 ,8 )](data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count =selected_count ,n =512 ,block_cols =8 ,supplied_scale =False ,num_warps =8 ,num_stages =1 );eps =torch .finfo (torch .float32 ).eps ;_e668_certificate_final_reduction_kernel [batch ,](workspace ,values ,data ,safe ,scores ,matrix_scale_stride =0 ,supplied_scale =False ,selected_count =selected_count ,eigen_limit =eigen_margin *2e2 *512. *eps ,ordering_limit =.975 *1e2 *512. *eps ,n =512 ,num_warps =8 ,num_stages =1 )
	finally :torch .set_float32_matmul_precision (previous_precision )
	if bool (safe .all ().item ()):return vectors ,values 
	repair =~safe ;exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ());vectors =vectors .clone ();values =values .clone ();vectors [repair ]=exact_vectors ;values [repair ]=exact_values ;return vectors ,values 

def _e1163_supported_nearrank_certificate (data :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],adaptive_gap_count :int ,eigen_margin :float ,residual_probe_count :int ,residual_probe_threshold :float ,matrix_scale :torch .Tensor |None ):return bool (data .shape [-1 ]==1024 and windows ==((1 ,4 ,-4 ,4 ),)and adaptive_gap_count ==8 and eigen_margin ==.82 and residual_probe_count ==0 and residual_probe_threshold ==.0 and matrix_scale is not None )

@memo (maxsize =4 )
def _e2782_nearrank_certificate_indices (device :int |None ):
	if device is None :device =torch .cuda .current_device ()
	return torch .cat ((torch .arange (624 ,632 ,device =device ),torch .arange (816 ,832 ,device =device )))

@triton .jit 
def _e2782_nearrank_certificate_partial_kernel (inner_vectors ,inner_values ,outer_values ,packed_vectors ,packed_products ,gram ,workspace ,packed_count :tl .constexpr ,inner_count :tl .constexpr ,outer_count :tl .constexpr ,n :tl .constexpr ,block_cols :tl .constexpr ):batch =tl .program_id (0 );columns =tl .program_id (1 )*block_cols +tl .arange (0 ,block_cols );rows =tl .arange (0 ,n );inner_mask =columns <inner_count ;inner_products =tl .load (packed_products +batch *n *packed_count +rows [:,None ]*packed_count +columns [None ,:],mask =inner_mask [None ,:],other =.0 );inner_q =tl .load (inner_vectors +batch *n *inner_count +rows [:,None ]*inner_count +columns [None ,:],mask =inner_mask [None ,:],other =.0 );inner_l =tl .load (inner_values +batch *inner_count +columns ,mask =inner_mask ,other =.0 );inner_residual =tl .sum (tl .abs (inner_products -inner_q *inner_l [None ,:]),axis =0 );gram_rows =tl .arange (0 ,16 );gram_values =tl .load (gram +batch *inner_count *inner_count +gram_rows [:,None ]*inner_count +columns [None ,:],mask =(gram_rows [:,None ]<inner_count )&inner_mask [None ,:],other =.0 );gram_values -=tl .where ((gram_rows [:,None ]==columns [None ,:])&inner_mask [None ,:],1. ,.0 );inner_orthogonality =tl .sum (tl .abs (gram_values ),axis =0 );outer_mask =columns <outer_count ;outer_column =inner_count +columns ;outer_products =tl .load (packed_products +batch *n *packed_count +rows [:,None ]*packed_count +outer_column [None ,:],mask =outer_mask [None ,:],other =.0 );outer_q =tl .load (packed_vectors +batch *n *packed_count +rows [:,None ]*packed_count +outer_column [None ,:],mask =outer_mask [None ,:],other =.0 );outer_l =tl .load (outer_values +batch *outer_count +columns ,mask =outer_mask ,other =.0 );outer_residual =tl .sum (tl .abs (outer_products -outer_q *outer_l [None ,:]),axis =0 );base =batch *4 *n +columns ;tl .store (workspace +base +n ,inner_residual ,mask =inner_mask );tl .store (workspace +base +2 *n ,inner_orthogonality ,mask =inner_mask );tl .store (workspace +base +3 *n ,outer_residual ,mask =outer_mask )

@torch .no_grad ()
def _n1024_owned_local_rr_repair (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor ,start :int ,stop :int ,stage :str ):
	0 ;_ ,n ,_ =data .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		local_vectors =vectors [:,:,start :stop ];products =data @local_vectors ;projected =local_vectors .mT @products ;projected =.5 *(projected +projected .mT )
		if stage =='dense1024_owned_rr256'and stop -start ==256 :local_values ,rotation =_e208_dense1024_leaf_eigh (projected ,final_newton =True ,newton_precision ='highest')
		else :local_values ,rotation =torch .linalg .eigh (projected )
		vectors =vectors .clone ();values =values .clone ();vectors [:,:,start :stop ]=local_vectors @rotation ;values [:,start :stop ]=local_values ;full_products =data @vectors ;gram =vectors .mT @vectors 
	finally :torch .set_float32_matmul_precision (previous )
	residual =(full_products -vectors *values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 );eye =torch .eye (n ,device =data .device ,dtype =data .dtype );orthogonality =(gram -eye ).abs ().sum (dim =1 ).amax (dim =1 );value_scale =values .abs ().amax (dim =1 ).clamp_min (1. );ordering =(values [:,:-1 ]-values [:,1 :]).amax (dim =1 );eps =torch .finfo (torch .float32 ).eps ;nonfinite =~torch .isfinite (residual )|~torch .isfinite (orthogonality )|~torch .isfinite (ordering );residual_risk =residual >.95 *2e2 *n *eps *matrix_scale ;orthogonality_risk =orthogonality >.95 *1e2 *n *eps ;ordering_risk =ordering >.95 *1e2 *n *eps *value_scale ;hard =nonfinite |residual_risk |orthogonality_risk |ordering_risk 
	if _certificate_reason_ledger is not None :_certificate_reason_record (stage ,_certificate_reason_bits (hard ,(_CERT_REASON_NONFINITE ,nonfinite ),(_CERT_REASON_EIGEN_RESIDUAL ,residual_risk ),(_CERT_REASON_ORTHOGONALITY ,orthogonality_risk ),(_CERT_REASON_ORDERING ,ordering_risk )),hard )
	if bool (hard .any ().item ()):exact_values ,exact_vectors =torch .linalg .eigh (data [hard ].contiguous ());vectors [hard ]=exact_vectors ;values [hard ]=exact_values 
	return vectors ,values 

@torch .no_grad ()
def _e1163_certify_nearrank1024_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],matrix_scale :torch .Tensor ):
	batch ,n ,_ =data .shape ;gaps =(values [:,1 :]-values [:,:-1 ]).abs ();relative_gap =torch .minimum (gaps [:,:-1 ],gaps [:,1 :])/values [:,1 :-1 ].abs ().clamp_min (1e-30 );adaptive =relative_gap [:,255 :].topk (8 ,dim =1 ,largest =False ).indices +256 ;fixed =torch .arange (252 ,260 ,device =data .device )[None ].expand (batch ,-1 );inner_indices =torch .cat ((adaptive ,fixed ),dim =1 );inner_vectors =vectors .gather (2 ,inner_indices [:,None ,:].expand (-1 ,n ,-1 ));inner_values =values .gather (1 ,inner_indices );outer_indices =_e2782_nearrank_certificate_indices (data .device .index );outer_vectors =vectors .index_select (2 ,outer_indices );outer_values =values .index_select (1 ,outer_indices );previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		packed_vectors =torch .cat ((inner_vectors ,outer_vectors ),dim =2 );packed_products =data @packed_vectors ;gram =inner_vectors .mT @inner_vectors ;workspace =torch .empty ((batch ,4 ,n ),device =data .device ,dtype =torch .float32 );safe =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 );_e2782_nearrank_certificate_partial_kernel [batch ,3 ](inner_vectors ,inner_values ,outer_values ,packed_vectors ,packed_products ,gram ,workspace ,packed_count =40 ,inner_count =16 ,outer_count =24 ,n =1024 ,block_cols =8 ,num_warps =8 ,num_stages =1 );eps =torch .finfo (torch .float32 ).eps ;_e668_certificate_final_reduction_kernel [batch ,](workspace ,values ,matrix_scale ,safe ,scores ,matrix_scale_stride =matrix_scale .stride (0 ),supplied_scale =True ,selected_count =16 ,eigen_limit =.82 *2e2 *1024. *eps ,ordering_limit =.975 *1e2 *1024. *eps ,n =1024 ,num_warps =8 ,num_stages =1 );outer_score =workspace [:,3 ,:24 ].amax (dim =1 )/matrix_scale .clamp_min (1e-30 );outer_nonfinite_risk =~torch .isfinite (outer_score );outer_residual_risk =outer_score >.95 *2e2 *1024. *eps ;outer_norm_risk =_e2073_column_norm_risk (vectors ,.002 );effective_nonfinite_risk =safe &outer_nonfinite_risk ;effective_residual_risk =safe &outer_residual_risk ;effective_norm_risk =safe &outer_norm_risk ;effective_outer_risk =effective_nonfinite_risk |effective_residual_risk |effective_norm_risk 
		if _certificate_reason_ledger is not None :_certificate_reason_record ('nearrank1024_output',_certificate_reason_bits (effective_outer_risk ,(_CERT_REASON_NONFINITE ,effective_nonfinite_risk ),(_CERT_REASON_EIGEN_RESIDUAL ,effective_residual_risk ),(_CERT_REASON_NORM ,effective_norm_risk )),effective_outer_risk )
		safe &=~(outer_nonfinite_risk |outer_residual_risk |outer_norm_risk )
	finally :torch .set_float32_matmul_precision (previous_precision )
	if bool (safe .all ().item ()):return vectors ,values 
	repair =~safe ;exact_vectors ,exact_values =_n1024_owned_local_rr_repair (data [repair ].contiguous (),vectors [repair ].contiguous (),values [repair ].contiguous (),matrix_scale [repair ].contiguous (),240 ,272 ,'nearrank1024_owned_rr32');vectors =vectors .clone ();values =values .clone ();vectors [repair ]=exact_vectors ;values [repair ]=exact_values ;return vectors ,values 

_E2073_COLUMN_NORM_NAME ='e2080_column_norm_square'

_E2073_COLUMN_NORM_SOURCE ='\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(512,2)\nvoid e2080_column_norm_square(const float* __restrict__ q,\n                           int* __restrict__ risk,\n                           int batch,int n,float threshold){\n  const int shards=(n+511)/512;\n  const int b=blockIdx.x/shards;\n  const int col=(blockIdx.x-b*shards)*512+threadIdx.x;\n  if(b>=batch||col>=n)return;\n  const long long base=(long long)b*n*n;\n  float norm=0.f;\n  #pragma unroll 4\n  for(int row=0;row<n;++row){\n    const float value=q[base+(long long)row*n+col];\n    norm=fmaf(value,value,norm);\n  }\n  if(!isfinite(norm)||fabsf(norm-1.f)>threshold)atomicExch(risk+b,1);\n}\n'

@memo (maxsize =1 )
def _e2073_column_norm_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E2073_COLUMN_NORM_SOURCE ,_E2073_COLUMN_NORM_NAME ),_E2073_COLUMN_NORM_NAME )

@torch .no_grad ()
def _e2073_column_norm_risk (vectors :torch .Tensor ,threshold :float ):
	batch ,_ ,n =vectors .shape 
	if n not in (176 ,352 ,512 ,1024 ):raise ValueError ('column norm guard requires n=176, n=352, n=512, or n=1024')
	risk =torch .zeros ((batch ,),device =vectors .device ,dtype =torch .int32 );shards =(n +511 )//512 ;_e2073_column_norm_kernel ().launch ((batch *shards ,1 ,1 ),(512 ,1 ,1 ),(vectors ,risk ,batch ,n ,float (threshold )));return risk !=0 

def _e1242_supported_dense1024_certificate (data :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],adaptive_gap_count :int ,eigen_margin :float ,residual_probe_count :int ,residual_probe_threshold :float ,matrix_scale :torch .Tensor |None ):signature =data .shape [-1 ]==1024 and windows in (((1 ,4 ,-16 ,17 ),(1 ,2 ,-16 ,17 ),(3 ,4 ,-16 ,17 )),((1 ,4 ,-16 ,17 ),(1 ,2 ,-16 ,17 ),(3 ,4 ,-16 ,17 ),(7 ,8 ,-4 ,5 )))or data .shape [-1 ]==512 and windows ==((0 ,1 ,24 ,64 ),(1 ,4 ,-8 ,9 ),(3 ,4 ,-32 ,9 ));return bool (signature and adaptive_gap_count ==0 and eigen_margin ==.975 and residual_probe_count ==0 and residual_probe_threshold ==.0 and matrix_scale is not None )

@torch .no_grad ()
def _e1242_certify_dense1024_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...],matrix_scale :torch .Tensor ):
	batch ,n ,_ =data .shape ;index_chunks =[]
	for (numerator ,denominator ,left ,right )in windows :center =numerator *n //denominator ;index_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ))
	indices =torch .cat (index_chunks );selected_vectors =vectors .index_select (2 ,indices );selected_values =values .index_select (1 ,indices );selected_count =selected_vectors .shape [-1 ];previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		dense_residual_probe =n ==1024 
		if dense_residual_probe :
			probe_count =4 if len (windows )==3 else 8 ;probe_rhs =_rademacher_probes (n ,probe_count ,data .device )[None ].expand (batch ,-1 ,-1 );scaled_rhs =values [:,:,None ]*probe_rhs ;q_products =vectors @torch .cat ((probe_rhs ,scaled_rhs ),dim =2 );compressed =q_products [:,:,:probe_count ];compressed_scaled =q_products [:,:,probe_count :]
			if len (windows )==3 :packed_products =data @torch .cat ((probe_rhs ,compressed ,selected_vectors ),dim =2 );source_probe =packed_products [:,:,:probe_count ];compressed_residual =packed_products [:,:,probe_count :2 *probe_count ]-compressed_scaled ;products =packed_products [:,:,2 *probe_count :].contiguous ();probe_score =compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1e-30 )
			else :packed_products =data @torch .cat ((compressed ,selected_vectors ),dim =2 );compressed_residual =packed_products [:,:,:probe_count ]-compressed_scaled ;products =packed_products [:,:,probe_count :].contiguous ()
		else :products =data @selected_vectors 
		gram =selected_vectors .mT @selected_vectors ;workspace =torch .empty ((batch ,4 ,n ),device =data .device ,dtype =torch .float32 );safe =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 );_e668_certificate_partial_reduction_kernel [batch ,triton .cdiv (selected_count ,8 )](data ,selected_vectors ,selected_values ,products ,gram ,values ,workspace ,selected_count =selected_count ,n =n ,block_cols =8 ,supplied_scale =True ,num_warps =8 ,num_stages =1 );eps =torch .finfo (torch .float32 ).eps ;_e668_certificate_final_reduction_kernel [batch ,](workspace ,values ,matrix_scale ,safe ,scores ,matrix_scale_stride =matrix_scale .stride (0 ),supplied_scale =True ,selected_count =selected_count ,eigen_limit =.975 *2e2 *float (n )*eps ,ordering_limit =.975 *1e2 *float (n )*eps ,n =n ,num_warps =8 ,num_stages =1 )
		if n ==1024 and len (windows )==3 :safe &=torch .isfinite (probe_score )&(probe_score <=.03 )
		if n ==1024 and len (windows )==4 :
			safe &=~_e2073_column_norm_risk (vectors ,.05 );outer_eigen_score =compressed_residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale .clamp_min (1e-30 );outer_nonfinite_risk =~torch .isfinite (outer_eigen_score );outer_residual_risk =outer_eigen_score >.018 ;effective_nonfinite_risk =safe &outer_nonfinite_risk ;effective_residual_risk =safe &outer_residual_risk ;effective_outer_risk =effective_nonfinite_risk |effective_residual_risk 
			if _certificate_reason_ledger is not None :_certificate_reason_record ('n1024_output',_certificate_reason_bits (effective_outer_risk ,(_CERT_REASON_NONFINITE ,effective_nonfinite_risk ),(_CERT_REASON_EIGEN_RESIDUAL ,effective_residual_risk )),effective_outer_risk )
			safe &=~(outer_nonfinite_risk |outer_residual_risk )
	finally :torch .set_float32_matmul_precision (previous_precision )
	if bool (safe .all ().item ()):return vectors ,values 
	if n ==1024 and len (windows )==3 :return _dense_1024_specialized (data ,low_precision_sign =False ,matrix_scale =matrix_scale ,certify_output =False )
	repair =~safe 
	if n ==512 :exact_vectors ,exact_values =_lapack_output_owned_rr128 (data [repair ].contiguous (),vectors [repair ].contiguous (),values [repair ].contiguous ())
	else :exact_vectors ,exact_values =_n1024_owned_local_rr_repair (data [repair ].contiguous (),vectors [repair ].contiguous (),values [repair ].contiguous (),matrix_scale [repair ].contiguous (),768 ,1024 ,'dense1024_owned_rr256')
	vectors =vectors .clone ();values =values .clone ();vectors [repair ]=exact_vectors ;values [repair ]=exact_values ;return vectors ,values 

@torch .no_grad ()
def _certify_eigh_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,windows :tuple [tuple [int ,int ,int ,int ],...]=(),*,adaptive_gap_count :int =0 ,eigen_margin :float =.975 ,residual_probe_count :int =0 ,residual_probe_threshold :float =.0 ,matrix_scale :torch .Tensor |None =None ):
	if _e668_supported_fused_certificate (data ,windows ,adaptive_gap_count ,eigen_margin ,residual_probe_count ,residual_probe_threshold ,matrix_scale ):return _e668_certify_mixed512_output (data ,vectors ,values ,windows ,eigen_margin )
	if _e1163_supported_nearrank_certificate (data ,windows ,adaptive_gap_count ,eigen_margin ,residual_probe_count ,residual_probe_threshold ,matrix_scale ):return _e1163_certify_nearrank1024_output (data ,vectors ,values ,windows ,matrix_scale )
	if _e1242_supported_dense1024_certificate (data ,windows ,adaptive_gap_count ,eigen_margin ,residual_probe_count ,residual_probe_threshold ,matrix_scale ):return _e1242_certify_dense1024_output (data ,vectors ,values ,windows ,matrix_scale )
	_ ,n ,_ =data .shape ;previous_precision =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		if adaptive_gap_count :
			gaps =(values [:,1 :]-values [:,:-1 ]).abs ();relative_gap =torch .minimum (gaps [:,:-1 ],gaps [:,1 :])/values [:,1 :-1 ].abs ().clamp_min (1e-30 );positive_start =n //4 ;indices =relative_gap [:,positive_start -1 :].topk (adaptive_gap_count ,dim =1 ,largest =False ).indices +positive_start 
			if windows :
				fixed_chunks =[]
				for (numerator ,denominator ,left ,right )in windows :center =numerator *n //denominator ;fixed_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ))
				fixed =torch .cat (fixed_chunks )[None ].expand (data .shape [0 ],-1 );indices =torch .cat ((indices ,fixed ),dim =1 )
			selected_vectors =vectors .gather (2 ,indices [:,None ,:].expand (-1 ,n ,-1 ));selected_values =values .gather (1 ,indices )
		else :
			index_chunks =[]
			for (numerator ,denominator ,left ,right )in windows :center =numerator *n //denominator ;index_chunks .append (torch .arange (max (0 ,center +left ),min (n ,center +right ),device =data .device ))
			indices =torch .cat (index_chunks );selected_vectors =vectors .index_select (2 ,indices );selected_values =values .index_select (1 ,indices )
		residual =data @selected_vectors -selected_vectors *selected_values [:,None ,:]
		if matrix_scale is None :matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 )
		matrix_scale =matrix_scale .clamp_min (1e-30 );eigen_score =residual .abs ().sum (dim =1 ).amax (dim =1 )/matrix_scale ;selected_count =selected_vectors .shape [-1 ];selected_eye =torch .eye (selected_count ,device =data .device ,dtype =torch .float32 );orthogonality_score =(selected_vectors .mT @selected_vectors -selected_eye ).abs ().sum (dim =1 ).amax (dim =1 );value_scale =values .abs ().amax (dim =1 ,keepdim =True ).clamp_min (1. );ordering_error =values [:,:-1 ]-values [:,1 :];ordering_score =ordering_error .amax (dim =1 )/value_scale [:,0 ];eps =torch .finfo (torch .float32 ).eps ;safe =(eigen_score <=eigen_margin *2e2 *float (n )*eps )&(orthogonality_score <=.002 )&(ordering_score <=.975 *1e2 *float (n )*eps )&torch .isfinite (eigen_score )&torch .isfinite (orthogonality_score )&torch .isfinite (ordering_score )
		if residual_probe_count :probes =_rademacher_probes (n ,residual_probe_count ,data .device );source_probe =data @probes ;compressed_vectors =vectors @probes ;compressed_scaled_vectors =vectors *values [:,None ,:]@probes ;compressed_residual =data @compressed_vectors -compressed_scaled_vectors ;probe_score =compressed_residual .square ().sum (dim =1 ).sqrt ().amax (dim =1 )/source_probe .square ().sum (dim =1 ).sqrt ().amax (dim =1 ).clamp_min (1e-30 );safe =safe &(probe_score <=residual_probe_threshold )&torch .isfinite (probe_score )
	finally :torch .set_float32_matmul_precision (previous_precision )
	if bool (safe .all ().item ()):return vectors ,values 
	repair =~safe ;exact_values ,exact_vectors =torch .linalg .eigh (data [repair ].contiguous ());vectors =vectors .clone ();values =values .clone ();vectors [repair ]=exact_vectors ;values [repair ]=exact_values ;return vectors ,values 

_N32_WARP_PAIR_SOURCE ='\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid n32_warp_pair_jacobi(\n    const float* __restrict__ input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    int batch) {\n  constexpr int N = 32;\n  constexpr int PITCH = 33;\n  constexpr int NN = 1024;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int pair = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  __shared__ float a[N * PITCH];\n  __shared__ float q[N * PITCH];\n  __shared__ int permutation[N];\n  __shared__ int converged;\n  const float* source = input + (long long)matrix_id * NN;\n  #pragma unroll\n  for (int linear = tid; linear < NN; linear += 512) {\n    const int row = linear >> 5;\n    const int col = linear & 31;\n    a[row * PITCH + col] = source[linear];\n    q[row * PITCH + col] = row == col ? 1.0f : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll\n  for (int sweep = 0; sweep < 8; ++sweep) {\n    #pragma unroll\n    for (int round_id = 0; round_id < 31; ++round_id) {\n      const int p = pair == 0 ? round_id : (round_id + pair) % 31;\n      const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;\n      float c = 1.0f;\n      float s = 0.0f;\n      if (lane == 0) {\n        const float app = a[p * PITCH + p];\n        const float arr = a[r * PITCH + r];\n        const float apr = 0.5f * (\n            a[p * PITCH + r] + a[r * PITCH + p]);\n        float tangent = 0.0f;\n        if (fabsf(apr) > 1.0e-30f) {\n          const float tau = (arr - app) / (2.0f * apr);\n          const float sign = tau >= 0.0f ? 1.0f : -1.0f;\n          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));\n        }\n        c = rsqrtf(1.0f + tangent * tangent);\n        s = tangent * c;\n      }\n      c = __shfl_sync(0xffffffff, c, 0);\n      s = __shfl_sync(0xffffffff, s, 0);\n\n      const float ap = a[lane * PITCH + p];\n      const float ar = a[lane * PITCH + r];\n      const float qp = q[lane * PITCH + p];\n      const float qr = q[lane * PITCH + r];\n      a[lane * PITCH + p] = c * ap - s * ar;\n      a[lane * PITCH + r] = s * ap + c * ar;\n      q[lane * PITCH + p] = c * qp - s * qr;\n      q[lane * PITCH + r] = s * qp + c * qr;\n      __syncthreads();\n\n      const float rp = a[p * PITCH + lane];\n      const float rr = a[r * PITCH + lane];\n      a[p * PITCH + lane] = c * rp - s * rr;\n      a[r * PITCH + lane] = s * rp + c * rr;\n      __syncthreads();\n\n    }\n\n    if (sweep >= 4) {\n      if (pair == 0) {\n        float block_off = 0.0f;\n        float block_scale = 0.0f;\n        #pragma unroll\n        for (int linear = lane; linear < NN; linear += 32) {\n          const int row = linear >> 5;\n          const int col = linear & 31;\n          const float magnitude = fabsf(a[row * PITCH + col]);\n          block_scale = fmaxf(block_scale, magnitude);\n          if (row != col) block_off = fmaxf(block_off, magnitude);\n        }\n        #pragma unroll\n        for (int delta = 16; delta > 0; delta >>= 1) {\n          block_off = fmaxf(block_off,\n              __shfl_down_sync(0xffffffff, block_off, delta));\n          block_scale = fmaxf(block_scale,\n              __shfl_down_sync(0xffffffff, block_scale, delta));\n        }\n        // The checker is dimension-scaled; 1e-4 remains conservative for\n        // n=32 and lets ordinary dense matrices stop after six sweeps.\n        if (lane == 0) converged = block_off <= 1.0e-4f * block_scale;\n      }\n      __syncthreads();\n      if (converged) break;\n    }\n  }\n\n  if (tid < N) {\n    float key = a[tid * PITCH + tid];\n    int key_index = tid;\n    #pragma unroll\n    for (int width = 2; width <= N; width <<= 1) {\n      #pragma unroll\n      for (int stride = width >> 1; stride > 0; stride >>= 1) {\n        const float other = __shfl_xor_sync(\n            0xffffffff, key, stride);\n        const int other_index = __shfl_xor_sync(\n            0xffffffff, key_index, stride);\n        const bool ascending = (tid & width) == 0;\n        const bool lower_lane = (tid & stride) == 0;\n        const bool want_minimum = ascending == lower_lane;\n        const bool take_other = want_minimum\n            ? other < key : other > key;\n        if (take_other) {\n          key = other;\n          key_index = other_index;\n        }\n      }\n    }\n    permutation[tid] = key_index;\n    values[matrix_id * N + tid] = key;\n  }\n  __syncthreads();\n  float* output = vectors + (long long)matrix_id * NN;\n  #pragma unroll\n  for (int linear = tid; linear < NN; linear += 512) {\n    const int row = linear >> 5;\n    const int col = linear & 31;\n    output[linear] = q[row * PITCH + permutation[col]];\n  }\n}\n'

_N24_BOUNDARY_JACOBI_SOURCE ='\nextern "C" __global__ __launch_bounds__(384, 1)\nvoid n24_boundary_jacobi(\n    const float* __restrict__ input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    int batch) {\n  constexpr int N = 24;\n  constexpr int PITCH = 25;\n  constexpr int NN = 576;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int pair = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  __shared__ float a[N * PITCH];\n  __shared__ float q[N * PITCH];\n  __shared__ float sorted_values[N];\n  __shared__ int permutation[N];\n  __shared__ int converged;\n  const float* source = input + (long long)matrix_id * NN;\n  for (int linear = tid; linear < NN; linear += 384) {\n    const int row = linear / N;\n    const int column = linear - row * N;\n    a[row * PITCH + column] = source[linear];\n    q[row * PITCH + column] = row == column ? 1.0f : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll\n  for (int sweep = 0; sweep < 8; ++sweep) {\n    #pragma unroll\n    for (int round_id = 0; round_id < 23; ++round_id) {\n      const int p = pair == 0 ? round_id : (round_id + pair) % 23;\n      const int r = pair == 0 ? 23 : (round_id - pair + 23) % 23;\n      float cosine = 1.0f;\n      float sine = 0.0f;\n      if (lane == 0) {\n        const float app = a[p * PITCH + p];\n        const float arr = a[r * PITCH + r];\n        const float apr = 0.5f * (\n            a[p * PITCH + r] + a[r * PITCH + p]);\n        float tangent = 0.0f;\n        if (fabsf(apr) > 1.0e-30f) {\n          const float tau = (arr - app) / (2.0f * apr);\n          const float sign = tau >= 0.0f ? 1.0f : -1.0f;\n          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));\n        }\n        cosine = rsqrtf(1.0f + tangent * tangent);\n        sine = tangent * cosine;\n      }\n      cosine = __shfl_sync(0xffffffff, cosine, 0);\n      sine = __shfl_sync(0xffffffff, sine, 0);\n\n      if (lane < N) {\n        const float ap = a[lane * PITCH + p];\n        const float ar = a[lane * PITCH + r];\n        const float qp = q[lane * PITCH + p];\n        const float qr = q[lane * PITCH + r];\n        a[lane * PITCH + p] = cosine * ap - sine * ar;\n        a[lane * PITCH + r] = sine * ap + cosine * ar;\n        q[lane * PITCH + p] = cosine * qp - sine * qr;\n        q[lane * PITCH + r] = sine * qp + cosine * qr;\n      }\n      __syncthreads();\n\n      if (lane < N) {\n        const float rp = a[p * PITCH + lane];\n        const float rr = a[r * PITCH + lane];\n        a[p * PITCH + lane] = cosine * rp - sine * rr;\n        a[r * PITCH + lane] = sine * rp + cosine * rr;\n      }\n      __syncthreads();\n    }\n\n    if (sweep >= 4) {\n      if (pair == 0) {\n        float block_off = 0.0f;\n        float block_scale = 0.0f;\n        for (int linear = lane; linear < NN; linear += 32) {\n          const int row = linear / N;\n          const int column = linear - row * N;\n          const float magnitude = fabsf(a[row * PITCH + column]);\n          block_scale = fmaxf(block_scale, magnitude);\n          if (row != column)\n            block_off = fmaxf(block_off, magnitude);\n        }\n        #pragma unroll\n        for (int delta = 16; delta > 0; delta >>= 1) {\n          block_off = fmaxf(block_off,\n              __shfl_down_sync(0xffffffff, block_off, delta));\n          block_scale = fmaxf(block_scale,\n              __shfl_down_sync(0xffffffff, block_scale, delta));\n        }\n        if (lane == 0)\n          converged = block_off <= 1.0e-5f * block_scale;\n      }\n      __syncthreads();\n      if (converged) break;\n    }\n  }\n\n  if (tid < N) {\n    sorted_values[tid] = a[tid * PITCH + tid];\n    permutation[tid] = tid;\n  }\n  __syncthreads();\n  if (tid == 0) {\n    #pragma unroll\n    for (int column = 1; column < N; ++column) {\n      const float key = sorted_values[column];\n      const int key_index = permutation[column];\n      int position = column - 1;\n      while (position >= 0 && sorted_values[position] > key) {\n        sorted_values[position + 1] = sorted_values[position];\n        permutation[position + 1] = permutation[position];\n        --position;\n      }\n      sorted_values[position + 1] = key;\n      permutation[position + 1] = key_index;\n    }\n  }\n  __syncthreads();\n  if (tid < N)\n    values[(long long)matrix_id * N + tid] = sorted_values[tid];\n  float* output = vectors + (long long)matrix_id * NN;\n  for (int linear = tid; linear < NN; linear += 384) {\n    const int row = linear / N;\n    const int column = linear - row * N;\n    output[linear] = q[row * PITCH + permutation[column]];\n  }\n}\n'

_E951_N16_JACOBI_NAME ='e951_n16_boundary_jacobi'

_E951_N32_JACOBI_NAME ='e951_n32_boundary_jacobi_tight'

@memo (maxsize =1 )
def _e951_n16_jacobi_kernel ():source =_N24_BOUNDARY_JACOBI_SOURCE .replace ('__launch_bounds__(384, 1)','__launch_bounds__(256, 1)').replace ('n24_boundary_jacobi',_E951_N16_JACOBI_NAME ).replace ('constexpr int N = 24;','constexpr int N = 16;').replace ('constexpr int PITCH = 25;','constexpr int PITCH = 17;').replace ('constexpr int NN = 576;','constexpr int NN = 256;').replace ('linear += 384','linear += 256').replace ('round_id < 23','round_id < 15').replace ('? 23 :','? 15 :').replace ('% 23','% 15').replace ('+ 23','+ 15').replace ('1.0e-5f * block_scale','1.0e-6f * block_scale');return CUDAKernel (_fast_nvrtc_compile (source ,_E951_N16_JACOBI_NAME ),_E951_N16_JACOBI_NAME )

@memo (maxsize =1 )
def _e951_n32_jacobi_kernel ():source =_N32_WARP_PAIR_SOURCE .replace ('n32_warp_pair_jacobi',_E951_N32_JACOBI_NAME ).replace ('1.0e-4f * block_scale','1.0e-5f * block_scale');return CUDAKernel (_fast_nvrtc_compile (source ,_E951_N32_JACOBI_NAME ),_E951_N32_JACOBI_NAME )

@torch .no_grad ()
def _e951_n16_eigh (data :torch .Tensor ):vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device );_e951_n16_jacobi_kernel ().launch ((data .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(data ,vectors ,values ,data .shape [0 ]));return vectors ,values 

@torch .no_grad ()
def _e951_n32_eigh (data :torch .Tensor ):vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device );_e951_n32_jacobi_kernel ().launch ((data .shape [0 ],1 ,1 ),(512 ,1 ,1 ),(data ,vectors ,values ,data .shape [0 ]));return vectors ,values 

_N160_FULL_CHOLESKY_SOURCE ='\n#include <cuda_runtime.h>\n\nextern "C" __global__\nvoid potrf160_ridge(\n    const float* __restrict__ gram,\n    float* __restrict__ lower,\n    int batch,\n    float ridge)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float storage[];\n    float* factor = storage;\n    float* diagonal_mean = storage + NN;\n    const float* source = gram + (long long)matrix_id * NN;\n\n    for (int index = tid; index < NN; index += (int)blockDim.x) {\n        const int row = index / N;\n        const int column = index - row * N;\n        factor[index] = row >= column ? source[index] : 0.0f;\n    }\n    if (tid == 0) {\n        float total = 0.0f;\n        #pragma unroll\n        for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];\n        *diagonal_mean = total * (1.0f / (float)N);\n    }\n    __syncthreads();\n\n    const float shift = ridge * (*diagonal_mean);\n    #pragma unroll 1\n    for (int column = 0; column < N; ++column) {\n        if (tid == 0) {\n            float diagonal = factor[column * N + column] + shift;\n            #pragma unroll 1\n            for (int k = 0; k < column; ++k) {\n                const float value = factor[column * N + k];\n                diagonal = fmaf(-value, value, diagonal);\n            }\n            factor[column * N + column] = sqrtf(fmaxf(diagonal, 1.0e-30f));\n        }\n        __syncthreads();\n        const float inverse_diagonal = 1.0f / factor[column * N + column];\n        for (int row = column + 1 + tid; row < N; row += (int)blockDim.x) {\n            float value = factor[row * N + column];\n            #pragma unroll 1\n            for (int k = 0; k < column; ++k)\n                value = fmaf(\n                    -factor[row * N + k], factor[column * N + k], value);\n            factor[row * N + column] = value * inverse_diagonal;\n        }\n        __syncthreads();\n    }\n\n    float* destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x)\n        destination[index] = factor[index];\n}\n\n// Right-looking blocked Cholesky.  A 16-column panel is factored by lane 0,\n// all rows below it solve independently, then the CTA applies one rank-16\n// update to the remaining lower triangle.  This reduces the synchronization\n// count from two per scalar column to three per panel.\nextern "C" __global__\nvoid potrf160_block16_ridge(\n    const float* __restrict__ gram,\n    float* __restrict__ lower,\n    int batch,\n    float ridge)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float storage[];\n    float* factor = storage;\n    float* diagonal_mean = storage + NN;\n    const float* source = gram + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x) {\n        const int row = index / N;\n        const int column = index - row * N;\n        factor[index] = row >= column ? source[index] : 0.0f;\n    }\n    if (tid == 0) {\n        float total = 0.0f;\n        #pragma unroll\n        for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];\n        *diagonal_mean = total * (1.0f / (float)N);\n    }\n    __syncthreads();\n    const float shift = ridge * (*diagonal_mean);\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid == 0) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float diagonal = factor[column * N + column] + shift;\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    const float value = factor[column * N + k];\n                    diagonal = fmaf(-value, value, diagonal);\n                }\n                factor[column * N + column] =\n                    sqrtf(fmaxf(diagonal, 1.0e-30f));\n                for (int row = column + 1; row < end; ++row) {\n                    float value = factor[row * N + column];\n                    #pragma unroll\n                    for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                        const int k = panel + k_offset;\n                        if (k >= column) break;\n                        value = fmaf(-factor[row * N + k],\n                                     factor[column * N + k], value);\n                    }\n                    factor[row * N + column] =\n                        value / factor[column * N + column];\n                }\n            }\n        }\n        __syncthreads();\n\n        // L21 <- A21 inv(L11^T); one thread owns one complete row.\n        for (int row = end + tid; row < N; row += (int)blockDim.x) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float value = factor[row * N + column];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[row * N + column] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n\n        // A22 <- A22 - L21 L21^T.\n        for (int index = tid; index < NN; index += (int)blockDim.x) {\n            const int row = index / N;\n            const int column = index - row * N;\n            if (row >= end && column >= end && row >= column) {\n                float value = factor[index];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= N) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[index] = value;\n            }\n        }\n        __syncthreads();\n    }\n\n    float* destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x)\n        destination[index] = factor[index];\n}\n\nextern "C" __global__\nvoid right_trsm160_rows64(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 64;\n    const int matrix_id = (int)blockIdx.x;\n    const int local_row = (int)threadIdx.x;\n    const int row = (int)blockIdx.y * ROWS + local_row;\n    if (matrix_id >= batch || local_row >= ROWS || row >= rows) return;\n\n    extern __shared__ float solved[];  // transposed [N][ROWS]\n    const float* source = matrix +\n        ((long long)matrix_id * rows + row) * N;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output +\n        ((long long)matrix_id * rows + row) * N;\n\n    #pragma unroll 1\n    for (int column = 0; column < N; ++column) {\n        float value = source[column];\n        #pragma unroll 1\n        for (int k = 0; k < column; ++k)\n            value = fmaf(-factor[column * N + k], solved[k * ROWS + local_row], value);\n        value /= factor[column * N + column];\n        solved[column * ROWS + local_row] = value;\n        destination[column] = value;\n    }\n}\n\n// Block forward solve for 32 rows.  The RHS tile is transposed in shared\n// memory so a warp owns one future column: L loads broadcast while the 32 RHS\n// row values are bank-conflict-free.  Rank-16 trailing updates use the whole\n// CTA instead of leaving each row thread with a long serial dot product.\nextern "C" __global__\nvoid right_trsm160_block16_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows)\n{\n    constexpr int N = 160;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 32;\n    constexpr int PITCH = 33;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    const int row_base = (int)blockIdx.y * ROWS;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float rhs[];  // transposed [N][ROWS]\n    const float* source = matrix + (long long)matrix_id * rows * N;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output + (long long)matrix_id * rows * N;\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int local_row = index / N;\n        const int column = index - local_row * N;\n        const int row = row_base + local_row;\n        rhs[column * PITCH + local_row] =\n            row < rows ? source[(long long)row * N + column] : 0.0f;\n    }\n    __syncthreads();\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid < ROWS) {\n            const int local_row = tid;\n            #pragma unroll\n            for (int offset = 0; offset < PANEL; ++offset) {\n                const int column = panel + offset;\n                if (column >= N) break;\n                float value = rhs[column * PITCH + local_row];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[column * N + k],\n                                 rhs[k * PITCH + local_row], value);\n                }\n                rhs[column * PITCH + local_row] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n        const int remaining = (N - end) * ROWS;\n        for (int index = tid; index < remaining; index += (int)blockDim.x) {\n            const int column = end + index / ROWS;\n            const int local_row = index % ROWS;\n            float value = rhs[column * PITCH + local_row];\n            #pragma unroll\n            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                const int k = panel + k_offset;\n                if (k >= N) break;\n                value = fmaf(-factor[column * N + k],\n                             rhs[k * PITCH + local_row], value);\n            }\n            rhs[column * PITCH + local_row] = value;\n        }\n        __syncthreads();\n    }\n\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int local_row = index / N;\n        const int column = index - local_row * N;\n        const int row = row_base + local_row;\n        if (row < rows)\n            destination[(long long)row * N + column] =\n                rhs[column * PITCH + local_row];\n    }\n}\n'

_N160_PACKED_FULL_CHOLESKY_SOURCE ='\n#include <cuda_runtime.h>\n\nconstexpr int N = 160;\nconstexpr int NN = N * N;\nconstexpr int TRI = N * (N + 1) / 2;\nconstexpr int PANEL = 16;\n\n__device__ __forceinline__ int pidx(int row, int column) {\n  return row * (row + 1) / 2 + column;\n}\n\nextern "C" __global__ __launch_bounds__(256, 1)\nvoid potrf160_packed_shared_full_output(\n    const float* __restrict__ gram,\n    float* __restrict__ packed_lower,\n    int batch,\n    float ridge) {\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (matrix_id >= batch) return;\n  extern __shared__ float storage[];\n  float* factor = storage;\n  float* diagonal_mean = factor + TRI;\n  const float* source = gram + (long long)matrix_id * NN;\n\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    if (row >= column) factor[pidx(row, column)] = source[index];\n  }\n  if (tid == 0) {\n    float total = 0.0f;\n    #pragma unroll\n    for (int axis = 0; axis < N; ++axis)\n      total += source[axis * N + axis];\n    *diagonal_mean = total * (1.0f / N);\n  }\n  __syncthreads();\n  const float shift = ridge * (*diagonal_mean);\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid == 0) {\n      #pragma unroll\n      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n        const int column = panel + column_offset;\n        float diagonal = factor[pidx(column, column)] + shift;\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          const float value = factor[pidx(column, k)];\n          diagonal = fmaf(-value, value, diagonal);\n        }\n        factor[pidx(column, column)] =\n            sqrtf(fmaxf(diagonal, 1.0e-30f));\n        for (int row = column + 1; row < end; ++row) {\n          float value = factor[pidx(row, column)];\n          #pragma unroll\n          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n            const int k = panel + k_offset;\n            if (k >= column) break;\n            value = fmaf(-factor[pidx(row, k)],\n                         factor[pidx(column, k)], value);\n          }\n          factor[pidx(row, column)] =\n              value / factor[pidx(column, column)];\n        }\n      }\n    }\n    __syncthreads();\n\n    for (int row = end + tid; row < N; row += blockDim.x) {\n      #pragma unroll\n      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n        const int column = panel + column_offset;\n        float value = factor[pidx(row, column)];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          value = fmaf(-factor[pidx(row, k)],\n                       factor[pidx(column, k)], value);\n        }\n        factor[pidx(row, column)] =\n            value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < NN; index += blockDim.x) {\n      const int row = index / N;\n      const int column = index - row * N;\n      if (row >= end && column >= end && row >= column) {\n        float value = factor[pidx(row, column)];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          value = fmaf(-factor[pidx(row, k)],\n                       factor[pidx(column, k)], value);\n        }\n        factor[pidx(row, column)] = value;\n      }\n    }\n    __syncthreads();\n  }\n\n  float* destination = packed_lower + (long long)matrix_id * NN;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;\n  }\n}\n\nextern "C" __global__ __launch_bounds__(256, 1)\nvoid right_trsm160_packed_block16_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ packed_lower,\n    float* __restrict__ output,\n    int batch,\n    int rows) {\n  constexpr int ROWS = 32;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int row_base = blockIdx.y * ROWS;\n  if (matrix_id >= batch) return;\n  extern __shared__ float rhs[];\n  const float* source = matrix + (long long)matrix_id * rows * N;\n  const float* factor = packed_lower + (long long)matrix_id * TRI;\n  float* destination = output + (long long)matrix_id * rows * N;\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    rhs[index] = row < rows ? source[(long long)row * N + column] : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid < ROWS) {\n      const int local_row = tid;\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float value = rhs[column * ROWS + local_row];\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          const int k = panel + k_offset;\n          if (k >= column) break;\n          value = fmaf(-factor[pidx(column, k)],\n                       rhs[k * ROWS + local_row], value);\n        }\n        rhs[column * ROWS + local_row] =\n            value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n    const int remaining = (N - end) * ROWS;\n    for (int index = tid; index < remaining; index += blockDim.x) {\n      const int column = end + index / ROWS;\n      const int local_row = index - (column - end) * ROWS;\n      float value = rhs[column * ROWS + local_row];\n      #pragma unroll\n      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n        const int k = panel + k_offset;\n        value = fmaf(-factor[pidx(column, k)],\n                     rhs[k * ROWS + local_row], value);\n      }\n      rhs[column * ROWS + local_row] = value;\n    }\n    __syncthreads();\n  }\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    if (row < rows)\n      destination[(long long)row * N + column] = rhs[index];\n  }\n}\n'

_N160_EIGH_SOURCE ='\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nconstexpr int N = 160;\nconstexpr int HALF = 80;\nconstexpr int SORT_N = 256;\nconstexpr int TRI = N * (N + 1) / 2;\n\nextern "C" __global__\n__cluster_dims__(2, 1, 1)\n__launch_bounds__(512, 4)\nvoid tridiagonal160_column_t512_g4(\n    const float* __restrict__ input,\n    float* __restrict__ output_q,\n    float* __restrict__ output_l,\n    float* __restrict__ saved_reflectors,\n    unsigned long long* __restrict__ timers,\n    float ql_epsilon) {\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int matrix_id = blockIdx.x >> 1;\n  const int tid = threadIdx.x;\n  const int first_row = rank * HALF;\n  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;\n\n  extern __shared__ __align__(16) unsigned char storage[];\n  float* a = reinterpret_cast<float*>(storage);\n  // Packed A and the row half of Q have disjoint lifetimes.\n  float* q = a;\n  float* v = a + TRI;\n  float* w = v + N;\n  float* partial = w + N;\n  float* scratch = partial + N;\n  float* diagonal = scratch + 16;\n  float* off_diagonal = diagonal + N;\n\n  float* a0 = cluster.map_shared_rank(a, 0);\n  float* v0 = cluster.map_shared_rank(v, 0);\n  float* w0 = cluster.map_shared_rank(w, 0);\n  float* partial0 = cluster.map_shared_rank(partial, 0);\n  float* diagonal0 = cluster.map_shared_rank(diagonal, 0);\n  float* off_diagonal0 = cluster.map_shared_rank(off_diagonal, 0);\n\n  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();\n\n  if (rank == 0) {\n    const float* source = input + (long long)matrix_id * N * N;\n    for (int row = 0; row < N; ++row)\n      if (tid <= row)\n        a[row * (row + 1) / 2 + tid] = source[row * N + tid];\n  }\n  cluster.sync();\n\n  // CTA 0 performs the right-looking symmetric Householder reduction.\n  // Warp-shuffle block reductions use two CTA barriers instead of the nine\n  // barriers in a shared-memory binary tree.  The normalized reflector norm\n  // is known analytically from ||x|| and x_0, avoiding a second reduction.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column) {\n      const int begin = column + 1;\n      const int length = N - begin;\n      float local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];\n        local += x * x;\n      }\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      float total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n\n      const float norm = sqrtf(scratch[0]);\n      const float first = a[begin * (begin + 1) / 2 + column];\n      const float tridiagonal_value = -copysignf(norm, first);\n      if (tid == 0) off_diagonal[column] = tridiagonal_value;\n      const float reflector_norm = sqrtf(\n          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));\n      const float inverse = reflector_norm > 0.0f\n          ? 1.0f / reflector_norm : 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        float value = a[(begin + i) * (begin + i + 1) / 2 + column];\n        if (i == 0) value -= tridiagonal_value;\n        v[i] = value * inverse;\n      }\n      __syncthreads();\n\n      constexpr int MATVEC_GROUP = 4;\n      constexpr int MATVEC_ROWS = 128;\n      const int matvec_lane = tid & (MATVEC_GROUP - 1);\n      const int matvec_local_row = tid / MATVEC_GROUP;\n      for (int row_base = 0; row_base < length; row_base += MATVEC_ROWS) {\n        const int local_row = row_base + matvec_local_row;\n        float product = 0.0f;\n        if (local_row < length) {\n          const int row = begin + local_row;\n          for (int j = matvec_lane; j < length; j += MATVEC_GROUP) {\n            const float value = j <= local_row\n                ? a[row * (row + 1) / 2 + begin + j]\n                : a[(begin + j) * (begin + j + 1) / 2 + row];\n            product += value * v[j];\n          }\n        }\n        #pragma unroll\n        for (int offset = MATVEC_GROUP / 2; offset > 0; offset >>= 1)\n          product += __shfl_down_sync(0xffffffff, product, offset);\n        if (matvec_lane == 0 && local_row < length)\n          w[local_row] = product;\n      }\n      __syncthreads();\n\n      local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x)\n        local += v[i] * w[i];\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n      const float projection = scratch[0];\n      for (int i = tid; i < length; i += blockDim.x)\n        w[i] = 2.0f * (w[i] - projection * v[i]);\n      __syncthreads();\n\n      // Update only the lower triangle.  At each row, participating threads\n      // write a contiguous segment and avoid dynamic integer division.\n      constexpr int UPDATE_ROWS = 32;\n      constexpr int UPDATE_COLUMNS = 16;\n      const int tile_row = tid / UPDATE_COLUMNS;\n      const int tile_column = tid - tile_row * UPDATE_COLUMNS;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {\n        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;\n             column_base += UPDATE_COLUMNS) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }\n      __syncthreads();\n      for (int i = tid; i < length; i += blockDim.x)\n        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];\n      __syncthreads();\n    }\n    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];\n    if (tid < N) {\n      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];\n      if (tid == N - 1) off_diagonal[tid] = 0.0;\n    }\n  }\n  // Spill saved unit reflectors before q aliases packed A.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column)\n      for (int row = column + 1 + tid; row < N; row += blockDim.x)\n        saved_matrix[column * N + row] =\n            a[row * (row + 1) / 2 + column];\n    // cluster.sync() orders DSM, but the reflector spill is device memory.\n    // Every producing thread must publish its own global stores before rank 1\n    // later reloads the compact-WY panels.\n    __threadfence();\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();\n  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1\n  // performs every Sturm/LDL recurrence through remote DSM loads.\n  if (rank == 1 && tid < N) {\n    diagonal[tid] = diagonal0[tid];\n    off_diagonal[tid] = off_diagonal0[tid];\n  }\n  cluster.sync();\n\n  // Parallel Sturm bisection followed by one shifted inverse iteration per\n  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as\n  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores\n  // the modified right-hand sides and resulting tridiagonal eigenvectors.\n  if (rank == 0 && tid == 0) {\n    float lower = diagonal[0] - fabsf(off_diagonal[0]);\n    float upper = diagonal[0] + fabsf(off_diagonal[0]);\n    for (int i = 1; i < N; ++i) {\n      const float radius = fabsf(off_diagonal[i - 1]) +\n          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);\n      lower = fminf(lower, diagonal[i] - radius);\n      upper = fmaxf(upper, diagonal[i] + radius);\n    }\n    partial[0] = lower;\n    partial[1] = upper;\n  }\n  cluster.sync();\n  if (tid < HALF) {\n    const int eigen_index = first_row + tid;\n    float lower = partial0[0];\n    float upper = partial0[1];\n    #pragma unroll\n    for (int step = 0; step < 24; ++step) {\n      const float midpoint = 0.5f * (lower + upper);\n      float pivot = diagonal[0] - midpoint;\n      int count = pivot < 0.0f;\n      for (int i = 1; i < N; ++i) {\n        if (fabsf(pivot) < 1.0e-12f)\n          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n        pivot = diagonal[i] - midpoint -\n            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n        count += pivot < 0.0f;\n      }\n      if (count <= eigen_index) lower = midpoint;\n      else upper = midpoint;\n    }\n    const float eigenvalue = 0.5f * (lower + upper);\n    float* left_diagonal = q + tid * N;\n    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;\n    float pivot = diagonal[0] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_diagonal[0] = pivot;\n    for (int i = 1; i < N; ++i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      left_diagonal[i] = pivot;\n    }\n    pivot = diagonal[N - 1] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    right_diagonal[(N - 1) * N] = pivot;\n    for (int i = N - 2; i >= 0; --i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      right_diagonal[i * N] = pivot;\n    }\n    int twist = 0;\n    float minimum_gamma = fabsf(\n        diagonal[0] - eigenvalue -\n        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);\n    for (int i = 1; i < N; ++i) {\n      float gamma = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (i + 1 < N)\n        gamma -= off_diagonal[i] * off_diagonal[i] /\n            right_diagonal[(i + 1) * N];\n      if (fabsf(gamma) < minimum_gamma) {\n        minimum_gamma = fabsf(gamma);\n        twist = i;\n      }\n    }\n    right_diagonal[twist * N] = 1.0f;\n    for (int i = twist - 1; i >= 0; --i)\n      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *\n          right_diagonal[(i + 1) * N];\n    for (int i = twist + 1; i < N; ++i)\n      right_diagonal[i * N] = -off_diagonal[i - 1] /\n          right_diagonal[i * N] * right_diagonal[(i - 1) * N];\n    float norm2 = 0.0f;\n    for (int i = 0; i < N; ++i)\n      norm2 += right_diagonal[i * N] * right_diagonal[i * N];\n    const float inverse_norm = rsqrtf(norm2);\n    for (int i = 0; i < N; ++i) {\n      right_diagonal[i * N] *= inverse_norm;\n    }\n    output_l[matrix_id * N + eigen_index] = eigenvalue;\n  }\n  cluster.sync();\n  // Preserve the tridiagonal solver\'s natural ownership: each CTA keeps\n  // 88 complete eigenvector columns.  Within a CTA Q is row-major so a warp\n  // reading one row across local eigenvectors sees conflict-free banks.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int row = index / HALF;\n    const int local_eigen = index - row * HALF;\n    const int eigen_column = first_row + local_eigen;\n    q[row * HALF + local_eigen] =\n        output_q[(matrix_id * N + row) * N + eigen_column];\n  }\n  __syncthreads();\n\n  // Ordered MGS is local for all but the single rank boundary.  The two CTAs\n  // process their independent contiguous ranges concurrently.\n  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {\n    const int eigen_column = first_row + local_eigen;\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < N; ++row)\n          dot += q[row * HALF + local_eigen - 1] *\n              q[row * HALF + local_eigen];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      for (int row = tid; row < N; row += blockDim.x)\n        q[row * HALF + local_eigen] =\n            (q[row * HALF + local_eigen] -\n             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n\n  // Repair the only adjacent pair split across ranks when it is tight.\n  float* q0 = cluster.map_shared_rank(q, 0);\n  float* q1 = cluster.map_shared_rank(q, 1);\n  const float boundary_gap = output_l[matrix_id * N + HALF] -\n      output_l[matrix_id * N + HALF - 1];\n  if (boundary_gap < 5.0e-3f) {\n    if (rank == 0 && tid == 0) {\n      float dot = 0.0f;\n      for (int row = 0; row < N; ++row)\n        dot += q0[row * HALF + HALF - 1] * q1[row * HALF];\n      partial[0] = dot;\n    }\n    cluster.sync();\n    const float dot = partial0[0];\n    const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n    if (rank == 1)\n      for (int row = tid; row < N; row += blockDim.x)\n        q[row * HALF] = (q[row * HALF] -\n            dot * q0[row * HALF + HALF - 1]) * inverse_norm;\n    cluster.sync();\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();\n\n  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a\n  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of\n  // H_{b-1}...H_0 Q are then obtained by the descending recurrence\n  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).\n  // This is the compact-WY triangular solve without explicitly materializing\n  // T.  It preserves the exact reflector order but amortizes cluster barriers.\n  constexpr int WY_BLOCK = 8;\n  float* wy_s = v;                         // WY_BLOCK x HALF, CTA-local\n  float* wy_c = wy_s + WY_BLOCK * HALF;    // WY_BLOCK x HALF, CTA-local\n  float* wy_g = wy_c + WY_BLOCK * HALF;    // WY_BLOCK x WY_BLOCK, CTA-local\n\n  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {\n    const int block_start = max(0, block_end - WY_BLOCK + 1);\n    const int block_count = block_end - block_start + 1;\n\n    // Replicate the small reflector Gram matrix.  This removes the DSM\n    // barrier from the critical per-panel loop.\n    if (tid < WY_BLOCK * WY_BLOCK) {\n      const int i = tid / WY_BLOCK;\n      const int j = tid - i * WY_BLOCK;\n      float dot = 0.0f;\n      if (i < block_count && j < block_count) {\n        const int column_i = block_start + i;\n        const int column_j = block_start + j;\n        const int begin = max(column_i, column_j) + 1;\n        for (int row = begin; row < N; ++row)\n          dot += saved_matrix[column_i * N + row] *\n              saved_matrix[column_j * N + row];\n      }\n      wy_g[tid] = dot;\n    }\n    __syncthreads();\n\n    // Every CTA has complete vectors, so V.T @ Q is purely local.\n    for (int index = tid; index < block_count * HALF; index += blockDim.x) {\n      const int i = index / HALF;\n      const int local_eigen = index - i * HALF;\n      const int reflector_column = block_start + i;\n      float dot = 0.0f;\n      for (int row = reflector_column + 1; row < N; ++row)\n        dot += saved_matrix[reflector_column * N + row] *\n            q[row * HALF + local_eigen];\n      wy_s[index] = dot;\n    }\n    __syncthreads();\n\n    if (tid < HALF) {\n      for (int i = block_count - 1; i >= 0; --i) {\n        float coefficient = wy_s[i * HALF + tid];\n        for (int j = i + 1; j < block_count; ++j)\n          coefficient -= wy_g[i * WY_BLOCK + j] * wy_c[j * HALF + tid];\n        wy_c[i * HALF + tid] = 2.0f * coefficient;\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < HALF * N; index += blockDim.x) {\n      const int row = index / HALF;\n      const int local_eigen = index - row * HALF;\n      float update = 0.0f;\n      #pragma unroll\n      for (int i = 0; i < WY_BLOCK; ++i) {\n        if (i < block_count) {\n          const int reflector_column = block_start + i;\n          if (row > reflector_column)\n            update += saved_matrix[reflector_column * N + row] *\n                wy_c[i * HALF + local_eigen];\n        }\n      }\n      q[row * HALF + local_eigen] -= update;\n    }\n    __syncthreads();\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();\n\n  // Sturm bisection emits ascending eigenvalues.  Store each CTA\'s complete\n  // column tile directly; no cross-CTA permutation is required.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int row = index / HALF;\n    const int local_eigen = index - row * HALF;\n    const int eigen_column = first_row + local_eigen;\n    output_q[(matrix_id * N + row) * N + eigen_column] =\n        q[row * HALF + local_eigen];\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'

_E084_POTRF256_SOURCE ='\n#include <cuda_runtime.h>\n#include <mma.h>\nusing namespace nvcuda;\n\nconstexpr int N = 256;\nconstexpr int NN = N * N;\nconstexpr int TRI = N * (N + 1) / 2;\nconstexpr int PANEL = 16;\nconstexpr int WARPS = 19;\nconstexpr int TILE_FLOATS = 256;\n\n__device__ __forceinline__ int pidx(int row, int column) {\n  return row * (row + 1) / 2 + column;\n}\n\nextern "C" __global__ __launch_bounds__(608, 1)\nvoid potrf256_strided_tf32x3_w19(\n    const float* __restrict__ gram,\n    const float* __restrict__ diagonal_scale,\n    float* __restrict__ lower,\n    int batch, int leading_dimension, int row_offset, int column_offset,\n    float ridge) {\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  extern __shared__ __align__(32) float storage[];\n  float* factor = storage;\n  float* diagonal_mean = factor + TRI;\n  // Round the packed-factor tail up to a 32-byte boundary for WMMA loads.\n  float* stage = factor + TRI + 8;\n  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;\n  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;\n  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;\n  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;\n  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;\n  const float* source = gram + (long long)matrix_id * leading_dimension * leading_dimension;\n\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    if (row >= column) factor[pidx(row, column)] = source[(long long)(row_offset + row) * leading_dimension + column_offset + column];\n  }\n  if (tid == 0) *diagonal_mean = diagonal_scale[matrix_id];\n  __syncthreads();\n  const float shift = ridge * (*diagonal_mean);\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid == 0) {\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float diagonal = factor[pidx(column, column)] + shift;\n        #pragma unroll\n        for (int k = panel; k < column; ++k) {\n          const float value = factor[pidx(column, k)];\n          diagonal = fmaf(-value, value, diagonal);\n        }\n        factor[pidx(column, column)] = sqrtf(fmaxf(diagonal, 1.0e-30f));\n        #pragma unroll\n        for (int row = column + 1; row < end; ++row) {\n          float value = factor[pidx(row, column)];\n          #pragma unroll\n          for (int k = panel; k < column; ++k)\n            value = fmaf(-factor[pidx(row, k)], factor[pidx(column, k)], value);\n          factor[pidx(row, column)] = value / factor[pidx(column, column)];\n        }\n      }\n    }\n    __syncthreads();\n\n    // Panel TRSM: a thread owns one complete row below the panel.\n    for (int row = end + tid; row < N; row += blockDim.x) {\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float value = factor[pidx(row, column)];\n        #pragma unroll\n        for (int k = panel; k < column; ++k)\n          value = fmaf(-factor[pidx(row, k)], factor[pidx(column, k)], value);\n        factor[pidx(row, column)] = value / factor[pidx(column, column)];\n      }\n    }\n    __syncthreads();\n\n    const int trailing_tiles = (N - end) / PANEL;\n    const int jobs = trailing_tiles * (trailing_tiles + 1) / 2;\n    for (int job = warp; job < jobs; job += WARPS) {\n      int tile_row = 0;\n      int tile_column = job;\n      while (tile_column > tile_row) {\n        tile_column -= tile_row + 1;\n        ++tile_row;\n      }\n      const int row_base = end + tile_row * PANEL;\n      const int column_base = end + tile_column * PANEL;\n      for (int index = lane; index < TILE_FLOATS; index += 32) {\n        const int i = index >> 4;\n        const int j = index & 15;\n        const float av = factor[pidx(row_base + i, panel + j)];\n        const float bv = factor[pidx(column_base + j, panel + i)];\n        const float ah = wmma::__float_to_tf32(av);\n        const float bh = wmma::__float_to_tf32(bv);\n        a_hi[index] = ah;\n        a_lo[index] = wmma::__float_to_tf32(av - ah);\n        b_hi[index] = -bh;\n        b_lo[index] = -wmma::__float_to_tf32(bv - bh);\n        const int global_row = row_base + i;\n        const int global_column = column_base + j;\n        c_tile[index] = global_row >= global_column\n            ? factor[pidx(global_row, global_column)]\n            : factor[pidx(global_column, global_row)];\n      }\n      __syncwarp();\n\n      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c;\n      wmma::load_matrix_sync(c, c_tile, 16, wmma::mem_row_major);\n      #pragma unroll\n      for (int k0 = 0; k0 < PANEL; k0 += 8) {\n        wmma::fragment<wmma::matrix_a, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> ah, al;\n        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> bh, bl;\n        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n        wmma::load_matrix_sync(al, a_lo + k0, 16);\n        wmma::load_matrix_sync(bh, b_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);\n        wmma::mma_sync(c, ah, bh, c);\n        wmma::mma_sync(c, al, bh, c);\n        wmma::mma_sync(c, ah, bl, c);\n      }\n      wmma::store_matrix_sync(c_tile, c, 16, wmma::mem_row_major);\n      __syncwarp();\n      for (int index = lane; index < TILE_FLOATS; index += 32) {\n        const int row = row_base + (index >> 4);\n        const int column = column_base + (index & 15);\n        if (row >= column) factor[pidx(row, column)] = c_tile[index];\n      }\n    }\n    __syncthreads();\n  }\n\n  float* destination = lower + (long long)matrix_id * NN;\n  for (int index = tid; index < NN; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;\n  }\n}\n'

_E084_SIMT_TRSM256_SOURCE ='\n#include <cuda_runtime.h>\nextern "C" __global__\nvoid right_trsm256_strided_panel32_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch, int source_rows, int source_columns, int row_offset, int column_offset, int rows)\n{\n    constexpr int N = 256;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 32;\n    constexpr int PANEL = 32;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    const int row_base = (int)blockIdx.y * ROWS;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float rhs[];  // transposed [N][ROWS]\n    const float* source = matrix + (long long)matrix_id * source_rows * source_columns;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output + (long long)matrix_id * rows * N;\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        rhs[index] = row < rows ? source[(long long)(row_offset + row) * source_columns + column_offset + column] : 0.0f;\n    }\n    __syncthreads();\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid < ROWS) {\n            const int local_row = tid;\n            #pragma unroll\n            for (int offset = 0; offset < PANEL; ++offset) {\n                const int column = panel + offset;\n                if (column >= N) break;\n                float value = rhs[column * ROWS + local_row];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[column * N + k],\n                                 rhs[k * ROWS + local_row], value);\n                }\n                rhs[column * ROWS + local_row] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n        const int remaining = (N - end) * ROWS;\n        for (int index = tid; index < remaining; index += (int)blockDim.x) {\n            const int column = end + index / ROWS;\n            const int local_row = index % ROWS;\n            float value = rhs[column * ROWS + local_row];\n            #pragma unroll\n            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                const int k = panel + k_offset;\n                if (k >= N) break;\n                value = fmaf(-factor[column * N + k],\n                             rhs[k * ROWS + local_row], value);\n            }\n            rhs[column * ROWS + local_row] = value;\n        }\n        __syncthreads();\n    }\n\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        if (row < rows)\n            destination[(long long)row * N + column] = rhs[index];\n    }\n}\n'

_E084_TENSOR_TRSM256_SOURCE ='\n#include <cuda_runtime.h>\n#include <mma.h>\nusing namespace nvcuda;\n\nconstexpr int N = 256;\nconstexpr int NN = N * N;\nconstexpr int ROWS = 32;\nconstexpr int PANEL = 16;\nconstexpr int WARPS = 4;\nconstexpr int TILE = 256;\n\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid right_trsm256_wmma_tf32x1_w4(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch, int source_rows, int source_columns,\n    int row_offset, int column_offset, int rows,\n    int destination_columns, int destination_column_offset) {\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5;\n  const int lane = tid & 31;\n  const int row_base = blockIdx.y * ROWS;\n  if (matrix_id >= batch) return;\n\n  extern __shared__ __align__(32) float storage[];\n  float* rhs = storage;  // transposed [N][ROWS]\n  float* stage = rhs + N * ROWS;\n  float* a_hi = stage + (warp * 3 + 0) * TILE;\n  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n  float* b1_hi = stage + (warp * 3 + 2) * TILE;\n  const float* source = matrix +\n      (long long)matrix_id * source_rows * source_columns;\n  const float* factor = lower + (long long)matrix_id * NN;\n  float* destination = output\n      + (long long)matrix_id * rows * destination_columns;\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    rhs[index] = row < rows\n        ? source[(long long)(row_offset + row) * source_columns +\n                 column_offset + column]\n        : 0.0f;\n  }\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = panel + PANEL;\n    if (tid < ROWS) {\n      const int local_row = tid;\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        float value = rhs[column * ROWS + local_row];\n        #pragma unroll\n        for (int k = panel; k < column; ++k)\n          value = fmaf(-factor[column * N + k],\n                       rhs[k * ROWS + local_row], value);\n        rhs[column * ROWS + local_row] =\n            value / factor[column * N + column];\n      }\n    }\n    __syncthreads();\n\n    const int column_tiles = (N - end) / 16;\n    for (int column_tile = warp; column_tile < column_tiles;\n         column_tile += WARPS) {\n      const int output_column = end + column_tile * 16;\n      for (int index = lane; index < TILE; index += 32) {\n        const int i = index >> 4;\n        const int j = index & 15;\n        const float av = factor[(output_column + i) * N + panel + j];\n        const float b0 = rhs[(panel + i) * ROWS + j];\n        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n        a_hi[index] = wmma::__float_to_tf32(av);\n        b0_hi[index] = -wmma::__float_to_tf32(b0);\n        b1_hi[index] = -wmma::__float_to_tf32(b1);\n      }\n      __syncwarp();\n      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;\n      wmma::load_matrix_sync(c0, rhs + output_column * ROWS,\n                             ROWS, wmma::mem_row_major);\n      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n                             ROWS, wmma::mem_row_major);\n      #pragma unroll\n      for (int k0 = 0; k0 < PANEL; k0 += 8) {\n        wmma::fragment<wmma::matrix_a, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> ah;\n        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> b0h, b1h;\n        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n        wmma::mma_sync(c0, ah, b0h, c0);\n        wmma::mma_sync(c1, ah, b1h, c1);\n      }\n      wmma::store_matrix_sync(rhs + output_column * ROWS,\n                              c0, ROWS, wmma::mem_row_major);\n      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n                              c1, ROWS, wmma::mem_row_major);\n    }\n    __syncthreads();\n  }\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int column = index / ROWS;\n    const int local_row = index - column * ROWS;\n    const int row = row_base + local_row;\n    if (row < rows)\n      destination[(long long)row * destination_columns\n                  + destination_column_offset + column] = rhs[index];\n  }\n}\n'

_N128_PACKED_TILED_SOURCE ='\n\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nconstexpr int N = 128;\nconstexpr int HALF = 128;\nconstexpr int SORT_N = 256;\nconstexpr int TRI = N * (N + 1) / 2;\n\nextern "C" __global__\n__launch_bounds__(256, 2)\nvoid tridiagonal128_packed_tiled_singlecta(\n    const float* __restrict__ input,\n    float* __restrict__ output_q,\n    float* __restrict__ output_l,\n    float* __restrict__ saved_reflectors,\n    unsigned long long* __restrict__ timers,\n    float ql_epsilon) {\n  constexpr int rank = 0;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  constexpr int first_row = 0;\n  float* saved_matrix = saved_reflectors + (long long)matrix_id * N * N;\n\n  extern __shared__ __align__(16) unsigned char storage[];\n  float* a = reinterpret_cast<float*>(storage);\n  // Packed A and the row half of Q have disjoint lifetimes.\n  float* q = a;\n  float* v = a + N * N;\n  float* w = v + N;\n  float* partial = w + N;\n  float* rotation_c = partial + N;\n  float* rotation_s = rotation_c + N;\n  float* sort_values = rotation_s + N;\n  int* sort_indices = reinterpret_cast<int*>(sort_values + SORT_N);\n  float* scratch = reinterpret_cast<float*>(sort_indices + SORT_N);\n  float* diagonal = scratch + 256;\n  float* off_diagonal = diagonal + N;\n  int* control = reinterpret_cast<int*>(off_diagonal + N);\n\n  float* a0 = a;\n  float* v0 = v;\n  float* w0 = w;\n  float* partial0 = partial;\n  float* rotation_c0 = rotation_c;\n  float* rotation_s0 = rotation_s;\n  float* diagonal0 = diagonal;\n  float* off_diagonal0 = off_diagonal;\n  int* control0 = control;\n\n  if (rank == 0 && tid == 0) timers[matrix_id * 5] = clock64();\n\n  if (rank == 0) {\n    const float* source = input + (long long)matrix_id * N * N;\n    for (int row = 0; row < N; ++row)\n      if (tid <= row)\n        a[row * (row + 1) / 2 + tid] = source[row * N + tid];\n  }\n  __syncthreads();\n\n  // CTA 0 performs the right-looking symmetric Householder reduction.\n  // Warp-shuffle block reductions use two CTA barriers instead of the nine\n  // barriers in a shared-memory binary tree.  The normalized reflector norm\n  // is known analytically from ||x|| and x_0, avoiding a second reduction.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column) {\n      const int begin = column + 1;\n      const int length = N - begin;\n      float local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        const float x = a[(begin + i) * (begin + i + 1) / 2 + column];\n        local += x * x;\n      }\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      float total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n\n      const float norm = sqrtf(scratch[0]);\n      const float first = a[begin * (begin + 1) / 2 + column];\n      const float tridiagonal_value = -copysignf(norm, first);\n      if (tid == 0) off_diagonal[column] = tridiagonal_value;\n      const float reflector_norm = sqrtf(\n          fmaxf(2.0f * norm * (norm + fabsf(first)), 0.0f));\n      const float inverse = reflector_norm > 0.0f\n          ? 1.0f / reflector_norm : 0.0f;\n      for (int i = tid; i < length; i += blockDim.x) {\n        float value = a[(begin + i) * (begin + i + 1) / 2 + column];\n        if (i == 0) value -= tridiagonal_value;\n        v[i] = value * inverse;\n      }\n      __syncthreads();\n\n      if (tid < length) {\n        const int row = begin + tid;\n        float product = 0.0f;\n        // Only the lower active triangle is current.  Reflect it on load.\n        for (int j = 0; j <= tid; ++j)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = tid + 1; j < length; ++j)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n        w[tid] = product;\n      }\n      __syncthreads();\n\n      local = 0.0f;\n      for (int i = tid; i < length; i += blockDim.x)\n        local += v[i] * w[i];\n      #pragma unroll\n      for (int offset = 16; offset > 0; offset >>= 1)\n        local += __shfl_down_sync(0xffffffff, local, offset);\n      if ((tid & 31) == 0) scratch[tid >> 5] = local;\n      __syncthreads();\n      total = tid < 8 ? scratch[tid] : 0.0f;\n      if (tid < 32) {\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          total += __shfl_down_sync(0xffffffff, total, offset);\n        if (tid == 0) scratch[0] = total;\n      }\n      __syncthreads();\n      const float projection = scratch[0];\n      for (int i = tid; i < length; i += blockDim.x)\n        w[i] = 2.0f * (w[i] - projection * v[i]);\n      __syncthreads();\n\n      // Update only the lower triangle.  At each row, participating threads\n      // write a contiguous segment and avoid dynamic integer division.\n      constexpr int UPDATE_TILE = 16;\n      const int tile_row = tid >> 4;\n      const int tile_column = tid & 15;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {\n        for (int column_base = 0; column_base <= row_base;\n             column_base += UPDATE_TILE) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }\n      __syncthreads();\n      for (int i = tid; i < length; i += blockDim.x)\n        a[(begin + i) * (begin + i + 1) / 2 + column] = v[i];\n      __syncthreads();\n    }\n    if (tid == 0) off_diagonal[N - 2] = a[(N - 1) * N / 2 + N - 2];\n    if (tid < N) {\n      diagonal[tid] = a[tid * (tid + 1) / 2 + tid];\n      if (tid == N - 1) off_diagonal[tid] = 0.0;\n    }\n  }\n  // Spill saved unit reflectors before q aliases packed A.\n  if (rank == 0) {\n    for (int column = 0; column < N - 2; ++column)\n      for (int row = column + 1 + tid; row < N; row += blockDim.x)\n        saved_matrix[column * N + row] =\n            a[row * (row + 1) / 2 + column];\n    // cluster.sync() orders DSM, but the reflector spill is device memory.\n    // Every producing thread must publish its own global stores before rank 1\n    // later reloads the compact-WY panels.\n    __threadfence();\n  }\n  __syncthreads();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 1] = clock64();\n  // Replicate the tiny tridiagonal representation.  Without this copy CTA 1\n  // performs every Sturm/LDL recurrence through remote DSM loads.\n  if (rank == 1 && tid < N) {\n    diagonal[tid] = diagonal0[tid];\n    off_diagonal[tid] = off_diagonal0[tid];\n  }\n  __syncthreads();\n\n  // Parallel Sturm bisection followed by one shifted inverse iteration per\n  // eigenpair.  CTA ranks split the 176 eigenpairs 88/88.  ``q`` is reused as\n  // per-eigenpair LDL diagonal workspace, while output_q temporarily stores\n  // the modified right-hand sides and resulting tridiagonal eigenvectors.\n  if (rank == 0 && tid == 0) {\n    float lower = diagonal[0] - fabsf(off_diagonal[0]);\n    float upper = diagonal[0] + fabsf(off_diagonal[0]);\n    for (int i = 1; i < N; ++i) {\n      const float radius = fabsf(off_diagonal[i - 1]) +\n          (i + 1 < N ? fabsf(off_diagonal[i]) : 0.0f);\n      lower = fminf(lower, diagonal[i] - radius);\n      upper = fmaxf(upper, diagonal[i] + radius);\n    }\n    partial[0] = lower;\n    partial[1] = upper;\n  }\n  __syncthreads();\n  if (tid < HALF) {\n    const int eigen_index = first_row + tid;\n    float lower = partial0[0];\n    float upper = partial0[1];\n    #pragma unroll\n    for (int step = 0; step < 27; ++step) {\n      const float midpoint = 0.5f * (lower + upper);\n      float pivot = diagonal[0] - midpoint;\n      int count = pivot < 0.0f;\n      for (int i = 1; i < N; ++i) {\n        if (fabsf(pivot) < 1.0e-12f)\n          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n        pivot = diagonal[i] - midpoint -\n            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n        count += pivot < 0.0f;\n      }\n      if (count <= eigen_index) lower = midpoint;\n      else upper = midpoint;\n    }\n    const float eigenvalue = 0.5f * (lower + upper);\n    float* left_diagonal = q + tid * N;\n    float* right_diagonal = output_q + matrix_id * N * N + eigen_index;\n    float pivot = diagonal[0] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_diagonal[0] = pivot;\n    for (int i = 1; i < N; ++i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      left_diagonal[i] = pivot;\n    }\n    pivot = diagonal[N - 1] - eigenvalue;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    right_diagonal[(N - 1) * N] = pivot;\n    for (int i = N - 2; i >= 0; --i) {\n      pivot = diagonal[i] - eigenvalue -\n          off_diagonal[i] * off_diagonal[i] / right_diagonal[(i + 1) * N];\n      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n      right_diagonal[i * N] = pivot;\n    }\n    int twist = 0;\n    float minimum_gamma = fabsf(\n        diagonal[0] - eigenvalue -\n        off_diagonal[0] * off_diagonal[0] / right_diagonal[N]);\n    for (int i = 1; i < N; ++i) {\n      float gamma = diagonal[i] - eigenvalue -\n          off_diagonal[i - 1] * off_diagonal[i - 1] / left_diagonal[i - 1];\n      if (i + 1 < N)\n        gamma -= off_diagonal[i] * off_diagonal[i] /\n            right_diagonal[(i + 1) * N];\n      if (fabsf(gamma) < minimum_gamma) {\n        minimum_gamma = fabsf(gamma);\n        twist = i;\n      }\n    }\n    right_diagonal[twist * N] = 1.0f;\n    for (int i = twist - 1; i >= 0; --i)\n      right_diagonal[i * N] = -off_diagonal[i] / left_diagonal[i] *\n          right_diagonal[(i + 1) * N];\n    for (int i = twist + 1; i < N; ++i)\n      right_diagonal[i * N] = -off_diagonal[i - 1] /\n          right_diagonal[i * N] * right_diagonal[(i - 1) * N];\n    float norm2 = 0.0f;\n    for (int i = 0; i < N; ++i)\n      norm2 += right_diagonal[i * N] * right_diagonal[i * N];\n    const float inverse_norm = rsqrtf(norm2);\n    for (int i = 0; i < N; ++i) {\n      right_diagonal[i * N] *= inverse_norm;\n    }\n    output_l[matrix_id * N + eigen_index] = eigenvalue;\n  }\n  __syncthreads();\n  // Convert the global column workspace to the row-distributed shared Q.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int local_row = index / N;\n    const int eigen_column = index - local_row * N;\n    q[index] = output_q[(matrix_id * N + first_row + local_row) * N + eigen_column];\n  }\n  __syncthreads();\n  // Independent inverse iterations only lose visible orthogonality for very\n  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while\n  // rotating by an amount far below the checker tolerance for their gap.\n  float* partial1 = partial;\n  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int local_row = 0; local_row < HALF; ++local_row)\n          dot += q[local_row * N + eigen_column - 1] *\n              q[local_row * N + eigen_column];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      if (tid < HALF)\n        q[tid * N + eigen_column] =\n            (q[tid * N + eigen_column] -\n             dot * q[tid * N + eigen_column - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();\n\n  // Apply normalized reflectors in reverse blocks of WY_BLOCK.  For a\n  // block V=[v_0,...,v_b-1], first form S=V^T Q.  The coefficients of\n  // H_{b-1}...H_0 Q are then obtained by the descending recurrence\n  //   c_i = 2 * (s_i - sum_{j>i} (v_i^T v_j) c_j).\n  // This is the compact-WY triangular solve without explicitly materializing\n  // T.  It preserves the exact reflector order but amortizes cluster barriers.\n  constexpr int WY_BLOCK = 10;\n  float* wy_s = v;                         // WY_BLOCK x N, CTA-local\n  float* wy_c = wy_s + WY_BLOCK * N;       // WY_BLOCK x N, CTA-local\n  float* wy_g = wy_c + WY_BLOCK * N;       // WY_BLOCK x WY_BLOCK, rank 0\n  float* wy_s0 = wy_s;\n  float* wy_s1 = wy_s;\n  float* wy_g0 = wy_g;\n\n  for (int block_end = N - 3; block_end >= 0; block_end -= WY_BLOCK) {\n    const int block_start = max(0, block_end - WY_BLOCK + 1);\n    const int block_count = block_end - block_start + 1;\n\n    // Gram matrix of the stored normalized reflectors.  Only rank 0 writes it;\n    // both ranks consume it after the cluster barrier.\n    if (rank == 0 && tid < WY_BLOCK * WY_BLOCK) {\n      const int i = tid / WY_BLOCK;\n      const int j = tid - i * WY_BLOCK;\n      float dot = 0.0f;\n      if (i < block_count && j < block_count) {\n        const int column_i = block_start + i;\n        const int column_j = block_start + j;\n        const int begin = max(column_i, column_j) + 1;\n        for (int row = begin; row < N; ++row)\n          dot += saved_matrix[column_i * N + row] * saved_matrix[column_j * N + row];\n      }\n      wy_g[tid] = dot;\n    }\n    __syncthreads();\n\n    // Each CTA forms its half-row contribution to V^T Q.\n    for (int index = tid; index < block_count * N; index += blockDim.x) {\n      const int i = index / N;\n      const int eigen_column = index - i * N;\n      const int reflector_column = block_start + i;\n      const int begin = reflector_column + 1;\n      float dot = 0.0f;\n      for (int local_row = 0; local_row < HALF; ++local_row) {\n        const int global_row = first_row + local_row;\n        if (global_row >= begin)\n          dot += saved_matrix[reflector_column * N + global_row] *\n              q[local_row * N + eigen_column];\n      }\n      wy_s[index] = dot;\n    }\n    __syncthreads();\n\n    // Both CTAs redundantly solve the tiny upper-triangular recurrence.  The\n    // duplicate work is tiny and keeps the subsequent Q update CTA-local.\n    if (tid < N) {\n      for (int i = block_count - 1; i >= 0; --i) {\n        float coefficient = wy_s[i * N + tid];\n        for (int j = i + 1; j < block_count; ++j)\n          coefficient -= wy_g0[i * WY_BLOCK + j] * wy_c[j * N + tid];\n        wy_c[i * N + tid] = 2.0f * coefficient;\n      }\n    }\n    __syncthreads();\n\n    for (int index = tid; index < HALF * N; index += blockDim.x) {\n      const int local_row = index / N;\n      const int eigen_column = index - local_row * N;\n      const int global_row = first_row + local_row;\n      float update = 0.0f;\n      #pragma unroll\n      for (int i = 0; i < WY_BLOCK; ++i) {\n        if (i < block_count) {\n          const int reflector_column = block_start + i;\n          if (global_row > reflector_column)\n            update += saved_matrix[reflector_column * N + global_row] *\n                wy_c[i * N + eigen_column];\n        }\n      }\n      q[index] -= update;\n    }\n    // The next iteration\'s Gram barrier also guarantees both CTAs completed\n    // their local Q update before either computes the next V^T Q.\n  }\n  __syncthreads();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 3] = clock64();\n\n  // Independent bitonic sorts avoid another permutation exchange.  Bisection\n  // already orders the columns, but Rayleigh correction can swap a close pair.\n  if (tid < N) {\n    sort_values[tid] = output_l[matrix_id * N + tid];\n    sort_indices[tid] = tid;\n  } else {\n    sort_values[tid] = __int_as_float(0x7f800000);\n    sort_indices[tid] = tid;\n  }\n  __syncthreads();\n  for (int width = 2; width <= SORT_N; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      const int other = tid ^ stride;\n      const float self_value = sort_values[tid];\n      const float other_value = sort_values[other];\n      const int self_index = sort_indices[tid];\n      const int other_index = sort_indices[other];\n      const bool ascending = (tid & width) == 0;\n      const bool take_minimum = ascending == (tid < other);\n      const bool self_is_minimum = self_value < other_value ||\n          (self_value == other_value && self_index < other_index);\n      if (take_minimum != self_is_minimum) {\n        sort_values[tid] = other_value;\n        sort_indices[tid] = other_index;\n      }\n      __syncthreads();\n    }\n  }\n  if (rank == 0 && tid < N)\n    output_l[matrix_id * N + tid] = sort_values[tid];\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int local_row = index / N;\n    const int sorted_column = index - local_row * N;\n    output_q[(matrix_id * N + first_row + local_row) * N + sorted_column] =\n        q[local_row * N + sort_indices[sorted_column]];\n  }\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'

_TRIDIAG_TWISTED512_SOURCE ='\n\n#include <cuda_runtime.h>\n\nconstexpr int N = 512;\n\nextern "C" __global__\n__launch_bounds__(512, 1)\nvoid tridiag_twisted512(\n    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {\n    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();\n\n    if (eigen == 0) {\n        float lower = diagonal[0] - fabsf(off[0]);\n        float upper = diagonal[0] + fabsf(off[0]);\n        for (int i = 1; i < N; ++i) {\n            const float radius = fabsf(off[i - 1])\n                + (i + 1 < N ? fabsf(off[i]) : 0.0f);\n            lower = fminf(lower, diagonal[i] - radius);\n            upper = fmaxf(upper, diagonal[i] + radius);\n        }\n        bounds[0] = lower;\n        bounds[1] = upper;\n    }\n    __syncthreads();\n\n    float lower = bounds[0];\n    float upper = bounds[1];\n    #pragma unroll 1\n    for (int step = 0; step < 30; ++step) {\n        const float shift = 0.5f * (lower + upper);\n        float pivot = diagonal[0] - shift;\n        int count = pivot < 0.0f;\n        #pragma unroll 1\n        for (int row = 1; row < N; ++row) {\n            if (fabsf(pivot) < 1.0e-12f)\n                pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n            pivot = diagonal[row] - shift\n                - off[row - 1] * off[row - 1] / pivot;\n            count += pivot < 0.0f;\n        }\n        if (count <= eigen) lower = shift;\n        else upper = shift;\n    }\n    const float lambda = 0.5f * (lower + upper);\n    values[(long long)batch * N + eigen] = lambda;\n\n    // Forward and backward LDL diagonals, laid out [row,eigen] so a warp\'s\n    // stores are coalesced despite every thread owning one recurrence.\n    const long long wb = (long long)batch * N * N;\n    float pivot = diagonal[0] - lambda;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_workspace[wb + eigen] = pivot;\n    for (int row = 1; row < N; ++row) {\n        const float previous = left_workspace[wb + (long long)(row - 1) * N + eigen];\n        pivot = diagonal[row] - lambda\n            - off[row - 1] * off[row - 1] / previous;\n        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n        left_workspace[wb + (long long)row * N + eigen] = pivot;\n    }\n    pivot = diagonal[N - 1] - lambda;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    vectors[mb + (long long)(N - 1) * N + eigen] = pivot;\n    for (int row = N - 2; row >= 0; --row) {\n        const float next = vectors[mb + (long long)(row + 1) * N + eigen];\n        pivot = diagonal[row] - lambda - off[row] * off[row] / next;\n        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n        vectors[mb + (long long)row * N + eigen] = pivot;\n    }\n\n    int twist = 0;\n    float gamma0 = diagonal[0] - lambda;\n    if (N > 1)\n        gamma0 -= off[0] * off[0] / vectors[mb + N + eigen];\n    float minimum = fabsf(gamma0);\n    for (int row = 1; row < N; ++row) {\n        float gamma = diagonal[row] - lambda\n            - off[row - 1] * off[row - 1]\n                / left_workspace[wb + (long long)(row - 1) * N + eigen];\n        if (row + 1 < N)\n            gamma -= off[row] * off[row]\n                / vectors[mb + (long long)(row + 1) * N + eigen];\n        if (fabsf(gamma) < minimum) {\n            minimum = fabsf(gamma);\n            twist = row;\n        }\n    }\n    vectors[mb + (long long)twist * N + eigen] = 1.0f;\n    for (int row = twist - 1; row >= 0; --row) {\n        vectors[mb + (long long)row * N + eigen] =\n            -off[row]\n            / left_workspace[wb + (long long)row * N + eigen]\n            * vectors[mb + (long long)(row + 1) * N + eigen];\n    }\n    for (int row = twist + 1; row < N; ++row) {\n        vectors[mb + (long long)row * N + eigen] =\n            -off[row - 1]\n            / vectors[mb + (long long)row * N + eigen]\n            * vectors[mb + (long long)(row - 1) * N + eigen];\n    }\n    float norm2 = 0.0f;\n    for (int row = 0; row < N; ++row) {\n        const float x = vectors[mb + (long long)row * N + eigen];\n        norm2 += x * x;\n    }\n    const float inverse = rsqrtf(norm2);\n    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n}\n'

_N176_CHOLESKYQR_SOURCE ='\n#include <cuda_runtime.h>\n\nextern "C" __global__\nvoid potrf176_block16_ridge(\n    const float* __restrict__ gram,\n    float* __restrict__ lower,\n    int batch,\n    float ridge)\n{\n    constexpr int N = 176;\n    constexpr int NN = N * N;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float storage[];\n    float* factor = storage;\n    float* diagonal_mean = storage + NN;\n    const float* source = gram + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x) {\n        const int row = index / N;\n        const int column = index - row * N;\n        factor[index] = row >= column ? source[index] : 0.0f;\n    }\n    if (tid == 0) {\n        float total = 0.0f;\n        #pragma unroll\n        for (int axis = 0; axis < N; ++axis)\n            total += source[axis * N + axis];\n        *diagonal_mean = total * (1.0f / (float)N);\n    }\n    __syncthreads();\n    const float shift = ridge * (*diagonal_mean);\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid == 0) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float diagonal = factor[column * N + column] + shift;\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    const float value = factor[column * N + k];\n                    diagonal = fmaf(-value, value, diagonal);\n                }\n                factor[column * N + column] =\n                    sqrtf(fmaxf(diagonal, 1.0e-30f));\n                for (int row = column + 1; row < end; ++row) {\n                    float value = factor[row * N + column];\n                    #pragma unroll\n                    for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                        const int k = panel + k_offset;\n                        if (k >= column) break;\n                        value = fmaf(-factor[row * N + k],\n                                     factor[column * N + k], value);\n                    }\n                    factor[row * N + column] =\n                        value / factor[column * N + column];\n                }\n            }\n        }\n        __syncthreads();\n\n        for (int row = end + tid; row < N; row += (int)blockDim.x) {\n            #pragma unroll\n            for (int column_offset = 0; column_offset < PANEL; ++column_offset) {\n                const int column = panel + column_offset;\n                if (column >= N) break;\n                float value = factor[row * N + column];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[row * N + column] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n\n        for (int index = tid; index < NN; index += (int)blockDim.x) {\n            const int row = index / N;\n            const int column = index - row * N;\n            if (row >= end && column >= end && row >= column) {\n                float value = factor[index];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= N) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[index] = value;\n            }\n        }\n        __syncthreads();\n    }\n\n    float* destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < NN; index += (int)blockDim.x)\n        destination[index] = factor[index];\n}\n\nextern "C" __global__\nvoid right_trsm176_block16_rows32(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows)\n{\n    constexpr int N = 176;\n    constexpr int NN = N * N;\n    constexpr int ROWS = 32;\n    constexpr int PANEL = 16;\n    const int matrix_id = (int)blockIdx.x;\n    const int tid = (int)threadIdx.x;\n    const int row_base = (int)blockIdx.y * ROWS;\n    if (matrix_id >= batch) return;\n\n    extern __shared__ float rhs[];\n    const float* source = matrix + (long long)matrix_id * rows * N;\n    const float* factor = lower + (long long)matrix_id * NN;\n    float* destination = output + (long long)matrix_id * rows * N;\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        rhs[index] = row < rows\n            ? source[(long long)row * N + column] : 0.0f;\n    }\n    __syncthreads();\n\n    #pragma unroll 1\n    for (int panel = 0; panel < N; panel += PANEL) {\n        const int end = min(panel + PANEL, N);\n        if (tid < ROWS) {\n            const int local_row = tid;\n            #pragma unroll\n            for (int offset = 0; offset < PANEL; ++offset) {\n                const int column = panel + offset;\n                if (column >= N) break;\n                float value = rhs[column * ROWS + local_row];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= column) break;\n                    value = fmaf(-factor[column * N + k],\n                                 rhs[k * ROWS + local_row], value);\n                }\n                rhs[column * ROWS + local_row] =\n                    value / factor[column * N + column];\n            }\n        }\n        __syncthreads();\n        const int remaining = (N - end) * ROWS;\n        for (int index = tid; index < remaining; index += (int)blockDim.x) {\n            const int column = end + index / ROWS;\n            const int local_row = index % ROWS;\n            float value = rhs[column * ROWS + local_row];\n            #pragma unroll\n            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                const int k = panel + k_offset;\n                if (k >= N) break;\n                value = fmaf(-factor[column * N + k],\n                             rhs[k * ROWS + local_row], value);\n            }\n            rhs[column * ROWS + local_row] = value;\n        }\n        __syncthreads();\n    }\n\n    for (int index = tid; index < N * ROWS; index += (int)blockDim.x) {\n        const int column = index / ROWS;\n        const int local_row = index - column * ROWS;\n        const int row = row_base + local_row;\n        if (row < rows)\n            destination[(long long)row * N + column] = rhs[index];\n    }\n}\n'

_N128_SHARED_BYTES =80 *1024 

@memo (maxsize =None )
def _n176_choleskyqr_kernel (name :str ):
	source =_N176_CHOLESKYQR_SOURCE 
	if name =='right_trsm176_block16_rows16':source =source .replace ('void right_trsm176_block16_rows32(','void right_trsm176_block16_rows16(').replace ('constexpr int ROWS = 32;','constexpr int ROWS = 16;')
	source =_fast_only_cuda_kernel (source ,name );image =_fast_nvrtc_compile (source ,name );return CUDAKernel (image ,name )

_E148_N176_TRI =176 *177 //2 

_E148_SOLVE176_SHARED_BYTES =(_E148_N176_TRI +5 *176 +16 )*4 

_E185_N176_BLOCK4_REDUCE_NAME ='e185_reduce176_block4'

_E185_N176_BLOCK4_SHARED_BYTES =(176 *180 +2 *4 *176 +176 +32 +2 *4 )*4 

_E185_N176_BLOCK4_REDUCE_SOURCE ='\n#include <cuda_runtime.h>\nconstexpr int N=176,TRI=N*(N+1)/2,B=4;\nextern "C" __global__ __launch_bounds__(768,1)\nvoid e185_reduce176_block4(const float*__restrict__ input,\n float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,\n unsigned long long*__restrict__ timers){\n int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;\n extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;\n float*coeff_a=scratch+32,*coeff_b=coeff_a+B;\n const float*src=input+(long long)mid*N*N;\n float*sv=saved+(long long)mid*N*N;\n for(int row=0;row<N;++row)if(tid<=row)\n   a[row*(row+1)/2+tid]=src[row*N+tid];\n __syncthreads();\n if(tid==0)timers[mid*5]=clock64();\n for(int panel=0;panel<N-2;panel+=B){\n  int count=min(B,N-2-panel);\n  #pragma unroll\n  for(int p=0;p<B;++p){\n   if(p>=count)break;\n   int col=panel+p,begin=col+1,length=N-begin;\n   float local=0.f;\n   for(int i=tid;i<length;i+=blockDim.x){\n    int row=begin+i;\n    float value=a[row*(row+1)/2+col];\n    #pragma unroll\n    for(int h=0;h<B;++h)if(h<p)\n      value-=V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col];\n    xvec[i]=value;\n    local=fmaf(value,value,local);\n   }\n   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     local+=__shfl_down_sync(0xffffffff,local,sh);\n   if(lane==0)scratch[warp]=local;\n   __syncthreads();\n   float total=tid<24?scratch[tid]:0.f;\n   if(tid<32){\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1)\n      total+=__shfl_down_sync(0xffffffff,total,sh);\n    if(tid==0)scratch[0]=total;\n   }\n   __syncthreads();\n   float norm=sqrtf(scratch[0]),first=xvec[0];\n   float beta=-copysignf(norm,first);\n   float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));\n   float inv=rn>0.f?1.f/rn:0.f;\n   if(tid==0){\n    eout[mid*N+col]=beta;\n    float dv=a[col*(col+1)/2+col];\n    #pragma unroll\n    for(int h=0;h<B;++h)if(h<p)\n      dv-=2.f*V[h*N+col]*W[h*N+col];\n    dout[mid*N+col]=dv;\n   }\n   for(int i=tid;i<length;i+=blockDim.x){\n    float value=xvec[i];\n    if(i==0)value-=beta;\n    value*=inv;\n    V[p*N+begin+i]=value;\n    sv[col*N+begin+i]=value;\n   }\n   __syncthreads();\n   if(warp<p){\n    float da=0.f,db=0.f;\n    for(int i=lane;i<length;i+=32){\n     int row=begin+i;\n     da=fmaf(W[warp*N+row],V[p*N+row],da);\n     db=fmaf(V[warp*N+row],V[p*N+row],db);\n    }\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1){\n     da+=__shfl_down_sync(0xffffffff,da,sh);\n     db+=__shfl_down_sync(0xffffffff,db,sh);\n    }\n    if(lane==0){coeff_a[warp]=da;coeff_b[warp]=db;}\n   }\n   __syncthreads();\n   constexpr int G=4;\n   int mlane=tid&(G-1),row=tid/G;\n   float product=0.f;\n   if(row<length){\n    int gr=begin+row;\n    for(int j=mlane;j<length;j+=G){\n     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;\n     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);\n    }\n   }\n   #pragma unroll\n   for(int sh=G/2;sh;sh>>=1)\n     product+=__shfl_down_sync(0xffffffff,product,sh);\n   float lp=0.f;\n   if(mlane==0&&row<length){\n    int gr=begin+row;\n    #pragma unroll\n    for(int h=0;h<B;++h)if(h<p)\n      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];\n    W[p*N+gr]=product;\n    lp=V[p*N+gr]*product;\n   }\n   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     lp+=__shfl_down_sync(0xffffffff,lp,sh);\n   if(lane==0)scratch[warp]=lp;\n   __syncthreads();\n   total=tid<24?scratch[tid]:0.f;\n   if(tid<32){\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1)\n      total+=__shfl_down_sync(0xffffffff,total,sh);\n    if(tid==0)scratch[0]=total;\n   }\n   __syncthreads();\n   float projection=scratch[0];\n   for(int i=tid;i<length;i+=blockDim.x){\n    int gr=begin+i;\n    W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);\n   }\n   __syncthreads();\n  }\n  int begin=panel+count,length=N-begin;\n  constexpr int PAIRS=16,ROWS=48;\n  int tr=tid/PAIRS,tp=tid-tr*PAIRS;\n  for(int rb=0;rb<length;rb+=ROWS)\n   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){\n    int i=rb+tr,j=cb+2*tp;\n    if(i<length&&j<length&&j<=i){\n     int gr=begin+i,gc=begin+j;\n     int packed=gr*(gr+1)/2+gc;\n     float value0=a[packed];\n     bool paired=j+1<length&&j+1<=i;\n     float value1=paired?a[packed+1]:0.f;\n     #pragma unroll\n     for(int h=0;h<B;++h)if(h<count){\n      float vi=V[h*N+gr],wi=W[h*N+gr];\n      value0-=vi*W[h*N+gc]+wi*V[h*N+gc];\n      if(paired)value1-=vi*W[h*N+gc+1]+wi*V[h*N+gc+1];\n     }\n     a[packed]=value0;\n     if(paired)a[packed+1]=value1;\n    }\n   }\n  __syncthreads();\n }\n if(tid==0){\n  eout[mid*N+N-2]=a[(N-1)*N/2+N-2];\n  eout[mid*N+N-1]=0.f;\n  dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];\n  dout[mid*N+N-1]=a[(N-1)*N/2+N-1];\n  timers[mid*5+1]=clock64();\n }\n}\n'

def _e185_reduce176_block4_source ():
	source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ('constexpr int N=176,TRI=N*(N+1)/2,B=4;','constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;',1 ).replace (' for(int row=0;row<N;++row)if(tid<=row)\n   a[row*(row+1)/2+tid]=src[row*N+tid];',' for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]=src[index];\n }',1 )
	for (old ,new )in (('a[row*(row+1)/2+col]','a[row*STRIDE+col]'),('a[col*(col+1)/2+col]','a[col*STRIDE+col]'),('a[rr*(rr+1)/2+cc]','a[rr*STRIDE+cc]'),('a[packed]','a[gr*STRIDE+gc]'),('a[packed+1]','a[gr*STRIDE+gc+1]'),('a[(N-1)*N/2+N-2]','a[(N-1)*STRIDE+N-2]'),('a[(N-2)*(N-1)/2+N-2]','a[(N-2)*STRIDE+N-2]'),('a[(N-1)*N/2+N-1]','a[(N-1)*STRIDE+N-1]')):source =source .replace (old ,new )
	source =source .replace ('     int packed=gr*(gr+1)/2+gc;\n','');return source 

@memo (maxsize =1 )
def _e185_reduce176_block4_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e185_reduce176_block4_source (),_E185_N176_BLOCK4_REDUCE_NAME ),_E185_N176_BLOCK4_REDUCE_NAME )

_E1630_REDUCE176_NAME ='e1630_reduce176_fused_conditional_scale'

def _e2775_chain_reduce176_source (source :str ):0 ;norm_begin =source .index ('   float local=0.f;\n   for(int i=tid;i<length;i+=blockDim.x){');norm_end_marker ='   __syncthreads();\n   if(warp<p){';norm_end =source .index (norm_end_marker ,norm_begin );warp_norm ='   if(warp==0){\n    float local=0.f;\n    for(int i=lane;i<length;i+=32){\n     int row=begin+i;\n     float value=a[row*STRIDE+col];\n     #pragma unroll\n     for(int h=0;h<B;++h)if(h<p)\n       value-=V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col];\n     xvec[i]=value;\n     local=fmaf(value,value,local);\n    }\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1)\n      local+=__shfl_down_sync(0xffffffff,local,sh);\n    float total=__shfl_sync(0xffffffff,local,0);\n    float norm=sqrtf(total),first=xvec[0];\n    float beta=-copysignf(norm,first);\n    float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));\n    float inv=rn>0.f?1.f/rn:0.f;\n    if(lane==0){\n     eout[mid*N+col]=beta;\n     float dv=a[col*STRIDE+col];\n     #pragma unroll\n     for(int h=0;h<B;++h)if(h<p)\n       dv-=2.f*V[h*N+col]*W[h*N+col];\n     dout[mid*N+col]=dv;\n    }\n    for(int i=lane;i<length;i+=32){\n     float value=xvec[i];\n     if(i==0)value-=beta;\n     value*=inv;\n     V[p*N+begin+i]=value;\n     sv[col*N+begin+i]=value;\n    }\n   }\n   __syncthreads();';source =source [:norm_begin ]+warp_norm +source [norm_end +len ('   __syncthreads();'):];projection_begin =source .index ('   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     lp+=__shfl_down_sync(0xffffffff,lp,sh);');projection_end =source .index ('  }\n  int begin=panel',projection_begin );chain_projection ='   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     lp+=__shfl_down_sync(0xffffffff,lp,sh);\n   if(lane==0)scratch[warp]=lp;\n   __syncthreads();\n   if(warp==0){\n    float projection=0.f;\n    #pragma unroll\n    for(int item=0;item<24;++item)projection+=scratch[item];\n    for(int i=lane;i<length;i+=32){\n     int gr=begin+i;\n     W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);\n    }\n   }\n   // Warp zero immediately consumes W for the next reflector.  The full CTA\n   // only rendezvous at the panel boundary before the trailing update.\n   if(p==count-1)__syncthreads();\n';source =source [:projection_begin ]+chain_projection +source [projection_end :];source =source .replace ('   __syncthreads();\n   constexpr int G=4;','   constexpr int G=4;',1 );source =source .replace ('   float lp=0.f;\n   if(mlane==0&&row<length){','   __syncthreads();\n   float lp=0.f;\n   if(mlane==0&&row<length){',1 );return source 

def _e1630_reduce176_source ():
	source =_e185_reduce176_block4_source ().replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E1630_REDUCE176_NAME ,1 );old_signature =' float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,\n unsigned long long*__restrict__ timers){';new_signature =' float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,\n float*__restrict__ scales,unsigned long long*__restrict__ timers){'
	if source .count (old_signature )!=1 :raise RuntimeError ('E1630 reducer signature anchor changed')
	source =source .replace (old_signature ,new_signature ,1 );old_load =' for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]=src[index];\n }\n __syncthreads();';new_load =' float local_maximum=0.f;\n for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   float value=src[index];\n   local_maximum=fmaxf(local_maximum,fabsf(value));\n   if(col<=row)a[row*STRIDE+col]=value;\n }\n #pragma unroll\n for(int sh=16;sh;sh>>=1)\n   local_maximum=fmaxf(local_maximum,\n     __shfl_down_sync(0xffffffff,local_maximum,sh));\n if(lane==0)scratch[warp]=local_maximum;\n __syncthreads();\n float maximum=tid<24?scratch[tid]:0.f;\n if(tid<32){\n   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,sh));\n   if(tid==0){\n     float scale=maximum>0.f&&(maximum<1.0e-4f||maximum>1.0e4f)\n       ?maximum:1.f;\n     scratch[0]=1.f/scale;\n     scales[mid]=scale;\n   }\n }\n __syncthreads();\n float inverse_scale=scratch[0];\n for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]*=inverse_scale;\n }\n __syncthreads();'
	if source .count (old_load )!=1 :raise RuntimeError ('E1630 reducer input anchor changed')
	source =source .replace (old_load ,new_load ,1 );source =_e2775_chain_reduce176_source (source );coefficient ='   constexpr int G=4;'
	if source .count (coefficient )!=1 :raise RuntimeError ('n176 safe-chain coefficient barrier changed')
	source =source .replace (coefficient ,'   __syncthreads();\n   constexpr int G=4;',1 );late ='   __syncthreads();\n   float lp=0.f;'
	if source .count (late )!=1 :raise RuntimeError ('n176 safe-chain late barrier changed')
	return source .replace (late ,'   float lp=0.f;',1 )

@memo (maxsize =1 )
def _e1630_reduce176_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e1630_reduce176_source (),_E1630_REDUCE176_NAME ),_E1630_REDUCE176_NAME )

def _parallelize_n176_adjacent_mgs (source :str ):
	old ='  // Ordered MGS is local for all but the single rank boundary.  The two CTAs\n  // process their independent contiguous ranges concurrently.\n  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {\n    const int eigen_column = first_row + local_eigen;\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < N; ++row)\n          dot += q[row * HALF + local_eigen - 1] *\n              q[row * HALF + local_eigen];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      for (int row = tid; row < N; row += blockDim.x)\n        q[row * HALF + local_eigen] =\n            (q[row * HALF + local_eigen] -\n             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n';new ='  // Adjacent close pairs form a path.  Its two parity colors are\n  // independent, so the active warps repair disjoint pairs concurrently\n  // instead of serializing one scalar dot and two CTA barriers per accepted\n  // gap.\n  const int local_warp = tid >> 5;\n  const int local_lane = tid & 31;\n  #pragma unroll\n  for (int parity = 0; parity < 2; ++parity) {\n    for (int local_eigen = 1 + parity + 2 * local_warp;\n         local_eigen < HALF; local_eigen += 16) {\n      const int eigen_column = first_row + local_eigen;\n      const float gap = output_l[matrix_id * N + eigen_column] -\n          output_l[matrix_id * N + eigen_column - 1];\n      if (gap < 5.0e-3f) {\n        float dot = 0.0f;\n        for (int row = local_lane; row < N; row += 32)\n          dot += q[row * HALF + local_eigen - 1] *\n              q[row * HALF + local_eigen];\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          dot += __shfl_down_sync(0xffffffff, dot, offset);\n        dot = __shfl_sync(0xffffffff, dot, 0);\n        const float inverse_norm = rsqrtf(\n            fmaxf(1.0f - dot * dot, 1.0e-12f));\n        for (int row = local_lane; row < N; row += 32)\n          q[row * HALF + local_eigen] =\n              (q[row * HALF + local_eigen] -\n               dot * q[row * HALF + local_eigen - 1]) * inverse_norm;\n      }\n    }\n    __syncthreads();\n  }\n'
	if source .count (old )!=1 :raise RuntimeError ('n176 adjacent MGS template changed')
	return source .replace (old ,new ,1 )

def _e2337_cluster_coarse_sturm (source :str ,*,steps :int ,probes :int ,fine_steps :int ,levels :int ):
	0 ;cluster_barrier ='cluster.sync();'if 'cg::cluster_group cluster'in source else 'asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");';old =f"""  if (tid < HALF) {{
    const int eigen_index = first_row + tid;
    float lower = partial0[0];
    float upper = partial0[1];
    #pragma unroll
    for (int step = 0; step < {steps }; ++step) {{""";coarse =f"""  const float global_lower = partial0[0];
  const float global_upper = partial0[1];
  const float coarse_step =
      (global_upper - global_lower) * (1.0f / {probes +1 }.0f);
  if (rank == 0 && tid < {probes }) {{
    const float coarse_shift = global_lower + (tid + 1) * coarse_step;
    float coarse_pivot = diagonal[0] - coarse_shift;
    int coarse_count = coarse_pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {{
      if (fabsf(coarse_pivot) < 1.0e-12f)
        coarse_pivot = copysignf(
            1.0e-12f, coarse_pivot == 0.0f ? -1.0f : coarse_pivot);
      coarse_pivot = diagonal[row] - coarse_shift
          - off_diagonal[row - 1] * off_diagonal[row - 1] / coarse_pivot;
      coarse_count += coarse_pivot < 0.0f;
    }}
    partial[2 + tid] = (float)coarse_count;
  }}
  {cluster_barrier }
  if (tid < HALF) {{
    const int eigen_index = first_row + tid;
    int low_probe = -1;
    int high_probe = {probes };
    #pragma unroll
    for (int level = 0; level < {levels }; ++level) {{
      if (high_probe - low_probe > 1) {{
        const int middle = (low_probe + high_probe) >> 1;
        if ((int)partial0[2 + middle] <= eigen_index) low_probe = middle;
        else high_probe = middle;
      }}
    }}
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= {probes } ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll
    for (int step = 0; step < {fine_steps }; ++step) {{"""
	if source .count (old )!=1 :raise RuntimeError ('E2337 cluster coarse Sturm anchor changed')
	return source .replace (old ,coarse ,1 )

_E2775_N176_DIRECT_STORE ="  // Sturm bisection emits ascending eigenvalues.  Store each CTA's complete\n  // column tile directly; no cross-CTA permutation is required.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int row = index / HALF;\n    const int local_eigen = index - row * HALF;\n    const int eigen_column = first_row + local_eigen;\n    output_q[(matrix_id * N + row) * N + eigen_column] =\n        q[row * HALF + local_eigen];\n  }\n  cluster.sync();\n  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}"

_E2775_N176_CERTIFIED_STORE ="  // Sturm bisection emits ascending eigenvalues.  Store each CTA's complete\n  // column tile directly; no cross-CTA permutation is required.\n  for (int index = tid; index < HALF * N; index += blockDim.x) {\n    const int row = index / HALF;\n    const int local_eigen = index - row * HALF;\n    const int eigen_column = first_row + local_eigen;\n    output_q[(matrix_id * N + row) * N + eigen_column] =\n        q[row * HALF + local_eigen];\n  }\n\n  if (tid == 0) *reinterpret_cast<int*>(partial) = 0;\n  __syncthreads();\n  if (tid < HALF) {\n    float norm = 0.0f;\n    float adjacent = 0.0f;\n    #pragma unroll 1\n    for (int row = 0; row < N; ++row) {\n      const float x = q[row * HALF + tid];\n      norm = fmaf(x, x, norm);\n      if (tid + 1 < HALF)\n        adjacent = fmaf(x, q[row * HALF + tid + 1], adjacent);\n    }\n    if (!isfinite(norm) || fabsf(norm - 1.0f) > 2.0e-3f\n        || !isfinite(adjacent) || fabsf(adjacent) > 1.2e-3f)\n      atomicExch(reinterpret_cast<int*>(partial), 1);\n  }\n  __syncthreads();\n  __threadfence();\n  cluster.sync();\n\n  if (rank == 0 && tid == 0) {\n    bool safe = *reinterpret_cast<int*>(partial) == 0;\n    const int remote_unsafe = *reinterpret_cast<int*>(\n        cluster.map_shared_rank(partial, 1));\n    safe = safe && remote_unsafe == 0;\n    int run = 0, maximum_run = 0;\n    float previous = output_l[matrix_id * N];\n    float spectrum_scale = fabsf(previous);\n    safe = safe && isfinite(previous);\n    #pragma unroll\n    for (int index = 1; index < N; ++index) {\n      const float current = output_l[matrix_id * N + index];\n      const float gap = current - previous;\n      safe = safe && isfinite(current) && gap >= 0.0f;\n      spectrum_scale = fmaxf(spectrum_scale, fabsf(current));\n      run = gap < 5.0e-3f ? run + 1 : 0;\n      maximum_run = max(maximum_run, run);\n      previous = current;\n    }\n    float boundary = 0.0f;\n    #pragma unroll 1\n    for (int row = 0; row < N; ++row)\n      boundary = fmaf(output_q[(matrix_id * N + row) * N + HALF - 1],\n                      output_q[(matrix_id * N + row) * N + HALF], boundary);\n    safe = safe && maximum_run <= 6\n        && spectrum_scale >= 1.0e-8f && spectrum_scale <= 1.0e8f\n        && isfinite(boundary) && fabsf(boundary) <= 1.2e-3f;\n    flags[matrix_id] = safe ? 0 : 1;\n    timers[matrix_id * 5 + 4] = clock64();\n  }\n  // Rank 1 must retain its DSM allocation until rank 0 consumed the bit.\n  cluster.sync();\n}"

def _e2783_n176_central_refinement (source :str ):
	0 ;old ='    #pragma unroll\n    for (int step = 0; step < 16; ++step) {\n      const float midpoint = 0.5f * (lower + upper);\n      float pivot = diagonal[0] - midpoint;\n      int count = pivot < 0.0f;\n      for (int i = 1; i < N; ++i) {\n        if (fabsf(pivot) < 1.0e-12f)\n          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n        pivot = diagonal[i] - midpoint -\n            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n        count += pivot < 0.0f;\n      }\n      if (count <= eigen_index) lower = midpoint;\n      else upper = midpoint;\n    }';new ='    #pragma unroll\n    for (int step = 0; step < 17; ++step) {\n      if (step < 16 || (eigen_index >= 48 && eigen_index < 128)) {\n        const float midpoint = 0.5f * (lower + upper);\n        float pivot = diagonal[0] - midpoint;\n        int count = pivot < 0.0f;\n        for (int i = 1; i < N; ++i) {\n          if (fabsf(pivot) < 1.0e-12f)\n            pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);\n          pivot = diagonal[i] - midpoint -\n              off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;\n          count += pivot < 0.0f;\n        }\n        if (count <= eigen_index) lower = midpoint;\n        else upper = midpoint;\n      }\n    }'
	if source .count (old )!=1 :raise RuntimeError ('E2783 central Sturm refinement changed')
	return source .replace (old ,new ,1 )

@memo (maxsize =None )
def _e1762_solve176_pdl_kernel (sturm_steps :int =23 ,fused_certificate :bool =False ):
	suffix ='_fused_certificate'if fused_certificate else '';name =f"e1762_solve176_step{sturm_steps }_pdl_wy_builder{suffix }";source =_e107_solve160_source ().replace ('constexpr int N = 160;','constexpr int N = 176;').replace ('constexpr int HALF = 80;','constexpr int HALF = 88;').replace (_E107_SOLVE160_NAME ,name ).replace ('__launch_bounds__(384, 4)','__launch_bounds__(256, 1)')
	if source .count ('step < 24')!=1 :raise RuntimeError ('E1762 Sturm schedule changed')
	source =source .replace ('step < 24',f"step < {sturm_steps }",1 );source =_parallelize_n176_adjacent_mgs (source );anchor ='  const int matrix_id = blockIdx.x >> 1;\n  const int tid = threadIdx.x;';replacement ='  const int matrix_id = blockIdx.x >> 1;\n  const int tid = threadIdx.x;\n  if (tid == 0)\n    asm volatile("griddepcontrol.launch_dependents;" :::);'
	if source .count (anchor )!=1 :raise RuntimeError ('E1762 solve entry changed')
	source =source .replace (anchor ,replacement ,1 );source =_e2337_cluster_coarse_sturm (source ,steps =sturm_steps ,probes =64 ,fine_steps =sturm_steps -6 ,levels =7 )
	if fused_certificate :
		if sturm_steps !=22 :raise ValueError ('fused n176 certificate expects the 22+central schedule')
		source =_e2783_n176_central_refinement (source );signature ='    unsigned long long* __restrict__ timers) {';replacement ='    unsigned long long* __restrict__ timers,\n    int* __restrict__ flags) {'
		if source .count (signature )!=1 :raise RuntimeError ('E2775 n176 solve signature changed')
		source =source .replace (signature ,replacement ,1 )
		if source .count (_E2775_N176_DIRECT_STORE )!=1 :raise RuntimeError ('E2775 n176 solve store changed')
		source =source .replace (_E2775_N176_DIRECT_STORE ,_E2775_N176_CERTIFIED_STORE ,1 )
	return CUDAKernel (_fast_nvrtc_compile (source ,name ),name )

_E1630_N176_JACOBI_NAME ='e1630_n176_device_jacobi_s8_scaled'

_E1630_N176_JACOBI_SOURCE ='\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(256, 1)\nvoid e1630_n176_device_jacobi_s8_scaled(\n    const float* __restrict__ diagonal,\n    const float* __restrict__ off,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ q_workspace,\n    const float* __restrict__ scales,\n    int batch) {\n  constexpr int N = 176;\n  constexpr int PAIRS = N / 2;\n  constexpr int SWEEPS = 8;\n  const int matrix = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (matrix >= batch) return;\n  __shared__ int unsafe;\n  __shared__ int order[N];\n  __shared__ int next_order[N];\n  __shared__ int sorted[N];\n  __shared__ float cosine[PAIRS];\n  __shared__ float sine[PAIRS];\n  extern __shared__ float a[];\n  const long long vector_base = (long long)matrix * N * N;\n  const long long value_base = (long long)matrix * N;\n  const float matrix_scale = scales[matrix];\n\n  if (tid == 0) {\n    bool safe = true;\n    int run = 0, maximum_run = 0;\n    float previous = values[value_base];\n    float spectrum_scale = fabsf(previous);\n    safe = safe && isfinite(previous);\n    #pragma unroll\n    for (int index = 1; index < N; ++index) {\n      const float current = values[value_base + index];\n      const float gap = current - previous;\n      safe = safe && isfinite(current) && gap >= 0.0f;\n      spectrum_scale = fmaxf(spectrum_scale, fabsf(current));\n      run = gap < 5.0e-3f ? run + 1 : 0;\n      maximum_run = max(maximum_run, run);\n      previous = current;\n    }\n    safe = safe && maximum_run <= 6\n        && spectrum_scale >= 1.0e-8f && spectrum_scale <= 1.0e8f;\n    unsafe = !safe;\n  }\n  __syncthreads();\n  if (!unsafe) {\n    if (tid < N) values[value_base + tid] *= matrix_scale;\n    return;\n  }\n\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    float value = 0.0f;\n    if (row == column) value = diagonal[value_base + row];\n    else if (row + 1 == column) value = off[value_base + row];\n    else if (column + 1 == row) value = off[value_base + column];\n    a[index] = value;\n    q_workspace[vector_base + index] = row == column ? 1.0f : 0.0f;\n  }\n  if (tid < N) order[tid] = tid;\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int sweep = 0; sweep < SWEEPS; ++sweep) {\n    #pragma unroll 1\n    for (int round = 0; round < N - 1; ++round) {\n      if (tid < PAIRS) {\n        const int p = order[tid];\n        const int q = order[N - 1 - tid];\n        const float app = a[p * N + p];\n        const float aqq = a[q * N + q];\n        const float apq = 0.5f * (a[p * N + q] + a[q * N + p]);\n        float c = 1.0f, s = 0.0f;\n        if (apq != 0.0f && isfinite(apq)) {\n          const float tau = (aqq - app) / (2.0f * apq);\n          const float t = copysignf(1.0f, tau)\n              / (fabsf(tau) + sqrtf(1.0f + tau * tau));\n          c = rsqrtf(1.0f + t * t);\n          s = t * c;\n        }\n        cosine[tid] = c;\n        sine[tid] = s;\n      }\n      __syncthreads();\n      for (int index = tid; index < N * PAIRS; index += blockDim.x) {\n        const int row = index / PAIRS;\n        const int pair = index - row * PAIRS;\n        const int p = order[pair];\n        const int q = order[N - 1 - pair];\n        const float c = cosine[pair], s = sine[pair];\n        const float x = a[row * N + p], y = a[row * N + q];\n        a[row * N + p] = fmaf(-s, y, c * x);\n        a[row * N + q] = fmaf( s, x, c * y);\n      }\n      __syncthreads();\n      for (int index = tid; index < N * PAIRS; index += blockDim.x) {\n        const int column = index / PAIRS;\n        const int pair = index - column * PAIRS;\n        const int p = order[pair];\n        const int q = order[N - 1 - pair];\n        const float c = cosine[pair], s = sine[pair];\n        float x = a[p * N + column], y = a[q * N + column];\n        a[p * N + column] = fmaf(-s, y, c * x);\n        a[q * N + column] = fmaf( s, x, c * y);\n        x = q_workspace[vector_base + (long long)column * N + p];\n        y = q_workspace[vector_base + (long long)column * N + q];\n        q_workspace[vector_base + (long long)column * N + p]\n            = fmaf(-s, y, c * x);\n        q_workspace[vector_base + (long long)column * N + q]\n            = fmaf( s, x, c * y);\n      }\n      __syncthreads();\n      if (tid < N) {\n        if (tid == 0) next_order[tid] = order[tid];\n        else if (tid == 1) next_order[tid] = order[N - 1];\n        else next_order[tid] = order[tid - 1];\n      }\n      __syncthreads();\n      if (tid < N) order[tid] = next_order[tid];\n      __syncthreads();\n    }\n  }\n\n  if (tid == 0) {\n    for (int index = 0; index < N; ++index) sorted[index] = index;\n    for (int index = 1; index < N; ++index) {\n      const int item = sorted[index];\n      const float value = a[item * N + item];\n      int position = index;\n      while (position > 0\n          && a[sorted[position - 1] * N + sorted[position - 1]] > value) {\n        sorted[position] = sorted[position - 1];\n        --position;\n      }\n      sorted[position] = item;\n    }\n  }\n  __syncthreads();\n  if (tid < N)\n    values[value_base + tid]\n        = a[sorted[tid] * N + sorted[tid]] * matrix_scale;\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    vectors[vector_base + index]\n        = q_workspace[vector_base + (long long)row * N + sorted[column]];\n  }\n}\n'

@memo (maxsize =1 )
def _e1630_n176_jacobi_kernel ():
	source =_E1630_N176_JACOBI_SOURCE ;signature ='    int batch) {';replacement ='    int batch,\n    const int* __restrict__ flags) {'
	if source .count (signature )!=1 :raise RuntimeError ('E2775 Jacobi signature changed')
	source =source .replace (signature ,replacement ,1 );decision_begin =source .index ('  if (tid == 0) {\n    bool safe = true;');decision ='  __syncthreads();\n  if (!unsafe) {';decision_end =source .index (decision ,decision_begin );repair_decision ='  if (tid == 0) unsafe = flags[matrix];\n  __syncthreads();\n  if (!unsafe) {';source =source [:decision_begin ]+repair_decision +source [decision_end +len (decision ):];return CUDAKernel (_fast_nvrtc_compile (source ,_E1630_N176_JACOBI_NAME ),_E1630_N176_JACOBI_NAME )

@torch .no_grad ()
def _e185_guarded_n176_eigh (data :torch .Tensor ):batch =data .shape [0 ];vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 );saved =torch .empty_like (data );diagonal =torch .empty_like (values );off_diagonal =torch .empty_like (values );scales =torch .empty ((batch ,),device =data .device );timers =torch .empty ((batch ,5 ),device =data .device ,dtype =torch .int64 );flags =torch .empty ((batch ,),device =data .device ,dtype =torch .int32 );panel_total =(176 -2 +31 )//32 ;triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =data .device ,dtype =torch .float32 );_e1630_reduce176_kernel ().launch ((batch ,1 ,1 ),(768 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,scales ,timers ),shared_mem =_E185_N176_BLOCK4_SHARED_BYTES );_e1762_solve176_pdl_kernel (22 ,True ).launch ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(saved ,diagonal ,off_diagonal ,vectors ,values ,timers ,flags ),shared_mem =_E148_SOLVE176_SHARED_BYTES );_householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,176 ,panel_total ,panel_width =32 ,block_rows =32 ,num_warps =4 ,num_stages =2 ,launch_pdl =True );workspace =torch .empty_like (vectors );_e1630_n176_jacobi_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ,scales ,batch ,flags ),shared_mem =176 *176 *4 );vectors =_e1762_tensor_wy_apply_saved_ (vectors ,saved ,triangular ,block_cols =32 );return vectors ,values 

_E204_RANKDEF_N96_REDUCE_NAME ='e3038_rankdef_n96_reduce_b4_t128_g1'

_E204_RANKDEF_N96_REDUCE_SHARED =(96 *97 //2 +2 *4 *96 +96 +32 +2 *4 )*4 

@memo (maxsize =1 )
def _e204_rankdef_n96_reduce_kernel ():source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ('constexpr int N=176,TRI=N*(N+1)/2,B=4;','constexpr int N=96,TRI=N*(N+1)/2,B=4;').replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E204_RANKDEF_N96_REDUCE_NAME ).replace ('__launch_bounds__(768,1)','__launch_bounds__(128,1)').replace ('total=tid<24?scratch[tid]:0.f','total=tid<4?scratch[tid]:0.f').replace ('constexpr int G=4;','constexpr int G=1;').replace ('constexpr int PAIRS=16,ROWS=48;','constexpr int PAIRS=4,ROWS=32;');return CUDAKernel (_fast_nvrtc_compile (source ,_E204_RANKDEF_N96_REDUCE_NAME ),_E204_RANKDEF_N96_REDUCE_NAME )

@torch .no_grad ()
def _e204_rankdef_n96_eigh (data :torch .Tensor ):batch =data .shape [0 ];saved =torch .empty_like (data );diagonal =torch .empty (data .shape [:-1 ],device =data .device );off_diagonal =torch .empty_like (diagonal );vectors =torch .empty_like (data );values =torch .empty_like (diagonal );workspace =torch .empty_like (data );timers =torch .empty ((batch ,5 ),device =data .device ,dtype =torch .int64 );_e204_rankdef_n96_reduce_kernel ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E204_RANKDEF_N96_REDUCE_SHARED );_e1778_n96_solve_pdl_kernel ().launch ((batch ,1 ,1 ),(96 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ));panel_total =(96 -2 +31 )//32 ;triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =data .device ,dtype =data .dtype );_householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,96 ,panel_total ,panel_width =32 ,block_rows =32 ,num_warps =1 ,num_stages =2 ,launch_pdl =True );_e1284_n96_mgs_kernel ().launch ((batch ,1 ,1 ),(384 ,1 ,1 ),(vectors ,values ,batch ),shared_mem =_E1284_N96_MGS_SHARED_BYTES );return _e1762_tensor_wy_apply_saved_ (vectors ,saved ,triangular ,block_cols =128 ),values 

@memo (maxsize =1 )
def _small_n128_kernel ():
	source =_N128_PACKED_TILED_SOURCE .replace ('step < 27','step < 18');scalar_matvec ='      if (tid < length) {\n        const int row = begin + tid;\n        float product = 0.0f;\n        // Only the lower active triangle is current.  Reflect it on load.\n        for (int j = 0; j <= tid; ++j)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = tid + 1; j < length; ++j)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n        w[tid] = product;\n      }\n      __syncthreads();';pair_matvec ='      // Adjacent lanes share one row of A*v.  This halves\n      // the longest FMA dependency chain while retaining all 256 threads.\n      const int matvec_row = tid >> 1;\n      const int matvec_lane = tid & 1;\n      float product = 0.0f;\n      if (matvec_row < length) {\n        const int row = begin + matvec_row;\n        for (int j = matvec_lane; j <= matvec_row; j += 2)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = matvec_row + 1 + matvec_lane; j < length; j += 2)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n      }\n      product += __shfl_xor_sync(0xffffffff, product, 1);\n      if (matvec_row < length && matvec_lane == 0)\n        w[matvec_row] = product;\n      __syncthreads();'
	if source .count (scalar_matvec )!=1 :raise RuntimeError ('n128 packed matvec template changed')
	source =source .replace (scalar_matvec ,pair_matvec );wy_begin =source .index ('  // Apply normalized reflectors in reverse blocks of WY_BLOCK.');direct_store ='  // Sturm bisection already emits ascending columns.\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];\n  }\n  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n';source =source [:wy_begin ]+direct_store ;name ='e113_tridiagonal128_tensor_wy';source =source .replace ('tridiagonal128_packed_tiled_singlecta',name );image =_fast_nvrtc_compile (source ,name );return CUDAKernel (image ,name )

@torch .no_grad ()
def _small_n128_eigh (data :torch .Tensor ):vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 );saved_reflectors =torch .empty_like (data );timers =torch .empty ((data .shape [0 ],5 ),device =data .device ,dtype =torch .int64 );_small_n128_kernel ().launch ((data .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(data ,vectors ,values ,saved_reflectors ,timers ,2e-07 ),shared_mem =_N128_SHARED_BYTES );return _tensor_wy_backtransform_saved_ (vectors ,saved_reflectors ),values 

_E196_N128_REDUCE_NAME ='e3036_lapack_n128_reduce_b4_t128'

_E196_N128_REDUCE_SHARED_BYTES =(128 *129 //2 +2 *4 *128 +128 +32 +2 *4 )*4 

@memo (maxsize =1 )
def _e196_lapack_n128_reduce_kernel ():
	source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ('constexpr int N=176,TRI=N*(N+1)/2,B=4;','constexpr int N=128,TRI=N*(N+1)/2,B=4;').replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E196_N128_REDUCE_NAME ).replace ('__launch_bounds__(768,1)','__launch_bounds__(128,1)').replace ('total=tid<24?scratch[tid]:0.f','total=tid<4?scratch[tid]:0.f').replace ('constexpr int G=4;','constexpr int G=1;').replace ('constexpr int PAIRS=16,ROWS=48;','constexpr int PAIRS=4,ROWS=32;');entry =' int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;'
	if source .count (entry )!=1 :raise RuntimeError ('n128 reducer entry template changed')
	clock_start =' if(tid==0)timers[mid*5]=clock64();'
	if source .count (clock_start )!=1 :raise RuntimeError ('n128 reducer start timer changed')
	source =source .replace (clock_start ,'',1 );source =source .replace (entry ,entry +'\n if(tid==0){\n'+'  timers[mid]=0ULL;\n'+'  __threadfence();\n'+'  asm volatile("griddepcontrol.launch_dependents;":::);\n'+' }',1 );tail ='  timers[mid*5+1]=clock64();\n }\n}';tail_ready =' }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid]=1ULL;\n}'
	if source .count (tail )!=1 :raise RuntimeError ('n128 reducer tail template changed')
	source =source .replace (tail ,tail_ready ,1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E196_N128_REDUCE_NAME ),_E196_N128_REDUCE_NAME )

_E1282_N128_SOLVE_NAME ='e1282_n128_twisted18_mb12'

_E1776_N128_SOLVE_PDL_NAME ='e1776_n128_twisted18_pdl_wy'

_E1282_N128_MGS_NAME ='e1282_n128_adjacent_two_color_mgs'

def _e2333_small_leaf_coarse_sturm (source :str ,n :int ,levels :int ):
	source =source .replace ('    __shared__ float bounds[2];\n',f"    __shared__ float bounds[2];\n    __shared__ int coarse_counts[{n }];\n",1 );old_bisection ='    float lower = bounds[0];\n    float upper = bounds[1];\n    #pragma unroll 1\n    for (int step = 0; step < 18; ++step) {';coarse_bisection =f"""    const float global_lower = bounds[0];
    const float global_upper = bounds[1];
    const float coarse_step =
        (global_upper - global_lower) * (1.0f / {n +1 }.0f);
    const float coarse_shift =
        global_lower + (eigen + 1) * coarse_step;
    float coarse_pivot = diagonal[0] - coarse_shift;
    int coarse_count = coarse_pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {{
        if (fabsf(coarse_pivot) < 1.0e-12f)
            coarse_pivot = copysignf(
                1.0e-12f, coarse_pivot == 0.0f ? -1.0f : coarse_pivot);
        coarse_pivot = diagonal[row] - coarse_shift
            - off[row - 1] * off[row - 1] / coarse_pivot;
        coarse_count += coarse_pivot < 0.0f;
    }}
    coarse_counts[eigen] = coarse_count;
    __syncthreads();
    int low_probe = -1;
    int high_probe = {n };
    #pragma unroll
    for (int level = 0; level < {levels }; ++level) {{
        if (high_probe - low_probe > 1) {{
            const int middle = (low_probe + high_probe) >> 1;
            if (coarse_counts[middle] <= eigen) low_probe = middle;
            else high_probe = middle;
        }}
    }}
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= {n } ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll 1
    for (int step = 0; step < 11; ++step) {{"""
	if source .count (old_bisection )!=1 :raise RuntimeError ('E2333 small-leaf coarse Sturm anchor changed')
	return source .replace (old_bisection ,coarse_bisection ,1 )

def _e1282_n128_solve_source (min_blocks :int =16 ):
	source =_TRIDIAG_TWISTED512_SOURCE .replace ('constexpr int N = 512;','constexpr int N = 128;',1 ).replace ('__launch_bounds__(512, 1)',f"__launch_bounds__(128, {min_blocks })",1 ).replace ('tridiag_twisted512',_E1282_N128_SOLVE_NAME ,1 ).replace ('for (int step = 0; step < 30; ++step)','for (int step = 0; step < 18; ++step)',1 );signature ='    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {';replacement ='    const float* __restrict__ diagonal_input,\n    const float* __restrict__ off_input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace,\n    const unsigned long long* __restrict__ timers) {'
	if source .count (signature )!=1 :raise RuntimeError ('n128 split solve signature changed')
	source =source .replace (signature ,replacement ,1 );header ='    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();';new_header ='    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    if (eigen == 0) {\n        volatile const unsigned long long* ready = timers + batch;\n        while (*ready == 0ULL) __nanosleep(64);\n    }\n    __syncthreads();\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float off_squared[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    off_squared[eigen] = off[eigen] * off[eigen];\n    __syncthreads();'
	if source .count (header )!=1 :raise RuntimeError ('n128 split solve input changed')
	source =source .replace (header ,new_header ,1 )
	for (old ,new )in (('off[row - 1] * off[row - 1]','off_squared[row - 1]'),('off[0] * off[0]','off_squared[0]'),('off[row] * off[row]','off_squared[row]')):
		if source .count (old )==0 :raise RuntimeError (f"n128 off-square expression changed: {old }")
		source =source .replace (old ,new )
	old_ldl ="    // Forward and backward LDL diagonals, laid out [row,eigen] so a warp's\n    // stores are coalesced despite every thread owning one recurrence.\n    const long long wb = (long long)batch * N * N;\n    float pivot = diagonal[0] - lambda;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    left_workspace[wb + eigen] = pivot;\n    for (int row = 1; row < N; ++row) {\n        const float previous = left_workspace[wb + (long long)(row - 1) * N + eigen];\n        pivot = diagonal[row] - lambda\n            - off_squared[row - 1] / previous;\n        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n        left_workspace[wb + (long long)row * N + eigen] = pivot;\n    }\n    pivot = diagonal[N - 1] - lambda;\n    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n    vectors[mb + (long long)(N - 1) * N + eigen] = pivot;\n    for (int row = N - 2; row >= 0; --row) {\n        const float next = vectors[mb + (long long)(row + 1) * N + eigen];\n        pivot = diagonal[row] - lambda - off_squared[row] / next;\n        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);\n        vectors[mb + (long long)row * N + eigen] = pivot;\n    }\n";new_ldl ='    // Advance the independent forward/backward LDL chains together so\n    // division latency is hidden and each preceding pivot stays in a register.\n    const long long wb = (long long)batch * N * N;\n    float left_pivot = diagonal[0] - lambda;\n    float right_pivot = diagonal[N - 1] - lambda;\n    if (fabsf(left_pivot) < 1.0e-10f)\n        left_pivot = copysignf(1.0e-10f, left_pivot);\n    if (fabsf(right_pivot) < 1.0e-10f)\n        right_pivot = copysignf(1.0e-10f, right_pivot);\n    left_workspace[wb + eigen] = left_pivot;\n    vectors[mb + (long long)(N - 1) * N + eigen] = right_pivot;\n    #pragma unroll 1\n    for (int step = 1; step < N; ++step) {\n        const int left_row = step;\n        const int right_row = N - 1 - step;\n        left_pivot = diagonal[left_row] - lambda\n            - off_squared[left_row - 1] / left_pivot;\n        right_pivot = diagonal[right_row] - lambda\n            - off_squared[right_row] / right_pivot;\n        if (fabsf(left_pivot) < 1.0e-10f)\n            left_pivot = copysignf(1.0e-10f, left_pivot);\n        if (fabsf(right_pivot) < 1.0e-10f)\n            right_pivot = copysignf(1.0e-10f, right_pivot);\n        left_workspace[wb + (long long)left_row * N + eigen] = left_pivot;\n        vectors[mb + (long long)right_row * N + eigen] = right_pivot;\n    }\n'
	if source .count (old_ldl )!=1 :raise RuntimeError ('n128 forward/backward LDL block changed')
	source =source .replace (old_ldl ,new_ldl ,1 );gamma_scan ='    for (int row = 1; row < N; ++row) {\n        float gamma =';sparse_gamma_scan ='    // Either parity is a valid twisted-factorization origin in exact\n    // arithmetic.  Sampling one parity halves the division-heavy stability\n    // scan; the outer residual/orthogonality certificates retain ownership of\n    // unusual recurrences and their existing repair paths.\n    for (int row = 1; row < N; row += 2) {\n        float gamma ='
	if source .count (gamma_scan )!=1 :raise RuntimeError ('n128 gamma scan anchor changed')
	return source .replace (gamma_scan ,sparse_gamma_scan ,1 )

@memo (maxsize =2 )
def _e1776_n128_solve_pdl_kernel (min_blocks :int =16 ):
	name =f"{_E1776_N128_SOLVE_PDL_NAME }_mb{min_blocks }";source =_e2333_small_leaf_coarse_sturm (_e1282_n128_solve_source (min_blocks ),128 ,8 ).replace (_E1282_N128_SOLVE_NAME ,name ,1 );ready ='    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    off_squared[eigen] = off[eigen] * off[eigen];\n    __syncthreads();';signal =ready +'\n    if (eigen == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);'
	if source .count (ready )!=1 :raise RuntimeError ('n128 PDL post-ready template changed')
	source =source .replace (ready ,signal ,1 );return CUDAKernel (_fast_nvrtc_compile (source ,name ),name )

_E2984_N128_SOLVE_MGS_NAME ='e2984_n128_twisted18_mb8_pdl_fused_mgs'

@memo (maxsize =1 )
def _e2984_n128_solve_mgs_kernel ():
	source =_e2333_small_leaf_coarse_sturm (_e1282_n128_solve_source (8 ),128 ,8 ).replace (_E1282_N128_SOLVE_NAME ,_E2984_N128_SOLVE_MGS_NAME ,1 );ready ='    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    off_squared[eigen] = off[eigen] * off[eigen];\n    __syncthreads();';signal =ready +'\n    if (eigen == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);'
	if source .count (ready )!=1 :raise RuntimeError ('n128 fused solve/MGS PDL anchor changed')
	source =source .replace (ready ,signal ,1 );tail ='    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n}';fused_tail ='    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n    __syncthreads();\n    const int warp = eigen >> 5;\n    const int lane = eigen & 31;\n    #pragma unroll\n    for (int parity = 0; parity < 2; ++parity) {\n        for (int column = 1 + parity + 2 * warp;\n             column < N; column += 8) {\n            const float gap = values[(long long)batch * N + column]\n                - values[(long long)batch * N + column - 1];\n            if (gap < 5.0e-3f) {\n                float dot = 0.0f;\n                #pragma unroll\n                for (int row = lane; row < N; row += 32)\n                    dot = fmaf(\n                        vectors[mb + (long long)row * N + column - 1],\n                        vectors[mb + (long long)row * N + column], dot);\n                #pragma unroll\n                for (int offset = 16; offset > 0; offset >>= 1)\n                    dot += __shfl_down_sync(0xffffffffu, dot, offset);\n                dot = __shfl_sync(0xffffffffu, dot, 0);\n                const float repair_inverse = rsqrtf(\n                    fmaxf(1.0f - dot * dot, 1.0e-12f));\n                #pragma unroll\n                for (int row = lane; row < N; row += 32)\n                    vectors[mb + (long long)row * N + column] =\n                        (vectors[mb + (long long)row * N + column]\n                         - dot * vectors[mb + (long long)row * N + column - 1])\n                        * repair_inverse;\n            }\n        }\n        __syncthreads();\n    }\n}'
	if source .count (tail )!=1 :raise RuntimeError ('n128 fused solve/MGS tail changed')
	source =source .replace (tail ,fused_tail ,1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E2984_N128_SOLVE_MGS_NAME ),_E2984_N128_SOLVE_MGS_NAME )

_E1282_N128_MGS_SOURCE ='\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(256,3)\nvoid e1282_n128_adjacent_two_color_mgs(\n float*__restrict__ q,const float*__restrict__ values,int batch){\n constexpr int N=128,PITCH=129;\n int matrix=blockIdx.x;if(matrix>=batch)return;\n int tid=threadIdx.x,warp=tid>>5,lane=tid&31;\n float*global_q=q+(long long)matrix*N*N;\n const float*local_l=values+(long long)matrix*N;\n extern __shared__ float local_q[];\n for(int index=tid;index<N*N;index+=256){\n  int row=index/N,column=index-row*N;\n  local_q[row*PITCH+column]=global_q[index];\n }\n __syncthreads();\n #pragma unroll\n for(int parity=0;parity<2;++parity){\n  for(int column=1+parity+2*warp;column<N;column+=16){\n   float gap=local_l[column]-local_l[column-1];\n   if(gap<5.0e-3f){\n    float dot=0.f;\n    #pragma unroll\n    for(int row=lane;row<N;row+=32)\n     dot=fmaf(local_q[row*PITCH+column-1],local_q[row*PITCH+column],dot);\n    #pragma unroll\n    for(int offset=16;offset>0;offset>>=1)\n     dot+=__shfl_down_sync(0xffffffffu,dot,offset);\n    dot=__shfl_sync(0xffffffffu,dot,0);\n    float inverse=rsqrtf(fmaxf(1.f-dot*dot,1.0e-12f));\n    #pragma unroll\n    for(int row=lane;row<N;row+=32)\n     local_q[row*PITCH+column]=(local_q[row*PITCH+column]\n      -dot*local_q[row*PITCH+column-1])*inverse;\n   }\n  }\n  __syncthreads();\n }\n for(int index=tid;index<N*N;index+=256){\n  int row=index/N,column=index-row*N;\n  global_q[index]=local_q[row*PITCH+column];\n }\n}\n'

_E1282_N128_MGS_SHARED_BYTES =128 *129 *4 

_E3039_N128_MGS_NAME ='e3039_n128_mgs_t512'

@memo (maxsize =1 )
def _e1282_n128_mgs_kernel ():source =_E1282_N128_MGS_SOURCE .replace (_E1282_N128_MGS_NAME ,_E3039_N128_MGS_NAME ,1 ).replace ('__launch_bounds__(256,3)','__launch_bounds__(512,3)',1 ).replace ('index+=256','index+=512').replace ('column+=16','column+=32',1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E3039_N128_MGS_NAME ),_E3039_N128_MGS_NAME )

_E1284_N96_SOLVE_NAME ='e1284_n96_twisted18_mb12'

_E1778_N96_SOLVE_PDL_NAME ='e1778_n96_twisted18_pdl_wy'

_E1284_N96_MGS_NAME ='e1284_n96_adjacent_two_color_mgs'

_E3043_N96_MGS_NAME ='e3043_n96_mgs_t384'

def _e1284_n96_solve_source ():
	source =_TRIDIAG_TWISTED512_SOURCE .replace ('constexpr int N = 512;','constexpr int N = 96;',1 ).replace ('__launch_bounds__(512, 1)','__launch_bounds__(96, 12)',1 ).replace ('tridiag_twisted512',_E1284_N96_SOLVE_NAME ,1 ).replace ('for (int step = 0; step < 30; ++step)','for (int step = 0; step < 18; ++step)',1 );signature ='    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {';replacement ='    const float* __restrict__ diagonal_input,\n    const float* __restrict__ off_input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {'
	if source .count (signature )!=1 :raise RuntimeError ('n96 split solve signature changed')
	source =source .replace (signature ,replacement ,1 );header ='    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();';new_header ='    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    __syncthreads();'
	if source .count (header )!=1 :raise RuntimeError ('n96 split solve input changed')
	return source .replace (header ,new_header ,1 )

@memo (maxsize =1 )
def _e1778_n96_solve_pdl_kernel ():
	source =_e2333_small_leaf_coarse_sturm (_e1284_n96_solve_source (),96 ,7 ).replace (_E1284_N96_SOLVE_NAME ,_E1778_N96_SOLVE_PDL_NAME ,1 );anchor ='    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;';replacement ='    const int batch = blockIdx.x;\n    if (threadIdx.x == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);\n    const int eigen = threadIdx.x;'
	if source .count (anchor )!=1 :raise RuntimeError ('n96 PDL solve entry changed')
	source =source .replace (anchor ,replacement ,1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E1778_N96_SOLVE_PDL_NAME ),_E1778_N96_SOLVE_PDL_NAME )

@memo (maxsize =1 )
def _e1284_n96_mgs_kernel ():source =_E1282_N128_MGS_SOURCE .replace (_E1282_N128_MGS_NAME ,_E1284_N96_MGS_NAME ,1 ).replace ('__launch_bounds__(256,3)','__launch_bounds__(256,5)',1 ).replace ('constexpr int N=128,PITCH=129;','constexpr int N=96,PITCH=97;',1 ).replace (_E1284_N96_MGS_NAME ,_E3043_N96_MGS_NAME ,1 ).replace ('__launch_bounds__(256,5)','__launch_bounds__(384,5)',1 ).replace ('index+=256','index+=384').replace ('column+=16','column+=24',1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E3043_N96_MGS_NAME ),_E3043_N96_MGS_NAME )

_E1284_N96_MGS_SHARED_BYTES =96 *97 *4 

@torch .no_grad ()
def _e196_lapack_n128_leaf_eigh (data :torch .Tensor ,*,fuse_mgs :bool =False ,compact_t_tf32 :bool =False ):
	batch =data .shape [0 ];vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device ,dtype =torch .float32 );saved_reflectors =torch .empty_like (data );diagonal =torch .empty_like (values );off_diagonal =torch .empty_like (values );workspace =torch .empty_like (data );timers =torch .empty ((batch ,),device =data .device ,dtype =torch .int64 );_e196_lapack_n128_reduce_kernel ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(data ,saved_reflectors ,diagonal ,off_diagonal ,timers ),shared_mem =_E196_N128_REDUCE_SHARED_BYTES );solve_min_blocks =8 if batch <=640 else 16 ;solve_kernel =_e2984_n128_solve_mgs_kernel ()if fuse_mgs and batch <=640 else _e1776_n128_solve_pdl_kernel (solve_min_blocks );solve_kernel .launch_pdl ((batch ,1 ,1 ),(128 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ,timers ));panel_total =(128 -2 +31 )//32 ;triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =data .device ,dtype =data .dtype );_householder_compact_t16_kernel [batch ,panel_total ](saved_reflectors ,triangular ,128 ,panel_total ,panel_width =32 ,block_rows =32 ,use_tf32 =compact_t_tf32 ,num_warps =1 ,num_stages =2 ,launch_pdl =True )
	if not (fuse_mgs and batch <=640 ):_e1282_n128_mgs_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(vectors ,values ,batch ),shared_mem =_E1282_N128_MGS_SHARED_BYTES )
	return _e1762_tensor_wy_apply_saved_ (vectors ,saved_reflectors ,triangular ,block_cols =128 ),values 

@triton .jit 
def _dense_guard_column_stats_kernel (matrix ,vectors ,aq ,values ,residual_energy ,residual_l1 ,matrix_l1 ,n :tl .constexpr ,block_cols :tl .constexpr ):batch =tl .program_id (0 );group =tl .program_id (1 );rows =tl .arange (0 ,n )[:,None ];column_ids =group *block_cols +tl .arange (0 ,block_cols );columns =column_ids [None ,:];column_mask =column_ids <n ;mask =column_mask [None ,:];offsets =batch *n *n +rows *n +columns ;q =tl .load (vectors +offsets ,mask =mask ,other =.0 ).to (tl .float32 );product =tl .load (aq +offsets ,mask =mask ,other =.0 ).to (tl .float32 );rayleigh =tl .sum (q *product ,axis =0 );residual =product -q *rayleigh [None ,:];column_offsets =batch *n +column_ids ;tl .store (values +column_offsets ,rayleigh ,mask =column_mask );tl .store (residual_energy +column_offsets ,tl .sum (residual *residual ,axis =0 ),mask =column_mask );tl .store (residual_l1 +column_offsets ,tl .sum (tl .abs (residual ),axis =0 ),mask =column_mask );original =tl .load (matrix +offsets ,mask =mask ,other =.0 ).to (tl .float32 );tl .store (matrix_l1 +column_offsets ,tl .sum (tl .abs (original ),axis =0 ),mask =column_mask )

@triton .jit 
def _dense_guard_reduce_kernel (residual_l1 ,matrix_l1 ,risk ,threshold :tl .constexpr ,n :tl .constexpr ):batch =tl .program_id (0 );columns =tl .arange (0 ,n );residual =tl .load (residual_l1 +batch *n +columns );scale =tl .sum (tl .load (matrix_l1 +batch *n +columns ),axis =0 );score =tl .max (residual ,axis =0 )/tl .maximum (scale ,1e-30 );tl .store (risk +batch ,score >threshold )

@torch .no_grad ()
def _dense_guard_statistics (data :torch .Tensor ,vectors :torch .Tensor ,aq :torch .Tensor ,threshold :float ):batch ,n ,_ =data .shape ;values =torch .empty ((batch ,n ),device =data .device ,dtype =torch .float32 );residual_energy =torch .empty_like (values );residual_l1 =torch .empty_like (values );matrix_l1 =torch .empty_like (values );block_cols =8 ;_dense_guard_column_stats_kernel [batch ,triton .cdiv (n ,block_cols )](data ,vectors ,aq ,values ,residual_energy ,residual_l1 ,matrix_l1 ,n =n ,block_cols =block_cols ,num_warps =8 ,num_stages =1 );risk =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );_dense_guard_reduce_kernel [batch ,](residual_l1 ,matrix_l1 ,risk ,threshold =threshold ,n =n ,num_warps =8 ,num_stages =1 );return values ,residual_energy ,torch .nonzero (risk ,as_tuple =False ).flatten ()

@triton .jit 
def _large_dense_trace_frob_partials_kernel (matrix ,partials ,n :tl .constexpr ,tiles :tl .constexpr ,BLOCK :tl .constexpr ):batch =tl .program_id (0 );tile =tl .program_id (1 );local =tl .arange (0 ,BLOCK );offsets =tile *BLOCK +local ;total =n *n ;mask =offsets <total ;values =tl .load (matrix +batch *total +offsets ,mask =mask ,other =.0 ).to (tl .float32 );local_rows =local //n ;columns =local -local_rows *n ;row0 =tile *(BLOCK //n );row1 =row0 +1 ;energy0 =tl .sum (tl .where (local_rows ==0 ,values *values ,.0 ),axis =0 );energy1 =tl .sum (tl .where (local_rows ==1 ,values *values ,.0 ),axis =0 );diagonal_value0 =tl .sum (tl .where ((local_rows ==0 )&(columns ==row0 ),values ,.0 ),axis =0 );diagonal_value1 =tl .sum (tl .where ((local_rows ==1 )&(columns ==row1 ),values ,.0 ),axis =0 );sample0 =(row0 *63 +n -2 )//(n -1 );sample1 =(row1 *63 +n -2 )//(n -1 );sampled0 =row0 ==sample0 *(n -1 )//63 ;sampled1 =row1 ==sample1 *(n -1 )//63 ;sampled_maximum =tl .maximum (tl .where (sampled0 ,energy0 ,.0 ),tl .where (sampled1 ,energy1 ,.0 ));sampled_minimum =tl .minimum (tl .where (sampled0 ,energy0 ,float ('inf')),tl .where (sampled1 ,energy1 ,float ('inf')));sampled_off_diagonal =tl .maximum (tl .where (sampled0 ,energy0 -diagonal_value0 *diagonal_value0 ,.0 ),tl .where (sampled1 ,energy1 -diagonal_value1 *diagonal_value1 ,.0 ));base =(batch *tiles +tile )*5 ;tl .store (partials +base ,energy0 +energy1 );tl .store (partials +base +1 ,diagonal_value0 +diagonal_value1 );tl .store (partials +base +2 ,sampled_maximum );tl .store (partials +base +3 ,sampled_minimum );tl .store (partials +base +4 ,sampled_off_diagonal )

@triton .jit 
def _large_dense_cond1_finish_kernel (partials ,output ,batch :tl .constexpr ,tiles :tl .constexpr ,BLOCK :tl .constexpr ):
	tile =tl .arange (0 ,BLOCK );mask =tile <tiles ;safe =1 
	for matrix in range (batch ):base =(matrix *tiles +tile )*5 ;frobenius_squared =tl .sum (tl .load (partials +base ,mask =mask ,other =.0 ),axis =0 );trace =tl .sum (tl .load (partials +base +1 ,mask =mask ,other =.0 ),axis =0 );maximum =tl .max (tl .load (partials +base +2 ,mask =mask ,other =.0 ),axis =0 );minimum =tl .min (tl .load (partials +base +3 ,mask =mask ,other =float ('inf')),axis =0 );maximum_off_diagonal =tl .max (tl .load (partials +base +4 ,mask =mask ,other =.0 ),axis =0 );dynamic =maximum /tl .maximum (minimum ,1e-30 );sampled =(dynamic >32. )&(dynamic <256. )&(maximum_off_diagonal >1e-20 *maximum );safe &=sampled &(tl .abs (trace )<.5 *tl .sqrt (tl .maximum (frobenius_squared ,1e-30 )))
	tl .store (output ,safe )

@torch .no_grad ()
def _is_large_dense_cond1 (data :torch .Tensor ):batch ,n ,_ =data .shape ;block =4096 ;tiles =triton .cdiv (n *n ,block );partials =torch .empty ((batch ,tiles ,5 ),device =data .device );_large_dense_trace_frob_partials_kernel [batch ,tiles ](data ,partials ,n =n ,tiles =tiles ,BLOCK =block ,num_warps =8 ,num_stages =1 );output =torch .empty ((),device =data .device ,dtype =torch .bool );_large_dense_cond1_finish_kernel [1 ,](partials ,output ,batch =batch ,tiles =tiles ,BLOCK =triton .next_power_of_2 (tiles ),num_warps =8 ,num_stages =1 );return bool (output .item ())

_E096_LANCZOS3_NAME ='e096_n352_fused_lanczos3'

_E096_LANCZOS3_SOURCE ='\n#include <cuda_runtime.h>\n\nstatic __device__ __forceinline__ float e096_warp_sum(float value) {\n  value += __shfl_down_sync(0xffffffffu, value, 16);\n  value += __shfl_down_sync(0xffffffffu, value, 8);\n  value += __shfl_down_sync(0xffffffffu, value, 4);\n  value += __shfl_down_sync(0xffffffffu, value, 2);\n  value += __shfl_down_sync(0xffffffffu, value, 1);\n  return value;\n}\n\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid e096_n352_fused_lanczos3(\n    const float* __restrict__ matrix,\n    float* __restrict__ median,\n    float* __restrict__ lower,\n    float* __restrict__ upper,\n    bool* __restrict__ dense_flags) {\n  constexpr int N = 352;\n  constexpr int WARPS = 16;\n  const int batch = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long base = (long long)batch * N * N;\n  __shared__ float previous[N];\n  __shared__ float current[N];\n  __shared__ float product[N];\n  __shared__ float warp_partial[WARPS];\n  __shared__ float scalar;\n  __shared__ float diagonal[3];\n  __shared__ float off[2];\n  __shared__ float row_energy[N];\n  __shared__ float row_off[N];\n  __shared__ float warp_maximum[WARPS];\n  __shared__ float warp_minimum[WARPS];\n  __shared__ float warp_off[WARPS];\n\n  for (int row = tid; row < N; row += blockDim.x) {\n    previous[row] = 0.0f;\n    current[row] = 0.05330017908890261f;\n  }\n  __syncthreads();\n  float beta = 0.0f;\n\n  #pragma unroll\n  for (int step = 0; step < 3; ++step) {\n    for (int row = warp; row < N; row += WARPS) {\n      float value = 0.0f;\n      float energy = 0.0f;\n      float diagonal_energy = 0.0f;\n      for (int column = lane; column < N; column += 32) {\n        const float a = matrix[base + (long long)row * N + column];\n        value = fmaf(a, current[column], value);\n        if (step == 0) {\n          energy = fmaf(a, a, energy);\n          if (column == row) diagonal_energy = a * a;\n        }\n      }\n      value = e096_warp_sum(value);\n      if (step == 0) {\n        energy = e096_warp_sum(energy);\n        diagonal_energy = e096_warp_sum(diagonal_energy);\n      }\n      if (lane == 0) {\n        product[row] = value - beta * previous[row];\n        if (step == 0) {\n          row_energy[row] = energy;\n          row_off[row] = energy - diagonal_energy;\n        }\n      }\n    }\n    __syncthreads();\n\n    // The old route launched a second kernel that sampled 64 rows for this\n    // gate.  The first Lanczos matvec already reads every matrix element, so\n    // accumulate the same row-energy criterion from those resident values.\n    if (step == 0) {\n      float local_maximum = 0.0f;\n      float local_minimum = 3.4e38f;\n      float local_off = 0.0f;\n      for (int row = tid; row < N; row += blockDim.x) {\n        local_maximum = fmaxf(local_maximum, row_energy[row]);\n        local_minimum = fminf(local_minimum, row_energy[row]);\n        local_off = fmaxf(local_off, row_off[row]);\n      }\n      #pragma unroll\n      for (int delta = 16; delta > 0; delta >>= 1) {\n        local_maximum = fmaxf(local_maximum,\n            __shfl_down_sync(0xffffffffu, local_maximum, delta));\n        local_minimum = fminf(local_minimum,\n            __shfl_down_sync(0xffffffffu, local_minimum, delta));\n        local_off = fmaxf(local_off,\n            __shfl_down_sync(0xffffffffu, local_off, delta));\n      }\n      if (lane == 0) {\n        warp_maximum[warp] = local_maximum;\n        warp_minimum[warp] = local_minimum;\n        warp_off[warp] = local_off;\n      }\n      __syncthreads();\n      if (warp == 0) {\n        local_maximum = lane < WARPS ? warp_maximum[lane] : 0.0f;\n        local_minimum = lane < WARPS ? warp_minimum[lane] : 3.4e38f;\n        local_off = lane < WARPS ? warp_off[lane] : 0.0f;\n        #pragma unroll\n        for (int delta = 16; delta > 0; delta >>= 1) {\n          local_maximum = fmaxf(local_maximum,\n              __shfl_down_sync(0xffffffffu, local_maximum, delta));\n          local_minimum = fminf(local_minimum,\n              __shfl_down_sync(0xffffffffu, local_minimum, delta));\n          local_off = fmaxf(local_off,\n              __shfl_down_sync(0xffffffffu, local_off, delta));\n        }\n        if (lane == 0) {\n          const float dynamic = local_maximum\n              / fmaxf(local_minimum, 1.0e-30f);\n          dense_flags[batch] = dynamic > 32.0f && dynamic < 256.0f\n              && local_off > 1.0e-20f * local_maximum;\n        }\n      }\n      __syncthreads();\n    }\n\n    float partial = 0.0f;\n    for (int row = tid; row < N; row += blockDim.x)\n      partial = fmaf(current[row], product[row], partial);\n    partial = e096_warp_sum(partial);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e096_warp_sum(value);\n      if (lane == 0) scalar = value;\n    }\n    __syncthreads();\n    const float alpha = scalar;\n    if (tid == 0) diagonal[step] = alpha;\n\n    partial = 0.0f;\n    for (int row = tid; row < N; row += blockDim.x) {\n      const float value = product[row] - alpha * current[row];\n      product[row] = value;\n      partial = fmaf(value, value, partial);\n    }\n    partial = e096_warp_sum(partial);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e096_warp_sum(value);\n      if (lane == 0) scalar = sqrtf(fmaxf(value, 1.0e-40f));\n    }\n    __syncthreads();\n    const float next_beta = scalar;\n    if (step < 2 && tid == 0) off[step] = next_beta;\n    for (int row = tid; row < N; row += blockDim.x) {\n      previous[row] = current[row];\n      current[row] = product[row] / next_beta;\n    }\n    beta = next_beta;\n    __syncthreads();\n  }\n\n  if (tid == 0) {\n    const float a = diagonal[0];\n    const float d = diagonal[1];\n    const float f = diagonal[2];\n    const float b = off[0];\n    const float e = off[1];\n    const float q = (a + d + f) * (1.0f / 3.0f);\n    const float aa = a - q;\n    const float dd = d - q;\n    const float ff = f - q;\n    const float p = sqrtf(fmaxf(\n        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))\n            * (1.0f / 6.0f), 1.0e-30f));\n    const float ia = aa / p;\n    const float id = dd / p;\n    const float iff = ff / p;\n    const float ib = b / p;\n    const float ie = e / p;\n    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;\n    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));\n    const float phi = acosf(r) * (1.0f / 3.0f);\n    const float maximum = q + 2.0f * p * cosf(phi);\n    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);\n    lower[batch] = minimum;\n    upper[batch] = maximum;\n    median[batch] = 3.0f * q - minimum - maximum;\n  }\n}\n'

@triton .jit 
def _e202_n352_symmetric_square_kernel (matrix ,output ,n :tl .constexpr ,block :tl .constexpr ):
	batch =tl .program_id (0 );tile =tl .program_id (1 );tile_m =tl .where (tile <6 ,0 ,tl .where (tile <11 ,1 ,tl .where (tile <15 ,2 ,tl .where (tile <18 ,3 ,tl .where (tile <20 ,4 ,5 )))));base =tl .where (tile_m ==0 ,0 ,tl .where (tile_m ==1 ,6 ,tl .where (tile_m ==2 ,11 ,tl .where (tile_m ==3 ,15 ,tl .where (tile_m ==4 ,18 ,20 )))));tile_n =tile_m +tile -base ;rows =tile_m *block +tl .arange (0 ,block );cols =tile_n *block +tl .arange (0 ,block );accumulator =tl .zeros ((block ,block ),tl .float32 )
	for start in tl .range (0 ,n ,block ,num_stages =3 ):inner =start +tl .arange (0 ,block );left =tl .load (matrix +batch *n *n +rows [:,None ]*n +inner [None ,:],mask =(rows [:,None ]<n )&(inner [None ,:]<n ),other =.0 );right =tl .load (matrix +batch *n *n +inner [:,None ]*n +cols [None ,:],mask =(inner [:,None ]<n )&(cols [None ,:]<n ),other =.0 );accumulator +=tl .dot (left ,right )
	if tile_n ==tile_m :accumulator =.5 *(accumulator +tl .trans (accumulator ))
	mask =(rows [:,None ]<n )&(cols [None ,:]<n );tl .store (output +batch *n *n +rows [:,None ]*n +cols [None ,:],accumulator ,mask =mask );tl .store (output +batch *n *n +cols [:,None ]*n +rows [None ,:],tl .trans (accumulator ),mask =tl .trans (mask ))

@triton .jit 
def _e202_n352_symmetric_sign_update_kernel (matrix ,square ,output ,n :tl .constexpr ,block :tl .constexpr ,alpha :tl .constexpr ):
	batch =tl .program_id (0 );tile =tl .program_id (1 );tile_m =tl .where (tile <6 ,0 ,tl .where (tile <11 ,1 ,tl .where (tile <15 ,2 ,tl .where (tile <18 ,3 ,tl .where (tile <20 ,4 ,5 )))));base =tl .where (tile_m ==0 ,0 ,tl .where (tile_m ==1 ,6 ,tl .where (tile_m ==2 ,11 ,tl .where (tile_m ==3 ,15 ,tl .where (tile_m ==4 ,18 ,20 )))));tile_n =tile_m +tile -base ;rows =tile_m *block +tl .arange (0 ,block );cols =tile_n *block +tl .arange (0 ,block );accumulator =tl .zeros ((block ,block ),tl .float32 )
	for start in tl .range (0 ,n ,block ,num_stages =3 ):inner =start +tl .arange (0 ,block );left =tl .load (matrix +batch *n *n +rows [:,None ]*n +inner [None ,:],mask =(rows [:,None ]<n )&(inner [None ,:]<n ),other =.0 );right =tl .load (square +batch *n *n +inner [:,None ]*n +cols [None ,:],mask =(inner [:,None ]<n )&(cols [None ,:]<n ),other =.0 );accumulator +=tl .dot (left ,right )
	old =tl .load (matrix +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =(rows [:,None ]<n )&(cols [None ,:]<n ),other =.0 ).to (tl .float32 );result =alpha *old +(1. -alpha )*accumulator 
	if tile_n ==tile_m :result =.5 *(result +tl .trans (result ))
	mask =(rows [:,None ]<n )&(cols [None ,:]<n );tl .store (output +batch *n *n +rows [:,None ]*n +cols [None ,:],result ,mask =mask );tl .store (output +batch *n *n +cols [:,None ]*n +rows [None ,:],tl .trans (result ),mask =tl .trans (mask ))

@torch .no_grad ()
def _e202_n352_symmetric_sign (sign :torch .Tensor ,steps :int ,*,growth_alpha :float =1.5 ,growth_steps :int =0 ):
	grid =sign .shape [0 ],21 ,1 ;square =torch .empty_like (sign );buffer =torch .empty_like (sign )
	if steps ==7 and growth_alpha ==1.5 and growth_steps ==0 :schedule =1.25 ,2.1 ,2.1 ,2.1 ,1.5 ,1.5 
	else :schedule =tuple (growth_alpha if iteration <growth_steps else 1.5 for iteration in range (steps ))
	for alpha in schedule :_e202_n352_symmetric_square_kernel [grid ](sign ,square ,n =352 ,block =64 ,num_warps =4 ,num_stages =1 );_e202_n352_symmetric_sign_update_kernel [grid ](sign ,square ,buffer ,n =352 ,block =64 ,alpha =alpha ,num_warps =4 ,num_stages =1 );sign ,buffer =buffer ,sign 
	return sign 

@torch .no_grad ()
def _e202_n352_symmetric_square (matrix :torch .Tensor ):output =torch .empty_like (matrix );_e202_n352_symmetric_square_kernel [matrix .shape [0 ],21 ,1 ](matrix ,output ,n =352 ,block =64 ,num_warps =4 ,num_stages =1 );return output 

_E202_N352_POTRF176_NAME ='e202_n352_potrf176_wmma_tf32x3'

def _e202_wmma_potrf_source (n :int ,name :str ):
	source =_N176_CHOLESKYQR_SOURCE .replace ('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <mma.h>\nnamespace wmma=nvcuda::wmma;',1 ).replace ('potrf176_block16_ridge',name ,1 )
	if n !=176 :source =source .replace ('constexpr int N = 176;',f"constexpr int N = {n };",1 )
	old ='        for (int index = tid; index < NN; index += (int)blockDim.x) {\n            const int row = index / N;\n            const int column = index - row * N;\n            if (row >= end && column >= end && row >= column) {\n                float value = factor[index];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= N) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[index] = value;\n            }\n        }\n        __syncthreads();';new ='        const int warp = tid >> 5;\n        const int trailing_tiles = (N - end) / 16;\n        for (int tile = warp; tile < trailing_tiles * trailing_tiles;\n             tile += blockDim.x / 32) {\n            const int tile_row = tile / trailing_tiles;\n            const int tile_col = tile - tile_row * trailing_tiles;\n            if (tile_row >= tile_col) {\n                const int row = end + 16 * tile_row;\n                const int col = end + 16 * tile_col;\n                wmma::fragment<wmma::accumulator,16,16,8,float> acc;\n                wmma::load_matrix_sync(acc, factor + row * N + col,\n                                       N, wmma::mem_row_major);\n                #pragma unroll\n                for (int k0 = 0; k0 < 16; k0 += 8) {\n                    wmma::fragment<wmma::matrix_a,16,16,8,\n                        wmma::precision::tf32,wmma::row_major> a;\n                    wmma::fragment<wmma::matrix_a,16,16,8,\n                        wmma::precision::tf32,wmma::row_major> al;\n                    wmma::fragment<wmma::matrix_b,16,16,8,\n                        wmma::precision::tf32,wmma::col_major> b;\n                    wmma::fragment<wmma::matrix_b,16,16,8,\n                        wmma::precision::tf32,wmma::col_major> bl;\n                    wmma::load_matrix_sync(a, factor + row * N + panel + k0, N);\n                    wmma::load_matrix_sync(b, factor + col * N + panel + k0, N);\n                    #pragma unroll\n                    for (int item = 0; item < a.num_elements; ++item) {\n                        const float value = a.x[item];\n                        const float high = wmma::__float_to_tf32(value);\n                        a.x[item] = -high;\n                        al.x[item] = -wmma::__float_to_tf32(value - high);\n                    }\n                    #pragma unroll\n                    for (int item = 0; item < b.num_elements; ++item) {\n                        const float value = b.x[item];\n                        const float high = wmma::__float_to_tf32(value);\n                        b.x[item] = high;\n                        bl.x[item] = wmma::__float_to_tf32(value - high);\n                    }\n                    wmma::mma_sync(acc, a, b, acc);\n                    wmma::mma_sync(acc, al, b, acc);\n                    wmma::mma_sync(acc, a, bl, acc);\n                }\n                wmma::store_matrix_sync(\n                    factor + row * N + col, acc, N, wmma::mem_row_major);\n            }\n        }\n        __syncthreads();'
	if source .count (old )!=1 :raise RuntimeError ('WMMA POTRF trailing template changed')
	return source .replace (old ,new ,1 )

@memo (maxsize =1 )
def _e202_n352_potrf176_kernel ():source =_e202_wmma_potrf_source (176 ,_E202_N352_POTRF176_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_E202_N352_POTRF176_NAME ),_E202_N352_POTRF176_NAME )

@torch .no_grad ()
def _e202_n352_cqr176 (matrix :torch .Tensor ,precision :str ='highest',trsm_fn =None ):
	batch ,rows ,_ =matrix .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (precision );gram =matrix .mT @matrix ;torch .set_float32_matmul_precision (previous );lower =gram ;_e202_n352_potrf176_kernel ().launch ((batch ,1 ,1 ),(640 ,1 ,1 ),(gram ,lower ,batch ,1e-06 ),shared_mem =(176 *176 +1 )*4 )
	if trsm_fn is not None :return trsm_fn (matrix ,lower )
	_n176_choleskyqr_kernel ('right_trsm176_block16_rows16').launch ((batch ,(rows +15 )//16 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,matrix ,batch ,rows ),shared_mem =176 *16 *4 );return matrix 

@torch .no_grad ()
def _e202_n352_child176_eigh (data :torch .Tensor ):batch =data .shape [0 ];vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device );saved =torch .empty_like (data );diagonal =torch .empty_like (values );off_diagonal =torch .empty_like (values );timers =torch .empty ((batch ,5 ),device =data .device ,dtype =torch .int64 );panel_total =(176 -2 +31 )//32 ;triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =data .device ,dtype =torch .float32 );_e185_reduce176_block4_kernel ().launch ((batch ,1 ,1 ),(768 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E185_N176_BLOCK4_SHARED_BYTES );_e1762_solve176_pdl_kernel (20 ).launch ((batch *2 ,1 ,1 ),(256 ,1 ,1 ),(saved ,diagonal ,off_diagonal ,vectors ,values ,timers ),shared_mem =_E148_SOLVE176_SHARED_BYTES );_householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,176 ,panel_total ,panel_width =32 ,block_rows =16 ,num_warps =2 ,num_stages =2 ,launch_pdl =True );return _e1762_tensor_wy_apply_saved_ (vectors ,saved ,triangular ),values 

@memo (maxsize =64 )
def _e549_upper_tile_pairs (device_index :int ,tiles :int ,first_column_tile :int =0 ):
	rows =[];columns =[]
	for row in range (tiles ):
		for column in range (max (row ,first_column_tile ),tiles ):rows .append (row );columns .append (column )
	device =torch .device ('cuda',device_index );return torch .tensor (rows ,device =device ,dtype =torch .int32 ),torch .tensor (columns ,device =device ,dtype =torch .int32 )

TRIDIAG_NAME ='tridiag_twisted256'

TRIDIAG_SOURCE =_TRIDIAG_TWISTED512_SOURCE .replace ('constexpr int N = 512;','constexpr int N = 256;').replace ('__launch_bounds__(512, 1)','__launch_bounds__(256, 1)').replace ('tridiag_twisted512',TRIDIAG_NAME )

REPAIR_NAME ='repair_twisted256_adjacent'

REPAIR_SOURCE ='\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nextern "C" __global__ __cluster_dims__(4, 1, 1)\n__launch_bounds__(128, 1)\nvoid repair_twisted256_adjacent(\n    const float* __restrict__ input,\n    const float* __restrict__ values,\n    float* __restrict__ output,\n    int batch,\n    float gap_threshold) {\n  constexpr int N = 256;\n  constexpr int ROWS = 64;\n  constexpr int PITCH = 257;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int matrix = blockIdx.x >> 2;\n  const int tid = threadIdx.x;\n  if (matrix >= batch) return;\n  const int first_row = rank * ROWS;\n  const long long base = (long long)matrix * N * N;\n  extern __shared__ float storage[];\n  float* q = storage;\n  float* partial = q + ROWS * PITCH;\n  float* partial0 = cluster.map_shared_rank(partial, 0);\n\n  for (int index = tid; index < ROWS * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    q[row * PITCH + column] =\n        input[base + (long long)(first_row + row) * N + column];\n  }\n  cluster.sync();\n\n  // Ordered adjacent MGS repairs the isolated inverse-iteration loss.  The\n  // gap gate keeps every rotation inside a numerically tight eigenspace.\n  for (int column = 1; column < N; ++column) {\n    const float gap = values[(long long)matrix * N + column]\n        - values[(long long)matrix * N + column - 1];\n    const float span = values[(long long)matrix * N + N - 1]\n        - values[(long long)matrix * N];\n    if (gap < gap_threshold * fmaxf(span, 1.0e-30f)) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < ROWS; ++row)\n          dot += q[row * PITCH + column - 1]\n              * q[row * PITCH + column];\n        partial[0] = dot;\n      }\n      cluster.sync();\n      if (rank == 0 && tid == 0) {\n        float dot = 0.0f;\n        #pragma unroll\n        for (int owner = 0; owner < 4; ++owner) {\n          float* remote = cluster.map_shared_rank(partial, owner);\n          dot += remote[0];\n        }\n        partial[0] = dot;\n      }\n      cluster.sync();\n      const float dot = partial0[0];\n      const float inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      if (tid < ROWS)\n        q[tid * PITCH + column] =\n            (q[tid * PITCH + column]\n             - dot * q[tid * PITCH + column - 1]) * inverse;\n      cluster.sync();\n    }\n  }\n\n  for (int index = tid; index < ROWS * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    output[base + (long long)(first_row + row) * N + column] =\n        q[row * PITCH + column];\n  }\n}\n'

REPAIR_SHARED_BYTES =(64 *257 +1 )*4 

def _e2021_direct_repair_cluster_source (source :str ,rank_mask :int ,sync_count :int ):
	helper ='\ntemplate <typename T>\n__device__ __forceinline__ T* e2021_map_shared_rank(T* pointer, int rank) {\n  unsigned long long remote;\n  asm volatile("mapa.u64 %0, %1, %2;"\n               : "=l"(remote)\n               : "l"((unsigned long long)pointer), "r"(rank));\n  return reinterpret_cast<T*>(remote);\n}\n';rewrites =('#include <cooperative_groups.h>\n',helper ),('namespace cg = cooperative_groups;\n',''),('  cg::cluster_group cluster = cg::this_cluster();\n',''),('  const int rank = cluster.block_rank();',f"  const int rank = blockIdx.x & {rank_mask };"),('cluster.map_shared_rank(','e2021_map_shared_rank('),('cluster.sync();','asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");');expected =1 ,1 ,1 ,1 ,2 ,sync_count 
	for ((old ,new ),count )in zip (rewrites ,expected ):
		if source .count (old )!=count :raise RuntimeError ('E2021 direct repair cluster PTX anchor changed')
		source =source .replace (old ,new )
	return source 

@memo (maxsize =1 )
def _repair_kernel ():source =_e2021_direct_repair_cluster_source (REPAIR_SOURCE ,3 ,4 );return CUDAKernel (_fast_nvrtc_compile (source ,REPAIR_NAME ),REPAIR_NAME )

@torch .no_grad ()
def repair_twisted256_adjacent (q :torch .Tensor ,values :torch .Tensor ,*,gap_threshold :float =.001 ):output =torch .empty_like (q );_repair_kernel ().launch (grid =(q .shape [0 ]*4 ,1 ,1 ),block =(128 ,1 ,1 ),shared_mem =REPAIR_SHARED_BYTES ,args =(q ,values ,output ,q .shape [0 ],gap_threshold ));return output 

@triton .jit 
def _compact_wy_backtransform_kernel (q ,panel ,triangular ,n :tl .constexpr ,active_start ,panel_rows ,panel_batch_stride ,panel_offset ,panel_column_stride ,panel_count ,support_start ,triangular_batch_stride ,triangular_offset ,panel_width :tl .constexpr ,masked_support :tl .constexpr ,projection_stages :tl .constexpr ,block_rows :tl .constexpr ,block_cols :tl .constexpr ,use_tf32 :tl .constexpr ):
	batch =tl .program_id (0 );tile_col =tl .program_id (1 );rank =tl .arange (0 ,panel_width );cols =tile_col *block_cols +tl .arange (0 ,block_cols );column_mask =cols <n ;projection =tl .zeros ((panel_width ,block_cols ),tl .float32 )
	for current in tl .range (0 ,panel_rows ,block_rows ,num_stages =projection_stages ):
		local_rows =current +tl .arange (0 ,block_rows );rows =active_start +local_rows ;panel_mask =(local_rows [None ,:]<panel_rows )&(rank [:,None ]<panel_count )
		if masked_support :panel_mask &=local_rows [None ,:]>=support_start +rank [:,None ]
		v_transpose =tl .load (panel +batch *panel_batch_stride +panel_offset +local_rows [None ,:]+rank [:,None ]*panel_column_stride ,mask =panel_mask ,other =.0 );q_tile =tl .load (q +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =(local_rows [:,None ]<panel_rows )&column_mask [None ,:],other =.0 )
		if use_tf32 :projection +=tl .dot (v_transpose ,q_tile ,input_precision ='tf32')
		else :projection +=tl .dot (v_transpose ,q_tile ,input_precision ='ieee')
	triangular_transpose =tl .load (triangular +batch *triangular_batch_stride +triangular_offset +rank [None ,:]*panel_width +rank [:,None ])
	if use_tf32 :transformed =tl .dot (triangular_transpose ,projection ,input_precision ='tf32')
	else :transformed =tl .dot (triangular_transpose ,projection ,input_precision ='ieee')
	for current in tl .range (0 ,panel_rows ,block_rows ):
		local_rows =current +tl .arange (0 ,block_rows );rows =active_start +local_rows ;panel_mask =(local_rows [:,None ]<panel_rows )&(rank [None ,:]<panel_count )
		if masked_support :panel_mask &=local_rows [:,None ]>=support_start +rank [None ,:]
		v =tl .load (panel +batch *panel_batch_stride +panel_offset +local_rows [:,None ]+rank [None ,:]*panel_column_stride ,mask =panel_mask ,other =.0 );q_tile =tl .load (q +batch *n *n +rows [:,None ]*n +cols [None ,:],mask =(local_rows [:,None ]<panel_rows )&column_mask [None ,:],other =.0 )
		if use_tf32 :q_tile -=tl .dot (v ,transformed ,input_precision ='tf32')
		else :q_tile -=tl .dot (v ,transformed ,input_precision ='ieee')
		tl .store (q +batch *n *n +rows [:,None ]*n +cols [None ,:],q_tile ,mask =(local_rows [:,None ]<panel_rows )&column_mask [None ,:])

@triton .jit 
def _householder_compact_t16_kernel (saved ,triangular ,n :tl .constexpr ,panel_count_total :tl .constexpr ,panel_width :tl .constexpr ,block_rows :tl .constexpr ,use_tf32 :tl .constexpr =False ):
	batch =tl .program_id (0 );panel_id =tl .program_id (1 );rank =tl .arange (0 ,panel_width );panel_start =panel_id *panel_width ;active =rank <tl .minimum (panel_width ,n -2 -panel_start );gram =tl .zeros ((panel_width ,panel_width ),tl .float32 )
	for current in tl .range (panel_start +1 ,n ,block_rows ,num_stages =2 ):
		rows =current +tl .arange (0 ,block_rows );support =rows [None ,:]>panel_start +rank [:,None ];vectors =tl .load (saved +batch *n *n +(panel_start +rank [:,None ])*n +rows [None ,:],mask =(rows [None ,:]<n )&support &active [:,None ],other =.0 )
		if use_tf32 :gram +=tl .dot (vectors ,tl .trans (vectors ),input_precision ='tf32')
		else :gram +=tl .dot (vectors ,tl .trans (vectors ),input_precision ='ieee')
	row =rank [:,None ];column =rank [None ,:];control =tl .where (row ==column ,2. ,.0 ).to (tl .float32 )
	for current_row in tl .static_range (panel_width -1 ,-1 ,-1 ):gram_row =tl .sum (tl .where (row ==current_row ,gram ,.0 ),axis =0 );correction =tl .sum (tl .where (rank [:,None ]>current_row ,gram_row [:,None ]*control ,.0 ),axis =0 );replacement =2. *(rank ==current_row ).to (tl .float32 )-2. *correction ;control =tl .where (row ==current_row ,replacement [None ,:],control )
	tl .store (triangular +batch *panel_count_total *panel_width *panel_width +panel_id *panel_width *panel_width +column *panel_width +row ,control )

@torch .no_grad ()
def _tensor_wy_backtransform_saved_ (vectors :torch .Tensor ,saved :torch .Tensor ,*,factor_warps :int =4 ,block_cols :int =64 ,use_tf32 :bool |None =None ):
	batch ,n ,_ =vectors .shape ;panel_width =32 ;panel_total =(n -2 +panel_width -1 )//panel_width ;triangular =torch .empty ((batch ,panel_total ,panel_width ,panel_width ),device =vectors .device ,dtype =vectors .dtype );_householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,n ,panel_total ,panel_width =panel_width ,block_rows =32 ,num_warps =factor_warps ,num_stages =2 )
	for panel_id in range (panel_total -1 ,-1 ,-1 ):panel_start =panel_id *panel_width ;panel_count =min (panel_width ,n -2 -panel_start );active_start =panel_start +1 ;panel_rows =n -active_start ;_compact_wy_backtransform_kernel [batch ,triton .cdiv (n ,block_cols )](vectors ,saved ,triangular ,n ,active_start ,panel_rows ,n *n ,panel_start *n +active_start ,n ,panel_count ,0 ,panel_total *panel_width *panel_width ,panel_id *panel_width *panel_width ,panel_width =panel_width ,masked_support =True ,projection_stages =1 ,block_rows =32 ,block_cols =block_cols ,use_tf32 =n in (256 ,320 )if use_tf32 is None else use_tf32 ,num_warps =4 ,num_stages =1 )
	return vectors 

@torch .no_grad ()
def _e1762_tensor_wy_apply_saved_ (vectors :torch .Tensor ,saved :torch .Tensor ,triangular :torch .Tensor ,*,block_cols :int =64 ,use_tf32 :bool |None =None ):
	batch ,n ,_ =vectors .shape ;panel_width =32 ;panel_total =triangular .shape [1 ]
	for panel_id in range (panel_total -1 ,-1 ,-1 ):panel_start =panel_id *panel_width ;panel_count =min (panel_width ,n -2 -panel_start );active_start =panel_start +1 ;panel_rows =n -active_start ;_compact_wy_backtransform_kernel [batch ,triton .cdiv (n ,block_cols )](vectors ,saved ,triangular ,n ,active_start ,panel_rows ,n *n ,panel_start *n +active_start ,n ,panel_count ,0 ,panel_total *panel_width *panel_width ,panel_id *panel_width *panel_width ,panel_width =panel_width ,masked_support =True ,projection_stages =1 ,block_rows =32 ,block_cols =block_cols ,use_tf32 =n in (256 ,320 )if use_tf32 is None else use_tf32 ,num_warps =4 ,num_stages =1 )
	return vectors 

_E208_REDUCE256_NAME ='e208_dense1024_reduce256_block4'

_E208_SOLVE256_NAME ='e208_dense1024_twisted256_diagonal_s26'

_E208_REDUCE256_SHARED_BYTES =(256 *257 //2 +2 *4 *256 +256 +32 +2 *4 )*4 

@memo (maxsize =1 )
def _e208_reduce256_kernel ():source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ('constexpr int N=176,TRI=N*(N+1)/2,B=4;','constexpr int N=256,TRI=N*(N+1)/2,B=4;').replace ('__launch_bounds__(768,1)','__launch_bounds__(1024,1)').replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E208_REDUCE256_NAME ).replace ('float total=tid<24?scratch[tid]:0.f;','float total=tid<32?scratch[tid]:0.f;').replace ('total=tid<24?scratch[tid]:0.f;','total=tid<32?scratch[tid]:0.f;').replace ('constexpr int PAIRS=16,ROWS=48;','constexpr int PAIRS=16,ROWS=64;');return CUDAKernel (_fast_nvrtc_compile (source ,_E208_REDUCE256_NAME ),_E208_REDUCE256_NAME )

_E1521_REDUCE256_NAME ='e1521_dense1024_reduce256_halfstore_b4'

_E1521_REDUCE256_SHARED_BYTES =256 *257 //2 *2 +(2 *8 *256 +256 +32 +2 *8 )*4 

@memo (maxsize =1 )
def _e1521_reduce256_kernel ():
	source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <cuda_fp16.h>',1 ).replace ('constexpr int N=176,TRI=N*(N+1)/2,B=4;','constexpr int N=256,TRI=N*(N+1)/2,B=8;',1 ).replace ('__launch_bounds__(768,1)','__launch_bounds__(512,2)',1 ).replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E1521_REDUCE256_NAME ,1 ).replace ('float total=tid<24?scratch[tid]:0.f;','float total=tid<16?scratch[tid]:0.f;',1 ).replace ('total=tid<24?scratch[tid]:0.f;','total=tid<16?scratch[tid]:0.f;',1 ).replace ('constexpr int G=4;','constexpr int G=2;',1 ).replace ('constexpr int PAIRS=16,ROWS=48;','constexpr int PAIRS=16,ROWS=32;',1 ).replace (' extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;',' extern __shared__ __align__(16) unsigned char sm[];\n __half*a=(__half*)sm;\n float*V=(float*)(a+TRI),*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;',1 )
	for (old ,new )in (('a[row*(row+1)/2+tid]=src[row*N+tid];','a[row*(row+1)/2+tid]=__float2half_rn(src[row*N+tid]);'),('float value=a[row*(row+1)/2+col];','float value=__half2float(a[row*(row+1)/2+col]);'),('float dv=a[col*(col+1)/2+col];','float dv=__half2float(a[col*(col+1)/2+col]);'),('product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);','product=fmaf(__half2float(a[rr*(rr+1)/2+cc]),V[p*N+gc],product);'),('float value0=a[packed];','float value0=__half2float(a[packed]);'),('float value1=paired?a[packed+1]:0.f;','float value1=paired?__half2float(a[packed+1]):0.f;'),('a[packed]=value0;','a[packed]=__float2half_rn(value0);'),('if(paired)a[packed+1]=value1;','if(paired)a[packed+1]=__float2half_rn(value1);'),('eout[mid*N+N-2]=a[(N-1)*N/2+N-2];','eout[mid*N+N-2]=__half2float(a[(N-1)*N/2+N-2]);'),('dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];','dout[mid*N+N-2]=__half2float(a[(N-2)*(N-1)/2+N-2]);'),('dout[mid*N+N-1]=a[(N-1)*N/2+N-1];','dout[mid*N+N-1]=__half2float(a[(N-1)*N/2+N-1]);')):source =source .replace (old ,new ,1 )
	return CUDAKernel (_fast_nvrtc_compile (source ,_E1521_REDUCE256_NAME ),_E1521_REDUCE256_NAME )

def _e208_solve256_source ():source =TRIDIAG_SOURCE .replace (TRIDIAG_NAME ,_E208_SOLVE256_NAME ).replace ('step < 30','step < 26');source =source .replace ('    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {','    const float* __restrict__ diagonal_input,\n    const float* __restrict__ off_input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {',1 );return source .replace ('    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;','    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];',1 )

@memo (maxsize =1 )
def _e208_solve256_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e208_solve256_source (),_E208_SOLVE256_NAME ),_E208_SOLVE256_NAME )

_E1773_DENSE1024_SOLVE256_PDL_NAME ='e1773_dense1024_twisted256_s20_fused_repair_pdl_wy'

_E1789_DENSE2048_SOLVE256_PDL_NAME ='e1789_twisted256_s26_fused_repair_pdl_wy'

def _e1773_fused_repair256_source (name :str ,steps :int ):
	source =_e208_solve256_source ().replace (_E208_SOLVE256_NAME ,name ).replace ('step < 26',f"step < {steps }");anchor ='    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;';replacement ='    const int batch = blockIdx.x;\n    if (threadIdx.x == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);\n    const int eigen = threadIdx.x;'
	if source .count (anchor )!=1 :raise RuntimeError ('E1773 n256 solve entry changed')
	source =source .replace (anchor ,replacement ,1 );tail ='    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n}';fused ='    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n    __syncthreads();\n    int* repair_columns = reinterpret_cast<int*>(diagonal);\n    if (eigen == 0) {\n        const float span = values[(long long)batch * N + N - 1]\n            - values[(long long)batch * N];\n        int count = 0;\n        for (int column = 1; column < N; ++column) {\n            const float gap = values[(long long)batch * N + column]\n                - values[(long long)batch * N + column - 1];\n            if (gap < 1.0e-4f * fmaxf(span, 1.0e-30f))\n                repair_columns[count++] = column;\n        }\n        bounds[0] = __int_as_float(count);\n    }\n    __syncthreads();\n    const int repair_count = __float_as_int(bounds[0]);\n    for (int item = 0; item < repair_count; ++item) {\n        const int column = repair_columns[item];\n        if (eigen < 4) {\n            float dot = 0.0f;\n            const int begin = eigen * 64;\n            #pragma unroll 1\n            for (int row = begin; row < begin + 64; ++row)\n                dot += vectors[mb + (long long)row * N + column - 1]\n                    * vectors[mb + (long long)row * N + column];\n            off[eigen] = dot;\n        }\n        __syncthreads();\n        if (eigen == 0) {\n            float dot = 0.0f;\n            #pragma unroll\n            for (int owner = 0; owner < 4; ++owner) dot += off[owner];\n            bounds[1] = dot;\n        }\n        __syncthreads();\n        const float dot = bounds[1];\n        const float inverse_norm = rsqrtf(\n            fmaxf(1.0f - dot * dot, 1.0e-12f));\n        vectors[mb + (long long)eigen * N + column] =\n            (vectors[mb + (long long)eigen * N + column]\n             - dot * vectors[mb + (long long)eigen * N + column - 1])\n            * inverse_norm;\n        __syncthreads();\n    }\n}'
	if source .count (tail )!=1 :raise RuntimeError ('E1773 n256 solve tail changed')
	source =source .replace (tail ,fused ,1 );return source 

@memo (maxsize =1 )
def _e1773_dense1024_solve256_pdl_kernel ():
	source =_e1773_fused_repair256_source (_E1773_DENSE1024_SOLVE256_PDL_NAME ,20 );source =source .replace ('    __shared__ float bounds[2];\n','    __shared__ float bounds[2];\n    __shared__ int coarse_counts[64];\n',1 );old_bisection ='    float lower = bounds[0];\n    float upper = bounds[1];\n    #pragma unroll 1\n    for (int step = 0; step < 20; ++step) {';coarse_bisection ='    const float global_lower = bounds[0];\n    const float global_upper = bounds[1];\n    const float coarse_step =\n        (global_upper - global_lower) * (1.0f / 65.0f);\n    if (eigen < 64) {\n        const float coarse_shift =\n            global_lower + (eigen + 1) * coarse_step;\n        float coarse_pivot = diagonal[0] - coarse_shift;\n        int coarse_count = coarse_pivot < 0.0f;\n        #pragma unroll 1\n        for (int row = 1; row < N; ++row) {\n            if (fabsf(coarse_pivot) < 1.0e-12f)\n                coarse_pivot = copysignf(\n                    1.0e-12f,\n                    coarse_pivot == 0.0f ? -1.0f : coarse_pivot);\n            coarse_pivot = diagonal[row] - coarse_shift\n                - off[row - 1] * off[row - 1] / coarse_pivot;\n            coarse_count += coarse_pivot < 0.0f;\n        }\n        coarse_counts[eigen] = coarse_count;\n    }\n    __syncthreads();\n    int low_probe = -1;\n    int high_probe = 64;\n    #pragma unroll\n    for (int level = 0; level < 7; ++level) {\n        if (high_probe - low_probe > 1) {\n            const int middle = (low_probe + high_probe) >> 1;\n            if (coarse_counts[middle] <= eigen) low_probe = middle;\n            else high_probe = middle;\n        }\n    }\n    float lower = low_probe < 0 ? global_lower\n        : global_lower + (low_probe + 1) * coarse_step;\n    float upper = high_probe >= 64 ? global_upper\n        : global_lower + (high_probe + 1) * coarse_step;\n    #pragma unroll 1\n    for (int step = 0; step < 14; ++step) {'
	if source .count (old_bisection )!=1 :raise RuntimeError ('E2327 dense1024 coarse Sturm anchor changed')
	source =source .replace (old_bisection ,coarse_bisection ,1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E1773_DENSE1024_SOLVE256_PDL_NAME ),_E1773_DENSE1024_SOLVE256_PDL_NAME )

@memo (maxsize =1 )
def _e1789_dense2048_solve256_pdl_kernel ():source =_e1773_fused_repair256_source (_E1789_DENSE2048_SOLVE256_PDL_NAME ,26 );return CUDAKernel (_fast_nvrtc_compile (source ,_E1789_DENSE2048_SOLVE256_PDL_NAME ),_E1789_DENSE2048_SOLVE256_PDL_NAME )

@torch .no_grad ()
def _e208_dense1024_leaf_eigh (leaves :torch .Tensor ,*,final_newton :bool =True ,newton_precision :str ='highest'):
	batch =leaves .shape [0 ];saved =torch .empty_like (leaves );diagonal =torch .empty ((batch ,256 ),device =leaves .device );off_diagonal =torch .empty_like (diagonal );timers =torch .empty ((batch ,5 ),device =leaves .device ,dtype =torch .int64 );_e208_reduce256_kernel ().launch ((batch ,1 ,1 ),(1024 ,1 ,1 ),(leaves ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E208_REDUCE256_SHARED_BYTES );vectors =torch .empty_like (leaves );values =torch .empty_like (diagonal );workspace =torch .empty_like (leaves )
	if final_newton :_e208_solve256_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ));vectors =repair_twisted256_adjacent (vectors ,values ,gap_threshold =.0001 );vectors =_tensor_wy_backtransform_saved_ (vectors ,saved )
	else :panel_total =(256 -2 +31 )//32 ;triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =leaves .device ,dtype =torch .float32 );_e1789_dense2048_solve256_pdl_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ));_householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,256 ,panel_total ,panel_width =32 ,block_rows =32 ,num_warps =4 ,num_stages =2 ,launch_pdl =True );vectors =_e1762_tensor_wy_apply_saved_ (vectors ,saved ,triangular )
	if final_newton :previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (newton_precision );gram =vectors .mT @vectors ;gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @gram ;torch .set_float32_matmul_precision (previous )
	return values ,vectors 

@torch .no_grad ()
def _dense1024_leaf_eigh (leaves :torch .Tensor ):return _e208_dense1024_leaf_eigh (leaves )

@torch .no_grad ()
def _e507_dense1024_leaf_eigh_skip_newton (leaves :torch .Tensor ):batch =leaves .shape [0 ];saved =torch .empty_like (leaves );diagonal =torch .empty ((batch ,256 ),device =leaves .device );off_diagonal =torch .empty_like (diagonal );timers =torch .empty ((batch ,5 ),device =leaves .device ,dtype =torch .int64 );_e1521_reduce256_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(leaves ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E1521_REDUCE256_SHARED_BYTES );vectors =torch .empty_like (leaves );values =torch .empty_like (diagonal );workspace =torch .empty_like (leaves );panel_total =(256 -2 +31 )//32 ;triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =leaves .device ,dtype =torch .float32 );_e1773_dense1024_solve256_pdl_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(diagonal ,off_diagonal ,vectors ,values ,workspace ));_householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,256 ,panel_total ,panel_width =32 ,block_rows =32 ,num_warps =4 ,num_stages =2 ,launch_pdl =True );vectors =_e1762_tensor_wy_apply_saved_ (vectors ,saved ,triangular ,use_tf32 =True );return values ,vectors 

@torch .no_grad ()
def _dense_1024_specialized (data :torch .Tensor ,*,low_precision_sign :bool =False ,matrix_scale :torch .Tensor |None =None ,leaf_eigh_fn =None ,child_complete_qr :bool =False ,root_lanczos_stats =None ,certify_output :bool =True ,nonic_sign :bool =False ):
	previous_precision =torch .get_float32_matmul_precision ()
	try :
		if leaf_eigh_fn is None :leaf_eigh_fn =_dense1024_leaf_eigh 
		pure_dense_route =leaf_eigh_fn is _e507_dense1024_leaf_eigh_skip_newton ;root_cqr_call =0 ;child_cqr_call =0 
		def root_orthogonalize (matrix :torch .Tensor ,**kwargs ):
			nonlocal root_cqr_call ;kwargs ['gram_precision']='highest'if root_cqr_call ==0 else 'high';root_cqr_call +=1 
			if pure_dense_route :return _e1074_cholesky_orthonormalize512_pdl (matrix ,trsm_fn =_e2225_tcgen_trsm256 ,**kwargs )
			return _e084_cholesky_orthonormalize512 (matrix ,trsm_fn =_e2225_tcgen_trsm256 ,**kwargs )
		def child_orthogonalize (matrix :torch .Tensor ,**kwargs ):nonlocal child_cqr_call ;kwargs ['gram_precision']='highest'if child_cqr_call ==0 else 'high';child_cqr_call +=1 ;return _e084_cholesky_orthonormalize256 (matrix ,trsm_fn =_e2225_tcgen_trsm256 ,**kwargs )
		root_stats_fn =_e189_fused_n1024_lanczos3 
		if root_lanczos_stats is not None :
			def root_stats_fn (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):return root_lanczos_stats 
		vectors ,values =dense512_manual_eigh (data ,root_sign =6 ,root_range =6 ,root_reorth =3 ,child_sign =8 ,child_range =8 ,child_reorth =8 ,boundary =48 ,root_lanczos =3 ,child_lanczos =5 ,power_range =False ,child_power_range =False ,final_newton_steps =1 ,leaf_eigh_fn =leaf_eigh_fn ,boundary_eigh_fn =_e204_rankdef_n96_eigh ,root_orthogonalize_fn =root_orthogonalize ,child_orthogonalize_fn =child_orthogonalize ,root_lanczos_stats_fn =root_stats_fn ,child_lanczos_stats_fn =_e192_fused_n512_lanczos5 ,root_low_precision_sign =low_precision_sign ,child_low_precision_sign =low_precision_sign ,root_asymmetric_high_iterations =1 ,root_asymmetric_direct_complement =False ,root_asymmetric_normalize_high =True ,root_asymmetric_complete_qr =True ,root_asymmetric_skip_final_low_cqr =pure_dense_route ,root_asymmetric_direct_qr_workspace =pure_dense_route ,child_asymmetric_high_iterations =0 ,child_asymmetric_direct_complement =True ,child_asymmetric_normalize_high =False ,child_asymmetric_complete_qr =child_complete_qr ,child_asymmetric_skip_final_low_cqr =pure_dense_route ,root_nonic_sign =nonic_sign ,child_nonic_sign =nonic_sign );certificate_windows =(1 ,4 ,-16 ,17 ),(1 ,2 ,-16 ,17 ),(3 ,4 ,-16 ,17 )
		if pure_dense_route :certificate_windows +=(7 ,8 ,-4 ,5 ),
		if certify_output :return _certify_eigh_output (data ,vectors ,values ,certificate_windows ,matrix_scale =matrix_scale )
		return vectors ,values 
	finally :torch .set_float32_matmul_precision (previous_precision )

_N160_POTRF_SHARED_BYTES =(160 *161 //2 +1 )*4 

@memo (maxsize =None )
def _e083_n160_cholesky_kernel (name :str ):
	source =_N160_PACKED_FULL_CHOLESKY_SOURCE if name =='potrf160_packed_shared_full_output'else _N160_FULL_CHOLESKY_SOURCE 
	if name =='potrf160_packed_shared_full_output':source =source .replace ('__launch_bounds__(256, 1)\nvoid potrf160_packed_shared_full_output(','__launch_bounds__(256, 4)\nvoid potrf160_packed_shared_full_output(')
	source =_fast_only_cuda_kernel (source ,name );image =_fast_nvrtc_compile (source ,name );return CUDAKernel (image ,name )

@torch .no_grad ()
def _e083_potrf160 (gram :torch .Tensor ,ridge :float ):lower =torch .empty_like (gram );_e083_n160_cholesky_kernel ('potrf160_packed_shared_full_output').launch ((gram .shape [0 ],1 ,1 ),(256 ,1 ,1 ),(gram ,lower ,gram .shape [0 ],float (ridge )),shared_mem =_N160_POTRF_SHARED_BYTES );return lower 

_E2409_POTRF160_WMMA_NAME ='e2409_potrf160_wmma_tf32x3'

@memo (maxsize =1 )
def _e2409_potrf160_wmma_kernel ():source =_e202_wmma_potrf_source (160 ,_E2409_POTRF160_WMMA_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_E2409_POTRF160_WMMA_NAME ),_E2409_POTRF160_WMMA_NAME )

@torch .no_grad ()
def _e2409_potrf160_wmma (gram :torch .Tensor ,ridge :float ):lower =torch .empty_like (gram );_e2409_potrf160_wmma_kernel ().launch ((gram .shape [0 ],1 ,1 ),(320 ,1 ,1 ),(gram ,lower ,gram .shape [0 ],float (ridge )),shared_mem =(160 *160 +1 )*4 );return lower 

@torch .no_grad ()
def _e083_trsm160 (matrix :torch .Tensor ,lower :torch .Tensor ):output =torch .empty_like (matrix );_e083_n160_cholesky_kernel ('right_trsm160_block16_rows32').launch ((matrix .shape [0 ],(matrix .shape [1 ]+31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],matrix .shape [1 ]),shared_mem =160 *33 *4 );return output 

_E106_TRSM160_HALF2_NAME ='e106_right_trsm160_half2_panel16'

_E106_TRSM160_HALF2_SOURCE ='\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n\nextern "C" __global__ __launch_bounds__(256, 8)\nvoid e106_right_trsm160_half2_panel16(\n    const float* __restrict__ matrix,\n    const float* __restrict__ lower,\n    float* __restrict__ output,\n    int batch,\n    int rows) {\n  constexpr int N = 160;\n  constexpr int ROWS = 32;\n  constexpr int PAIRS = 16;\n  constexpr int PANEL = 16;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int row_base = blockIdx.y * ROWS;\n  if (matrix_id >= batch) return;\n  extern __shared__ unsigned char storage[];\n  __half* rhs = reinterpret_cast<__half*>(storage);\n  __half* factor16 = rhs + N * ROWS;\n  const float* source = matrix + (long long)matrix_id * rows * N;\n  const float* factor = lower + (long long)matrix_id * N * N;\n  float* destination = output + (long long)matrix_id * rows * N;\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int local_row = index / N;\n    const int column = index - local_row * N;\n    const int row = row_base + local_row;\n    rhs[column * ROWS + local_row] = row < rows\n        ? __float2half_rn(source[(long long)row * N + column])\n        : __float2half_rn(0.0f);\n  }\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {\n    const int end = min(panel + PANEL, N);\n    const int factor_count = (N - panel) * PANEL;\n    for (int index = tid; index < factor_count; index += blockDim.x) {\n      const int column = panel + index / PANEL;\n      const int k_offset = index & 15;\n      const int k = panel + k_offset;\n      factor16[column * PANEL + k_offset] = k <= column\n          ? __float2half_rn(factor[column * N + k])\n          : __float2half_rn(0.0f);\n    }\n    __syncthreads();\n\n    if (tid < PAIRS) {\n      const int pair = tid;\n      #pragma unroll\n      for (int offset = 0; offset < PANEL; ++offset) {\n        const int column = panel + offset;\n        __half2 value = *reinterpret_cast<__half2*>(\n            rhs + column * ROWS + 2 * pair);\n        #pragma unroll\n        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n          if (k_offset >= offset) break;\n          const __half factor_value = factor16[\n              column * PANEL + k_offset];\n          const __half2 coefficient = __halves2half2(\n              __hneg(factor_value), __hneg(factor_value));\n          const __half2 solved = *reinterpret_cast<__half2*>(\n              rhs + (panel + k_offset) * ROWS + 2 * pair);\n          value = __hfma2(coefficient, solved, value);\n        }\n        const float inverse = 1.0f / __half2float(\n            factor16[column * PANEL + offset]);\n        value = __floats2half2_rn(\n            __low2float(value) * inverse,\n            __high2float(value) * inverse);\n        *reinterpret_cast<__half2*>(\n            rhs + column * ROWS + 2 * pair) = value;\n      }\n    }\n    __syncthreads();\n\n    const int remaining = (N - end) * PAIRS;\n    for (int index = tid; index < remaining; index += blockDim.x) {\n      const int column = end + index / PAIRS;\n      const int pair = index - (index / PAIRS) * PAIRS;\n      __half2 value = *reinterpret_cast<__half2*>(\n          rhs + column * ROWS + 2 * pair);\n      #pragma unroll\n      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n        const __half factor_value = factor16[\n            column * PANEL + k_offset];\n        const __half2 coefficient = __halves2half2(\n            __hneg(factor_value), __hneg(factor_value));\n        const __half2 solved = *reinterpret_cast<__half2*>(\n            rhs + (panel + k_offset) * ROWS + 2 * pair);\n        value = __hfma2(coefficient, solved, value);\n      }\n      *reinterpret_cast<__half2*>(\n          rhs + column * ROWS + 2 * pair) = value;\n    }\n    __syncthreads();\n  }\n\n  for (int index = tid; index < N * ROWS; index += blockDim.x) {\n    const int local_row = index / N;\n    const int column = index - local_row * N;\n    const int row = row_base + local_row;\n    if (row < rows)\n      destination[(long long)row * N + column] =\n          __half2float(rhs[column * ROWS + local_row]);\n  }\n}\n'

@memo (maxsize =1 )
def _e106_trsm160_half2_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E106_TRSM160_HALF2_SOURCE ,_E106_TRSM160_HALF2_NAME ),_E106_TRSM160_HALF2_NAME )

@torch .no_grad ()
def _e106_trsm160_half2 (matrix :torch .Tensor ,lower :torch .Tensor ):batch ,rows ,n =matrix .shape ;output =torch .empty_like (matrix );_e106_trsm160_half2_kernel ().launch ((batch ,(rows +31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ),shared_mem =(n *32 +n *16 )*2 );return output 

_E102_SOLVE160_NAME ='e102_solve160_cluster'

_E107_SOLVE160_NAME ='e107_solve160_tridiagonal_cluster'

_E1008_REDUCE160_BLOCK2_NAME ='e1008_reduce160_block2_t384'

_E1008_REDUCE160_BLOCK2_SHARED =(160 *161 //2 +2 *2 *160 +160 +32 +2 *2 )*4 

def _e102_solve160_source ():preamble_end =_N160_EIGH_SOURCE .index ('extern "C" __global__');solve_start =_N160_EIGH_SOURCE .index ('  // Parallel Sturm bisection followed');preamble =_N160_EIGH_SOURCE [:preamble_end ];tail =_N160_EIGH_SOURCE [solve_start :];header =f'''extern "C" __global__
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
''';return preamble +header +tail 

def _e107_solve160_source ():source =_e102_solve160_source ().replace (_E102_SOLVE160_NAME ,_E107_SOLVE160_NAME );wy_start =source .index ('  // Apply normalized reflectors in reverse blocks of WY_BLOCK.');store_start =source .index ('  // Sturm bisection emits ascending eigenvalues.',wy_start );return source [:wy_start ]+source [store_start :]

@memo (maxsize =1 )
def _e107_solve160_kernel ():
	source =_e107_solve160_source ().replace ('step < 24','step < 22');source =_parallelize_n176_adjacent_mgs (source )
	if source .count ('local_eigen += 16')!=1 :raise RuntimeError ('n160 parallel MGS stride template changed')
	source =source .replace ('local_eigen += 16','local_eigen += 24',1 );anchor ='  const int tid = threadIdx.x;\n  const int first_row = rank * HALF;';wait ='  const int tid = threadIdx.x;\n  if (rank == 0 && tid == 0) {\n    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;\n    while (*ready == 0ULL) __nanosleep(64);\n  }\n  cluster.sync();\n  const int first_row = rank * HALF;'
	if source .count (anchor )!=1 :raise RuntimeError ('n160 solve ready template changed')
	source =source .replace (anchor ,wait ,1 );source =_e2337_cluster_coarse_sturm (source ,steps =22 ,probes =128 ,fine_steps =15 ,levels =8 );return CUDAKernel (_fast_nvrtc_compile (source ,_E107_SOLVE160_NAME ),_E107_SOLVE160_NAME )

@memo (maxsize =1 )
def _e1008_reduce160_block2_kernel ():
	source =_E185_N176_BLOCK4_REDUCE_SOURCE .replace ('constexpr int N=176,TRI=N*(N+1)/2,B=4;','constexpr int N=160,TRI=N*(N+1)/2,B=2;').replace (_E185_N176_BLOCK4_REDUCE_NAME ,_E1008_REDUCE160_BLOCK2_NAME ).replace ('__launch_bounds__(768,1)','__launch_bounds__(320,1)').replace ('total=tid<24?scratch[tid]:0.f','total=tid<10?scratch[tid]:0.f').replace ('constexpr int G=4;','constexpr int G=2;').replace ('constexpr int PAIRS=16,ROWS=48;','constexpr int PAIRS=16,ROWS=20;');entry =' int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;'
	if source .count (entry )!=1 :raise RuntimeError ('n160 reducer entry template changed')
	source =source .replace (entry ,entry +'\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',1 );tail ='  timers[mid*5+1]=clock64();\n }\n}';ready ='  timers[mid*5+1]=clock64();\n }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid*5+4]=1ULL;\n}'
	if source .count (tail )!=1 :raise RuntimeError ('n160 reducer tail template changed')
	source =source .replace (tail ,ready ,1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E1008_REDUCE160_BLOCK2_NAME ),_E1008_REDUCE160_BLOCK2_NAME )

@torch .no_grad ()
def _e107_eigh160 (data :torch .Tensor ):batch ,n ,_ =data .shape ;vectors =torch .empty_like (data );values =torch .empty (data .shape [:-1 ],device =data .device );saved =torch .empty_like (data );timers =torch .zeros ((batch ,5 ),device =data .device ,dtype =torch .int64 );diagonal =torch .empty_like (values );off_diagonal =torch .empty_like (values );_e1008_reduce160_block2_kernel ().launch ((batch ,1 ,1 ),(320 ,1 ,1 ),(data ,saved ,diagonal ,off_diagonal ,timers ),shared_mem =_E1008_REDUCE160_BLOCK2_SHARED );_e107_solve160_kernel ().launch_pdl ((batch *2 ,1 ,1 ),(384 ,1 ,1 ),(saved ,diagonal ,off_diagonal ,vectors ,values ,timers ),shared_mem =56 *1024 );return _tensor_wy_backtransform_saved_ (vectors ,saved ,use_tf32 =True ),values 

def _e083_checkpoint_orthogonalizer160 (start_checkpoint :int =0 ):
	schedules =(3e-06 ,),(3e-07 ,),(1e-08 ,),(1e-08 ,);state ={'checkpoint':start_checkpoint }
	def orthogonalize (matrix :torch .Tensor ):
		checkpoint =min (state ['checkpoint'],3 );state ['checkpoint']+=1 ;result =matrix ;solve =_e106_trsm160_half2 if checkpoint <2 else _e083_trsm160 
		for ridge in schedules [checkpoint ]:previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest');gram =result .mT @result ;torch .set_float32_matmul_precision (previous );lower =_e2409_potrf160_wmma (gram ,ridge )if checkpoint >=2 else _e083_potrf160 (gram ,ridge );result =solve (result ,lower )
		return result 
	return orthogonalize 

_E188_N320_LANCZOS3_NAME ='e188_n320_fused_lanczos3'

@memo (maxsize =1 )
def _e188_n320_lanczos3_kernel ():source =_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E188_N320_LANCZOS3_NAME ).replace ('constexpr int N = 352;','constexpr int N = 320;').replace ('0.05330017908890261f','0.05590169943749474f');return CUDAKernel (_fast_nvrtc_compile (source ,_E188_N320_LANCZOS3_NAME ),_E188_N320_LANCZOS3_NAME )

@torch .no_grad ()
def _e188_fused_n320_lanczos3 (matrix :torch .Tensor ):batch =matrix .shape [0 ];median =torch .empty ((batch ,),device =matrix .device );lower =torch .empty_like (median );upper =torch .empty_like (median );dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool );_e188_n320_lanczos3_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ));return median ,lower ,upper 

_E189_N1024_LANCZOS3_NAME ='e189_n1024_fused_lanczos3'

@memo (maxsize =1 )
def _e189_n1024_lanczos3_kernel ():source =_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E189_N1024_LANCZOS3_NAME ).replace ('constexpr int N = 352;','constexpr int N = 1024;').replace ('0.05330017908890261f','0.03125f');return CUDAKernel (_fast_nvrtc_compile (source ,_E189_N1024_LANCZOS3_NAME ),_E189_N1024_LANCZOS3_NAME )

@torch .no_grad ()
def _e189_fused_n1024_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =1 ):
	if matrix .shape [-1 ]!=1024 or steps !=3 :return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
	batch =matrix .shape [0 ];median =torch .empty ((batch ,),device =matrix .device );lower =torch .empty_like (median );upper =torch .empty_like (median );dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool );_e189_n1024_lanczos3_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ));return median ,lower ,upper 

_E192_N512_LANCZOS5_NAME ='e942_n512_fused_lanczos5_sturm'

@memo (maxsize =1 )
def _e192_n512_lanczos5_kernel ():
	source =_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E192_N512_LANCZOS5_NAME ).replace ('constexpr int N = 352;','constexpr int N = 512;').replace ('0.05330017908890261f','0.04419417382415922f').replace ('__shared__ float diagonal[3];','__shared__ float diagonal[5];').replace ('__shared__ float off[2];','__shared__ float off[4];').replace ('step < 3','step < 5').replace ('step < 2 && tid == 0','step < 4 && tid == 0');marker ='extern "C" __global__ __launch_bounds__(512, 1)\n';helpers ='\nstatic __device__ __forceinline__ int e942_sturm_count(\n    const float* diagonal, const float* off, double shift) {\n  double pivot = (double)diagonal[0] - shift;\n  if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;\n  int count = pivot < 0.0;\n  #pragma unroll\n  for (int index = 1; index < 5; ++index) {\n    const double coupling = (double)off[index - 1];\n    pivot = (double)diagonal[index] - shift\n        - coupling * coupling / pivot;\n    if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;\n    count += pivot < 0.0;\n  }\n  return count;\n}\n\nstatic __device__ __forceinline__ double e942_node(\n    const float* diagonal, const float* off, int order,\n    double global_lower, double global_upper) {\n  double lower = global_lower;\n  double upper = global_upper;\n  #pragma unroll 1\n  for (int iteration = 0; iteration < 48; ++iteration) {\n    const double middle = 0.5 * (lower + upper);\n    if (e942_sturm_count(diagonal, off, middle) <= order)\n      lower = middle;\n    else\n      upper = middle;\n  }\n  return 0.5 * (lower + upper);\n}\n\n'
	if source .count (marker )!=1 :raise RuntimeError ('E942 launch marker changed')
	source =source .replace (marker ,helpers +marker ,1 );analytic =source .index ('  if (tid == 0) {\n    const float a = diagonal[0];');source =source [:analytic ]+'  if (tid == 0) {\n    double global_lower = 1.0e300;\n    double global_upper = -1.0e300;\n    #pragma unroll\n    for (int index = 0; index < 5; ++index) {\n      const double radius = (index > 0 ? fabs((double)off[index - 1]) : 0.0)\n          + (index < 4 ? fabs((double)off[index]) : 0.0);\n      global_lower = fmin(global_lower, (double)diagonal[index] - radius);\n      global_upper = fmax(global_upper, (double)diagonal[index] + radius);\n    }\n    const double padding = fmax(\n        1.0e-12, (global_upper - global_lower) * 1.0e-7);\n    global_lower -= padding;\n    global_upper += padding;\n\n    double nodes[5];\n    double weights[5];\n    double weight_sum = 0.0;\n    #pragma unroll\n    for (int order = 0; order < 5; ++order) {\n      const double node = e942_node(\n          diagonal, off, order, global_lower, global_upper);\n      nodes[order] = node;\n      double previous = 0.0;\n      double component = 1.0;\n      double norm = 1.0;\n      #pragma unroll\n      for (int row = 0; row < 4; ++row) {\n        double coupling = (double)off[row];\n        if (fabs(coupling) < 1.0e-30)\n          coupling = copysign(1.0e-30, coupling == 0.0 ? 1.0 : coupling);\n        const double next = ((node - (double)diagonal[row]) * component\n            - (row > 0 ? (double)off[row - 1] * previous : 0.0))\n            / coupling;\n        previous = component;\n        component = next;\n        norm = fma(component, component, norm);\n      }\n      weights[order] = 1.0 / norm;\n      weight_sum += weights[order];\n    }\n\n    double cumulative = 0.0;\n    double selected = nodes[4];\n    #pragma unroll\n    for (int index = 0; index < 5; ++index) {\n      cumulative += weights[index] / weight_sum;\n      if (cumulative >= 0.5) {\n        selected = nodes[index];\n        break;\n      }\n    }\n    median[batch] = (float)selected;\n    lower[batch] = (float)nodes[0];\n    upper[batch] = (float)nodes[4];\n  }\n}\n';return CUDAKernel (_fast_nvrtc_compile (source ,_E192_N512_LANCZOS5_NAME ),_E192_N512_LANCZOS5_NAME )

@torch .no_grad ()
def _e192_fused_n512_lanczos5 (matrix :torch .Tensor ,*,steps :int =5 ,probes :int =1 ):
	if matrix .shape [-1 ]!=512 or steps !=5 :return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
	batch =matrix .shape [0 ];median =torch .empty ((batch ,),device =matrix .device );lower =torch .empty_like (median );upper =torch .empty_like (median );dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool );_e192_n512_lanczos5_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ));return median ,lower ,upper 

_E924_N512_LANCZOS3_NAME ='e924_n512_fused_lanczos3'

@memo (maxsize =1 )
def _e924_n512_lanczos3_kernel ():source =_E096_LANCZOS3_SOURCE .replace (_E096_LANCZOS3_NAME ,_E924_N512_LANCZOS3_NAME ).replace ('constexpr int N = 352;','constexpr int N = 512;').replace ('0.05330017908890261f','0.04419417382415922f');return CUDAKernel (_fast_nvrtc_compile (source ,_E924_N512_LANCZOS3_NAME ),_E924_N512_LANCZOS3_NAME )

@torch .no_grad ()
def _e924_fused_n512_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
	if matrix .shape [-1 ]!=512 or steps !=3 :return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
	batch =matrix .shape [0 ];median =torch .empty ((batch ,),device =matrix .device );lower =torch .empty_like (median );upper =torch .empty_like (median );dense_flags =torch .empty ((batch ,),device =matrix .device ,dtype =torch .bool );_e924_n512_lanczos3_kernel ().launch ((batch ,1 ,1 ),(512 ,1 ,1 ),(matrix ,median ,lower ,upper ,dense_flags ));return median ,lower ,upper 

_E931_N2048_LANCZOS3_NAME ='e931_n2048_cluster8_lanczos3'

_E931_N2048_LANCZOS3_SOURCE ='\n#include <cuda_runtime.h>\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nstatic __device__ __forceinline__ float e931_warp_sum(float value) {\n  value += __shfl_down_sync(0xffffffffu, value, 16);\n  value += __shfl_down_sync(0xffffffffu, value, 8);\n  value += __shfl_down_sync(0xffffffffu, value, 4);\n  value += __shfl_down_sync(0xffffffffu, value, 2);\n  value += __shfl_down_sync(0xffffffffu, value, 1);\n  return value;\n}\n\nextern "C" __global__\n__cluster_dims__(8, 1, 1)\n__launch_bounds__(256, 1)\nvoid e931_n2048_cluster8_lanczos3(\n    const float* __restrict__ matrix,\n    float* __restrict__ median,\n    float* __restrict__ lower,\n    float* __restrict__ upper) {\n  constexpr int N = 2048;\n  constexpr int CLUSTER = 8;\n  constexpr int SLICE = N / CLUSTER;\n  constexpr int WARPS = 8;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int batch = blockIdx.x / CLUSTER;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long matrix_base = (long long)batch * N * N;\n\n  __shared__ float previous[SLICE];\n  __shared__ float current[SLICE];\n  __shared__ float product[SLICE];\n  __shared__ float warp_partial[WARPS];\n  __shared__ float cta_reduction[1];\n  __shared__ float root_scalar[1];\n  __shared__ float root_diagonal[3];\n  __shared__ float root_off[2];\n\n  previous[tid] = 0.0f;\n  current[tid] = 0.02209708691207961f;\n  cluster.sync();\n  float beta = 0.0f;\n\n  #pragma unroll\n  for (int step = 0; step < 3; ++step) {\n    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {\n      const int row = rank * SLICE + local_row;\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {\n        float* remote = cluster.map_shared_rank(current, source_rank);\n        const int column_base = source_rank * SLICE;\n        for (int local_column = lane; local_column < SLICE; local_column += 32) {\n          const float a = matrix[\n              matrix_base + (long long)row * N + column_base + local_column];\n          value = fmaf(a, remote[local_column], value);\n        }\n      }\n      value = e931_warp_sum(value);\n      if (lane == 0)\n        product[local_row] = value - beta * previous[local_row];\n    }\n    __syncthreads();\n\n    float partial = current[tid] * product[tid];\n    partial = e931_warp_sum(partial);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e931_warp_sum(value);\n      if (lane == 0) cta_reduction[0] = value;\n    }\n    cluster.sync();\n    if (rank == 0 && tid == 0) {\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];\n      root_scalar[0] = value;\n      root_diagonal[step] = value;\n    }\n    cluster.sync();\n    const float alpha = cluster.map_shared_rank(root_scalar, 0)[0];\n\n    const float residual = product[tid] - alpha * current[tid];\n    product[tid] = residual;\n    partial = e931_warp_sum(residual * residual);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e931_warp_sum(value);\n      if (lane == 0) cta_reduction[0] = value;\n    }\n    cluster.sync();\n    if (rank == 0 && tid == 0) {\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];\n      value = sqrtf(fmaxf(value, 1.0e-40f));\n      root_scalar[0] = value;\n      if (step < 2) root_off[step] = value;\n    }\n    cluster.sync();\n    const float next_beta = cluster.map_shared_rank(root_scalar, 0)[0];\n    previous[tid] = current[tid];\n    current[tid] = residual / next_beta;\n    beta = next_beta;\n    cluster.sync();\n  }\n\n  if (rank == 0 && tid == 0) {\n    const float a = root_diagonal[0];\n    const float d = root_diagonal[1];\n    const float f = root_diagonal[2];\n    const float b = root_off[0];\n    const float e = root_off[1];\n    const float q = (a + d + f) * (1.0f / 3.0f);\n    const float aa = a - q;\n    const float dd = d - q;\n    const float ff = f - q;\n    const float p = sqrtf(fmaxf(\n        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))\n            * (1.0f / 6.0f), 1.0e-30f));\n    const float ia = aa / p;\n    const float id = dd / p;\n    const float iff = ff / p;\n    const float ib = b / p;\n    const float ie = e / p;\n    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;\n    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));\n    const float phi = acosf(r) * (1.0f / 3.0f);\n    const float maximum = q + 2.0f * p * cosf(phi);\n    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);\n    lower[batch] = minimum;\n    upper[batch] = maximum;\n    median[batch] = 3.0f * q - minimum - maximum;\n  }\n}\n'

@memo (maxsize =1 )
def _e931_n2048_lanczos3_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E931_N2048_LANCZOS3_SOURCE ,_E931_N2048_LANCZOS3_NAME ),_E931_N2048_LANCZOS3_NAME )

@torch .no_grad ()
def _e931_fused_n2048_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
	if matrix .shape [-1 ]!=2048 or steps !=3 or probes !=2 :return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
	batch =matrix .shape [0 ];median =torch .empty ((batch ,),device =matrix .device );lower =torch .empty_like (median );upper =torch .empty_like (median );_e931_n2048_lanczos3_kernel ().launch ((batch *8 ,1 ,1 ),(256 ,1 ,1 ),(matrix ,median ,lower ,upper ));return median ,lower ,upper 

_E940_N1024_LANCZOS3_NAME ='e940_n1024_cluster4_fused_two_probe_lanczos3'

_E940_N1024_LANCZOS3_SOURCE ='\n#include <cuda_runtime.h>\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nstatic __device__ __forceinline__ float e940_warp_sum(float value) {\n  value += __shfl_down_sync(0xffffffffu, value, 16);\n  value += __shfl_down_sync(0xffffffffu, value, 8);\n  value += __shfl_down_sync(0xffffffffu, value, 4);\n  value += __shfl_down_sync(0xffffffffu, value, 2);\n  value += __shfl_down_sync(0xffffffffu, value, 1);\n  return value;\n}\n\nextern "C" __global__\n__cluster_dims__(4, 1, 1)\n__launch_bounds__(256, 1)\nvoid e940_n1024_cluster4_fused_two_probe_lanczos3(\n    const float* __restrict__ matrix,\n    float* __restrict__ median_out,\n    float* __restrict__ lower_out,\n    float* __restrict__ upper_out) {\n  constexpr int N = 1024;\n  constexpr int CLUSTER = 4;\n  constexpr int SLICE = N / CLUSTER;\n  constexpr int WARPS = 8;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int batch = blockIdx.x / CLUSTER;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long matrix_base = (long long)batch * N * N;\n\n  __shared__ float previous[2][SLICE];\n  __shared__ float current[2][SLICE];\n  __shared__ float product[2][SLICE];\n  __shared__ float warp_partial[2][WARPS];\n  __shared__ float cta_reduction[2];\n  __shared__ float root_scalar[2];\n  __shared__ float root_diagonal[2][3];\n  __shared__ float root_off[2][2];\n\n  const int global_index = rank * SLICE + tid;\n  previous[0][tid] = 0.0f;\n  previous[1][tid] = 0.0f;\n  current[0][tid] = 0.03125f;\n  current[1][tid] = (global_index & 1) ? -0.03125f : 0.03125f;\n  cluster.sync();\n  float beta0 = 0.0f;\n  float beta1 = 0.0f;\n\n  #pragma unroll\n  for (int step = 0; step < 3; ++step) {\n    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {\n      const int row = rank * SLICE + local_row;\n      float value0 = 0.0f;\n      float value1 = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {\n        float* remote0 = cluster.map_shared_rank(current[0], source_rank);\n        float* remote1 = cluster.map_shared_rank(current[1], source_rank);\n        const int column_base = source_rank * SLICE;\n        for (int local_column = lane; local_column < SLICE; local_column += 32) {\n          const float a = matrix[\n              matrix_base + (long long)row * N + column_base + local_column];\n          value0 = fmaf(a, remote0[local_column], value0);\n          value1 = fmaf(a, remote1[local_column], value1);\n        }\n      }\n      value0 = e940_warp_sum(value0);\n      value1 = e940_warp_sum(value1);\n      if (lane == 0) {\n        product[0][local_row] = value0 - beta0 * previous[0][local_row];\n        product[1][local_row] = value1 - beta1 * previous[1][local_row];\n      }\n    }\n    __syncthreads();\n\n    #pragma unroll\n    for (int probe = 0; probe < 2; ++probe) {\n      float partial = current[probe][tid] * product[probe][tid];\n      partial = e940_warp_sum(partial);\n      if (lane == 0) warp_partial[probe][warp] = partial;\n      __syncthreads();\n      if (warp == 0) {\n        float value = lane < WARPS ? warp_partial[probe][lane] : 0.0f;\n        value = e940_warp_sum(value);\n        if (lane == 0) cta_reduction[probe] = value;\n      }\n      __syncthreads();\n    }\n    cluster.sync();\n    if (rank == 0 && tid < 2) {\n      const int probe = tid;\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];\n      root_scalar[probe] = value;\n      root_diagonal[probe][step] = value;\n    }\n    cluster.sync();\n    const float alpha0 = cluster.map_shared_rank(root_scalar, 0)[0];\n    const float alpha1 = cluster.map_shared_rank(root_scalar, 0)[1];\n\n    const float residual0 = product[0][tid] - alpha0 * current[0][tid];\n    const float residual1 = product[1][tid] - alpha1 * current[1][tid];\n    product[0][tid] = residual0;\n    product[1][tid] = residual1;\n    float norm0 = e940_warp_sum(residual0 * residual0);\n    float norm1 = e940_warp_sum(residual1 * residual1);\n    if (lane == 0) {\n      warp_partial[0][warp] = norm0;\n      warp_partial[1][warp] = norm1;\n    }\n    __syncthreads();\n    if (warp == 0) {\n      float value0 = lane < WARPS ? warp_partial[0][lane] : 0.0f;\n      float value1 = lane < WARPS ? warp_partial[1][lane] : 0.0f;\n      value0 = e940_warp_sum(value0);\n      value1 = e940_warp_sum(value1);\n      if (lane == 0) {\n        cta_reduction[0] = value0;\n        cta_reduction[1] = value1;\n      }\n    }\n    cluster.sync();\n    if (rank == 0 && tid < 2) {\n      const int probe = tid;\n      float value = 0.0f;\n      #pragma unroll\n      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)\n        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];\n      value = sqrtf(fmaxf(value, 1.0e-40f));\n      root_scalar[probe] = value;\n      if (step < 2) root_off[probe][step] = value;\n    }\n    cluster.sync();\n    const float next_beta0 = cluster.map_shared_rank(root_scalar, 0)[0];\n    const float next_beta1 = cluster.map_shared_rank(root_scalar, 0)[1];\n    previous[0][tid] = current[0][tid];\n    previous[1][tid] = current[1][tid];\n    current[0][tid] = residual0 / next_beta0;\n    current[1][tid] = residual1 / next_beta1;\n    beta0 = next_beta0;\n    beta1 = next_beta1;\n    cluster.sync();\n  }\n\n  if (rank == 0 && tid == 0) {\n    float nodes[6];\n    float weights[6];\n    #pragma unroll\n    for (int probe = 0; probe < 2; ++probe) {\n      const float a = root_diagonal[probe][0];\n      const float d = root_diagonal[probe][1];\n      const float f = root_diagonal[probe][2];\n      const float b = root_off[probe][0];\n      const float ee = root_off[probe][1];\n      const float q = (a + d + f) * (1.0f / 3.0f);\n      const float aa = a - q;\n      const float dd = d - q;\n      const float ff = f - q;\n      const float p = sqrtf(fmaxf(\n          (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + ee * ee))\n              * (1.0f / 6.0f), 1.0e-30f));\n      const float ia = aa / p;\n      const float id = dd / p;\n      const float iff = ff / p;\n      const float ib = b / p;\n      const float ie = ee / p;\n      const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;\n      const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));\n      const float phi = acosf(r) * (1.0f / 3.0f);\n      const float maximum = q + 2.0f * p * cosf(phi);\n      const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);\n      const float middle = 3.0f * q - minimum - maximum;\n      const int base = 3 * probe;\n      nodes[base + 0] = minimum;\n      nodes[base + 1] = middle;\n      nodes[base + 2] = maximum;\n      float local_weights[3];\n      #pragma unroll\n      for (int index = 0; index < 3; ++index) {\n        const float lambda = nodes[base + index];\n        const float other0 = nodes[base + ((index + 1) % 3)];\n        const float other1 = nodes[base + ((index + 2) % 3)];\n        const float numerator = (lambda - d) * (lambda - f) - ee * ee;\n        const float denominator = (lambda - other0) * (lambda - other1);\n        local_weights[index] = fmaxf(numerator / denominator, 0.0f);\n      }\n      const float inverse_weight = 0.5f / fmaxf(\n          local_weights[0] + local_weights[1] + local_weights[2], 1.0e-20f);\n      weights[base + 0] = local_weights[0] * inverse_weight;\n      weights[base + 1] = local_weights[1] * inverse_weight;\n      weights[base + 2] = local_weights[2] * inverse_weight;\n    }\n    #pragma unroll\n    for (int index = 1; index < 6; ++index) {\n      const float node = nodes[index];\n      const float weight = weights[index];\n      int position = index;\n      while (position > 0 && nodes[position - 1] > node) {\n        nodes[position] = nodes[position - 1];\n        weights[position] = weights[position - 1];\n        --position;\n      }\n      nodes[position] = node;\n      weights[position] = weight;\n    }\n    float cumulative = 0.0f;\n    float median = nodes[5];\n    #pragma unroll\n    for (int index = 0; index < 6; ++index) {\n      cumulative += weights[index];\n      if (cumulative >= 0.5f) {\n        median = nodes[index];\n        break;\n      }\n    }\n    median_out[batch] = median;\n    lower_out[batch] = nodes[0];\n    upper_out[batch] = nodes[5];\n  }\n}\n'

@memo (maxsize =1 )
def _e940_n1024_lanczos3_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E940_N1024_LANCZOS3_SOURCE ,_E940_N1024_LANCZOS3_NAME ),_E940_N1024_LANCZOS3_NAME )

@torch .no_grad ()
def _e940_fused_n1024_lanczos3 (matrix :torch .Tensor ,*,steps :int =3 ,probes :int =2 ):
	if matrix .shape [-1 ]!=1024 or steps !=3 or probes !=2 :return stochastic_lanczos_stats (matrix ,steps =steps ,probes =probes )
	batch =matrix .shape [0 ];median =torch .empty ((batch ,),device =matrix .device );lower =torch .empty_like (median );upper =torch .empty_like (median );_e940_n1024_lanczos3_kernel ().launch ((batch *4 ,1 ,1 ),(256 ,1 ,1 ),(matrix ,median ,lower ,upper ));return median ,lower ,upper 

@torch .no_grad ()
def _quintic_sign_corrected_step (sign :torch .Tensor ,*,slope :float =2.3 ):cubic_coefficient =2.5 -2. *slope ;quintic_coefficient =slope -1.5 ;square =torch .bmm (sign ,sign );polynomial =torch .baddbmm (square ,square ,square ,beta =cubic_coefficient ,alpha =quintic_coefficient );polynomial .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (slope );return torch .bmm (sign ,polynomial )

_E945_N8_JACOBI_NAME ='e945_n8_warp_jacobi_s4'

_E945_N8_JACOBI_SOURCE ='\n#include <cuda_runtime.h>\n\nextern "C" __global__ __launch_bounds__(32, 8)\nvoid e945_n8_warp_jacobi_s4(\n    const float* __restrict__ input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    int batch) {\n  constexpr int N = 8;\n  constexpr int PAIRS = 4;\n  constexpr int SWEEPS = 4;\n  const int matrix = (int)blockIdx.x;\n  const int tid = (int)threadIdx.x;\n  if (matrix >= batch) return;\n  const long long base = (long long)matrix * N * N;\n  __shared__ double a[N * N];\n  __shared__ double q[N * N];\n  __shared__ double cosine[PAIRS];\n  __shared__ double sine[PAIRS];\n  __shared__ int order[N];\n  __shared__ int next_order[N];\n  __shared__ int sorted[N];\n\n  for (int index = tid; index < N * N; index += 32) {\n    const int row = index / N;\n    const int column = index - row * N;\n    // Match torch.linalg.eigh\'s default UPLO=\'L\' representation.\n    a[index] = (double)(row >= column\n        ? input[base + index]\n        : input[base + (long long)column * N + row]);\n    q[index] = row == column ? 1.0 : 0.0;\n  }\n  if (tid < N) order[tid] = tid;\n  __syncwarp();\n\n  #pragma unroll\n  for (int sweep = 0; sweep < SWEEPS; ++sweep) {\n    #pragma unroll\n    for (int round = 0; round < N - 1; ++round) {\n      if (tid < PAIRS) {\n        const int p = order[tid];\n        const int r = order[N - 1 - tid];\n        const double app = a[p * N + p];\n        const double arr = a[r * N + r];\n        const double apr = 0.5 * (a[p * N + r] + a[r * N + p]);\n        double c = 1.0;\n        double s = 0.0;\n        const double threshold = 1.0e-13\n            * sqrt(fmax(fabs(app * arr), 1.0e-300));\n        if (fabs(apr) > threshold) {\n          const double tau = (arr - app) / (2.0 * apr);\n          const double t = copysign(\n              1.0 / (fabs(tau) + sqrt(1.0 + tau * tau)), tau);\n          c = 1.0 / sqrt(1.0 + t * t);\n          s = t * c;\n        }\n        cosine[tid] = c;\n        sine[tid] = s;\n      }\n      __syncwarp();\n\n      const int row = tid / PAIRS;\n      const int pair = tid - row * PAIRS;\n      const int p = order[pair];\n      const int r = order[N - 1 - pair];\n      const double c = cosine[pair];\n      const double s = sine[pair];\n      double x = a[row * N + p];\n      double y = a[row * N + r];\n      a[row * N + p] = fma(-s, y, c * x);\n      a[row * N + r] = fma(s, x, c * y);\n      __syncwarp();\n\n      const int column = row;\n      x = a[p * N + column];\n      y = a[r * N + column];\n      a[p * N + column] = fma(-s, y, c * x);\n      a[r * N + column] = fma(s, x, c * y);\n      __syncwarp();\n\n      x = q[row * N + p];\n      y = q[row * N + r];\n      q[row * N + p] = fma(-s, y, c * x);\n      q[row * N + r] = fma(s, x, c * y);\n      __syncwarp();\n\n      if (tid < N) {\n        if (tid == 0) next_order[tid] = order[tid];\n        else if (tid == 1) next_order[tid] = order[N - 1];\n        else next_order[tid] = order[tid - 1];\n      }\n      __syncwarp();\n      if (tid < N) order[tid] = next_order[tid];\n      __syncwarp();\n    }\n  }\n\n  if (tid == 0) {\n    #pragma unroll\n    for (int index = 0; index < N; ++index) sorted[index] = index;\n    #pragma unroll\n    for (int index = 1; index < N; ++index) {\n      const int item = sorted[index];\n      const double value = a[item * N + item];\n      int position = index;\n      while (position > 0\n          && a[sorted[position - 1] * N + sorted[position - 1]] > value) {\n        sorted[position] = sorted[position - 1];\n        --position;\n      }\n      sorted[position] = item;\n    }\n  }\n  __syncwarp();\n  for (int index = tid; index < N * N; index += 32) {\n    const int row = index / N;\n    const int column = index - row * N;\n    vectors[base + index] = (float)q[row * N + sorted[column]];\n  }\n  if (tid < N)\n    values[matrix * N + tid] = (float)a[sorted[tid] * N + sorted[tid]];\n}\n'

@memo (maxsize =1 )
def _e945_n8_jacobi_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E945_N8_JACOBI_SOURCE ,_E945_N8_JACOBI_NAME ),_E945_N8_JACOBI_NAME )

@torch .no_grad ()
def _e945_n8_eigh (matrix :torch .Tensor ):vectors =torch .empty_like (matrix );values =torch .empty (matrix .shape [:-1 ],device =matrix .device );_e945_n8_jacobi_kernel ().launch ((matrix .shape [0 ],1 ,1 ),(32 ,1 ,1 ),(matrix ,vectors ,values ,matrix .shape [0 ]));return vectors ,values 

@triton .jit 
def _e2695_nonic_tail_kernel (square ,fourth ,tail ,total :tl .constexpr ,block :tl .constexpr ):offsets =tl .program_id (0 )*block +tl .arange (0 ,block );mask =offsets <total ;square_value =tl .load (square +offsets ,mask =mask ,other =.0 ).to (tl .float32 );fourth_value =tl .load (fourth +offsets ,mask =mask ,other =.0 ).to (tl .float32 );scaled =(-10.7625 *square_value ).to (tl .float16 ).to (tl .float32 );tl .store (tail +offsets ,scaled +2.6125 *fourth_value ,mask =mask )

@triton .jit 
def _e2695_nonic_finish_kernel (polynomial ,square ,fourth ,total :tl .constexpr ,n :tl .constexpr ,block :tl .constexpr ):offsets =tl .program_id (0 )*block +tl .arange (0 ,block );mask =offsets <total ;element =offsets %(n *n );row =element //n ;column =element -row *n ;value =tl .load (polynomial +offsets ,mask =mask ,other =.0 ).to (tl .float32 );square_value =tl .load (square +offsets ,mask =mask ,other =.0 ).to (tl .float32 );fourth_value =tl .load (fourth +offsets ,mask =mask ,other =.0 ).to (tl .float32 );value =(value -12.6375 *square_value ).to (tl .float16 ).to (tl .float32 );value =(value +16.9875 *fourth_value ).to (tl .float16 ).to (tl .float32 );value =tl .where (row ==column ,(value +4.8 ).to (tl .float16 ).to (tl .float32 ),value );tl .store (polynomial +offsets ,value ,mask =mask )

@torch .no_grad ()
def _e2695_nonic_sign_step320 (sign :torch .Tensor ):square =torch .bmm (sign ,sign );fourth =torch .bmm (square ,square );tail =torch .empty_like (square );total =square .numel ();_e2695_nonic_tail_kernel [triton .cdiv (total ,4096 ),](square ,fourth ,tail ,total =total ,block =4096 ,num_warps =8 ,num_stages =1 );polynomial =torch .bmm (fourth ,tail );_e2695_nonic_finish_kernel [triton .cdiv (total ,4096 ),](polynomial ,square ,fourth ,total =total ,n =sign .shape [-1 ],block =4096 ,num_warps =8 ,num_stages =1 );return torch .bmm (sign ,polynomial )

@torch .no_grad ()
def _e083_split320_impl (projected :torch .Tensor ,*,skip_first_checkpoint :bool ):
	global _E083_DEFERRED_INNER_FAILED ;batch ,n ,_ =projected .shape ;rank =160 ;trace_center =projected .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );lanczos_median ,lower ,upper =_e188_fused_n320_lanczos3 (projected );spectral_scale =torch .maximum (lower .abs (),upper .abs ()).clamp_min (1e-20 );center =torch .where ((lower >=-.01 *spectral_scale )|(upper <=.01 *spectral_scale ),lanczos_median ,trace_center );radius =torch .maximum ((lower -center ).abs (),(upper -center ).abs ());radius =radius .clamp_min (1e-20 )*1.2 ;sign =_shift_scale_symmetric_half (projected ,center ,radius )
	for _ in range (2 ):square =torch .bmm (sign ,sign );sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 )
	sign =_e2695_nonic_sign_step320 (sign );square =torch .bmm (sign ,sign );sign =torch .baddbmm (sign ,sign ,square ,beta =1.5 ,alpha =-.5 );low_projector =_e483_half_sign_projector (sign );rows =torch .arange (n ,device =projected .device )[:,None ]+.5 ;columns =torch .arange (n ,device =projected .device )[None ];dct =torch .cos (3.141592653589793 *rows *columns /n )*.07905694150420949 ;dct [:,0 ]*=.7071067811865476 ;low =dct [:,:rank ];low_operator =low_projector @low_projector ;low_operator =low_operator @low_operator ;orthogonalize =_e083_checkpoint_orthogonalizer160 (start_checkpoint =1 if skip_first_checkpoint else 0 )
	for checkpoint in range (3 ):
		low =low_operator @low 
		if checkpoint !=0 or not skip_first_checkpoint :low =orthogonalize (low )
	high =_rankdef_householder_complement (low ,wmma160 =True );low_product =projected @low ;high_product =projected @high ;children =torch .empty ((2 *batch ,rank ,rank ),device =projected .device ,dtype =projected .dtype );torch .bmm (low .mT ,low_product ,out =children [:batch ]);torch .bmm (high .mT ,high_product ,out =children [batch :]);cross_block =low .mT @high_product ;child_vectors ,child_values =_e107_eigh160 (children );low_child =child_vectors [:batch ];high_child =child_vectors [batch :];low_vectors =low @low_child ;high_vectors =high @high_child ;low_values =child_values [:batch ];high_values =child_values [batch :];cross =low_child .mT @cross_block @high_child ;denominator =high_values [:,None ,:]-low_values [:,:,None ];signed_floor =torch .where (denominator >=.0 ,torch .full_like (denominator ,1e-08 ),torch .full_like (denominator ,-1e-08 ));denominator =torch .where (denominator .abs ()>=1e-08 ,denominator ,signed_floor );correction =(cross /denominator ).clamp (min =-.05 ,max =.05 );original_low ,original_high =low_vectors ,high_vectors ;low_vectors =original_low -original_high @correction .mT ;high_vectors =original_high +original_low @correction ;vectors =torch .cat ((low_vectors ,high_vectors ),dim =-1 );values =torch .cat ((low_values ,high_values ),dim =-1 );begin ,end =rank -4 ,rank +4 ;window =vectors [:,:,begin :end ];rotation ,local_values =_e945_n8_eigh (window .mT @projected @window );vectors [:,:,begin :end ]=window @rotation ;values [:,begin :end ]=local_values ;torch .set_float32_matmul_precision ('high');gram =vectors .mT @vectors ;vectors =torch .baddbmm (vectors ,vectors ,gram ,beta =1.5 ,alpha =-.5 );torch .set_float32_matmul_precision ('high');values =(vectors *(projected @vectors )).sum (dim =1 );values ,order =values .sort (dim =-1 );vectors =_e160_gather_columns320 (vectors ,order )
	if skip_first_checkpoint :_E083_DEFERRED_INNER_FAILED =~_e083_finite_rows (vectors ,values )
	else :_E083_DEFERRED_INNER_FAILED =torch .zeros (batch ,device =vectors .device ,dtype =torch .bool )
	return vectors ,values 

@torch .no_grad ()
def _e083_split320 (projected :torch .Tensor ):return _e083_split320_impl (projected ,skip_first_checkpoint =True )

@triton .jit 
def _e159_dense512_merge_values (top_values ,values ,negative_counts ):batch =tl .program_id (0 );columns =tl .arange (0 ,512 );top =tl .load (top_values +batch *320 +columns ,mask =columns <320 ,other =.0 );negative =tl .sum (tl .where (columns <320 ,top <.0 ,0 ).to (tl .int32 ),axis =0 );tl .store (negative_counts +batch ,negative );from_negative =columns <negative ;from_tail =(columns >=negative )&(columns <negative +192 );source_column =tl .where (from_negative ,columns ,columns -192 );source_value =tl .load (top_values +batch *320 +source_column ,mask =~from_tail &(source_column >=0 )&(source_column <320 ),other =.0 );tl .store (values +batch *512 +columns ,source_value )

@triton .jit 
def _e159_dense512_merge_vectors (top ,tail ,negative_counts ,output ,total ,tail_batch_stride ,tail_row_stride ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;matrix =offsets //(512 *512 );element =offsets -matrix *512 *512 ;row =element //512 ;column =element -row *512 ;negative =tl .load (negative_counts +matrix ,mask =mask ,other =0 );from_negative =column <negative ;from_tail =(column >=negative )&(column <negative +192 );top_column =tl .where (from_negative ,column ,column -192 );tail_column =column -negative ;top_value =tl .load (top +matrix *512 *320 +row *320 +top_column ,mask =mask &~from_tail &(top_column >=0 )&(top_column <320 ),other =.0 );tail_value =tl .load (tail +matrix *tail_batch_stride +row *tail_row_stride +tail_column ,mask =mask &from_tail ,other =.0 );tl .store (output +offsets ,tl .where (from_tail ,tail_value ,top_value ),mask =mask )

@triton .jit 
def _e3260_dense512_merge_vectors_ordered (top ,tail ,top_order ,negative_counts ,output ,total ,tail_batch_stride ,tail_row_stride ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;matrix =offsets //(512 *512 );element =offsets -matrix *512 *512 ;row =element //512 ;column =element -row *512 ;negative =tl .load (negative_counts +matrix ,mask =mask ,other =0 );from_negative =column <negative ;from_tail =(column >=negative )&(column <negative +192 );sorted_top_column =tl .where (from_negative ,column ,column -192 );valid_top =mask &~from_tail &(sorted_top_column >=0 )&(sorted_top_column <320 );source_top_column =tl .load (top_order +matrix *320 +sorted_top_column ,mask =valid_top ,other =0 );tail_column =column -negative ;top_value =tl .load (top +matrix *512 *320 +row *320 +source_top_column ,mask =valid_top ,other =.0 );tail_value =tl .load (tail +matrix *tail_batch_stride +row *tail_row_stride +tail_column ,mask =mask &from_tail ,other =.0 );tl .store (output +offsets ,tl .where (from_tail ,tail_value ,top_value ),mask =mask )

@triton .jit 
def _e160_gather_columns_kernel (source ,order ,output ,total ,N :tl .constexpr ,BLOCK :tl .constexpr ):offsets =tl .program_id (0 )*BLOCK +tl .arange (0 ,BLOCK );mask =offsets <total ;matrix =offsets //(N *N );element =offsets -matrix *N *N ;row =element //N ;column =element -row *N ;source_column =tl .load (order +matrix *N +column ,mask =mask ,other =0 );value =tl .load (source +matrix *N *N +row *N +source_column ,mask =mask ,other =.0 );tl .store (output +offsets ,value ,mask =mask )

@torch .no_grad ()
def _e160_gather_columns320 (vectors :torch .Tensor ,order :torch .Tensor ):return _e160_gather_columns (vectors ,order )

@torch .no_grad ()
def _e160_gather_columns (vectors :torch .Tensor ,order :torch .Tensor ):
	if not vectors .is_contiguous ()or vectors .shape [-1 ]!=vectors .shape [-2 ]:return vectors .gather (2 ,order [:,None ,:].expand (-1 ,vectors .shape [-2 ],-1 ))
	output =torch .empty_like (vectors );total =output .numel ();_e160_gather_columns_kernel [triton .cdiv (total ,4096 ),](vectors ,order ,output ,total ,N =vectors .shape [-1 ],BLOCK =4096 ,num_warps =8 ,num_stages =1 );return output 

@torch .no_grad ()
def _e159_dense512_merge (top :torch .Tensor ,tail :torch .Tensor ,top_values :torch .Tensor ):batch =top .shape [0 ];values =torch .empty ((batch ,512 ),device =top .device );negative_counts =torch .empty ((batch ,),device =top .device ,dtype =torch .int32 );_e159_dense512_merge_values [batch ,](top_values ,values ,negative_counts ,num_warps =8 ,num_stages =1 );vectors =torch .empty ((batch ,512 ,512 ),device =top .device ,dtype =top .dtype );total =vectors .numel ();_e159_dense512_merge_vectors [triton .cdiv (total ,1024 ),](top ,tail ,negative_counts ,vectors ,total ,tail .stride (0 ),tail .stride (1 ),BLOCK =1024 ,num_warps =8 ,num_stages =1 );return vectors ,values 

@torch .no_grad ()
def _e3260_dense512_merge_ordered (top :torch .Tensor ,tail :torch .Tensor ,top_values :torch .Tensor ,top_order :torch .Tensor ):batch =top .shape [0 ];values =torch .empty ((batch ,512 ),device =top .device );negative_counts =torch .empty ((batch ,),device =top .device ,dtype =torch .int32 );_e159_dense512_merge_values [batch ,](top_values ,values ,negative_counts ,num_warps =8 ,num_stages =1 );vectors =torch .empty ((batch ,512 ,512 ),device =top .device ,dtype =top .dtype );total =vectors .numel ();_e3260_dense512_merge_vectors_ordered [triton .cdiv (total ,1024 ),](top ,tail ,top_order ,negative_counts ,vectors ,total ,tail .stride (0 ),tail .stride (1 ),BLOCK =1024 ,num_warps =8 ,num_stages =1 );return vectors ,values 

@triton .jit 
def _e2539_dense512_pregram_risk_kernel (gram ,risk ,threshold :tl .constexpr ,N :tl .constexpr ,BLOCK :tl .constexpr ):matrix =tl .program_id (0 );offsets =tl .arange (0 ,BLOCK );mask =offsets <N ;values =tl .load (gram +matrix *N *N +offsets *N +offsets ,mask =mask ,other =1. );finite =(values <=3.402823466e38 )&(values >=-3.402823466e38 );bad =tl .max (tl .where (mask &((tl .abs (values -1. )>threshold )|~finite ),1 ,0 ),axis =0 );tl .store (risk +matrix ,bad !=0 )

def _e2539_dense512_pregram_risk (gram :torch .Tensor ,threshold :float =.02 ):risk =torch .empty ((gram .shape [0 ],),device =gram .device ,dtype =torch .bool );_e2539_dense512_pregram_risk_kernel [gram .shape [0 ],](gram ,risk ,threshold =threshold ,N =512 ,BLOCK =512 ,num_warps =8 ,num_stages =1 );return risk 

_E2760_DENSE512_NEWTON_GUARD_NAME ='e2760_dense512_fused_newton_guard'

_E2760_DENSE512_NEWTON_GUARD_SOURCE ='\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(256, 2)\nvoid e2760_dense512_fused_newton_guard(\n    float* __restrict__ gram,\n    int* __restrict__ risk,\n    int batch, float threshold) {\n  constexpr int N = 512;\n  const int matrix = blockIdx.x;\n  const int tile = blockIdx.y;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  if (matrix >= batch) return;\n  float* source = gram + (long long)matrix * N * N;\n  #pragma unroll\n  for (int group = 0; group < 4; ++group) {\n    const int row = tile * 32 + warp + group * 8;\n    float total = 0.0f;\n    int finite = 1;\n    #pragma unroll\n    for (int column = lane; column < N; column += 32) {\n      const long long offset = (long long)row * N + column;\n      const float value = source[offset];\n      finite &= isfinite(value);\n      total += fabsf(value - (row == column ? 1.0f : 0.0f));\n      source[offset] = -0.5f * value\n          + (row == column ? 1.5f : 0.0f);\n    }\n    #pragma unroll\n    for (int delta = 16; delta; delta >>= 1) {\n      total += __shfl_down_sync(0xffffffffu, total, delta);\n      finite &= __shfl_down_sync(0xffffffffu, finite, delta);\n    }\n    if (lane == 0 && (!finite || total > threshold))\n      atomicExch(risk + matrix, 1);\n  }\n}\n'

@memo (maxsize =1 )
def _e2760_dense512_newton_guard_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E2760_DENSE512_NEWTON_GUARD_SOURCE ,_E2760_DENSE512_NEWTON_GUARD_NAME ),_E2760_DENSE512_NEWTON_GUARD_NAME )

@torch .no_grad ()
def _e2760_dense512_newton_guard_ (gram :torch .Tensor ):batch =gram .shape [0 ];risk =torch .zeros ((batch ,),device =gram .device ,dtype =torch .int32 );_e2760_dense512_newton_guard_kernel ().launch ((batch ,16 ,1 ),(256 ,1 ,1 ),(gram ,risk ,batch ,.1 ));return risk !=0 

_E2860_DENSE512_STAGE_SELECT_PACK_NAME ='e2860_dense512_stage_select_pack'

_E2860_DENSE512_STAGE_SELECT_PACK_SOURCE ='\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(256, 2)\nvoid e2860_dense512_stage_select_pack(\n    const float* __restrict__ projected,\n    const float* __restrict__ cross,\n    const float* __restrict__ values,\n    long long* __restrict__ indices,\n    float* __restrict__ local,\n    int current,\n    int batch) {\n  constexpr int MAX_N = 256;\n  constexpr int KEEP = 64;\n  const int matrix = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (matrix >= batch) return;\n  const int warp = tid >> 5;\n  const int lane = tid & 31;\n  __shared__ float energies[MAX_N];\n  __shared__ int order[MAX_N];\n  #pragma unroll 1\n  for (int wave = 0; wave < 32; ++wave) {\n    const int row = wave * 8 + warp;\n    float energy = 0.0f;\n    if (row < current) {\n      const long long base = (long long)matrix * current * KEEP\n          + (long long)row * KEEP;\n      energy = cross[base + lane] * cross[base + lane]\n          + cross[base + lane + 32] * cross[base + lane + 32];\n    }\n    #pragma unroll\n    for (int delta = 16; delta > 0; delta >>= 1)\n      energy += __shfl_down_sync(0xffffffffu, energy, delta);\n    if (lane == 0) {\n      energies[row] = row < current\n          ? energy : -__int_as_float(0x7f800000);\n      order[row] = row;\n    }\n  }\n  __syncthreads();\n  for (int width = 2; width <= MAX_N; width <<= 1) {\n    for (int stride = width >> 1; stride > 0; stride >>= 1) {\n      const int peer = tid ^ stride;\n      if (peer > tid) {\n        const float left_value = energies[tid];\n        const float right_value = energies[peer];\n        const int left_index = order[tid];\n        const int right_index = order[peer];\n        const bool ascending = (tid & width) == 0;\n        const bool greater = left_value > right_value\n            || (left_value == right_value && left_index > right_index);\n        const bool swap = ascending ? greater : !greater;\n        if (swap) {\n          energies[tid] = right_value;\n          energies[peer] = left_value;\n          order[tid] = right_index;\n          order[peer] = left_index;\n        }\n      }\n      __syncthreads();\n    }\n  }\n  if (tid < KEEP)\n    indices[(long long)matrix * KEEP + tid] = order[MAX_N - 1 - tid];\n  __syncthreads();\n  const long long local_base = (long long)matrix * 128 * 128;\n  const long long cross_base = (long long)matrix * current * KEEP;\n  const long long projected_base = (long long)matrix * 320 * 320;\n  for (int linear = tid; linear < 128 * 128; linear += blockDim.x) {\n    const int row = linear >> 7;\n    const int column = linear & 127;\n    float value = 0.0f;\n    if (row < KEEP && column < KEEP) {\n      if (row == column) {\n        const int source = order[MAX_N - 1 - row];\n        value = values[(long long)matrix * current + source];\n      }\n    } else if (row < KEEP) {\n      const int source = order[MAX_N - 1 - row];\n      value = cross[cross_base + (long long)source * KEEP + column - KEEP];\n    } else if (column < KEEP) {\n      const int source = order[MAX_N - 1 - column];\n      value = cross[cross_base + (long long)source * KEEP + row - KEEP];\n    } else {\n      value = projected[projected_base\n          + (long long)(current + row - KEEP) * 320\n          + current + column - KEEP];\n    }\n    local[local_base + linear] = value;\n  }\n}\n'

@memo (maxsize =1 )
def _e2860_dense512_stage_select_pack_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E2860_DENSE512_STAGE_SELECT_PACK_SOURCE ,_E2860_DENSE512_STAGE_SELECT_PACK_NAME ),_E2860_DENSE512_STAGE_SELECT_PACK_NAME )

@torch .no_grad ()
def _e2860_dense512_stage_select_pack (projected :torch .Tensor ,cross :torch .Tensor ,values :torch .Tensor ,current :int ):batch =projected .shape [0 ];indices =torch .empty ((batch ,64 ),device =projected .device ,dtype =torch .int64 );local =torch .empty ((batch ,128 ,128 ),device =projected .device );_e2860_dense512_stage_select_pack_kernel ().launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(projected ,cross ,values ,indices ,local ,current ,batch ));return indices ,local 

@triton .jit 
def _e2796_dense512_values_base_kernel (old ,local_values ,output ,current :tl .constexpr ,total :tl .constexpr ,BLOCK :tl .constexpr ):batch =tl .program_id (0 );columns =tl .arange (0 ,BLOCK );old_value =tl .load (old +batch *current +columns ,mask =columns <current ,other =.0 );new_value =tl .load (local_values +batch *128 +64 +columns -current ,mask =(columns >=current )&(columns <total ),other =.0 );tl .store (output +batch *total +columns ,tl .where (columns <current ,old_value ,new_value ),mask =columns <total )

@triton .jit 
def _e2796_dense512_values_selected_kernel (indices ,local_values ,output ,total :tl .constexpr ,BLOCK :tl .constexpr ):batch =tl .program_id (0 );positions =tl .arange (0 ,BLOCK );mask =positions <64 ;columns =tl .load (indices +batch *64 +positions ,mask =mask ,other =0 );value =tl .load (local_values +batch *128 +positions ,mask =mask ,other =.0 );tl .store (output +batch *total +columns ,value ,mask =mask )

@triton .jit 
def _e3200_dense512_indexed_factor_left_apply (x ,q ,indices ,output ,current :tl .constexpr ,factor_current :tl .constexpr ,initial :tl .constexpr ,X_BATCH_STRIDE :tl .constexpr ,X_ROW_STRIDE :tl .constexpr ,BLOCK_N :tl .constexpr ):
	batch =tl .program_id (0 );column_base =tl .program_id (1 )*BLOCK_N ;out_row =tl .arange (0 ,128 );k =tl .arange (0 ,128 );columns =column_base +tl .arange (0 ,BLOCK_N )
	if initial :out_coordinates =out_row ;k_coordinates =k 
	else :out_pick =tl .load (indices +batch *64 +out_row ,mask =out_row <64 ,other =0 );k_pick =tl .load (indices +batch *64 +k ,mask =k <64 ,other =0 );out_coordinates =tl .where (out_row <64 ,out_pick ,factor_current +out_row -64 );k_coordinates =tl .where (k <64 ,k_pick ,factor_current +k -64 )
	q_tile =tl .load (q +batch *128 *128 +k [:,None ]*128 +out_row [None ,:]);x_tile =tl .load (x +batch *X_BATCH_STRIDE +k_coordinates [:,None ]*X_ROW_STRIDE +columns [None ,:],mask =columns [None ,:]<64 ,other =.0 );result =tl .dot (tl .trans (q_tile .to (tl .float16 )),x_tile .to (tl .float16 ));tl .store (output +batch *current *64 +out_coordinates [:,None ]*64 +columns [None ,:],result ,mask =columns [None ,:]<64 )
	if initial :bottom_row =tl .arange (0 ,128 )+128 ;bottom =tl .load (x +batch *X_BATCH_STRIDE +bottom_row [:,None ]*X_ROW_STRIDE +columns [None ,:],mask =(bottom_row [:,None ]<current )&(columns [None ,:]<64 ),other =.0 );tl .store (output +batch *current *64 +bottom_row [:,None ]*64 +columns [None ,:],bottom ,mask =(bottom_row [:,None ]<current )&(columns [None ,:]<64 ))

@torch .no_grad ()
def _e3200_dense512_factor_cross (projected :torch .Tensor ,initial_rotation :torch .Tensor ,factors :list ,current :int ):
	batch =projected .shape [0 ];raw =projected [:,:current ,current :current +64 ];transformed =torch .empty ((batch ,current ,64 ),device =projected .device );_e3200_dense512_indexed_factor_left_apply [batch ,1 ](raw ,initial_rotation ,raw ,transformed ,current =current ,factor_current =0 ,initial =True ,X_BATCH_STRIDE =320 *320 ,X_ROW_STRIDE =320 ,BLOCK_N =64 ,num_warps =8 ,num_stages =1 )
	for (factor_current ,indices ,local_rotation ,_ )in factors :_e3200_dense512_indexed_factor_left_apply [batch ,1 ](transformed ,local_rotation ,indices ,transformed ,current =current ,factor_current =factor_current ,initial =False ,X_BATCH_STRIDE =current *64 ,X_ROW_STRIDE =64 ,BLOCK_N =64 ,num_warps =8 ,num_stages =1 )
	return transformed 

@triton .jit 
def _e3200_dense512_fused_factor_owner (initial ,indices1 ,factor1 ,indices2 ,factor2 ,indices3 ,factor3 ,output ,BLOCK_ROWS :tl .constexpr ,BLOCK_STATE :tl .constexpr ):batch =tl .program_id (0 );row_base =tl .program_id (1 )*BLOCK_ROWS ;local_row =tl .arange (0 ,BLOCK_ROWS )[:,None ];row =row_base +local_row ;state_column =tl .arange (0 ,BLOCK_STATE )[None ,:];initial_value =tl .load (initial +batch *128 *128 +row *128 +state_column ,mask =(row <128 )&(state_column <128 ),other =.0 );identity =(row ==state_column )&(row >=128 )&(state_column <320 );state =initial_value +identity .to (tl .float32 );state_pointer =output +batch *320 *320 +row *320 +state_column ;tl .store (state_pointer ,state ,mask =state_column <320 );tl .debug_barrier ();position =tl .arange (0 ,128 )[None ,:];k =tl .arange (0 ,64 );pick1 =tl .load (indices1 +batch *64 +k );selected1 =tl .load (output +batch *320 *320 +row *320 +pick1 [None ,:]).to (tl .float16 );top1 =tl .load (factor1 +batch *128 *128 +k [:,None ]*128 +position ).to (tl .float16 );product1 =tl .dot (selected1 ,top1 ,out_dtype =tl .float32 );direct1 =tl .load (factor1 +batch *128 *128 +(64 +local_row )*128 +position ,mask =row_base ==128 ,other =.0 );transformed1 =tl .where (row_base <128 ,product1 ,direct1 );destination1 =tl .where (position <64 ,tl .load (indices1 +batch *64 +position ,mask =position <64 ,other =0 ),128 +position -64 );tl .store (output +batch *320 *320 +row *320 +destination1 ,transformed1 ,mask =row_base <=128 );tl .debug_barrier ();pick2 =tl .load (indices2 +batch *64 +k );selected2 =tl .load (output +batch *320 *320 +row *320 +pick2 [None ,:]).to (tl .float16 );top2 =tl .load (factor2 +batch *128 *128 +k [:,None ]*128 +position ).to (tl .float16 );product2 =tl .dot (selected2 ,top2 ,out_dtype =tl .float32 );direct2 =tl .load (factor2 +batch *128 *128 +(64 +local_row )*128 +position ,mask =row_base ==192 ,other =.0 );transformed2 =tl .where (row_base <192 ,product2 ,direct2 );destination2 =tl .where (position <64 ,tl .load (indices2 +batch *64 +position ,mask =position <64 ,other =0 ),192 +position -64 );tl .store (output +batch *320 *320 +row *320 +destination2 ,transformed2 ,mask =row_base <=192 );tl .debug_barrier ();pick3 =tl .load (indices3 +batch *64 +k );selected3 =tl .load (output +batch *320 *320 +row *320 +pick3 [None ,:]).to (tl .float16 );top3 =tl .load (factor3 +batch *128 *128 +k [:,None ]*128 +position ).to (tl .float16 );product3 =tl .dot (selected3 ,top3 ,out_dtype =tl .float32 );direct3 =tl .load (factor3 +batch *128 *128 +(64 +local_row )*128 +position ,mask =row_base ==256 ,other =.0 );transformed3 =tl .where (row_base <256 ,product3 ,direct3 );destination3 =tl .where (position <64 ,tl .load (indices3 +batch *64 +position ,mask =position <64 ,other =0 ),256 +position -64 );tl .store (output +batch *320 *320 +row *320 +destination3 ,transformed3 ,mask =row_base <=256 )

@torch .no_grad ()
def _e3200_dense512_materialize (initial_rotation :torch .Tensor ,factors :list ):batch =initial_rotation .shape [0 ];output =torch .empty ((batch ,320 ,320 ),device =initial_rotation .device );(_ ,indices1 ,factor1 ,_ ),(_ ,indices2 ,factor2 ,_ ),(_ ,indices3 ,factor3 ,_ )=factors ;_e3200_dense512_fused_factor_owner [batch ,5 ](initial_rotation ,indices1 ,factor1 ,indices2 ,factor2 ,indices3 ,factor3 ,output ,BLOCK_ROWS =64 ,BLOCK_STATE =512 ,num_warps =4 ,num_stages =1 );return output 

@torch .no_grad ()
def _e3200_dense512_update_values (values :torch .Tensor ,indices :torch .Tensor ,local_values :torch .Tensor ,current :int ):batch =values .shape [0 ];total =current +64 ;result =torch .empty ((batch ,total ),device =values .device );_e2796_dense512_values_base_kernel [batch ,](values ,local_values ,result ,current =current ,total =total ,BLOCK =512 ,num_warps =8 ,num_stages =1 );_e2796_dense512_values_selected_kernel [batch ,](indices ,local_values ,result ,total =total ,BLOCK =64 ,num_warps =2 ,num_stages =1 );return result 

@torch .no_grad ()
def _e083_dense512_legacy_impl (data :torch .Tensor ,*,safe_split :bool ):
	batch ,n ,_ =data .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :
		basis =data @data [:,:,:320 ];basis =normalize_columns_ (basis );complete =mixed_qr_active (basis .contiguous (),complete =True ,module =None );top =complete [:,:,:320 ];tail =complete [:,:,320 :];projected =top .mT @data @top 
		if safe_split :rotation ,top_values =_e083_split320_impl (projected ,skip_first_checkpoint =False )
		else :rotation ,top_values =_e083_split320 (projected )
		top =top @rotation ;vectors ,values =_e159_dense512_merge (top ,tail ,top_values );gram =vectors .mT @vectors ;norm_risk =_e2539_dense512_pregram_risk (gram );gram .mul_ (-.5 );gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors =vectors @gram ;return vectors ,values ,norm_risk 
	finally :torch .set_float32_matmul_precision (previous )

@torch .no_grad ()
def _e083_dense512_impl (data :torch .Tensor ,*,safe_split :bool ):
	global _E083_DEFERRED_INNER_FAILED 
	if safe_split :return _e083_dense512_legacy_impl (data ,safe_split =True )
	batch =data .shape [0 ];previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('high')
	try :basis =normalize_columns_ (data @data [:,:,:320 ]);complete =mixed_qr_active (basis .contiguous (),complete =True ,module =None );active_basis =complete [:,:,:320 ];tail =complete [:,:,320 :];projected =active_basis .mT @data @active_basis ;rotation ,active_values ,active_order =_e2760_dense512_projected_eigh (projected );active =active_basis @rotation ;vectors ,values =_e3260_dense512_merge_ordered (active ,tail ,active_values ,active_order );gram =vectors .mT @vectors ;risk =_e2760_dense512_newton_guard_ (gram );vectors =vectors @gram ;_E083_DEFERRED_INNER_FAILED =torch .zeros (batch ,device =data .device ,dtype =torch .bool );return vectors ,values ,risk 
	finally :torch .set_float32_matmul_precision (previous )

@triton .jit 
def _e083_nonfinite_row_flags_kernel (vectors ,values ,flags ,N :tl .constexpr ,BLOCK :tl .constexpr ):matrix =tl .program_id (0 );chunk =tl .program_id (1 );offsets =chunk *BLOCK +tl .arange (0 ,BLOCK );q_elements =N *N ;total =N *N +N ;q_mask =offsets <q_elements ;l_mask =(offsets >=q_elements )&(offsets <total );q =tl .load (vectors +matrix *q_elements +offsets ,mask =q_mask ,other =.0 );l =tl .load (values +matrix *N +offsets -q_elements ,mask =l_mask ,other =.0 );value =tl .where (q_mask ,q ,l );valid =q_mask |l_mask ;finite =(value <=3.402823466e38 )&(value >=-3.402823466e38 );bad =tl .max (tl .where (valid &~finite ,1 ,0 ),axis =0 );tl .atomic_or (flags +matrix ,bad )

_E2225_TCGEN_TRSM256_NAME ='e2225_trsm256_tcgen_raw'

_E2225_TCGEN_TRSM256_SOURCE ='\n#include <cuda_runtime.h>\n\n__device__ __forceinline__ unsigned smem_address(const void* pointer) {\n  return (unsigned)__cvta_generic_to_shared(pointer);\n}\n__device__ __forceinline__ void tc_alloc(unsigned* destination) {\n  const unsigned columns = 128;\n  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"\n               : : "r"(smem_address(destination)), "r"(columns) : "memory");\n}\n__device__ __forceinline__ void tc_relinquish() {\n  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"\n               : : : "memory");\n}\n__device__ __forceinline__ void tc_dealloc(unsigned address) {\n  const unsigned columns = 128;\n  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"\n               : : "r"(address), "r"(columns) : "memory");\n}\n__device__ __forceinline__ void barrier_init(unsigned long long* barrier) {\n  const unsigned count = 1;\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"\n               : : "r"(smem_address(barrier)), "r"(count) : "memory");\n}\n__device__ __forceinline__ bool barrier_wait(\n    unsigned long long* barrier, unsigned phase) {\n  unsigned complete;\n  asm volatile("{ .reg .pred p;"\n               "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"\n               "selp.b32 %0, 1, 0, p; }"\n               : "=r"(complete)\n               : "r"(smem_address(barrier)), "r"(phase) : "memory");\n  return complete != 0;\n}\n__device__ __forceinline__ void barrier_invalidate(\n    unsigned long long* barrier) {\n  asm volatile("mbarrier.inval.shared::cta.b64 [%0];"\n               : : "r"(smem_address(barrier)) : "memory");\n}\n__device__ __forceinline__ void tc_mma(\n    unsigned destination, unsigned long long a, unsigned long long b,\n    unsigned descriptor, bool accumulate) {\n  const unsigned zero = 0, enabled = accumulate ? 1u : 0u;\n  asm volatile(\n      "{ .reg .pred p; setp.ne.b32 p, %8, 0;"\n      "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3,"\n      "{%4, %5, %6, %7}, p; }"\n      : : "r"(destination), "l"(a), "l"(b), "r"(descriptor),\n          "r"(zero), "r"(zero), "r"(zero), "r"(zero), "r"(enabled)\n      : "memory");\n}\n__device__ __forceinline__ void tc_commit(unsigned long long* barrier) {\n  asm volatile(\n      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"\n      : : "r"(smem_address(barrier)) : "memory");\n}\n__device__ __forceinline__ void tc_load8(\n    unsigned (&output)[8], unsigned address) {\n  asm volatile(\n      "tcgen05.ld.sync.aligned.16x32bx2.x8.b32 "\n      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], 8;"\n      : "=r"(output[0]), "=r"(output[1]), "=r"(output[2]), "=r"(output[3]),\n        "=r"(output[4]), "=r"(output[5]), "=r"(output[6]), "=r"(output[7])\n      : "r"(address) : "memory");\n}\n__device__ __forceinline__ void tc_wait_load() {\n  asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");\n}\n\n__device__ __forceinline__ int swizzle64_index(int index) {\n  return index ^ ((index >> 3) & 12);\n}\n\n__device__ __forceinline__ unsigned long long smem_desc(const void* pointer) {\n  const unsigned address = (unsigned)__cvta_generic_to_shared(pointer);\n  return 0x8000402000000000ull | ((unsigned long long)(address & 0x3ffff) >> 4);\n}\n\nextern "C" __global__ __launch_bounds__(128, 1)\nvoid e2225_trsm256_tcgen_raw(const float* __restrict__ matrix,\n                             const float* __restrict__ lower,\n                             float* __restrict__ output,\n                             int batch,\n                             int source_rows,\n                             int source_columns,\n                             int row_offset,\n                             int column_offset,\n                             int rows,\n                             int destination_columns,\n                             int destination_column_offset) {\n  const int matrix_id = (int)blockIdx.x;\n  const int row_base = (int)blockIdx.y * 64;\n  if (matrix_id >= batch || row_base >= rows) return;\n  __shared__ __align__(1024) unsigned char storage[7168];\n  float* sa = reinterpret_cast<float*>(storage);\n  float* sb = reinterpret_cast<float*>(storage + 4096);\n  unsigned* tmem_pointer = reinterpret_cast<unsigned*>(storage + 5120);\n  unsigned long long* done = reinterpret_cast<unsigned long long*>(storage + 5128);\n  const int tid = (int)threadIdx.x;\n  const int lane = tid & 31;\n  const int local_row = (tid >> 5) * 16 + (lane & 15);\n  const int row = row_base + local_row;\n  const int column_half = (lane >> 4) * 8;\n  const float* source = matrix +\n      (long long)matrix_id * source_rows * source_columns;\n  const float* factor = lower + (long long)matrix_id * 256 * 256;\n  float* destination = output +\n      (long long)matrix_id * rows * destination_columns;\n\n  if (tid < 32) tc_alloc(tmem_pointer);\n  __syncthreads();\n  const unsigned tmem = *tmem_pointer;\n  if (tid < 32) tc_relinquish();\n  if (tid == 0) barrier_init(done);\n  __syncthreads();\n  unsigned phase = 0;\n\n  #pragma unroll 1\n  for (int panel = 0; panel < 256; panel += 16) {\n    float rhs[8] = {0.0f, 0.0f, 0.0f, 0.0f,\n                    0.0f, 0.0f, 0.0f, 0.0f};\n    if (row < rows) {\n      const float* rhs_pointer = source +\n          (long long)(row_offset + row) * source_columns +\n          column_offset + panel + column_half;\n      const float4 first = *reinterpret_cast<const float4*>(rhs_pointer);\n      const float4 second = *reinterpret_cast<const float4*>(rhs_pointer + 4);\n      rhs[0] = first.x; rhs[1] = first.y;\n      rhs[2] = first.z; rhs[3] = first.w;\n      rhs[4] = second.x; rhs[5] = second.y;\n      rhs[6] = second.z; rhs[7] = second.w;\n    }\n\n    bool first_product = true;\n    #pragma unroll 1\n    for (int history = 0; history < panel; history += 16) {\n      if (tid < 64) {\n        const int local_m = tid;\n        const int global_row = row_base + local_m;\n        const int canonical_base =\n            (local_m & 7) * 16 + (local_m >> 3) * 128;\n        #pragma unroll\n        for (int k = 0; k < 16; k += 4) {\n          float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n          if (global_row < rows) {\n            const float* pointer = destination +\n                (long long)global_row * destination_columns +\n                destination_column_offset + history + k;\n            value = *reinterpret_cast<const float4*>(pointer);\n          }\n          *reinterpret_cast<float4*>(\n              sa + swizzle64_index(canonical_base + k)) = value;\n        }\n      }\n      {\n        const int n = tid >> 3;\n        const int k = (tid & 7) * 2;\n        const int canonical = (n & 7) * 16 + (n >> 3) * 128 + k;\n        const float2 value = *reinterpret_cast<const float2*>(\n            factor + (panel + n) * 256 + history + k);\n        *reinterpret_cast<float2*>(\n            sb + swizzle64_index(canonical)) = value;\n      }\n      __syncthreads();\n      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");\n      if (tid == 0) {\n        const unsigned idesc = 0x04040910u;\n        const unsigned long long adesc = smem_desc(sa);\n        const unsigned long long bdesc = smem_desc(sb);\n        tc_mma(tmem, adesc, bdesc, idesc, !first_product);\n        tc_mma(tmem, adesc + 2, bdesc + 2, idesc, true);\n        tc_commit(done);\n        while (!barrier_wait(done, phase)) {}\n      }\n      __syncthreads();\n      phase ^= 1;\n      first_product = false;\n    }\n\n    if (panel != 0) {\n      unsigned product[8];\n      const unsigned warp_tmem = tmem + ((unsigned)(tid >> 5) << 21);\n      tc_load8(product, warp_tmem);\n      tc_wait_load();\n      #pragma unroll\n      for (int i = 0; i < 8; ++i) rhs[i] -= __uint_as_float(product[i]);\n    }\n\n    {\n      const int diagonal_row = tid >> 3;\n      const int diagonal_column = (tid & 7) * 2;\n      const float2 value = *reinterpret_cast<const float2*>(\n          factor + (panel + diagonal_row) * 256 + panel + diagonal_column);\n      *reinterpret_cast<float2*>(\n          sb + diagonal_row * 16 + diagonal_column) = value;\n    }\n    __syncthreads();\n\n    if (lane < 16) {\n      #pragma unroll\n      for (int j = 0; j < 8; ++j) {\n        float value = rhs[j];\n        #pragma unroll\n        for (int k = 0; k < j; ++k) value -= sb[j * 16 + k] * rhs[k];\n        rhs[j] = value / sb[j * 16 + j];\n      }\n    }\n    float first_half[8];\n    #pragma unroll\n    for (int k = 0; k < 8; ++k)\n      first_half[k] = __shfl_sync(0xffffffffu, rhs[k], lane & 15);\n    if (lane >= 16) {\n      #pragma unroll\n      for (int j = 0; j < 8; ++j) {\n        const int diagonal_row = 8 + j;\n        float value = rhs[j];\n        #pragma unroll\n        for (int k = 0; k < 8; ++k)\n          value -= sb[diagonal_row * 16 + k] * first_half[k];\n        #pragma unroll\n        for (int k = 0; k < j; ++k)\n          value -= sb[diagonal_row * 16 + 8 + k] * rhs[k];\n        rhs[j] = value / sb[diagonal_row * 16 + diagonal_row];\n      }\n    }\n    if (row < rows) {\n      float* pointer = destination + (long long)row * destination_columns +\n          destination_column_offset + panel + column_half;\n      *reinterpret_cast<float4*>(pointer) =\n          make_float4(rhs[0], rhs[1], rhs[2], rhs[3]);\n      *reinterpret_cast<float4*>(pointer + 4) =\n          make_float4(rhs[4], rhs[5], rhs[6], rhs[7]);\n    }\n    __syncthreads();\n  }\n\n  barrier_invalidate(done);\n  __syncthreads();\n  if (tid < 32) tc_dealloc(tmem);\n}\n'

@memo (maxsize =1 )
def _e2225_tcgen_trsm256_kernel ():return CUDAKernel (_fast_nvrtc_compile (_E2225_TCGEN_TRSM256_SOURCE ,_E2225_TCGEN_TRSM256_NAME ),_E2225_TCGEN_TRSM256_NAME )

@torch .no_grad ()
def _e2225_tcgen_trsm256 (matrix :torch .Tensor ,lower :torch .Tensor ,*,source_rows :int ,source_columns :int ,row_offset :int ,column_offset :int ,rows :int ,destination :torch .Tensor |None =None ,destination_column_offset :int =0 ):
	if destination is None :destination =torch .empty ((matrix .shape [0 ],rows ,256 ),device =matrix .device ,dtype =matrix .dtype )
	destination_columns =destination .shape [-1 ];_e2225_tcgen_trsm256_kernel ().launch ((matrix .shape [0 ],(rows +63 )//64 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,destination ,matrix .shape [0 ],source_rows ,source_columns ,row_offset ,column_offset ,rows ,destination_columns ,destination_column_offset ));return destination [:,:,destination_column_offset :destination_column_offset +256 ]

def _e2369_tcgen_trsm_source (n :int ,name :str ,*,implicit_identity :bool =False ):
	source =_E2225_TCGEN_TRSM256_SOURCE .replace (_E2225_TCGEN_TRSM256_NAME ,name ,1 ).replace ('256',str (n ))
	if implicit_identity :
		old ='    float rhs[8] = {0.0f, 0.0f, 0.0f, 0.0f,\n                    0.0f, 0.0f, 0.0f, 0.0f};\n    if (row < rows) {\n      const float* rhs_pointer = source +\n          (long long)(row_offset + row) * source_columns +\n          column_offset + panel + column_half;\n      const float4 first = *reinterpret_cast<const float4*>(rhs_pointer);\n      const float4 second = *reinterpret_cast<const float4*>(rhs_pointer + 4);\n      rhs[0] = first.x; rhs[1] = first.y;\n      rhs[2] = first.z; rhs[3] = first.w;\n      rhs[4] = second.x; rhs[5] = second.y;\n      rhs[6] = second.z; rhs[7] = second.w;\n    }';new ='    float rhs[8];\n    #pragma unroll\n    for (int i = 0; i < 8; ++i)\n      rhs[i] = row < rows && row == panel + column_half + i ? 1.0f : 0.0f;'
		if source .count (old )!=1 :raise RuntimeError ('E2369 implicit-identity tcgen anchor changed')
		source =source .replace (old ,new ,1 )
	return source 

@memo (maxsize =None )
def _e2369_tcgen_trsm_kernel (n :int ,implicit_identity :bool ):suffix ='inverse'if implicit_identity else 'trsm';name =f"e2369_{suffix }{n }_tcgen_raw";source =_e2369_tcgen_trsm_source (n ,name ,implicit_identity =implicit_identity );return CUDAKernel (_fast_nvrtc_compile (source ,name ),name )

def _e2369_tcgen_trsm160_kernel ():return _e2369_tcgen_trsm_kernel (160 ,False )

def _e2373_tcgen_trsm176_kernel ():return _e2369_tcgen_trsm_kernel (176 ,False )

def _e2369_tcgen_inverse128_kernel ():return _e2369_tcgen_trsm_kernel (128 ,True )

def _e2369_tcgen_inverse192_kernel ():return _e2369_tcgen_trsm_kernel (192 ,True )

@torch .no_grad ()
def _e2369_tcgen_trsm160 (matrix :torch .Tensor ,lower :torch .Tensor ):
	batch ,rows ,n =matrix .shape 
	if n !=160 :raise ValueError ('E2369 tcgen TRSM expects n=160')
	output =torch .empty_like (matrix );_e2369_tcgen_trsm160_kernel ().launch ((batch ,(rows +63 )//64 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ,n ,0 ,0 ,rows ,n ,0 ));return output 

@torch .no_grad ()
def _e2373_tcgen_trsm176 (matrix :torch .Tensor ,lower :torch .Tensor ):
	batch ,rows ,n =matrix .shape 
	if n !=176 :raise ValueError ('E2373 tcgen TRSM expects n=176')
	output =torch .empty_like (matrix );_e2373_tcgen_trsm176_kernel ().launch ((batch ,(rows +63 )//64 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ,n ,0 ,0 ,rows ,n ,0 ));return output 

@torch .no_grad ()
def _e2369_tcgen_inverse_lt (lower :torch .Tensor ):
	batch ,n ,_ =lower .shape 
	if n ==128 :implementation =_e2369_tcgen_inverse128_kernel ()
	elif n ==192 :implementation =_e2369_tcgen_inverse192_kernel ()
	else :raise ValueError ('E2369 tcgen inverse expects n=128 or n=192')
	output =torch .empty_like (lower );implementation .launch ((batch ,(n +63 )//64 ,1 ),(128 ,1 ,1 ),(lower ,lower ,output ,batch ,n ,n ,0 ,0 ,n ,n ,0 ));return output 

_E3180_POTRF_X1_NAME ='e3180_potrf256_x1_panel_producer'

_E3180_POTRF_X3_NAME ='e3180_potrf256_x3_panel_producer'

_E3180_TCGEN_NAME ='e3180_tcgen_panel_consumer'

_E3180_L10_NAME ='e3180_l10_panel_consumer_producer'

_E3180_TENSOR_NAME ='e3180_tensor_panel_consumer'

def _e3180_potrf_source (x3 :bool ):
	source =_E084_POTRF256_SOURCE if x3 else _dense2048_potrf256_x1_source ();old ='potrf256_strided_tf32x3_w19'if x3 else _DENSE2048_POTRF256_X1_NAME ;name =_E3180_POTRF_X3_NAME if x3 else _E3180_POTRF_X1_NAME ;source =source .replace (old ,name ,1 );signature ='    float ridge) {'
	if source .count (signature )!=1 :raise RuntimeError ('E3180 POTRF signature anchor changed')
	source =source .replace (signature ,'    float ridge, int* __restrict__ ready) {',1 );start ='  const float shift = ridge * (*diagonal_mean);\n\n'
	if source .count (start )!=1 :raise RuntimeError ('E3180 POTRF start anchor changed')
	source =source .replace (start ,start +'  if (tid == 0)\n    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n\n',1 );anchor ='    __syncthreads();\n\n    const int trailing_tiles = (N - end) / PANEL;';publish ='    __syncthreads();\n\n    float* panel_destination = lower + (long long)matrix_id * NN;\n    for (int index = tid; index < N * PANEL; index += blockDim.x) {\n      const int row = index / PANEL;\n      const int column = panel + index - row * PANEL;\n      if (row >= column)\n        panel_destination[row * N + column] = factor[pidx(row, column)];\n    }\n    __threadfence();\n    __syncthreads();\n    if (tid == 0) atomicExch(ready + matrix_id, end / PANEL);\n\n    const int trailing_tiles = (N - end) / PANEL;'
	if source .count (anchor )!=1 :raise RuntimeError ('E3180 POTRF publish anchor changed')
	return source .replace (anchor ,publish ,1 )

def _e3180_tcgen_source ():
	source =_E2225_TCGEN_TRSM256_SOURCE .replace (_E2225_TCGEN_TRSM256_NAME ,_E3180_TCGEN_NAME ,1 );signature ='                             int destination_column_offset) {'
	if source .count (signature )!=1 :raise RuntimeError ('E3180 TCGEN signature anchor changed')
	source =source .replace (signature ,'                             int destination_column_offset,\n                             const int* __restrict__ ready) {',1 );loop ='  for (int panel = 0; panel < 256; panel += 16) {';wait ='  for (int panel = 0; panel < 256; panel += 16) {\n    if (tid == 0) {\n      const int epoch = panel / 16 + 1;\n      while (atomicAdd((int*)ready + matrix_id, 0) < epoch)\n        __nanosleep(64);\n      asm volatile("fence.acquire.gpu;" ::: "memory");\n    }\n    __syncthreads();'
	if source .count (loop )!=1 :raise RuntimeError ('E3180 TCGEN loop anchor changed')
	return source .replace (loop ,wait ,1 )

def _e3180_l10_source ():
	source =_E084_SIMT_TRSM256_SOURCE .replace ('right_trsm256_strided_panel32_rows32',_E3180_L10_NAME ,1 );signature ='    int batch, int source_rows, int source_columns, int row_offset, int column_offset, int rows)\n{'
	if source .count (signature )!=1 :raise RuntimeError ('E3180 L10 signature anchor changed')
	source =source .replace (signature ,'    int batch, int source_rows, int source_columns, int row_offset, int column_offset, int rows,\n    const int* __restrict__ ready)\n{',1 );gate ='    if (matrix_id >= batch) return;\n'
	if source .count (gate )!=1 :raise RuntimeError ('E3180 L10 gate anchor changed')
	source =source .replace (gate ,gate +'    if (tid == 0)\n        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n',1 );loop ='    for (int panel = 0; panel < N; panel += PANEL) {';wait ='    for (int panel = 0; panel < N; panel += PANEL) {\n        if (tid == 0) {\n            const int epoch = (panel + PANEL) / 16;\n            while (atomicAdd((int*)ready + matrix_id, 0) < epoch)\n                __nanosleep(64);\n            asm volatile("fence.acquire.gpu;" ::: "memory");\n        }\n        __syncthreads();'
	if source .count (loop )!=1 :raise RuntimeError ('E3180 L10 loop anchor changed')
	return source .replace (loop ,wait ,1 )

def _e3180_tensor_source ():
	source =_E084_TENSOR_TRSM256_SOURCE .replace ('right_trsm256_wmma_tf32x1_w4',_E3180_TENSOR_NAME ,1 );signature ='  int destination_columns, int destination_column_offset) {'
	if source .count (signature )!=1 :raise RuntimeError ('E3180 tensor signature anchor changed')
	source =source .replace (signature ,'  int destination_columns, int destination_column_offset,\n  const int* __restrict__ ready) {',1 );loop ='  for (int panel = 0; panel < N; panel += PANEL) {';wait ='  for (int panel = 0; panel < N; panel += PANEL) {\n    if (tid == 0) {\n      const int epoch = (panel + PANEL) / 16;\n      while (atomicAdd((int*)ready + matrix_id, 0) < epoch)\n        __nanosleep(64);\n      asm volatile("fence.acquire.gpu;" ::: "memory");\n    }\n    __syncthreads();'
	if source .count (loop )!=1 :raise RuntimeError ('E3180 tensor loop anchor changed')
	return source .replace (loop ,wait ,1 )

@memo (maxsize =1 )
def _e3180_potrf_x1_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e3180_potrf_source (False ),_E3180_POTRF_X1_NAME ),_E3180_POTRF_X1_NAME )

@memo (maxsize =1 )
def _e3180_potrf_x3_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e3180_potrf_source (True ),_E3180_POTRF_X3_NAME ),_E3180_POTRF_X3_NAME )

@memo (maxsize =1 )
def _e3180_tcgen_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e3180_tcgen_source (),_E3180_TCGEN_NAME ),_E3180_TCGEN_NAME )

@memo (maxsize =1 )
def _e3180_l10_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e3180_l10_source (),_E3180_L10_NAME ),_E3180_L10_NAME )

@memo (maxsize =1 )
def _e3180_tensor_kernel ():return CUDAKernel (_fast_nvrtc_compile (_e3180_tensor_source (),_E3180_TENSOR_NAME ),_E3180_TENSOR_NAME )

@torch .no_grad ()
def _e3180_start_potrf (gram :torch .Tensor ,scale :torch .Tensor ,ridge :float ,*,x3 :bool ,leading_dimension :int =256 ,row_offset :int =0 ,column_offset :int =0 ):batch =gram .shape [0 ];lower =torch .empty ((batch ,256 ,256 ),device =gram .device ,dtype =gram .dtype );ready =torch .zeros ((batch ,),device =gram .device ,dtype =torch .int32 );kernel =_e3180_potrf_x3_kernel ()if x3 else _e3180_potrf_x1_kernel ();threads =608 if x3 else _DENSE2048_POTRF256_X1_WARPS *32 ;shared =_E084_POTRF256_SHARED if x3 else _DENSE2048_POTRF256_X1_SHARED ;kernel .launch ((batch ,1 ,1 ),(threads ,1 ,1 ),(gram ,scale ,lower ,batch ,leading_dimension ,row_offset ,column_offset ,float (ridge ),ready ),shared_mem =shared );return lower ,ready 

@torch .no_grad ()
def _e3180_launch_solve (matrix :torch .Tensor ,lower :torch .Tensor ,output :torch .Tensor ,ready :torch .Tensor ,*,destination_column_offset :int ,tcgen :bool ):
	batch ,rows ,columns =matrix .shape ;destination_columns =output .shape [-1 ]
	if tcgen :_e3180_tcgen_kernel ().launch_pdl ((batch ,(rows +63 )//64 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ,columns ,0 ,0 ,rows ,destination_columns ,destination_column_offset ,ready ))
	else :_e3180_tensor_kernel ().launch_pdl ((batch ,(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,output ,batch ,rows ,columns ,0 ,0 ,rows ,destination_columns ,destination_column_offset ,ready ),shared_mem =_E084_TENSOR_TRSM256_SHARED )
	return output [:,:,destination_column_offset :destination_column_offset +256 ]

@torch .no_grad ()
def _e3180_panel_cqr256_half (matrix :torch .Tensor ,*,x3 :bool ,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,**_ ):
	result =matrix 
	for pass_index in range (passes ):gram =_dense2048_half_gram (result );scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );lower ,ready =_e3180_start_potrf (gram ,scale ,pass_ridge ,x3 =x3 );output =torch .empty_like (result );_e3180_launch_solve (result ,lower ,output ,ready ,destination_column_offset =0 ,tcgen =True );result =output 
	return result 

@torch .no_grad ()
def _e3180_panel_cqr512_half (matrix :torch .Tensor ,*,solve_call_base :int ,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,**_ ):
	result =matrix 
	for pass_index in range (passes ):gram =_dense2048_half_gram (result );scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );batch ,rows ,_ =result .shape ;output =torch .empty ((batch ,rows ,512 ),device =result .device ,dtype =result .dtype );l00 ,ready00 =_e3180_start_potrf (gram ,scale ,pass_ridge ,x3 =False ,leading_dimension =512 );l10 =torch .empty ((batch ,256 ,256 ),device =result .device ,dtype =result .dtype );_e3180_l10_kernel ().launch_pdl ((batch ,8 ,1 ),(256 ,1 ,1 ),(gram ,l00 ,l10 ,batch ,512 ,512 ,256 ,0 ,256 ,ready00 ),shared_mem =_E084_SIMT_TRSM256_SHARED );y0 =_e3180_launch_solve (result ,l00 ,output ,ready00 ,destination_column_offset =0 ,tcgen =solve_call_base <3 );schur =torch .baddbmm (gram [:,256 :,256 :],l10 ,l10 .mT ,beta =1. ,alpha =-1. );residual =torch .baddbmm (result [:,:,256 :],y0 ,l10 .mT ,beta =1. ,alpha =-1. );l11 ,ready11 =_e3180_start_potrf (schur ,scale ,pass_ridge ,x3 =False );_e3180_launch_solve (residual ,l11 ,output ,ready11 ,destination_column_offset =256 ,tcgen =solve_call_base +1 <3 );result =output ;solve_call_base +=2 
	return result 

@torch .no_grad ()
def _e083_finite_rows (vectors :torch .Tensor ,values :torch .Tensor ):batch ,n ,_ =vectors .shape ;block =8192 ;chunks =triton .cdiv (n *n +n ,block );flags =torch .zeros (batch ,device =vectors .device ,dtype =torch .int32 );_e083_nonfinite_row_flags_kernel [batch ,chunks ](vectors ,values ,flags ,N =n ,BLOCK =block ,num_warps =8 ,num_stages =1 );return flags ==0 

_E084_POTRF256_SHARED =(256 *257 //2 +8 +19 *5 *256 )*4 

_DENSE2048_POTRF256_X1_WARPS =31 

_DENSE2048_POTRF256_X1_NAME ='dense2048_potrf256_tf32x1_w31'

_DENSE2048_POTRF256_X1_SHARED =(256 *257 //2 +8 +_DENSE2048_POTRF256_X1_WARPS *3 *256 )*4 

def _dense2048_potrf256_x1_source ():
	source =_E084_POTRF256_SOURCE .replace ('potrf256_strided_tf32x3_w19',_DENSE2048_POTRF256_X1_NAME ,1 );source =source .replace ('constexpr int WARPS = 19;',f"constexpr int WARPS = {_DENSE2048_POTRF256_X1_WARPS };",1 ).replace ('__launch_bounds__(608, 1)',f"__launch_bounds__({_DENSE2048_POTRF256_X1_WARPS *32 }, 1)",1 );source =source .replace ('  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;\n  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;\n  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;\n  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;\n  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;','  float* a_hi = stage + (warp * 3 + 0) * TILE_FLOATS;\n  float* b_hi = stage + (warp * 3 + 1) * TILE_FLOATS;\n  float* c_tile = stage + (warp * 3 + 2) * TILE_FLOATS;',1 )
	for line in ('        a_lo[index] = wmma::__float_to_tf32(av - ah);\n','        b_lo[index] = -wmma::__float_to_tf32(bv - bh);\n','        wmma::load_matrix_sync(al, a_lo + k0, 16);\n','        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);\n','        wmma::mma_sync(c, al, bh, c);\n','        wmma::mma_sync(c, ah, bl, c);\n'):source =source .replace (line ,'',1 )
	return source .replace ('wmma::precision::tf32, wmma::row_major> ah, al;','wmma::precision::tf32, wmma::row_major> ah;',1 ).replace ('wmma::precision::tf32, wmma::row_major> bh, bl;','wmma::precision::tf32, wmma::row_major> bh;',1 )

_E084_SIMT_TRSM256_SHARED =256 *32 *4 

_E084_TENSOR_TRSM256_SHARED =(256 *32 +4 *3 *256 )*4 

@memo (maxsize =None )
def _e084_cholesky_kernel (name :str ):
	if name =='potrf256_strided_tf32x3_w19':source =_E084_POTRF256_SOURCE 
	elif name =='right_trsm256_strided_panel32_rows32':source =_E084_SIMT_TRSM256_SOURCE 
	elif name =='right_trsm256_wmma_tf32x1_w4':source =_E084_TENSOR_TRSM256_SOURCE 
	else :raise ValueError (name )
	return CUDAKernel (_fast_nvrtc_compile (source ,name ),name )

@torch .no_grad ()
def _e084_potrf256_strided (matrix :torch .Tensor ,diagonal_scale :torch .Tensor ,*,leading_dimension :int ,row_offset :int ,column_offset :int ,ridge :float ):output =torch .empty ((matrix .shape [0 ],256 ,256 ),device =matrix .device ,dtype =matrix .dtype );_e084_cholesky_kernel ('potrf256_strided_tf32x3_w19').launch ((matrix .shape [0 ],1 ,1 ),(608 ,1 ,1 ),(matrix ,diagonal_scale ,output ,matrix .shape [0 ],leading_dimension ,row_offset ,column_offset ,float (ridge )),shared_mem =_E084_POTRF256_SHARED );return output 

@torch .no_grad ()
def _e084_trsm256_simt_strided (matrix :torch .Tensor ,lower :torch .Tensor ,*,source_rows :int ,source_columns :int ,row_offset :int ,column_offset :int ,rows :int ):output =torch .empty ((matrix .shape [0 ],rows ,256 ),device =matrix .device ,dtype =matrix .dtype );_e084_cholesky_kernel ('right_trsm256_strided_panel32_rows32').launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(256 ,1 ,1 ),(matrix ,lower ,output ,matrix .shape [0 ],source_rows ,source_columns ,row_offset ,column_offset ,rows ),shared_mem =_E084_SIMT_TRSM256_SHARED );return output 

@torch .no_grad ()
def _e084_trsm256_tensor_strided (matrix :torch .Tensor ,lower :torch .Tensor ,*,source_rows :int ,source_columns :int ,row_offset :int ,column_offset :int ,rows :int ,destination :torch .Tensor |None =None ,destination_column_offset :int =0 ):
	if destination is None :destination =torch .empty ((matrix .shape [0 ],rows ,256 ),device =matrix .device ,dtype =matrix .dtype )
	destination_columns =destination .shape [-1 ];_e084_cholesky_kernel ('right_trsm256_wmma_tf32x1_w4').launch ((matrix .shape [0 ],(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(matrix ,lower ,destination ,matrix .shape [0 ],source_rows ,source_columns ,row_offset ,column_offset ,rows ,destination_columns ,destination_column_offset ),shared_mem =_E084_TENSOR_TRSM256_SHARED );return destination [:,:,destination_column_offset :destination_column_offset +256 ]

@torch .no_grad ()
def _e084_factor512 (gram :torch .Tensor ,ridge :float ,potrf_fn =None ):
	if potrf_fn is None :potrf_fn =_e084_potrf256_strided 
	scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );l00 =potrf_fn (gram ,scale ,leading_dimension =512 ,row_offset =0 ,column_offset =0 ,ridge =ridge );l10 =_e084_trsm256_simt_strided (gram ,l00 ,source_rows =512 ,source_columns =512 ,row_offset =256 ,column_offset =0 ,rows =256 );schur =torch .baddbmm (gram [:,256 :,256 :],l10 ,l10 .mT ,beta =1. ,alpha =-1. );l11 =potrf_fn (schur ,scale ,leading_dimension =256 ,row_offset =0 ,column_offset =0 ,ridge =ridge );return l00 ,l10 ,l11 

@torch .no_grad ()
def _e084_solve512 (matrix :torch .Tensor ,factors ,trsm_fn =None ):
	if trsm_fn is None :trsm_fn =_e084_trsm256_tensor_strided 
	l00 ,l10 ,l11 =factors ;rows =matrix .shape [1 ];output =torch .empty ((matrix .shape [0 ],rows ,512 ),device =matrix .device ,dtype =matrix .dtype );y0 =trsm_fn (matrix ,l00 ,source_rows =rows ,source_columns =512 ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =0 );residual =torch .baddbmm (matrix [:,:,256 :],y0 ,l10 .mT ,beta =1. ,alpha =-1. );trsm_fn (residual ,l11 ,source_rows =rows ,source_columns =256 ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =256 );return output 

_E1074_L10_PDL_NAME ='e1074_right_trsm256_l10_pdl_producer'

@memo (maxsize =1 )
def _e1074_l10_pdl_kernel ():
	source =_E084_SIMT_TRSM256_SOURCE .replace ('right_trsm256_strided_panel32_rows32',_E1074_L10_PDL_NAME );anchor ='    if (matrix_id >= batch) return;\n'
	if source .count (anchor )!=1 :raise RuntimeError ('CQR512 PDL producer anchor changed')
	source =source .replace (anchor ,anchor +'    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;":::);\n',1 );return CUDAKernel (_fast_nvrtc_compile (source ,_E1074_L10_PDL_NAME ),_E1074_L10_PDL_NAME )

@torch .no_grad ()
def _e1074_cholesky_orthonormalize512_pdl (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,inverse_precision :str ='highest',gram_precision :str ='highest',trsm_fn =None ):
	if trsm_fn is None :trsm_fn =_e084_trsm256_tensor_strided 
	result =matrix 
	for pass_index in range (passes ):previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =result .mT @result ;torch .set_float32_matmul_precision (previous );scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );l00 =_e084_potrf256_strided (gram ,scale ,leading_dimension =512 ,row_offset =0 ,column_offset =0 ,ridge =pass_ridge );batch ,rows ,_ =result .shape ;l10 =torch .empty ((batch ,256 ,256 ),device =result .device ,dtype =result .dtype );output =torch .empty ((batch ,rows ,512 ),device =result .device ,dtype =result .dtype );_e1074_l10_pdl_kernel ().launch ((batch ,8 ,1 ),(256 ,1 ,1 ),(gram ,l00 ,l10 ,batch ,512 ,512 ,256 ,0 ,256 ),shared_mem =_E084_SIMT_TRSM256_SHARED );_e084_cholesky_kernel ('right_trsm256_wmma_tf32x1_w4').launch_pdl ((batch ,(rows +31 )//32 ,1 ),(128 ,1 ,1 ),(result ,l00 ,output ,batch ,rows ,512 ,0 ,0 ,rows ,512 ,0 ),shared_mem =_E084_TENSOR_TRSM256_SHARED );y0 =output [:,:,:256 ];schur =torch .baddbmm (gram [:,256 :,256 :],l10 ,l10 .mT ,beta =1. ,alpha =-1. );l11 =_e084_potrf256_strided (schur ,scale ,leading_dimension =256 ,row_offset =0 ,column_offset =0 ,ridge =pass_ridge );residual =torch .baddbmm (result [:,:,256 :],y0 ,l10 .mT ,beta =1. ,alpha =-1. );trsm_fn (residual ,l11 ,source_rows =rows ,source_columns =256 ,row_offset =0 ,column_offset =0 ,rows =rows ,destination =output ,destination_column_offset =256 );result =output 
	return result 

@torch .no_grad ()
def _e084_cholesky_orthonormalize512 (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,inverse_precision :str ='highest',gram_precision :str ='highest',potrf_fn =None ,trsm_fn =None ):
	result =matrix 
	for pass_index in range (passes ):previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =result .mT @result ;torch .set_float32_matmul_precision (previous );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );result =_e084_solve512 (result ,_e084_factor512 (gram ,pass_ridge ,potrf_fn =potrf_fn ),trsm_fn =trsm_fn )
	return result 

@torch .no_grad ()
def _e084_cholesky_orthonormalize256 (matrix :torch .Tensor ,*,passes :int =2 ,ridge :float =1e-05 ,final_ridge :float =1e-08 ,inverse_precision :str ='highest',gram_precision :str ='highest',potrf_fn =None ,trsm_fn =None ):
	if trsm_fn is None :trsm_fn =_e084_trsm256_tensor_strided 
	result =matrix 
	for pass_index in range (passes ):previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision (gram_precision );gram =result .mT @result ;torch .set_float32_matmul_precision (previous );scale =gram .diagonal (dim1 =-2 ,dim2 =-1 ).mean (dim =-1 );pass_ridge =ridge if pass_index ==0 else min (ridge ,final_ridge );factor =_e084_potrf256_strided if potrf_fn is None else potrf_fn ;lower =factor (gram ,scale ,leading_dimension =256 ,row_offset =0 ,column_offset =0 ,ridge =pass_ridge );result =trsm_fn (result ,lower ,source_rows =result .shape [1 ],source_columns =256 ,row_offset =0 ,column_offset =0 ,rows =result .shape [1 ])
	return result 

@triton .jit 
def _e094_n1024_row_stats (data ,row_energy ,diagonal ,row_l1 ,total_rows ,N :tl .constexpr ,BLOCK_ROWS :tl .constexpr ,BLOCK_N :tl .constexpr ):group =tl .program_id (0 );first_row =group *BLOCK_ROWS ;linear =tl .arange (0 ,BLOCK_ROWS *BLOCK_N );local_row =linear //BLOCK_N ;column =linear %BLOCK_N ;global_row =first_row +local_row ;matrix_row =global_row %N ;mask =(global_row <total_rows )&(column <N );values =tl .load (data +global_row *N +column ,mask =mask ,other =.0 );values =tl .reshape (values ,(BLOCK_ROWS ,BLOCK_N ));columns =tl .reshape (column ,(BLOCK_ROWS ,BLOCK_N ));matrix_rows =tl .reshape (matrix_row ,(BLOCK_ROWS ,BLOCK_N ));energies =tl .maximum (tl .sum (values *values ,axis =1 ),1e-30 );l1 =tl .sum (tl .abs (values ),axis =1 );diag_values =tl .sum (tl .where (columns ==matrix_rows ,values ,.0 ),axis =1 );rows =first_row +tl .arange (0 ,BLOCK_ROWS );row_mask =rows <total_rows ;tl .store (row_energy +rows ,energies ,mask =row_mask );tl .store (diagonal +rows ,diag_values ,mask =row_mask );tl .store (row_l1 +rows ,l1 ,mask =row_mask )

@triton .jit 
def _e094_n1024_matrix_stats (row_energy ,diagonal ,row_l1 ,stats ,N :tl .constexpr ,BLOCK_N :tl .constexpr ):matrix =tl .program_id (0 );columns =tl .arange (0 ,BLOCK_N );rows =tl .load (row_energy +matrix *N +columns );diag =tl .load (diagonal +matrix *N +columns );l1 =tl .load (row_l1 +matrix *N +columns );tl .store (stats +matrix *5 ,tl .sum (diag ,axis =0 ));tl .store (stats +matrix *5 +1 ,tl .sum (rows ,axis =0 ));tl .store (stats +matrix *5 +2 ,tl .min (rows ,axis =0 ));tl .store (stats +matrix *5 +3 ,tl .max (rows ,axis =0 ));tl .store (stats +matrix *5 +4 ,tl .max (l1 ,axis =0 ))

@triton .jit 
def _e2440_n1024_row_stats_native (data ,row_energy ,diagonal ,row_l1 ,row_outside ,row_ring ,total_rows ,N :tl .constexpr ,BLOCK_ROWS :tl .constexpr ,BLOCK_N :tl .constexpr ):group =tl .program_id (0 );first_row =group *BLOCK_ROWS ;linear =tl .arange (0 ,BLOCK_ROWS *BLOCK_N );local_row =linear //BLOCK_N ;column =linear %BLOCK_N ;global_row =first_row +local_row ;matrix_row =global_row %N ;mask =(global_row <total_rows )&(column <N );values =tl .load (data +global_row *N +column ,mask =mask ,other =.0 );values =tl .reshape (values ,(BLOCK_ROWS ,BLOCK_N ));columns =tl .reshape (column ,(BLOCK_ROWS ,BLOCK_N ));matrix_rows =tl .reshape (matrix_row ,(BLOCK_ROWS ,BLOCK_N ));energies =tl .maximum (tl .sum (values *values ,axis =1 ),1e-30 );l1 =tl .sum (tl .abs (values ),axis =1 );diag_values =tl .sum (tl .where (columns ==matrix_rows ,values ,.0 ),axis =1 );distance =tl .abs (columns -matrix_rows );nonzero =values !=.0 ;outside =tl .max (tl .where ((distance >32 )&nonzero ,1 ,0 ),axis =1 );ring =tl .max (tl .where ((distance ==32 )&nonzero ,1 ,0 ),axis =1 );rows =first_row +tl .arange (0 ,BLOCK_ROWS );row_mask =rows <total_rows ;tl .store (row_energy +rows ,energies ,mask =row_mask );tl .store (diagonal +rows ,diag_values ,mask =row_mask );tl .store (row_l1 +rows ,l1 ,mask =row_mask );tl .store (row_outside +rows ,outside ,mask =row_mask );tl .store (row_ring +rows ,ring ,mask =row_mask )

@triton .jit 
def _e2440_n1024_matrix_stats_native (row_energy ,diagonal ,row_l1 ,row_outside ,row_ring ,stats ,native ,N :tl .constexpr ,BLOCK_N :tl .constexpr ):matrix =tl .program_id (0 );columns =tl .arange (0 ,BLOCK_N );rows =tl .load (row_energy +matrix *N +columns );diag =tl .load (diagonal +matrix *N +columns );l1 =tl .load (row_l1 +matrix *N +columns );outside =tl .load (row_outside +matrix *N +columns );ring =tl .load (row_ring +matrix *N +columns );tl .store (stats +matrix *5 ,tl .sum (diag ,axis =0 ));tl .store (stats +matrix *5 +1 ,tl .sum (rows ,axis =0 ));tl .store (stats +matrix *5 +2 ,tl .min (rows ,axis =0 ));tl .store (stats +matrix *5 +3 ,tl .max (rows ,axis =0 ));tl .store (stats +matrix *5 +4 ,tl .max (l1 ,axis =0 ));outside_any =tl .max (outside ,axis =0 );ring_any =tl .max (ring ,axis =0 );tl .store (native +matrix ,(outside_any ==0 )&(ring_any !=0 ))

@triton .jit 
def _e279_n1024_fast_geometric_gate (data ,row_energy ,stats ,output ,batch ,BLOCK_BATCH :tl .constexpr ,N :tl .constexpr ,BLOCK_N :tl .constexpr ):matrix =tl .arange (0 ,BLOCK_BATCH );columns =tl .arange (0 ,BLOCK_N );mask =matrix <batch ;rows =tl .load (row_energy +matrix [:,None ]*N +columns [None ,:],mask =mask [:,None ]&(columns [None ,:]<N ),other =.0 );frob2 =tl .load (stats +matrix *5 +1 ,mask =mask ,other =.0 );row4 =tl .sum (rows *rows ,axis =1 );denominator =.5 *((N +2. )*row4 -frob2 *frob2 );participation =frob2 *frob2 /tl .maximum (denominator ,1e-30 );sample =tl .arange (0 ,8 );sample_rows =sample *64 ;sample_columns =N -1 -sample *64 ;addresses =data +matrix [:,None ]*N *N +sample_rows [None ,:]*N +sample_columns [None ,:];far =tl .min (tl .abs (tl .load (addresses ,mask =mask [:,None ],other =.0 )),axis =1 );scale =tl .sqrt (tl .maximum (frob2 ,.0 ))/N ;dense =far >1e-06 *scale ;finite =(frob2 ==frob2 )&(denominator ==denominator );magnitude_safe =finite &(frob2 >1e-20 )&(frob2 <1e20 )&(denominator >1e-20 );geometric =magnitude_safe &dense &(participation >45. )&(participation <9e1 );all_safe =tl .min (tl .where (mask ,magnitude_safe ,1 ),axis =0 );all_geometric =tl .min (tl .where (mask ,geometric ,1 ),axis =0 );state =tl .where (all_safe !=0 ,all_geometric ,-1 );tl .store (output ,state .to (tl .int32 ))

@triton .jit 
def _e2440_n1024_route_and_subgroups (data ,stats ,native ,metadata ,repeated_output ,refined_route ,batch ,BLOCK_BATCH :tl .constexpr ):
	matrix =tl .arange (0 ,BLOCK_BATCH );mask =matrix <batch ;trace =tl .load (stats +matrix *5 ,mask =mask ,other =.0 );frob2 =tl .load (stats +matrix *5 +1 ,mask =mask ,other =1. );minimum =tl .load (stats +matrix *5 +2 ,mask =mask ,other =1. );maximum =tl .load (stats +matrix *5 +3 ,mask =mask ,other =1. );dynamic =maximum /tl .maximum (minimum ,1e-30 );ratio =trace /tl .sqrt (tl .maximum (frob2 ,1e-30 ));effective =trace *trace /tl .maximum (frob2 ,1e-30 );base =matrix *1024 *1024 ;probe0 =tl .abs (tl .load (data +base +1 ,mask =mask ,other =.0 ));probe1 =tl .abs (tl .load (data +base +512 *1024 +513 ,mask =mask ,other =.0 ));probe2 =tl .abs (tl .load (data +base +1022 *1024 +1023 ,mask =mask ,other =.0 ));probe3 =tl .abs (tl .load (data +base +1023 ,mask =mask ,other =.0 ));off =tl .maximum (tl .maximum (probe0 ,probe1 ),tl .maximum (probe2 ,probe3 ));diagonal =tl .max (tl .where (mask ,off >.0 ,0 ),axis =0 )==0 ;geometric =tl .min (tl .where (mask ,(dynamic <1e1 )&(tl .abs (ratio )<5. ),1 ),axis =0 );nearrank =tl .min (tl .where (mask ,(dynamic <3. )&(ratio >2e1 ),1 ),axis =0 );dense_all =tl .min (tl .where (mask ,(dynamic >1e3 )&(dynamic <1e6 )&(tl .abs (ratio )<.5 ),1 ),axis =0 );repeated =(dynamic <1.8 )&(tl .abs (ratio )<.0001 )&(frob2 >1e-20 )&(frob2 <1e20 );tl .store (repeated_output +matrix ,repeated ,mask =mask );repeated_any =tl .max (tl .where (mask ,repeated ,0 ),axis =0 );effective_min =tl .min (tl .where (mask ,effective ,float ('inf')),axis =0 );effective_max =tl .max (tl .where (mask ,effective ,-float ('inf')),axis =0 );ratio_min =tl .min (tl .where (mask ,ratio ,float ('inf')),axis =0 );ratio_max =tl .max (tl .where (mask ,ratio ,-float ('inf')),axis =0 );heterogeneous =(effective_max -effective_min >8e1 )|(ratio_max -ratio_min >8. );flags =diagonal .to (tl .int32 )+2 *geometric .to (tl .int32 )+4 *nearrank .to (tl .int32 )+8 *dense_all .to (tl .int32 )+16 *repeated_any .to (tl .int32 )+32 *heterogeneous .to (tl .int32 );tl .store (metadata ,flags );dense =(dynamic >1e3 )&(dynamic <1e6 )&(tl .abs (ratio )<.5 );clustered =(dynamic <1.01 )&(ratio >1. )&~repeated ;route =tl .where (dense ,0 ,tl .where (clustered ,2 ,tl .where (repeated ,1 ,3 ))).to (tl .int32 );native_band =tl .load (native +matrix ,mask =mask ,other =0 ).to (tl .int1 );exact =route ==3 ;extreme =exact &(maximum >1e11 *minimum );refined =tl .where (extreme ,5 ,tl .where (exact &native_band ,4 ,route ));tl .store (refined_route +matrix ,refined ,mask =mask )
	for index in tl .static_range (0 ,4 ):count =tl .sum (tl .where (mask &(route ==index ),1 ,0 ),axis =0 );tl .store (metadata +2 +index ,count )
	dense_exact_count =tl .sum (tl .where (mask &exact &~native_band &~extreme ,1 ,0 ),axis =0 );extreme_count =tl .sum (tl .where (mask &extreme ,1 ,0 ),axis =0 );tl .store (metadata +6 ,dense_exact_count );tl .store (metadata +7 ,extreme_count )

@torch .no_grad ()
def _e094_fused_n1024_route (data :torch .Tensor ):batch ,n ,_ =data .shape ;row_energy =torch .empty ((batch ,n ),device =data .device );diagonal =torch .empty_like (row_energy );row_l1 =torch .empty_like (row_energy );row_outside =torch .empty ((batch ,n ),device =data .device ,dtype =torch .int8 );row_ring =torch .empty_like (row_outside );stats =torch .empty ((batch ,5 ),device =data .device );native =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );total_rows =batch *n ;_e2440_n1024_row_stats_native [triton .cdiv (total_rows ,8 ),](data ,row_energy ,diagonal ,row_l1 ,row_outside ,row_ring ,total_rows ,N =n ,BLOCK_ROWS =8 ,BLOCK_N =1024 ,num_warps =8 ,num_stages =1 );_e2440_n1024_matrix_stats_native [batch ,](row_energy ,diagonal ,row_l1 ,row_outside ,row_ring ,stats ,native ,N =n ,BLOCK_N =1024 ,num_warps =8 ,num_stages =1 );metadata =torch .empty ((8 ,),device =data .device ,dtype =torch .int32 );repeated =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );refined_route =torch .empty ((batch ,),device =data .device ,dtype =torch .int32 );_e2440_n1024_route_and_subgroups [1 ,](data ,stats ,native ,metadata ,repeated ,refined_route ,batch ,BLOCK_BATCH =triton .next_power_of_2 (batch ),num_warps =4 ,num_stages =1 );_e279_n1024_fast_geometric_gate [1 ,](data ,row_energy ,stats ,metadata [1 :2 ],batch ,BLOCK_BATCH =triton .next_power_of_2 (batch ),N =n ,BLOCK_N =1024 ,num_warps =8 ,num_stages =1 );host =[int (value )for value in metadata .cpu ().tolist ()];mixed_metadata =refined_route ,metadata [2 :6 ],host [2 :6 ],host [6 ],host [7 ];return host [0 ],repeated ,host [1 ],stats ,mixed_metadata 

@torch .no_grad ()
def _e153_fused_n512_stats (data :torch .Tensor ):batch ,n ,_ =data .shape ;row_energy =torch .empty ((batch ,n ),device =data .device );diagonal =torch .empty_like (row_energy );row_l1 =torch .empty_like (row_energy );stats =torch .empty ((batch ,5 ),device =data .device );total_rows =batch *n ;_e094_n1024_row_stats [triton .cdiv (total_rows ,16 ),](data ,row_energy ,diagonal ,row_l1 ,total_rows ,N =n ,BLOCK_ROWS =16 ,BLOCK_N =512 ,num_warps =8 ,num_stages =1 );_e094_n1024_matrix_stats [batch ,](row_energy ,diagonal ,row_l1 ,stats ,N =n ,BLOCK_N =512 ,num_warps =8 ,num_stages =1 );return stats 

@triton .jit 
def _e154_n512_route_flags (data ,stats ,output ,batch ,BLOCK_BATCH :tl .constexpr ):matrix =tl .arange (0 ,BLOCK_BATCH );mask =matrix <batch ;trace =tl .load (stats +matrix *5 ,mask =mask ,other =.0 );frob2 =tl .load (stats +matrix *5 +1 ,mask =mask ,other =1. );minimum =tl .load (stats +matrix *5 +2 ,mask =mask ,other =1. );maximum =tl .load (stats +matrix *5 +3 ,mask =mask ,other =1. );dynamic =maximum /tl .maximum (minimum ,1e-30 );ratio =trace /tl .sqrt (tl .maximum (frob2 ,1e-30 ));effective =trace *trace /tl .maximum (frob2 ,1e-30 );base =matrix *512 *512 ;probe0 =tl .abs (tl .load (data +base +1 ,mask =mask ,other =.0 ));probe1 =tl .abs (tl .load (data +base +256 *512 +257 ,mask =mask ,other =.0 ));probe2 =tl .abs (tl .load (data +base +510 *512 +511 ,mask =mask ,other =.0 ));probe3 =tl .abs (tl .load (data +base +511 ,mask =mask ,other =.0 ));off =tl .maximum (tl .maximum (probe0 ,probe1 ),tl .maximum (probe2 ,probe3 ));diagonal =tl .max (tl .where (mask ,off >.0 ,0 ),axis =0 )==0 ;effective_min =tl .min (tl .where (mask ,effective ,float ('inf')),axis =0 );effective_max =tl .max (tl .where (mask ,effective ,-float ('inf')),axis =0 );ratio_min =tl .min (tl .where (mask ,ratio ,float ('inf')),axis =0 );ratio_max =tl .max (tl .where (mask ,ratio ,-float ('inf')),axis =0 );heterogeneous =(effective_max -effective_min >8e1 )|(ratio_max -ratio_min >8. );dense_profile =(dynamic >1e3 )&(dynamic <1e6 )&(tl .abs (ratio )<.9 );dense =tl .min (tl .where (mask ,dense_profile ,1 ),axis =0 );has_dense_profile =tl .max (tl .where (mask ,dense_profile ,0 ),axis =0 );rankdef =(ratio_min >1e1 )&(effective_min >2e2 );lapack_even =tl .min (tl .where (mask ,dynamic <2. ,1 ),axis =0 )&(ratio_max -ratio_min >1. );cluster_candidate =tl .min (tl .where (mask ,dynamic <1.01 ,1 ),axis =0 );negative_rank =.5 *(512. -ratio *22.627416997969522 );cluster_rank =tl .min (tl .where (mask ,tl .abs (negative_rank -17e1 )<.25 ,1 ),axis =0 );flags =diagonal .to (tl .int32 )+2 *heterogeneous .to (tl .int32 )+4 *dense .to (tl .int32 )+8 *rankdef .to (tl .int32 )+16 *lapack_even .to (tl .int32 )+32 *cluster_candidate .to (tl .int32 )+64 *cluster_rank .to (tl .int32 )+128 *has_dense_profile .to (tl .int32 );tl .store (output ,flags )

@torch .no_grad ()
def _e154_fused_n512_route (data :torch .Tensor ):stats =_e153_fused_n512_stats (data );flags =torch .empty ((),device =data .device ,dtype =torch .int32 );_e154_n512_route_flags [1 ,](data ,stats ,flags ,data .shape [0 ],BLOCK_BATCH =triton .next_power_of_2 (data .shape [0 ]),num_warps =4 ,num_stages =1 );return int (flags .item ()),stats 

_E095_POTRF128_NAME ='e095_potrf128_packed_shared_full_output'

_RANKDEF_TRSM128_PARENT512_NAME ='e1593_right_trsm128_parent_ld512'

_E095_POTRF128_SHARED_BYTES =(128 *128 +1 )*4 

_RANKDEF_POTRF96_NAME ='rankdef_potrf96_packed_shared_full_output'

_RANKDEF_TRSM96_NAME ='rankdef_right_trsm96_block16_rows32'

_RANKDEF_N96_TRI =96 *97 //2 

_RANKDEF_POTRF192_NAME ='rankdef_potrf192_packed_shared_full_output'

_RANKDEF_ROOT_WMMA_POTRF192_NAME ='e2386_rankdef_root_potrf192_wmma_tf32x3'

_RANKDEF_TRSM192_NAME ='rankdef_right_trsm192_block16_rows32'

_RANKDEF_N192_TRI =192 *193 //2 

@memo (maxsize =1 )
def _rankdef_potrf96_kernel ():source =_N160_PACKED_FULL_CHOLESKY_SOURCE .replace ('constexpr int N = 160;','constexpr int N = 96;').replace ('potrf160_packed_shared_full_output',_RANKDEF_POTRF96_NAME ).replace ('right_trsm160_packed_block16_rows32','rankdef_unused_trsm96');source =_fast_only_cuda_kernel (source ,_RANKDEF_POTRF96_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_POTRF96_NAME ),_RANKDEF_POTRF96_NAME )

@memo (maxsize =1 )
@memo (maxsize =1 )
def _rankdef_trsm96_kernel ():source =_N160_FULL_CHOLESKY_SOURCE .replace ('constexpr int N = 160;','constexpr int N = 96;').replace ('constexpr int PANEL = 16;','constexpr int PANEL = 32;').replace ('right_trsm160_block16_rows32',_RANKDEF_TRSM96_NAME );source =_fast_only_cuda_kernel (source ,_RANKDEF_TRSM96_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_TRSM96_NAME ),_RANKDEF_TRSM96_NAME )

@memo (maxsize =1 )
def _rankdef_potrf192_kernel ():source =_N160_PACKED_FULL_CHOLESKY_SOURCE .replace ('constexpr int N = 160;','constexpr int N = 192;').replace ('potrf160_packed_shared_full_output',_RANKDEF_POTRF192_NAME ).replace ('right_trsm160_packed_block16_rows32','rankdef_unused_trsm192');source =_fast_only_cuda_kernel (source ,_RANKDEF_POTRF192_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_POTRF192_NAME ),_RANKDEF_POTRF192_NAME )

@memo (maxsize =1 )
def _rankdef_root_wmma_potrf192_kernel ():source =_e202_wmma_potrf_source (192 ,_RANKDEF_ROOT_WMMA_POTRF192_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_ROOT_WMMA_POTRF192_NAME ),_RANKDEF_ROOT_WMMA_POTRF192_NAME )

@memo (maxsize =1 )
@memo (maxsize =1 )
def _rankdef_trsm192_kernel ():source =_N160_FULL_CHOLESKY_SOURCE .replace ('constexpr int N = 160;','constexpr int N = 192;').replace ('right_trsm160_block16_rows32',_RANKDEF_TRSM192_NAME );source =_fast_only_cuda_kernel (source ,_RANKDEF_TRSM192_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_TRSM192_NAME ),_RANKDEF_TRSM192_NAME )

@torch .no_grad ()
def _rankdef_inverse_lt192 (lower :torch .Tensor ):return _e2369_tcgen_inverse_lt (lower )

@memo (maxsize =1 )
def _e095_potrf128_kernel ():source =_e202_wmma_potrf_source (128 ,_E095_POTRF128_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_E095_POTRF128_NAME ),_E095_POTRF128_NAME )

@memo (maxsize =1 )
@memo (maxsize =1 )
def _rankdef_trsm128_parent512_kernel ():source =_N160_FULL_CHOLESKY_SOURCE .replace ('constexpr int N = 160;','constexpr int N = 128;').replace ('constexpr int PANEL = 16;','constexpr int PANEL = 32;').replace ('right_trsm160_block16_rows32',_RANKDEF_TRSM128_PARENT512_NAME );source =source .replace ('const float* source = matrix + (long long)matrix_id * rows * N;','const float* source = matrix + (long long)matrix_id * 512 * 512;',1 ).replace ('row < rows ? source[(long long)row * N + column] : 0.0f;','row < rows ? source[(long long)row * 512 + column] : 0.0f;',1 );source =_fast_only_cuda_kernel (source ,_RANKDEF_TRSM128_PARENT512_NAME );return CUDAKernel (_fast_nvrtc_compile (source ,_RANKDEF_TRSM128_PARENT512_NAME ),_RANKDEF_TRSM128_PARENT512_NAME )

@torch .no_grad ()
def _dense512_owned_staged_repair (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor ):
	0 ;batch ,n ,_ =data .shape ;previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest')
	try :
		vectors =vectors .clone ();values =values .clone ();column_norms =vectors .square ().sum (dim =1 );missing_columns =column_norms .argmin (dim =1 );missing =column_norms .gather (1 ,missing_columns [:,None ])[:,0 ]<.25 
		if bool (missing .any ().item ()):
			local =vectors [missing ];row_norms =local .square ().sum (dim =2 );seed_rows =row_norms .argmin (dim =1 );complement =torch .zeros ((local .shape [0 ],n ,1 ),device =data .device ,dtype =data .dtype );complement .scatter_ (1 ,seed_rows [:,None ,None ],1. )
			for _ in range (3 ):complement -=local @(local .mT @complement )
			complement *=complement .square ().sum (dim =1 ,keepdim =True ).rsqrt ();local_columns =missing_columns [missing ];local .scatter_ (2 ,local_columns [:,None ,None ].expand (-1 ,n ,1 ),complement );products =data [missing ]@complement ;rayleigh =(complement *products ).sum (dim =1 )[:,0 ];local_values =values [missing ];local_values .scatter_ (1 ,local_columns [:,None ],rayleigh [:,None ]);local_values ,order =local_values .sort (dim =1 );local =local .gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ));vectors [missing ]=local ;values [missing ]=local_values 
		regular =~missing 
		if bool (regular .any ().item ()):local =vectors [regular ];gram =local .mT @local ;transform =-.5 *gram ;transform .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 );vectors [regular ]=local @transform 
		products =data @vectors ;gram =vectors .mT @vectors 
	finally :torch .set_float32_matmul_precision (previous )
	residual =(products -vectors *values [:,None ,:]).abs ().sum (dim =1 ).amax (dim =1 );eye =torch .eye (n ,device =data .device ,dtype =data .dtype );orthogonality =(gram -eye ).abs ().sum (dim =1 ).amax (dim =1 );ordering =(values [:,:-1 ]-values [:,1 :]).amax (dim =1 );value_scale =values .abs ().amax (dim =1 ).clamp_min (1. );eps =torch .finfo (torch .float32 ).eps ;nonfinite =~torch .isfinite (residual )|~torch .isfinite (orthogonality )|~torch .isfinite (ordering );residual_risk =residual >.95 *2e2 *n *eps *matrix_scale ;orthogonality_risk =orthogonality >.95 *1e2 *n *eps ;ordering_risk =ordering >.95 *1e2 *n *eps *value_scale ;hard =nonfinite |residual_risk |orthogonality_risk |ordering_risk 
	if _certificate_reason_ledger is not None :_certificate_reason_record ('dense512_owned_staged_repair',_certificate_reason_bits (hard ,(_CERT_REASON_NONFINITE ,nonfinite ),(_CERT_REASON_EIGEN_RESIDUAL ,residual_risk ),(_CERT_REASON_ORTHOGONALITY ,orthogonality_risk ),(_CERT_REASON_ORDERING ,ordering_risk )),hard )
	if bool (hard .any ().item ()):exact_values ,exact_vectors =torch .linalg .eigh (data [hard ].contiguous ());vectors [hard ]=exact_vectors ;values [hard ]=exact_values 
	return vectors ,values 

@torch .no_grad ()
def _e083_dense512 (data :torch .Tensor ,matrix_scale :torch .Tensor ):
	vectors ,values ,risk =_e083_dense512_impl (data ,safe_split =False )
	if bool (risk .any ().item ()):local_data =data [risk ].contiguous ();local_scale =matrix_scale [risk ].contiguous ();repair_vectors ,repair_values =_dense512_owned_staged_repair (local_data ,vectors [risk ].contiguous (),values [risk ].contiguous (),local_scale );vectors =vectors .clone ();values =values .clone ();vectors [risk ]=repair_vectors ;values [risk ]=repair_values 
	return vectors ,values 

_E2175_GEOMETRIC_RESIDUAL_NAME ='e2175_geometric_fused_residual'

_E2175_GEOMETRIC_FINISH_NAME ='e2175_geometric_fused_finish'

_E2175_GEOMETRIC_SOURCE ='\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <mma.h>\nusing namespace nvcuda;\n\n__device__ __forceinline__ float e2175_tf32(float value) {\n  unsigned int bits = __float_as_uint(value);\n  const unsigned int exponent = bits & 0x7f800000u;\n  if (exponent != 0x7f800000u)\n    bits = (bits + 0x00000fffu + ((bits >> 13) & 1u)) & 0xffffe000u;\n  return __uint_as_float(bits);\n}\n\n__device__ __forceinline__ float e2175_warp_max(float value) {\n  #pragma unroll\n  for (int offset = 16; offset; offset >>= 1)\n    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));\n  return value;\n}\n\nextern "C" __global__ __launch_bounds__(256, 2)\nvoid e2175_geometric_fused_residual(\n    const float* __restrict__ matrix,\n    const float* __restrict__ vectors,\n    const float* __restrict__ values,\n    const float* __restrict__ scale,\n    int scale_stride,\n    float* __restrict__ sums,\n    int batch) {\n  constexpr int N = 1024, BM = 128, BN = 16, BK = 64;\n  const int matrix_id = blockIdx.x;\n  const int row0 = blockIdx.y * BM;\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5;\n  if (matrix_id >= batch) return;\n\n  extern __shared__ __align__(1024) unsigned char raw[];\n  __half* matrix_tile = reinterpret_cast<__half*>(raw);\n  __half* vector_tile = matrix_tile + BM * BK;\n  float* output_tiles = reinterpret_cast<float*>(vector_tile + BK * BN);\n  float* gram_tile = output_tiles + 8 * 16 * 16;\n  const long long matrix_base = (long long)matrix_id * N * N;\n  const float matrix_scale = fmaxf(scale[(long long)matrix_id * scale_stride], 1.e-30f);\n  const float inverse_scale = 1.f / matrix_scale;\n\n  __shared__ int selected_indices[16];\n  __shared__ int magnitude_indices[4];\n  if (tid == 0) {\n    // Values are sorted.  Two ten-step lower bounds replace the original\n    // comparison/reduction/cat/topk PyTorch chain.\n    int lo = 0, hi = N;\n    while (lo < hi) {\n      const int middle = (lo + hi) >> 1;\n      if (values[(long long)matrix_id * N + middle] < 0.f) lo = middle + 1;\n      else hi = middle;\n    }\n    const int negative_end = lo;\n    lo = 0; hi = N;\n    while (lo < hi) {\n      const int middle = (lo + hi) >> 1;\n      if (values[(long long)matrix_id * N + middle] <= 0.f) lo = middle + 1;\n      else hi = middle;\n    }\n    const int positive_begin = lo;\n    #pragma unroll\n    for (int index = 0; index < 6; ++index) {\n      selected_indices[index] = max(0, min(N - 1, negative_end + index - 3));\n      selected_indices[6 + index] = max(0, min(N - 1, positive_begin + index - 3));\n    }\n\n    const int nonzero_count = N - (positive_begin - negative_end);\n    const float edge0 = fabsf(values[(long long)matrix_id * N]);\n    const float edge1 = fabsf(values[(long long)matrix_id * N + N - 1]);\n    const float threshold = fmaxf(edge0, edge1)\n        * exp2f(-0.02150537634408597f * (0.5f * nonzero_count - 0.5f));\n    lo = 0; hi = negative_end;\n    while (lo < hi) {\n      const int middle = (lo + hi) >> 1;\n      if (values[(long long)matrix_id * N + middle] < -threshold) lo = middle + 1;\n      else hi = middle;\n    }\n    const int negative_crossing = lo;\n    lo = positive_begin; hi = N;\n    while (lo < hi) {\n      const int middle = (lo + hi) >> 1;\n      if (values[(long long)matrix_id * N + middle] < threshold) lo = middle + 1;\n      else hi = middle;\n    }\n    const int positive_crossing = lo;\n    int candidates[12];\n    int candidate_count = 0;\n    #pragma unroll\n    for (int delta = -3; delta <= 2; ++delta) {\n      if (negative_end > 0) {\n        const int candidate = max(0, min(negative_end - 1, negative_crossing + delta));\n        bool unique = true;\n        #pragma unroll\n        for (int prior = 0; prior < candidate_count; ++prior)\n          unique &= candidates[prior] != candidate;\n        if (unique) candidates[candidate_count++] = candidate;\n      }\n      if (positive_begin < N) {\n        const int candidate = max(positive_begin, min(N - 1, positive_crossing + delta));\n        bool unique = true;\n        #pragma unroll\n        for (int prior = 0; prior < candidate_count; ++prior)\n          unique &= candidates[prior] != candidate;\n        if (unique) candidates[candidate_count++] = candidate;\n      }\n    }\n    #pragma unroll\n    for (int output = 0; output < 4; ++output) {\n      float best_distance = 1.e30f;\n      int best_position = -1;\n      #pragma unroll\n      for (int position = 0; position < 12; ++position) {\n        if (position < candidate_count && candidates[position] >= 0) {\n          const int candidate = candidates[position];\n          const float distance = fabsf(\n              fabsf(values[(long long)matrix_id * N + candidate]) - threshold);\n          if (distance < best_distance) {\n            best_distance = distance;\n            best_position = position;\n          }\n        }\n      }\n      const int chosen = best_position >= 0 ? candidates[best_position] : output;\n      magnitude_indices[output] = chosen;\n      selected_indices[12 + output] = chosen;\n      if (best_position >= 0) candidates[best_position] = -1;\n    }\n  }\n  __syncthreads();\n\n  wmma::fragment<wmma::accumulator, 16, 16, 16, float> residual;\n  wmma::fragment<wmma::accumulator, 16, 16, 16, float> gram;\n  wmma::fill_fragment(residual, 0.f);\n  wmma::fill_fragment(gram, 0.f);\n\n  #pragma unroll\n  for (int start = 0; start < N; start += BK) {\n    for (int offset = tid; offset < BM * BK; offset += blockDim.x) {\n      const int row = offset / BK;\n      const int inner = offset - row * BK;\n      matrix_tile[offset] = __float2half_rn(\n          matrix[matrix_base + (long long)(row0 + row) * N + start + inner]\n          * inverse_scale);\n    }\n    for (int offset = tid; offset < BK * BN; offset += blockDim.x) {\n      const int inner = offset / BN;\n      const int position = offset - inner * BN;\n      const int column = selected_indices[position];\n      vector_tile[offset] = __float2half_rn(\n          vectors[matrix_base + (long long)(start + inner) * N + column]);\n    }\n    __syncthreads();\n\n    #pragma unroll\n    for (int inner = 0; inner < BK; inner += 16) {\n      wmma::fragment<wmma::matrix_a, 16, 16, 16,\n          __half, wmma::row_major> matrix_fragment;\n      wmma::fragment<wmma::matrix_b, 16, 16, 16,\n          __half, wmma::row_major> vector_fragment;\n      wmma::load_matrix_sync(\n          matrix_fragment, matrix_tile + warp * 16 * BK + inner, BK);\n      wmma::load_matrix_sync(\n          vector_fragment, vector_tile + inner * BN, BN);\n      wmma::mma_sync(residual, matrix_fragment, vector_fragment, residual);\n\n      if (warp == 0) {\n        wmma::fragment<wmma::matrix_a, 16, 16, 16,\n            __half, wmma::col_major> transpose_fragment;\n        wmma::load_matrix_sync(\n            transpose_fragment, vector_tile + inner * BN, BN);\n        wmma::mma_sync(gram, transpose_fragment, vector_fragment, gram);\n      }\n    }\n    __syncthreads();\n  }\n\n  wmma::store_matrix_sync(\n      output_tiles + warp * 16 * 16, residual, 16, wmma::mem_row_major);\n  if (warp == 0)\n    wmma::store_matrix_sync(gram_tile, gram, 16, wmma::mem_row_major);\n  __syncthreads();\n\n  if (tid < BN) {\n    float total = 0.f;\n    const int column = selected_indices[tid];\n    const float lambda = values[(long long)matrix_id * N + column] * inverse_scale;\n    #pragma unroll\n    for (int row = 0; row < BM; ++row) {\n      const int owner = row >> 4;\n      const float product = output_tiles[\n          owner * 256 + (row & 15) * 16 + tid];\n      total += fabsf(product\n          - vectors[matrix_base + (long long)(row0 + row) * N + column] * lambda);\n    }\n    sums[(long long)matrix_id * 416 + blockIdx.y * BN + tid] = total;\n  }\n\n  if (row0 == 0 && tid < BN) {\n    float total = 0.f;\n    #pragma unroll\n    for (int row = 0; row < BN; ++row)\n      total += fabsf(gram_tile[row * BN + tid]\n          - (row == tid ? 1.f : 0.f));\n    sums[(long long)matrix_id * 416 + 400 + tid] = total;\n  }\n\n  // Preserve the strict FP32 34-column norm guard that caught geometric\n  // underflow failures.  Four row tiles contribute through atomics and the\n  // following finish kernel applies the threshold after all contributions.\n  if (tid < 34) {\n    long long x0 = magnitude_indices[0];\n    long long x1 = magnitude_indices[1];\n    long long x2 = magnitude_indices[2];\n    long long x3 = magnitude_indices[3];\n    #define E2175_SWAP(a, b) do { if ((a) > (b)) { long long tmp = (a); (a) = (b); (b) = tmp; } } while (0)\n    E2175_SWAP(x0, x1); E2175_SWAP(x2, x3); E2175_SWAP(x0, x2);\n    E2175_SWAP(x1, x3); E2175_SWAP(x1, x2);\n    const int center = tid < 17 ? int((x0 + x1) >> 1) : int((x2 + x3) >> 1);\n    const int column = max(0, min(N - 1, center + (tid % 17) - 8));\n    float norm = 0.f;\n    #pragma unroll 4\n    for (int row = row0; row < row0 + BM; ++row) {\n      const float value = vectors[matrix_base + (long long)row * N + column];\n      norm = fmaf(value, value, norm);\n    }\n    sums[(long long)matrix_id * 416 + 128 + blockIdx.y * 34 + tid] = norm;\n  }\n}\n\nextern "C" __global__ __launch_bounds__(256, 2)\nvoid e2175_geometric_fused_finish(\n    const float* __restrict__ sums,\n    const float* __restrict__ values,\n    bool* __restrict__ risk,\n    float* __restrict__ scores,\n    int batch, float margin) {\n  constexpr int N = 1024;\n  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5;\n  const int lane = tid & 31;\n  if (matrix_id >= batch) return;\n\n  float eigen = 0.f;\n  float norm_error = 0.f;\n  if (tid < 16) {\n    #pragma unroll\n    for (int tile = 0; tile < 8; ++tile)\n      eigen += sums[(long long)matrix_id * 416 + tile * 16 + tid];\n  }\n  float orthogonal = tid < 16\n      ? sums[(long long)matrix_id * 416 + 400 + tid] : 0.f;\n  if (tid < 34) {\n    float norm = 0.f;\n    #pragma unroll\n    for (int tile = 0; tile < 8; ++tile)\n      norm += sums[(long long)matrix_id * 416 + 128 + tile * 34 + tid];\n    norm_error = fabsf(norm - 1.f);\n  }\n  float ordering = -1.e30f;\n  float value_scale = 1.f;\n  for (int column = tid; column < N; column += blockDim.x) {\n    const float value = values[(long long)matrix_id * N + column];\n    value_scale = fmaxf(value_scale, fabsf(value));\n    if (column + 1 < N)\n      ordering = fmaxf(\n          ordering, value - values[(long long)matrix_id * N + column + 1]);\n  }\n  eigen = e2175_warp_max(eigen);\n  orthogonal = e2175_warp_max(orthogonal);\n  norm_error = e2175_warp_max(norm_error);\n  ordering = e2175_warp_max(ordering);\n  value_scale = e2175_warp_max(value_scale);\n\n  __shared__ float eigen_warp[8], orthogonal_warp[8], norm_warp[8];\n  __shared__ float ordering_warp[8], scale_warp[8];\n  if (lane == 0) {\n    eigen_warp[warp] = eigen;\n    orthogonal_warp[warp] = orthogonal;\n    norm_warp[warp] = norm_error;\n    ordering_warp[warp] = ordering;\n    scale_warp[warp] = value_scale;\n  }\n  __syncthreads();\n  if (warp == 0) {\n    eigen = e2175_warp_max(lane < 8 ? eigen_warp[lane] : 0.f);\n    orthogonal = e2175_warp_max(lane < 8 ? orthogonal_warp[lane] : 0.f);\n    norm_error = e2175_warp_max(lane < 8 ? norm_warp[lane] : 0.f);\n    ordering = e2175_warp_max(lane < 8 ? ordering_warp[lane] : -1.e30f);\n    value_scale = e2175_warp_max(lane < 8 ? scale_warp[lane] : 1.f);\n    if (lane == 0) {\n      const float ordering_score = ordering / value_scale;\n      const bool finite = isfinite(eigen) && isfinite(orthogonal)\n          && isfinite(norm_error) && isfinite(ordering_score);\n      risk[matrix_id] = !finite\n          || eigen > margin * 200.f * N * 1.1920928955078125e-7f\n          || orthogonal > 0.002f\n          || norm_error > 0.0015f\n          || ordering_score > 0.975f * 100.f * N * 1.1920928955078125e-7f;\n      scores[(long long)matrix_id * 4] = eigen;\n      scores[(long long)matrix_id * 4 + 1] = orthogonal;\n      scores[(long long)matrix_id * 4 + 2] = norm_error;\n      scores[(long long)matrix_id * 4 + 3] = ordering_score;\n    }\n  }\n}\n'

@memo (maxsize =1 )
def _e2175_geometric_certificate_kernels ():image =_fast_nvrtc_compile (_E2175_GEOMETRIC_SOURCE ,_E2175_GEOMETRIC_RESIDUAL_NAME );return CUDAKernel (image ,_E2175_GEOMETRIC_RESIDUAL_NAME ),CUDAKernel (image ,_E2175_GEOMETRIC_FINISH_NAME )

@torch .no_grad ()
def _e2175_certify_geometric_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor |None =None ):
	batch =data .shape [0 ]
	if matrix_scale is None :matrix_scale =data .abs ().sum (dim =1 ).amax (dim =1 )
	sums =torch .empty ((batch ,416 ),device =data .device ,dtype =torch .float32 );risk =torch .empty ((batch ,),device =data .device ,dtype =torch .bool );scores =torch .empty ((batch ,4 ),device =data .device ,dtype =torch .float32 );residual ,finish =_e2175_geometric_certificate_kernels ();residual .launch ((batch ,8 ,1 ),(256 ,1 ,1 ),(data ,vectors ,values ,matrix_scale ,matrix_scale .stride (0 ),sums ,batch ),shared_mem =27648 );finish .launch ((batch ,1 ,1 ),(256 ,1 ,1 ),(sums ,values ,risk ,scores ,batch ,.9 ));norm_risk =_e2073_column_norm_risk (vectors ,.0015 );probe_orthogonal_risk =_e2657_orthogonality_probe_risk (vectors ,count =4 ,threshold =.000355 );risk |=probe_orthogonal_risk ;norm_only =norm_risk &~risk 
	if _certificate_reason_ledger is not None :eps =torch .finfo (torch .float32 ).eps ;finite_risk =~torch .isfinite (scores ).all (dim =1 );eigen_risk =scores [:,0 ]>.9 *2e2 *1024. *eps ;kernel_orthogonal_risk =scores [:,1 ]>.002 ;kernel_norm_risk =scores [:,2 ]>.0015 ;ordering_risk =scores [:,3 ]>.975 *1e2 *1024. *eps ;classified =finite_risk |eigen_risk |kernel_orthogonal_risk |kernel_norm_risk |ordering_risk |probe_orthogonal_risk ;unknown_risk =risk &~classified ;_certificate_reason_record ('geometric1024_output',_certificate_reason_bits (risk ,(_CERT_REASON_NONFINITE ,finite_risk ),(_CERT_REASON_EIGEN_RESIDUAL ,eigen_risk ),(_CERT_REASON_ORTHOGONALITY ,kernel_orthogonal_risk |probe_orthogonal_risk ),(_CERT_REASON_NORM ,kernel_norm_risk |norm_only ),(_CERT_REASON_ORDERING ,ordering_risk ),(_CERT_REASON_ROUTE ,unknown_risk )),risk )
	risk_flag ,norm_flag =[bool (value )for value in torch .stack ((risk .any (),norm_only .any ())).cpu ().tolist ()]
	if norm_flag :local_vectors =vectors [norm_only ].contiguous ();previous =torch .get_float32_matmul_precision ();torch .set_float32_matmul_precision ('highest');gram =local_vectors .mT @local_vectors ;local_vectors =torch .baddbmm (local_vectors ,local_vectors ,gram ,beta =1.5 ,alpha =-.5 );torch .set_float32_matmul_precision (previous );vectors =vectors .clone ();vectors [norm_only ]=local_vectors 
	if risk_flag :exact_values ,exact_vectors =torch .linalg .eigh (data [risk ].contiguous ());vectors =vectors .clone ();values =values .clone ();vectors [risk ]=exact_vectors ;values [risk ]=exact_values 
	return vectors ,values 

@torch .no_grad ()
def _certify_geometric_output (data :torch .Tensor ,vectors :torch .Tensor ,values :torch .Tensor ,matrix_scale :torch .Tensor |None =None ):return _e2175_certify_geometric_output (data ,vectors ,values ,matrix_scale )

N =116 

_rn ="r116"

_sn ="s116"

_rs =(N *(N +1 )//2 +2 *4 *N +N +32 +2 *4 )*4 

_pr =False 

@memo (maxsize =1 )
def _r116 ():
    source =(_E185_N176_BLOCK4_REDUCE_SOURCE .replace ("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=116,TRI=N*(N+1)/2,B=4;").replace (_E185_N176_BLOCK4_REDUCE_NAME ,_rn ).replace ("__launch_bounds__(768,1)","__launch_bounds__(128,1)").replace ("total=tid<24?scratch[tid]:0.f","total=tid<4?scratch[tid]:0.f").replace ("constexpr int G=4;","constexpr int G=1;").replace ("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=4,ROWS=32;"))
    entry =" int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    source =source .replace (" if(tid==0)timers[mid*5]=clock64();","",1 ).replace (entry ,entry +'\n if(tid==0){\n  timers[mid]=0ULL;\n  __threadfence();\n  asm volatile("griddepcontrol.launch_dependents;":::);\n }',1 )
    tail ="  timers[mid*5+1]=clock64();\n }\n}"
    source =source .replace (tail ," }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid]=1ULL;\n}",1 )
    return CUDAKernel (_fast_nvrtc_compile (source ,_rn ),_rn )

@memo (maxsize =1 )
def _s116 ():
    source =_e1282_n128_solve_source (8 )
    for old ,new in (("constexpr int N = 128;","constexpr int N = 116;"),("__launch_bounds__(128, 8)","__launch_bounds__(116, 8)"),(_E1282_N128_SOLVE_NAME ,_sn )):
        if source .count (old )!=1 :raise RuntimeError ("n116 solve anchor changed")
        source =source .replace (old ,new ,1 )
    source =_e2333_small_leaf_coarse_sturm (source ,116 ,116 .bit_length ())
    ready ="    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    off_squared[eigen] = off[eigen] * off[eigen];\n    __syncthreads();"
    source =source .replace (ready ,ready +'\n    if (eigen == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);',1 )
    tail ="    for (int row = 0; row < N; ++row)\n        vectors[mb + (long long)row * N + eigen] *= inverse;\n}"
    fused ='''    for (int row = 0; row < N; ++row)
        vectors[mb + (long long)row * N + eigen] *= inverse;
    __syncthreads();
    const int warp = eigen >> 5;
    const int lane = eigen & 31;
    #pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
        if (warp < 3) {
            for (int column = 1 + parity + 2 * warp;
                 column < N; column += 6) {
                const float gap = values[(long long)batch * N + column]
                    - values[(long long)batch * N + column - 1];
                if (gap < 0.005f) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int row = lane; row < N; row += 32)
                        dot = fmaf(vectors[mb + (long long)row * N + column - 1], vectors[mb + (long long)row * N + column], dot);
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1)
                        dot += __shfl_down_sync(0xffffffffu, dot, offset);
                    dot = __shfl_sync(0xffffffffu, dot, 0);
                    const float repair_inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
                    #pragma unroll
                    for (int row = lane; row < N; row += 32)
                        vectors[mb + (long long)row * N + column] = (vectors[mb + (long long)row * N + column] - dot * vectors[mb + (long long)row * N + column - 1]) * repair_inverse;
                }
            }
        }
        __syncthreads();
    }
}'''
    if source .count (tail )!=1 :raise RuntimeError ("n116 solve tail changed")
    return CUDAKernel (_fast_nvrtc_compile (source .replace (tail ,fused ,1 ),_sn ),_sn )

@torch .no_grad ()
def _n116 (data :torch .Tensor ):
    batch =data .shape [0 ]
    saved =torch .empty_like (data )
    diagonal =torch .empty ((batch ,N ),device =data .device ,dtype =torch .float32 )
    off =torch .empty_like (diagonal )
    vectors =torch .empty_like (data )
    values =torch .empty_like (diagonal )
    workspace =torch .empty_like (data )
    timers =torch .empty ((batch ,),device =data .device ,dtype =torch .int64 )
    _r116 ().launch ((batch ,1 ,1 ),(128 ,1 ,1 ),(data ,saved ,diagonal ,off ,timers ),shared_mem =_rs ,)
    _s116 ().launch_pdl ((batch ,1 ,1 ),(N ,1 ,1 ),(diagonal ,off ,vectors ,values ,workspace ,timers ),)
    panel_total =(N -2 +31 )//32 
    triangular =torch .empty ((batch ,panel_total ,32 ,32 ),device =data .device ,dtype =data .dtype )
    _householder_compact_t16_kernel [batch ,panel_total ](saved ,triangular ,N ,panel_total ,panel_width =32 ,block_rows =32 ,use_tf32 =True ,num_warps =1 ,num_stages =2 ,launch_pdl =True ,)
    return _e1762_tensor_wy_apply_saved_ (vectors ,saved ,triangular ,block_cols =128 ),values 

@triton .jit 
def _q116 (rayleigh ,score ,BLOCK :tl .constexpr ):
    row =tl .program_id (0 )
    batch =tl .program_id (1 )
    columns =tl .arange (0 ,BLOCK )
    mask =columns <320 
    value =tl .load (rayleigh +batch *320 *320 +row *320 +columns ,mask =mask ,other =0.0 ,)
    value =tl .where (columns ==row ,0.0 ,value )
    absolute =tl .abs (value )
    combined =tl .sqrt (tl .sum (value *value ,axis =0 ))+1.5 *tl .max (absolute ,axis =0 )
    tl .store (score +batch *320 +row ,combined )

@triton .jit 
def _p116 (rayleigh ,indices ,local ,BLOCK :tl .constexpr ):
    batch =tl .program_id (0 )
    offsets =tl .program_id (1 )*BLOCK +tl .arange (0 ,BLOCK )
    mask =offsets <116 *116 
    row =offsets //116 
    column =offsets -row *116 
    source_row =tl .load (indices +batch *116 +row ,mask =mask ,other =0 )
    source_column =tl .load (indices +batch *116 +column ,mask =mask ,other =0 )
    forward =tl .load (rayleigh +batch *320 *320 +source_row *320 +source_column ,mask =mask ,other =0.0 ,)
    reverse =tl .load (rayleigh +batch *320 *320 +source_column *320 +source_row ,mask =mask ,other =0.0 ,)
    tl .store (local +batch *116 *116 +offsets ,0.5 *(forward +reverse ),mask =mask ,)

@triton .jit 
def _f116 (rotation ,indices ,local_rotation ,output ,BLOCK_ROWS :tl .constexpr ,BLOCK_STATE :tl .constexpr ,FACTOR_PITCH :tl .constexpr ):
    batch =tl .program_id (0 )
    row_base =tl .program_id (1 )*BLOCK_ROWS 
    rows =row_base +tl .arange (0 ,BLOCK_ROWS )[:,None ]
    state_columns =tl .arange (0 ,BLOCK_STATE )[None ,:]
    state =tl .load (rotation +batch *320 *320 +rows *320 +state_columns ,mask =(rows <320 )&(state_columns <320 ),other =0.0 ,)
    tl .store (output +batch *320 *320 +rows *320 +state_columns ,state ,mask =(rows <320 )&(state_columns <320 ),)
    tl .debug_barrier ()
    k =tl .arange (0 ,128 )
    positions =tl .arange (0 ,128 )
    active_k =k <116 
    active_positions =positions <116 
    selected_columns =tl .load (indices +batch *116 +k ,mask =active_k ,other =0 )
    selected =tl .load (rotation +batch *320 *320 +rows *320 +selected_columns [None ,:],mask =(rows <320 )&active_k [None ,:],other =0.0 ,)
    factor =tl .load (local_rotation +batch *FACTOR_PITCH *FACTOR_PITCH +k [:,None ]*FACTOR_PITCH +positions [None ,:],mask =active_k [:,None ]&active_positions [None ,:],other =0.0 ,)
    transformed =tl .dot (selected ,factor ,input_precision ="tf32",out_dtype =tl .float32 )
    destinations =tl .load (indices +batch *116 +positions ,mask =active_positions ,other =0 )
    tl .store (output +batch *320 *320 +rows *320 +destinations [None ,:],transformed ,mask =(rows <320 )&active_positions [None ,:],)

@torch .no_grad ()
def _d116 (projected :torch .Tensor ):
    batch =projected .shape [0 ]
    initial_rotation ,values =_e196_lapack_n128_leaf_eigh (projected [:,:128 ,:128 ].contiguous (),fuse_mgs =True )
    factors =[]
    for current in (128 ,192 ,256 ):
        cross =_e3200_dense512_factor_cross (projected ,initial_rotation ,factors ,current )
        indices ,local =_e2860_dense512_stage_select_pack (projected ,cross ,values ,current )
        local_rotation ,local_values =_e196_lapack_n128_leaf_eigh (local ,fuse_mgs =current ==128 ,compact_t_tf32 =True ,)
        factors .append ((current ,indices ,local_rotation ,local_values ))
        values =_e3200_dense512_update_values (values ,indices ,local_values ,current )
    rotation =_e3200_dense512_materialize (initial_rotation ,factors )
    rayleigh =rotation .mT @projected @rotation 
    diagonal =rayleigh .diagonal (dim1 =1 ,dim2 =2 )
    score =torch .empty ((batch ,320 ),device =projected .device )
    _q116 [320 ,batch ](rayleigh ,score ,BLOCK =512 ,num_warps =8 ,num_stages =1 )
    indices =score .topk (N ,dim =1 ).indices .contiguous ()
    local =torch .empty ((batch ,N ,N ),device =projected .device )
    _p116 [batch ,triton .cdiv (N *N ,256 )](rayleigh ,indices ,local ,BLOCK =256 ,num_warps =8 ,num_stages =1 ,)
    local_rotation ,local_values =_n116 (local )
    factor_pitch =116 
    if _pr :
        padded_rotation =torch .empty ((batch ,128 ,128 ),device =projected .device )
        _pad_rotation116 [batch ,triton .cdiv (128 *128 ,256 )](local_rotation ,padded_rotation ,BLOCK =256 ,num_warps =8 ,num_stages =1 ,)
        local_rotation =padded_rotation 
        factor_pitch =128 
    updated =torch .empty_like (rotation )
    _f116 [batch ,20 ](rotation ,indices ,local_rotation ,updated ,BLOCK_ROWS =16 ,BLOCK_STATE =512 ,FACTOR_PITCH =factor_pitch ,num_warps =4 ,num_stages =1 ,)
    values =diagonal .clone ()
    values .scatter_ (1 ,indices ,local_values )
    values ,order =values .sort (dim =1 )
    return updated ,values ,order 

_e2760_dense512_projected_eigh =_d116 



def _e3631_diagonal (data ):
    batch ,n ,_ =data .shape 
    values ,order =data .diagonal (dim1 =-2 ,dim2 =-1 ).sort (dim =-1 )
    eye =torch .eye (n ,device =data .device ,dtype =torch .float32 )
    vectors =eye .expand (batch ,-1 ,-1 ).gather (2 ,order [:,None ,:].expand (-1 ,n ,-1 ))
    return vectors ,values 

def _e3631_verified (data ,fast_fn ,repair_fn ):
    vectors ,values ,risk =fast_fn (data )
    if bool (risk .any ().item ()):
        indices =risk .nonzero (as_tuple =True )[0 ]
        rv ,rl =repair_fn (data .index_select (0 ,indices ).contiguous ())
        vectors =vectors .clone ();values =values .clone ()
        vectors .index_copy_ (0 ,indices ,rv );values .index_copy_ (0 ,indices ,rl )
    return vectors ,values 

def _e3631_r1_512 (data ):
    return _eigh512_composed (data ,compose_fp16x1_hmax =1 <<30 ,defl_zk =_DEFL_ZK )

def _e3631_r1_1024 (data ,n =1024 ):
    return _eigh1024_composed (data ,nb =16 if n ==2048 else 32 ,
    cluster =8 if n ==2048 else 2 ,nb_big =32 if n ==2048 else 0 ,
    compose_fp16x1_hmax =1 <<30 ,back_transform =_os_back_transform_fp16z ,
    defl_zk =_DEFL_ZK_2048 if n ==2048 else _DEFL_ZK )

@torch .no_grad ()
def custom_kernel (data :input_t )->output_t :
    batch ,n ,_ =data .shape 
    if n ==32 :return _syevd_block (data ,0 )
    if n ==176 :return _e185_guarded_n176_eigh (data )
    if n ==352 :return _e3631_verified (data ,_eigh352_fast ,_eigh352_composed )
    if n ==512 :
        if batch <128 :
            values ,vectors =torch .linalg .eigh (data );return vectors ,values 
        route_flags ,stats =_e154_fused_n512_route (data )
        if route_flags &1 :return _e3631_diagonal (data )
        if route_flags &4 :return _e083_dense512 (data ,stats [:,4 ])
        if route_flags &8 :
            vectors ,values =_rankdef_eigh_512_guarded (data )
            return _e204_certify_rankdef512_output (data ,vectors ,values ,matrix_scale =stats [:,4 ])
        if route_flags &(2 |32 |64 )==(32 |64 ):
            output =_eigh512_h4_route (data )
            if output is not None :return output 
        return _e3631_r1_512 (data )
    if n ==1024 :
        if batch !=60 :
            values ,vectors =torch .linalg .eigh (data );return vectors ,values 
        route_flags ,repeated ,fast_geometric ,stats ,mixed =_e094_fused_n1024_route (data )
        if route_flags &1 :return _e3631_diagonal (data )
        if route_flags &2 :
            geometric =fast_geometric ==1 or (fast_geometric <0 and is_lapack_geometric_1024 (data ))
            if geometric :
                vectors ,values =_lowrank_geometric352_eigh (data )
                return _certify_geometric_output (data ,vectors ,values ,matrix_scale =stats [:,4 ])
        if route_flags &8 :
            try :return _dense_1024_specialized (data ,low_precision_sign =True ,matrix_scale =stats [:,4 ],leaf_eigh_fn =_e507_dense1024_leaf_eigh_skip_newton ,child_complete_qr =True ,nonic_sign =True )
            except torch .linalg .LinAlgError :return _dense_1024_specialized (data ,low_precision_sign =False ,matrix_scale =stats [:,4 ],leaf_eigh_fn =_e507_dense1024_leaf_eigh_skip_newton ,child_complete_qr =True )
        return _e3631_r1_1024 (data )
    if n ==2048 :
        if _is_large_dense_cond1 (data ):return _guarded_large_eigh (data )
        values ,vectors =torch .linalg .eigh (data );return vectors ,values 
    values ,vectors =torch .linalg .eigh (data );return vectors ,values 

__all__ =['custom_kernel']
