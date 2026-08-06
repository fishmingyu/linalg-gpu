"""TF32x3 tensor TRSM for accurate nearrank n1024 CQR checkpoints."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

NAME="e318_right_trsm256_wmma_tf32x3_w4"
@functools.cache
def kernel():
 src=sub._E084_TENSOR_TRSM256_SOURCE.replace("right_trsm256_wmma_tf32x1_w4",NAME)
 src=src.replace(
  "float* a_hi = stage + (warp * 3 + 0) * TILE;\n  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n  float* b1_hi = stage + (warp * 3 + 2) * TILE;",
  "float* a_hi = stage + (warp * 6 + 0) * TILE;\n  float* a_lo = stage + (warp * 6 + 1) * TILE;\n  float* b0_hi = stage + (warp * 6 + 2) * TILE;\n  float* b0_lo = stage + (warp * 6 + 3) * TILE;\n  float* b1_hi = stage + (warp * 6 + 4) * TILE;\n  float* b1_lo = stage + (warp * 6 + 5) * TILE;")
 src=src.replace(
  "a_hi[index] = wmma::__float_to_tf32(av);\n        b0_hi[index] = -wmma::__float_to_tf32(b0);\n        b1_hi[index] = -wmma::__float_to_tf32(b1);",
  "const float ah = wmma::__float_to_tf32(av);\n        const float b0h = wmma::__float_to_tf32(b0);\n        const float b1h = wmma::__float_to_tf32(b1);\n        a_hi[index] = ah;\n        a_lo[index] = wmma::__float_to_tf32(av - ah);\n        b0_hi[index] = -b0h;\n        b0_lo[index] = -wmma::__float_to_tf32(b0 - b0h);\n        b1_hi[index] = -b1h;\n        b1_lo[index] = -wmma::__float_to_tf32(b1 - b1h);")
 src=src.replace(
  "wmma::precision::tf32, wmma::row_major> ah;\n        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> b0h, b1h;\n        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n        wmma::mma_sync(c0, ah, b0h, c0);\n        wmma::mma_sync(c1, ah, b1h, c1);",
  "wmma::precision::tf32, wmma::row_major> ah, al;\n        wmma::fragment<wmma::matrix_b, 16, 16, 8,\n                       wmma::precision::tf32, wmma::row_major> b0h, b0l, b1h, b1l;\n        wmma::load_matrix_sync(ah, a_hi + k0, 16);\n        wmma::load_matrix_sync(al, a_lo + k0, 16);\n        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b0l, b0_lo + k0 * 16, 16);\n        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b1l, b1_lo + k0 * 16, 16);\n        wmma::mma_sync(c0, ah, b0h, c0);\n        wmma::mma_sync(c0, al, b0h, c0);\n        wmma::mma_sync(c0, ah, b0l, c0);\n        wmma::mma_sync(c1, ah, b1h, c1);\n        wmma::mma_sync(c1, al, b1h, c1);\n        wmma::mma_sync(c1, ah, b1l, c1);")
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,NAME),NAME)

@torch.no_grad()
def solve(matrix,lower):
 batch,rows,_=matrix.shape;out=torch.empty_like(matrix)
 kernel().launch((batch,(rows+31)//32,1),(128,1,1),
  (matrix,lower,out,batch,rows,256,0,0,rows,256,0),shared_mem=(256*32+4*6*256)*4)
 return out
@torch.no_grad()
def cqr(matrix,**kwargs):
 old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision(kwargs.get("gram_precision","highest"))
 gram=matrix.mT@matrix;torch.set_float32_matmul_precision(old)
 scale=gram.diagonal(dim1=-2,dim2=-1).mean(-1)
 lower=sub._e084_potrf256_strided(gram,scale,leading_dimension=256,row_offset=0,column_offset=0,ridge=float(kwargs.get("ridge",1e-6)))
 result=solve(matrix,lower)
 torch.set_float32_matmul_precision("highest")
 residual=torch.baddbmm(matrix,result,lower.mT,beta=1.0,alpha=-1.0)
 result=result+solve(residual,lower)
 eye=torch.eye(256,device=matrix.device).expand(matrix.shape[0],-1,-1)
 result=0.5*result@(3.0*eye-result.mT@result)
 torch.set_float32_matmul_precision(old)
 return result
@torch.no_grad()
def candidate(data,mode):
 calls={"v":0}
 def selected(matrix,**kwargs):
  i=calls["v"];calls["v"]+=1;use=mode=="both" or (mode=="first" and i==0) or(mode=="second" and i==1)
  return cqr(matrix,**kwargs) if use else sub.cholesky_orthonormalize(matrix,**kwargs)
 return sub.nearrank1024_qr_candidate(data,qr_module=None,split_fn=sub.spectral_split_fast_cholesky,
  cholesky_fn=selected,compact_wy_fn=sub.compact_wy_orthogonalize_1024x384,
  low_precision_projector=False,low_precision_sign=True)
def timed(fn,repeats=3):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for seed in (770005,17,5907,99173,20260703):
  x=generate_input(60,1024,0,benchmark_input_seed(seed),"nearrank")
  for mode in (("none","first","second","both") if seed==770005 else ("first",)):
   fn=lambda m=mode:candidate(x,m);med,s=timed(fn,3 if seed==770005 else 1);out=fn();good,msg=check_implementation(x,out)
   print(f"seed={seed} mode={mode} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
