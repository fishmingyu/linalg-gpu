"""Matrix-form the two full n512 Newton steps in LAPACK-even."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

def compile_variant(fn,name,old,new,remove=""):
 src=inspect.getsource(fn).replace(f"def {fn.__name__}(",f"def {name}(",1);assert old in src;src=src.replace(old,new)
 if remove:assert remove in src;src=src.replace(remove,"")
 exec(src,sub.__dict__);return sub.__dict__[name]
inner=compile_variant(sub.lapack_even_manual,"inner_manual", """    eye512 = torch.eye(n, device=data.device).expand(batch, -1, -1)
    q = 0.5 * q @ (3.0 * eye512 - q.mT @ q)
""", """    gram512 = q.mT @ q
    gram512.mul_(-0.5)
    gram512.diagonal(dim1=-2, dim2=-1).add_(1.5)
    q = q @ gram512
""")
outer=compile_variant(sub._lapack_even_guarded_fast,"outer_guarded", """    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
""", """    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
""")
def timed(fn,repeats=9):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");orig_i=sub.lapack_even_manual;orig_o=sub._lapack_even_guarded_fast
 for name,use_i,use_o in (("base",0,0),("inner",1,0),("outer",0,1),("both",1,1)):
  sub.lapack_even_manual=inner if use_i else orig_i;sub._lapack_even_guarded_fast=outer if use_o else orig_o
  try:med,s,out=timed(lambda:sub.custom_kernel(x))
  finally:sub.lapack_even_manual=orig_i;sub._lapack_even_guarded_fast=orig_o
  print(f"name={name} median={med:.4f} samples={s} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
