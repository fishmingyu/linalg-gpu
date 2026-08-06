"""Matrix-form the child/root/outer Newton steps in rankdef512."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

src=inspect.getsource(sub._rankdef_positive384_fast).replace("def _rankdef_positive384_fast(","def positive_matrix(",1)
old1='''    eye192 = torch.eye(192, device=data.device).expand(
        2 * batch, -1, -1
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    child_vectors = 0.5 * child_vectors @ (
        3.0 * eye192 - child_vectors.mT @ child_vectors
    )
'''
new1='''    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    child_gram = child_vectors.mT @ child_vectors
    child_gram.mul_(-0.5)
    child_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    child_vectors = child_vectors @ child_gram
'''
old2='''    eye384 = torch.eye(384, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye384 - vectors.mT @ vectors)
'''
new2='''    root_gram = vectors.mT @ vectors
    root_gram.mul_(-0.5)
    root_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ root_gram
'''
assert old1 in src and old2 in src;exec(src.replace(old1,new1).replace(old2,new2),sub.__dict__);positive_matrix=sub.__dict__["positive_matrix"]
src=inspect.getsource(sub._rankdef_eigh_512_guarded).replace("def _rankdef_eigh_512_guarded(","def outer_matrix(",1)
old='''        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
''';new='''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);outer_matrix=sub.__dict__["outer_matrix"]
def timed(fn,repeats=9):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(770003),"rankdef");op=sub._rankdef_positive384_fast;oo=sub._rankdef_eigh_512_guarded
 for name,pi,oi in (("base",op,oo),("positive",positive_matrix,oo),("outer",op,outer_matrix),("all",positive_matrix,outer_matrix)):
  sub._rankdef_positive384_fast=pi;sub._rankdef_eigh_512_guarded=oi
  try:med,s,out=timed(lambda:sub.custom_kernel(x))
  finally:sub._rankdef_positive384_fast=op;sub._rankdef_eigh_512_guarded=oo
  print(f"name={name} median={med:.4f} samples={s} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
