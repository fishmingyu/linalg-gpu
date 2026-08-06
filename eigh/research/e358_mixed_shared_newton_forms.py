"""Matrix-form shared mixed512 dense and n256-leaf Newton steps."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

src=inspect.getsource(sub.truncated_range_eigh).replace("def truncated_range_eigh(","def truncated_matrix(",1)
old='''            vectors = 0.5 * vectors @ (
                3.0 * eye - vectors.mT @ vectors
            )
''';new='''            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);truncated_matrix=sub.__dict__["truncated_matrix"]
src=inspect.getsource(sub._e208_dense1024_leaf_eigh).replace("def _e208_dense1024_leaf_eigh(","def leaf_matrix(",1)
old='''    eye = torch.eye(256, device=leaves.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
''';new='''    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);leaf_matrix=sub.__dict__["leaf_matrix"]
def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");ot=sub.truncated_range_eigh;ol=sub._e208_dense1024_leaf_eigh
 for name,t,l in (("base",ot,ol),("dense",truncated_matrix,ol),("leaf",ot,leaf_matrix),("both",truncated_matrix,leaf_matrix)):
  sub.truncated_range_eigh=t;sub._e208_dense1024_leaf_eigh=l
  try:med,s,out=timed(lambda:sub.custom_kernel(x))
  finally:sub.truncated_range_eigh=ot;sub._e208_dense1024_leaf_eigh=ol
  print(f"name={name} median={med:.4f} samples={s} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
