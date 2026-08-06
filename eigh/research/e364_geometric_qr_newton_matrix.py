"""Matrix-form compact-WY's optional full-rank Newton correction."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
src=inspect.getsource(sub.compact_wy_orthogonalize_1024x384).replace("def compact_wy_orthogonalize_1024x384(","def candidate_compact(",1)
old='''    eye = torch.eye(width, device=matrix.device).expand(batch, -1, -1)
    for _ in range(newton_steps):
        result = 0.5 * result @ (3.0 * eye - result.mT @ result)
''';new='''    for _ in range(newton_steps):
        gram = result.mT @ result
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        result = result @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);candidate_compact=sub.__dict__["candidate_compact"]
@torch.no_grad()
def call(x,candidate):
 orig=sub.compact_wy_orthogonalize_1024x384
 if candidate:sub.compact_wy_orthogonalize_1024x384=candidate_compact
 try:return sub.custom_kernel(x)
 finally:sub.compact_wy_orthogonalize_1024x384=orig
@torch.no_grad()
def main():
 x=generate_input(60,1024,0,benchmark_input_seed(780007),"lapack_dense_geometric_spectrum");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=call(x,1);print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
