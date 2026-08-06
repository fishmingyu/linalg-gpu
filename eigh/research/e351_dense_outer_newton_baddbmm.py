"""Fuse dense512's outer Newton affine update into baddbmm."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
source=inspect.getsource(sub._e083_dense512).replace("def _e083_dense512(","def candidate_dense(",1)
old="""        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        return vectors, values
"""
new="""        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(
            vectors, vectors, gram, beta=1.5, alpha=-0.5
        )
        return vectors, values
"""
assert old in source;exec(source.replace(old,new),sub.__dict__);candidate_dense=sub.__dict__["candidate_dense"]
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(1029),"dense");orig=sub._e083_dense512
 def candidate():
  sub._e083_dense512=candidate_dense
  try:return sub.custom_kernel(x)
  finally:sub._e083_dense512=orig
 funcs={"baseline":lambda:sub.custom_kernel(x),"candidate":candidate};funcs["baseline"]();candidate();torch.cuda.synchronize();samples={k:[] for k in funcs}
 for repeat in range(20):
  order=("baseline","candidate") if repeat%2==0 else ("candidate","baseline")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=candidate();print(f"samples={samples}");print(f"medians={med} speedup={med['baseline']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
