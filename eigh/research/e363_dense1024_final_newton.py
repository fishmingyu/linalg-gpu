"""Matrix-form dense512_manual_eigh's final full-rank Newton."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
src=inspect.getsource(sub.dense512_manual_eigh).replace("def dense512_manual_eigh(","def candidate_manual(",1)
old='''        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        for _ in range(final_newton_steps):
            vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
''';new='''        for _ in range(final_newton_steps):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);candidate_manual=sub.__dict__["candidate_manual"]
@torch.no_grad()
def call(x,candidate):
 orig=sub.dense512_manual_eigh
 if candidate:sub.dense512_manual_eigh=candidate_manual
 try:return sub.custom_kernel(x)
 finally:sub.dense512_manual_eigh=orig
@torch.no_grad()
def main():
 x=generate_input(60,1024,2,benchmark_input_seed(75342),"dense");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=call(x,1);print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
