"""Matrix-form spectral_split_eigh_2048's final full-rank Newton."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
src=inspect.getsource(sub.spectral_split_eigh_2048).replace("def spectral_split_eigh_2048(","def candidate_split(",1)
old='''        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        torch.set_float32_matmul_precision(newton_precision)
        for _ in range(newton_steps):
            vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
''';new='''        torch.set_float32_matmul_precision(newton_precision)
        for _ in range(newton_steps):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);candidate_split=sub.__dict__["candidate_split"]
@torch.no_grad()
def call(x,candidate):
 orig=sub.spectral_split_eigh_2048
 if candidate:sub.spectral_split_eigh_2048=candidate_split
 try:return sub.custom_kernel(x)
 finally:sub.spectral_split_eigh_2048=orig
@torch.no_grad()
def main():
 x=generate_input(8,2048,1,benchmark_input_seed(224466),"dense");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=call(x,1);print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
