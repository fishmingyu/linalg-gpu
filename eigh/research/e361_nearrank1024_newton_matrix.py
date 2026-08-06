"""Matrix-form nearrank1024's final full-rank Newton correction."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
src=inspect.getsource(sub.nearrank1024_qr_candidate).replace("def nearrank1024_qr_candidate(","def candidate_nearrank(",1)
old='''    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
''';new='''    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
''';assert old in src;exec(src.replace(old,new),sub.__dict__);candidate_nearrank=sub.__dict__["candidate_nearrank"]
def timed(fn,repeats=13):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(60,1024,0,benchmark_input_seed(770005),"nearrank");orig=sub.nearrank1024_qr_candidate
 def candidate():
  sub.nearrank1024_qr_candidate=candidate_nearrank
  try:return sub.custom_kernel(x)
  finally:sub.nearrank1024_qr_candidate=orig
 funcs={"base":lambda:sub.custom_kernel(x),"candidate":candidate};funcs["base"]();candidate();torch.cuda.synchronize();samples={k:[] for k in funcs}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=candidate();print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
