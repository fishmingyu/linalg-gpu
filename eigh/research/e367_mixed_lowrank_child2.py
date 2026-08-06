"""Reduce mixed lowrank child P4+CQR applications from three to two."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
src=inspect.getsource(sub._e212_mixed_lowrank_child_split).replace("def _e212_mixed_lowrank_child_split(","def candidate_child(",1)
old='''    for _ in range(3):
        low = _rankdef_cqr96(
            operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )
''';new=old.replace("range(3)","range(2)");assert old in src;exec(src.replace(old,new),sub.__dict__);candidate_child=sub.__dict__["candidate_child"]
@torch.no_grad()
def call(x,candidate):
 orig=sub._e212_mixed_lowrank_child_split
 if candidate:sub._e212_mixed_lowrank_child_split=candidate_child
 try:return sub.custom_kernel(x)
 finally:sub._e212_mixed_lowrank_child_split=orig
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(18):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=call(x,1);print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
