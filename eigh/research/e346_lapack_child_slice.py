"""Delete P^4 @ leading-identity in the LAPACK n256 child split."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
source=inspect.getsource(sub._lapack_even_child_one_sided256).replace("def _lapack_even_child_one_sided256(","def candidate_child(",1)
old='''    low = eye[:, :, :rank].clone()
    for iteration in range(4):
        low = low_operator @ low
        if iteration == 0:
            normalize_columns_(low)
        else:
            low = _lapack_child_cqr128(low)
'''
new='''    low = low_operator[:, :, :rank].contiguous()
    normalize_columns_(low)
    for _ in range(1, 4):
        low = low_operator @ low
        low = _lapack_child_cqr128(low)
'''
assert old in source;exec(source.replace(old,new),sub.__dict__);candidate_child=sub.__dict__["candidate_child"]
@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");orig=sub._lapack_even_child_one_sided256
 def candidate():
  sub._lapack_even_child_one_sided256=candidate_child
  try:return sub.custom_kernel(x)
  finally:sub._lapack_even_child_one_sided256=orig
 funcs={"baseline":lambda:sub.custom_kernel(x),"candidate":candidate};funcs["baseline"]();candidate();torch.cuda.synchronize();samples={k:[] for k in funcs}
 for repeat in range(16):
  order=("baseline","candidate") if repeat%2==0 else ("candidate","baseline")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=candidate();print(f"samples={samples}");print(f"medians={med} speedup={med['baseline']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
