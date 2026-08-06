"""Remove unused full-buffer zero fills from mixed_qr_active."""

from __future__ import annotations
import inspect, statistics, torch
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

source=inspect.getsource(sub.mixed_qr_active)
source=source.replace("def mixed_qr_active(","def candidate_qr(",1)
source=source.replace("data = torch.zeros((batch, 512, 512), device=matrix.device)","data = torch.empty((batch, 512, 512), device=matrix.device)")
source=source.replace("h = torch.zeros_like(data)","h = torch.empty_like(data)")
exec(source,sub.__dict__)
candidate_qr=sub.__dict__["candidate_qr"]

def timed(fn,repeats=15):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out

@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum")
 original=sub.mixed_qr_active;captured={}
 def capture(matrix,**kwargs):captured["x"]=matrix;return original(matrix,**kwargs)
 sub.mixed_qr_active=capture
 try:sub.custom_kernel(x)
 finally:sub.mixed_qr_active=original
 low=captured["x"]
 for name,fn in (("base_qr",lambda:original(low,complete=True,module=None)),("candidate_qr",lambda:candidate_qr(low,complete=True,module=None))):
  med,s,out=timed(fn,9);print(f"{name} median={med:.4f} samples={s} orth={((out.mT@out-torch.eye(512,device='cuda')).abs().amax()).item():.3g}",flush=True)
 funcs={"baseline":lambda:sub.custom_kernel(x)}
 def candidate():
  sub.mixed_qr_active=candidate_qr
  try:return sub.custom_kernel(x)
  finally:sub.mixed_qr_active=original
 funcs["candidate"]=candidate;samples={k:[] for k in funcs}
 for repeat in range(16):
  order=("baseline","candidate") if repeat%2==0 else ("candidate","baseline")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=candidate()
 print(f"samples={samples}")
 print(f"medians={med} speedup={med['baseline']/med['candidate']:.5f} check={check_implementation(x,out)}")

if __name__=="__main__":main()
