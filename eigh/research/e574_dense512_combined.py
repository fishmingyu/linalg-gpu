"""E574: combine compact QR320, boundary8, and robust n160 step22."""
from __future__ import annotations
import statistics
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e570_dense512_compact_qr320 import compact_qr320
from research.e571_dense512_boundary_width import CANDIDATES
from research.e573_dense512_n160_steps import kernel
from utils import clear_l2_cache

SEEDS=[1029+x for x in (0,1,7,17,41,97,211,509,1009,4093,8191,16381)]
SEEDS += [_combine(1029,x) for x in (17,5907,99173,20260703)]

@torch.no_grad()
def call(data,candidate=True):
 if not candidate:return sub.custom_kernel(data)
 old_qr,old_split,old_solve=sub.mixed_qr_active,sub._e083_split320,sub._e107_solve160_kernel
 sub.mixed_qr_active=compact_qr320;sub._e083_split320=CANDIDATES["b8"];sub._e107_solve160_kernel=lambda:kernel(22)
 try:return sub.custom_kernel(data)
 finally:sub.mixed_qr_active,sub._e083_split320,sub._e107_solve160_kernel=old_qr,old_split,old_solve

@torch.no_grad()
def main():
 passed=0
 for declared in SEEDS:
  data=generate_input(640,512,2,benchmark_input_seed(declared),"dense")
  try:out=call(data);torch.cuda.synchronize();checked=check_implementation(data,out)
  except Exception as error:torch.cuda.synchronize();checked=(False,repr(error))
  passed+=checked[0];print(declared,checked,flush=True)
 print("SEEDS",passed,len(SEEDS),flush=True)
 data=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
 funcs={"production":lambda:call(data,False),"candidate":lambda:call(data,True)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};deltas=[];outputs={}
 for pair in range(32):
  order=("production","candidate") if pair%2==0 else ("candidate","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["candidate"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
