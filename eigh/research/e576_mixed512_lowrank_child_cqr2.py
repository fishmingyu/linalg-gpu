"""E576: validate two instead of three child CQRs in mixed lowrank512."""
from __future__ import annotations
import statistics
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e221_lowrank512_ablations import CHILD
from utils import clear_l2_cache

ORIGINAL=sub._e212_mixed_lowrank_child_split
SEEDS=[770001+x for x in (0,1,7,17,41,97,211,509,1009,4093,8191,16381)]
SEEDS += [_combine(770001,x) for x in (17,5907,99173,20260703)]

def child2(data):
 return CHILD(data,sign_steps=5,operator_squarings=2,cqr_steps=2)

@torch.no_grad()
def call(data,candidate=True):
 if not candidate:return sub.custom_kernel(data)
 old=sub._e212_mixed_lowrank_child_split;sub._e212_mixed_lowrank_child_split=child2
 try:return sub.custom_kernel(data)
 finally:sub._e212_mixed_lowrank_child_split=old

@torch.no_grad()
def main():
 for declared in SEEDS:
  data=generate_input(640,512,2,benchmark_input_seed(declared),"mixed")
  low=data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()
  old=sub._e212_mixed_lowrank_child_split;sub._e212_mixed_lowrank_child_split=child2
  try:local=sub._e212_mixed_lowrank512(low);parent=call(data,True)
  except Exception as error:torch.cuda.synchronize();print(declared,"ERROR",repr(error),flush=True);continue
  finally:sub._e212_mixed_lowrank_child_split=old
  torch.cuda.synchronize();print(declared,"count",low.shape[0],"sub",check_implementation(low,local),"parent",check_implementation(data,parent),flush=True)
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed")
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
