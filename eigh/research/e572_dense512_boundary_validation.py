"""E572: dense512 narrow-boundary seed validation."""
from __future__ import annotations
import argparse
import torch
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e571_dense512_boundary_width import CANDIDATES,call

SEEDS=[1029+x for x in (0,1,7,17,41,97,211,509,1009,4093,8191,16381)]
SEEDS += [_combine(1029,x) for x in (17,5907,99173,20260703)]

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument("width",choices=("b8","b16"));args=p.parse_args();fn=CANDIDATES[args.width]
 passed=0
 for declared in SEEDS:
  data=generate_input(640,512,2,benchmark_input_seed(declared),"dense")
  try:out=call(data,fn);torch.cuda.synchronize();checked=check_implementation(data,out)
  except Exception as error:torch.cuda.synchronize();checked=(False,repr(error))
  passed+=checked[0];print(args.width,declared,checked,flush=True)
 print("SUMMARY",args.width,passed,len(SEEDS),flush=True)
if __name__=="__main__":main()
