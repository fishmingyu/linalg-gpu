"""E579: multi-seed validation of E578 unified dense/PSD scheduler."""
from __future__ import annotations
import argparse,torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.e578_mixed512_dense_psd_unified as e578

SEEDS=[770001+x for x in (0,1,7,17,41,97,211,509,1009,4093,8191,16381)]
SEEDS += [_combine(770001,x) for x in (17,5907,99173,20260703)]

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1);p.add_argument("--guard",action="store_true");a=p.parse_args()
 old_guard=e578.PSD_GUARD;e578.PSD_GUARD=a.guard
 for declared in SEEDS[a.shard::a.shards]:
  data=generate_input(640,512,2,benchmark_input_seed(declared),"mixed");out=e578.call(data);torch.cuda.synchronize();masks=sub.mixed_profile_masks(data)
  checks={"parent":check_implementation(data,out)}
  for name in ("dense","psd","rowscale"):
   m=masks[name];checks[name]=check_implementation(data[m].contiguous(),(out[0][m].contiguous(),out[1][m].contiguous()))
  print(declared,{k:(v[0],v[1]) for k,v in checks.items()},flush=True)
 e578.PSD_GUARD=old_guard
if __name__=="__main__":main()
