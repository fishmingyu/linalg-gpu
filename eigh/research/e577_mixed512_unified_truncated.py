"""E577: screen one rank320 solver for dense/PSD/rowscale mixed groups."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

def timed(fn,repeats=12):
 fn();torch.cuda.synchronize();samples=[];out=None
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();samples.append(a.elapsed_time(b))
 return statistics.median(samples),samples,out

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");masks=sub.mixed_profile_masks(data)
 groups={"dense":masks["dense"],"psd":masks["psd"],"rowscale":masks["rowscale"],"dpr":masks["dense"]|masks["psd"]|masks["rowscale"],"dprl":masks["dense"]|masks["psd"]|masks["rowscale"]|masks["lowrank"]}
 for name,mask in groups.items():
  local=data[mask].contiguous();med,samples,out=timed(lambda x=local:sub.mixed_dense_fast(x));print(name,local.shape[0],med,samples,check_implementation(local,out),flush=True)
  if name in ("dpr","dprl"):
   for profile in ("dense","psd","rowscale","lowrank"):
    selected=masks[profile][mask]
    if bool(selected.any()):print(" ",profile,int(selected.sum()),check_implementation(local[selected].contiguous(),(out[0][selected].contiguous(),out[1][selected].contiguous())),flush=True)
if __name__=="__main__":main()
