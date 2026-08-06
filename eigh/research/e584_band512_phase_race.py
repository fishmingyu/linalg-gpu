"""E584: isolate tridiagonal solve vs repair vs replay race."""
from __future__ import annotations
import torch,submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");band=data[sub.mixed_profile_masks(data)["band"]].contiguous();tri,refl=sub._e214_band32_to_tridiagonal_n512(band);torch.cuda.synchronize();refs=None
 for i in range(32):
  q=torch.empty_like(band);l=torch.empty((band.shape[0],512),device=band.device);work=torch.empty_like(band)
  sub._e187_mixed_tridiag24_kernel().launch((band.shape[0],1,1),(512,1,1),(tri,q,l,work));raw=q.clone();repaired=sub._band16_repair_twisted512(q,l,gap=1e-4);final=sub._e243_band32_sparse_wy_replay(repaired,refl);torch.cuda.synchronize()
  if refs is None:refs=(raw.clone(),repaired.clone(),final.clone(),l.clone())
  diffs=tuple(float((x-y).abs().amax()) for x,y in zip((raw,repaired,final,l),refs));print(i,diffs,check_implementation(band,(final,l)),flush=True)
if __name__=="__main__":main()
