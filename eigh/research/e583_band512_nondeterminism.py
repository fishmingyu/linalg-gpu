"""E583: locate native-band mixed512 nondeterminism by phase hashes/errors."""
from __future__ import annotations
import torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

@torch.no_grad()
def solve(band):
 tri,refl=sub._e214_band32_to_tridiagonal_n512(band)
 count=band.shape[0];q=torch.empty_like(band);l=torch.empty((count,512),device=band.device);work=torch.empty_like(band)
 sub._e187_mixed_tridiag24_kernel().launch((count,1,1),(512,1,1),(tri,q,l,work))
 q=sub._band16_repair_twisted512(q,l,gap=1e-4)
 q=sub._e243_band32_sparse_wy_replay(q,refl)
 return q,l,tri,refl

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");band=data[sub.mixed_profile_masks(data)["band"]].contiguous();print("count",band.shape[0])
 reference=None
 for i in range(24):
  q,l,tri,refl=solve(band);torch.cuda.synchronize();checked=check_implementation(band,(q,l))
  if reference is None:reference=(tri.clone(),refl.clone(),q.clone(),l.clone())
  diffs=tuple(float((x-y).abs().amax()) for x,y in zip((tri,refl,q,l),reference))
  finite=tuple(bool(torch.isfinite(x).all()) for x in (tri,refl,q,l))
  print(i,checked,"diffs",diffs,"finite",finite,flush=True)
if __name__=="__main__":main()
