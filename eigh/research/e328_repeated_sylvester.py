"""First-order block Sylvester refinement for width-64 repeated Krylov."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@torch.no_grad()
def candidate(data, width=64, solver=None):
 if solver is None:
  solver=sub.mixed_repeated_krylov_eigh
 q,l=solver(data,seed_width=width)
 old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("high")
 aq=data@q;b=q.mT@aq;b=.5*(b+b.mT)
 group=torch.arange(512,device=data.device)//32
 delta=l[:,None,:]-l[:,:,None]
 mask=group[:,None]!=group[None,:]
 k=torch.where(mask[None],b/delta.clamp(min=-1e30,max=1e30),0.0)
 # Guard the diagonal 0/0 and enforce the exact skew symmetry expected from
 # the symmetric projected matrix.
 k=torch.nan_to_num(k);k=.5*(k-k.mT)
 q=q+q@k
 if width <= 48:
  eye=torch.eye(512,device=data.device).expand(data.shape[0],-1,-1)
  q=0.5*q@(3.0*eye-q.mT@q)
 torch.set_float32_matmul_precision(old)
 return q,l
def timed(fn,repeats=6):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for seed in (770001,17,5907,99173,20260703,314159,675891):
  mixed=generate_input(640,512,2,benchmark_input_seed(seed),"mixed");x=mixed[sub.mixed_profile_masks(mixed)["repeated"]].contiguous();fn=lambda:candidate(x)
  for width in (32,36,40):
   fn=lambda w=width:candidate(x,w);timing=""
   if seed==770001:med,s=timed(fn);timing=f" ms={med:.4f} samples={s}"
   out=fn();print(f"seed={seed} count={x.shape[0]} width={width}{timing} check={check_implementation(x,out)}")
if __name__=="__main__":main()
