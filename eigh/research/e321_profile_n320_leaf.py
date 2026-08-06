"""Exclusive phase timings for the mixed512 direct n320 EVD leaf."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
def timed(fn,repeats=8):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));
 return statistics.median(s),s
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");x=x[sub.mixed_profile_masks(x)["dense"]].contiguous();b=x.shape[0]
 basis=sub.normalize_columns_(x@x[:,:,:320]);eye=torch.eye(512,device=x.device).expand(b,-1,-1);seed=torch.empty((b,512,384),device=x.device);seed[:,:,:320]=basis;seed[:,:,320:]=eye[:,:,320:384]
 top=sub.mixed_qr_active(seed,complete=True,module=None)[:,:,:320];p=top.mT@x@top
 saved=torch.empty_like(p);d=torch.empty((b,320),device=x.device);off=torch.empty_like(d);timers=torch.empty((b,5),device=x.device,dtype=torch.int64)
 def reduce(threads=1024):
  sub._e147_reduce320_kernel().launch((b,1,1),(threads,1,1),(p,saved,d,off,timers),shared_mem=sub._E147_REDUCE320_SHARED_BYTES);return saved
 reduce();q=torch.empty_like(p);l=torch.empty_like(d)
 def solve(threads=512):
  sub._e147_solve320_kernel().launch((b*2,1,1),(threads,1,1),(saved,d,off,q,l,timers),shared_mem=sub._E147_SOLVE320_SHARED_BYTES);return q
 solve()
 for name,fn in (("reduce1024",lambda:reduce(1024)),("reduce768",lambda:reduce(768)),("solve256",lambda:solve(256)),("solve320",lambda:solve(320)),("solve384",lambda:solve(384)),("solve512",lambda:solve(512)),("replay",lambda:sub._tensor_wy_backtransform_saved_(q.clone(),saved)),("complete",lambda:sub._e146_direct_eigh320(p))):
  try:med,s=timed(fn);print(f"{name:12s} median={med:.4f} samples={s}")
  except Exception as e:print(name,"failed",e)
if __name__=="__main__":main()
