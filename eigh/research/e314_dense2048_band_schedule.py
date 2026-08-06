"""Parent A/B of B32 chase ownership for the 32 dense2048 n512 leaves."""
from __future__ import annotations
from contextlib import contextmanager
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e295_band32_reduction_schedule import cluster_kernel
from utils import clear_l2_cache

@torch.no_grad()
def reduce(matrix,cluster,threads):
 out=matrix.clone(); refl=torch.empty((matrix.shape[0],512,16,64),device=matrix.device)
 cluster_kernel(cluster).launch((matrix.shape[0]*cluster,1,1),(threads,1,1),(out,refl));return out,refl

@contextmanager
def patched(cluster,threads):
 old=sub._e214_band32_to_tridiagonal_n512
 sub._e214_band32_to_tridiagonal_n512=lambda x:reduce(x,cluster,threads)
 try:yield
 finally:sub._e214_band32_to_tridiagonal_n512=old

def timed(fn,repeats=5):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s

@torch.no_grad()
def main():
 x=generate_input(8,2048,1,benchmark_input_seed(224466),"dense")
 for c,t in ((2,1024),(4,1024),(8,512)):
  with patched(c,t):
   med,s=timed(lambda:sub.custom_kernel(x));o=sub.custom_kernel(x);good,msg=check_implementation(x,o)
  print(f"cluster={c} threads={t} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
