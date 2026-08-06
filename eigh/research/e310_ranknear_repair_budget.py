"""Minimize prefix-256 complement repair for rankdef/nearrank n1024."""

from __future__ import annotations

import statistics
import torch
import triton
import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache

@torch.no_grad()
def repair(tri,q,l,cycles,passes):
    rank=256; outside=q[:,:,rank:]
    basis=torch.empty((q.shape[0],1024,rank),device=q.device)
    sub._e095_rademacher128_kernel[(triton.cdiv(basis.numel(),256),)](
        basis,total=basis.numel(),num_warps=8,num_stages=1)
    old=torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision("highest")
    for _ in range(cycles):
        basis-=outside@(outside.mT@basis)
        basis=sub._e084_cholesky_orthonormalize256(
            basis,passes=passes,ridge=1e-4,final_ridge=1e-7,gram_precision="highest")
    lv=(basis*(tri@basis)).sum(1); lv,order=lv.sort(1)
    basis=basis.gather(2,order[:,None,:].expand(-1,1024,-1))
    oq=q.clone(); ol=l.clone(); oq[:,:,:rank]=basis; ol[:,:rank]=lv
    torch.set_float32_matmul_precision(old); return oq,ol

def timed(fn,repeats=4):
    fn(); torch.cuda.synchronize(); samples=[]
    for _ in range(repeats):
        clear_l2_cache(); a=torch.cuda.Event(True); b=torch.cuda.Event(True)
        a.record(); out=fn(); b.record(); b.synchronize(); samples.append(a.elapsed_time(b)); del out
    return statistics.median(samples),samples

@torch.no_grad()
def main():
    seed=benchmark_input_seed(770002); mixed=generate_input(60,1024,2,seed,"mixed")
    labels=mixed_labels(60,1024,seed); mask=(labels==3)|(labels==4)
    matrix=mixed[mask].contiguous(); band,panels=sub.dense_to_band32(matrix,precision="tf32x3",save_panels=True)
    tri,refl=reduce(band); q,l=tridiag_solve(tri,steps=30)
    for cycles,passes in ((1,1),(1,2),(2,1),(2,2),(3,1),(3,2)):
        fn=lambda c=cycles,p=passes:repair(tri,q,l,c,p); med,samples=timed(fn)
        oq,ol=fn(); oq=sparse_replay(oq,refl); oq=sub.dense_panel_backtransform(oq,panels,precision="highest")
        eye=torch.eye(1024,device=matrix.device).expand(matrix.shape[0],-1,-1)
        oq=.5*oq@(3*eye-oq.mT@oq); ol=(oq*(matrix@oq)).sum(1); ol,order=ol.sort(1)
        oq=oq.gather(2,order[:,None,:].expand(-1,1024,-1))
        print(f"cycles={cycles} cqr={passes} repair_ms={med:.4f} samples={samples} check={check_implementation(matrix,(oq,ol))}")

if __name__=="__main__":main()
