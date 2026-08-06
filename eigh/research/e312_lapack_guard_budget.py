"""Sweep LAPACK-even local repair rows and child range on the full parent."""

from __future__ import annotations

import statistics
import torch
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

@torch.no_grad()
def guarded(data, *, repair_rows:int, child_range:int):
    vectors,values,risk=sub._lapack_even_fast_solver(
        data,child_low_precision_sign=False,child_range=child_range,return_risk=True)
    batch,n,_=data.shape
    count=min(batch,repair_rows)
    row_indices=risk[:,1].topk(count).indices
    local_data=data[row_indices]; local_vectors=vectors[row_indices]; local_values=values[row_indices]
    products=local_data@local_vectors
    residual_energy=(products-local_vectors*local_values[:,None,:]).square().sum(1)
    column_indices=residual_energy.topk(128,dim=1).indices
    gather=column_indices[:,None,:].expand(-1,n,-1)
    selected=local_vectors.gather(2,gather); selected_products=products.gather(2,gather)
    projected=selected.mT@selected_products; projected=.5*(projected+projected.mT)
    rotation,repaired_values=sub._e196_lapack_n128_leaf_eigh(projected)
    local_vectors=local_vectors.clone(); local_vectors.scatter_(2,gather,selected@rotation)
    local_values=local_values.clone(); local_values.scatter_(1,column_indices,repaired_values)
    local_values,order=local_values.sort(1)
    local_vectors=local_vectors.gather(2,order[:,None,:].expand(-1,n,-1))
    repaired_products=local_data@local_vectors
    repaired_residual=(repaired_products-local_vectors*local_values[:,None,:]).abs().sum(1).amax(1)
    matrix_scale=local_data.abs().sum(1).amax(1).clamp_min(1e-20)
    scaled=repaired_residual/(torch.finfo(torch.float32).eps*n*matrix_scale)
    hard=scaled>140.0
    if bool(hard.any()):
        q,l=sub._lapack_even_safe_solver(local_data[hard].contiguous())
        local_vectors[hard]=q; local_values[hard]=l
    vectors=vectors.clone(); values=values.clone()
    vectors[row_indices]=local_vectors; values[row_indices]=local_values
    old=torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision("high")
    eye=torch.eye(n,device=data.device).expand(batch,-1,-1)
    vectors=.5*vectors@(3*eye-vectors.mT@vectors)
    torch.set_float32_matmul_precision(old)
    return vectors,values

def timed(fn,repeats=4):
    fn(); torch.cuda.synchronize(); samples=[]
    for _ in range(repeats):
        clear_l2_cache(); a=torch.cuda.Event(True); b=torch.cuda.Event(True)
        a.record(); out=fn(); b.record(); b.synchronize(); samples.append(a.elapsed_time(b)); del out
    return statistics.median(samples),samples

@torch.no_grad()
def main():
    matrix=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum")
    for child_range,rows in ((16,16),(16,24),(16,33),(14,33),(14,48),(12,64)):
        fn=lambda c=child_range,r=rows:guarded(matrix,repair_rows=r,child_range=c)
        med,samples=timed(fn); out=fn(); good,msg=check_implementation(matrix,out)
        print(f"range={child_range} rows={rows} median={med:.4f} samples={samples} check={good} {msg}")

if __name__=="__main__":main()
