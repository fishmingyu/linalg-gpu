"""Event profile of the public n176 fast path."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def run(data):
    batch=data.shape[0]
    vectors=torch.empty_like(data);values=torch.empty(data.shape[:-1],device=data.device)
    saved=torch.empty_like(data);diagonal=torch.empty_like(values);off=torch.empty_like(values)
    timers=torch.empty((batch,5),device=data.device,dtype=torch.int64)
    safe=torch.empty((),device=data.device,dtype=torch.bool)
    events=[torch.cuda.Event(True) for _ in range(5)];events[0].record()
    sub._e185_reduce176_block4_kernel().launch(
        (batch,1,1),(768,1,1),(data,saved,diagonal,off,timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    );events[1].record()
    sub._e148_solve176_kernel(23,parallel_mgs=True).launch(
        (batch*2,1,1),(256,1,1),(saved,diagonal,off,vectors,values,timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    );events[2].record()
    sub._e185_n176_output_guard_kernel().launch((1,1,1),(32,1,1),(values,safe,batch));events[3].record()
    vectors=sub._tensor_wy_backtransform_saved_(vectors,saved);events[4].record();events[-1].synchronize()
    return (vectors,values),[events[i].elapsed_time(events[i+1]) for i in range(4)]


@torch.no_grad()
def main():
    data=generate_input(40,176,1,benchmark_input_seed(423011),"dense")
    for _ in range(3):run(data)
    output,phases=run(data)
    print(f"phases reduce={phases[0]:.6f} solve={phases[1]:.6f} guard={phases[2]:.6f} replay={phases[3]:.6f} total={sum(phases):.6f} check={check_implementation(data,output)}")


if __name__=="__main__":main()
