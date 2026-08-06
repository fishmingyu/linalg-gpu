"""Legacy cuSOLVER batched Jacobi on mixed1024's exact remainder."""

from __future__ import annotations

import ctypes
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


class Syevj:
    def __init__(self, stream: int):
        self.lib = ctypes.CDLL(
            "/usr/local/cuda-13.2/targets/sbsa-linux/lib/libcusolver.so.12"
        )
        p=ctypes.c_void_p;i=ctypes.c_int
        signatures={
            "cusolverDnCreate":([ctypes.POINTER(p)],i),
            "cusolverDnSetStream":([p,p],i),
            "cusolverDnCreateSyevjInfo":([ctypes.POINTER(p)],i),
            "cusolverDnXsyevjSetTolerance":([p,ctypes.c_double],i),
            "cusolverDnXsyevjSetMaxSweeps":([p,i],i),
            "cusolverDnXsyevjSetSortEig":([p,i],i),
            "cusolverDnSsyevjBatched_bufferSize":(
                [p,i,i,i,p,i,p,ctypes.POINTER(i),p,i],i
            ),
            "cusolverDnSsyevjBatched":(
                [p,i,i,i,p,i,p,p,i,p,p,i],i
            ),
        }
        for name,(args,result) in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=result
        self.handle=p();self.info_params=p()
        self.check(self.lib.cusolverDnCreate(ctypes.byref(self.handle)),"create")
        self.check(self.lib.cusolverDnSetStream(self.handle,p(stream)),"stream")
        self.check(self.lib.cusolverDnCreateSyevjInfo(ctypes.byref(self.info_params)),"params")

    @staticmethod
    def check(status,name):
        if status != 0: raise RuntimeError(f"{name} status={status}")

    def prepare(self,matrix,tolerance,max_sweeps):
        self.batch,self.n,_=matrix.shape
        self.check(self.lib.cusolverDnXsyevjSetTolerance(self.info_params,tolerance),"tol")
        self.check(self.lib.cusolverDnXsyevjSetMaxSweeps(self.info_params,max_sweeps),"sweeps")
        self.check(self.lib.cusolverDnXsyevjSetSortEig(self.info_params,1),"sort")
        self.values=torch.empty((self.batch,self.n),device=matrix.device)
        self.info=torch.empty((self.batch,),device=matrix.device,dtype=torch.int32)
        lwork=ctypes.c_int()
        self.check(
            self.lib.cusolverDnSsyevjBatched_bufferSize(
                self.handle,1,0,self.n,ctypes.c_void_p(matrix.data_ptr()),
                self.n,ctypes.c_void_p(self.values.data_ptr()),
                ctypes.byref(lwork),self.info_params,self.batch,
            ),"buffer",
        )
        self.lwork=lwork.value
        self.work=torch.empty((max(1,self.lwork),),device=matrix.device)

    def run(self,matrix):
        self.check(
            self.lib.cusolverDnSsyevjBatched(
                self.handle,1,0,self.n,ctypes.c_void_p(matrix.data_ptr()),
                self.n,ctypes.c_void_p(self.values.data_ptr()),
                ctypes.c_void_p(self.work.data_ptr()),self.lwork,
                ctypes.c_void_p(self.info.data_ptr()),self.info_params,self.batch,
            ),"run",
        )
        return matrix.mT,self.values


def masks(data):
    _,repeated,_,stats=sub._e094_fused_n1024_route(data)
    dynamic=stats[:,3]/stats[:,2].clamp_min(1e-30)
    ratio=stats[:,0]/stats[:,1].clamp_min(1e-30).sqrt()
    dense=(dynamic>1e3)&(dynamic<1e6)&(ratio.abs()<0.5)
    repeated=repeated&~dense
    return ~(dense|repeated)


def timed(function,repeats=5):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    matrix=data[masks(data)].contiguous()
    solver=Syevj(int(torch.cuda.current_stream().cuda_stream))
    for tolerance,sweeps in ((1e-2,5),(1e-3,10),(1e-4,15),(1e-5,20),(1e-7,50)):
        try:
            solver.prepare(matrix,tolerance,sweeps)
            scratch=torch.empty_like(matrix)
            def call():
                scratch.copy_(matrix)
                return solver.run(scratch)
            median,samples,output=timed(call)
            info=solver.info.cpu().tolist()
            print(
                f"tol={tolerance} sweeps={sweeps} lwork={solver.lwork} "
                f"median={median:.6f} samples={samples} "
                f"info_max={max(info)} check={check_implementation(matrix,output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(f"tol={tolerance} sweeps={sweeps} ERROR {type(error).__name__}: {error}",flush=True)


if __name__=="__main__":main()
