"""Rank-320 geometric route with a magnitude split and owned n160 leaves."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def cqr160(matrix: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = sub._e083_potrf160(gram, 1.0e-6)
    return sub._e083_trsm160(matrix, lower)


@torch.no_grad()
def magnitude320(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        eye = torch.eye(n,device=data.device).expand(batch,-1,-1)
        squared = data @ data
        ratio = (2.0*torch.finfo(torch.float32).eps) ** (1.0/1023.0)
        squared_ratio = ratio*ratio
        energy = (1.0-squared_ratio**n)/(1.0-squared_ratio)
        leading = data.square().sum(dim=(-2,-1)).sqrt() / energy**0.5
        threshold = leading * ratio ** (rank-0.5)
        center = threshold.square()
        upper = (1.05*leading).square()
        radius = torch.maximum(center,upper-center).clamp_min(1e-20)*1.2
        sign = ((squared-center[:,None,None]*eye)/radius[:,None,None]).half()
        for _ in range(26):
            square = torch.bmm(sign,sign)
            sign = torch.baddbmm(sign,sign,square,beta=1.5,alpha=-0.5)
        operator = 0.5*(eye-sign.float())
        operator = operator @ operator
        operator = operator @ operator
        indices = operator.diagonal(dim1=-2,dim2=-1).topk(rank,dim=-1).indices
        low = operator.gather(2,indices[:,None,:].expand(-1,n,-1)).contiguous()
        low = cqr160(low)
        low = cqr160(operator @ low)
        high_operator = eye-operator
        indices = high_operator.diagonal(dim1=-2,dim2=-1).topk(rank,dim=-1).indices
        high = high_operator.gather(2,indices[:,None,:].expand(-1,n,-1)).contiguous()
        high = cqr160(high)
        torch.set_float32_matmul_precision("highest")
        high = torch.baddbmm(high,low,low.mT@high,beta=1.0,alpha=-1.0)
        high = torch.baddbmm(high,low,low.mT@high,beta=1.0,alpha=-1.0)
        torch.set_float32_matmul_precision("high")
        high = cqr160(high)
        basis = torch.cat((low,high),dim=-1)
        transformed = basis.mT @ data @ basis
        children = torch.cat(
            (transformed[:,:rank,:rank],transformed[:,rank:,rank:]),dim=0
        ).contiguous()
        cross_block = transformed[:, :rank, rank:]
        child_vectors,child_values = sub._e107_eigh160(children)
        low_child, high_child = child_vectors[:batch], child_vectors[batch:]
        low_vectors = basis[:,:,:rank] @ low_child
        high_vectors = basis[:,:,rank:] @ high_child
        low_values, high_values = child_values[:batch], child_values[batch:]
        cross = low_child.mT @ cross_block @ high_child
        denominator = high_values[:,None,:] - low_values[:,:,None]
        floor = torch.where(
            denominator >= 0,
            torch.full_like(denominator,1e-8),
            torch.full_like(denominator,-1e-8),
        )
        denominator = torch.where(denominator.abs()>=1e-8,denominator,floor)
        correction=(cross/denominator).clamp(-0.05,0.05)
        original_low,original_high=low_vectors,high_vectors
        low_vectors=original_low-original_high@correction.mT
        high_vectors=original_high+original_low@correction
        vectors=torch.cat((low_vectors,high_vectors),dim=-1)
        torch.set_float32_matmul_precision("highest")
        gram=vectors.mT@vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2,dim2=-1).add_(1.5)
        vectors=vectors@gram
        values=(vectors*(data@vectors)).sum(dim=1)
        values,order=values.sort(dim=-1)
        vectors=vectors.gather(2,order[:,None,:].expand(-1,n,-1))
        return vectors,values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def rank320(data: torch.Tensor):
    batch,n,_=data.shape
    rank=320
    eye=torch.eye(n,device=data.device).expand(batch,-1,-1)
    previous=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis=data@(data@eye[:,:,:rank])
        torch.set_float32_matmul_precision("highest")
        basis=sub.cholesky_orthonormalize(
            basis,passes=1,ridge=3e-6,final_ridge=1e-7,
            inverse_precision="high",
        )
        torch.set_float32_matmul_precision("high")
        basis=data@(data@basis)
        torch.set_float32_matmul_precision("highest")
        seed=torch.empty((batch,n,384),device=data.device)
        seed[:,:,:rank]=basis
        seed[:,:,rank:]=eye[:,:,rank:384]
        full=sub.compact_wy_orthogonalize_1024x384(
            None,seed,complete=True,newton_steps=1,
            newton_precision="high",paired_replay=True,
        )
        basis=full[:,:,:rank]
        complement=full[:,:,rank:]
        projected=basis.mT@data@basis
        rotation,values=magnitude320(projected)
        dominant=basis@rotation
        return sub._merge_geometric352_output(complement,dominant,values)
    finally:
        torch.set_float32_matmul_precision(previous)


def timed(function,repeats=12):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    data=generate_input(60,1024,0,benchmark_input_seed(780007),"lapack_dense_geometric_spectrum")
    for name,function in (("production",lambda:sub.custom_kernel(data)),("rank320",lambda:rank320(data))):
        median,samples,output=timed(function)
        print(f"{name} median={median:.6f} samples={samples} check={check_implementation(data,output)}",flush=True)


if __name__=="__main__":main()
