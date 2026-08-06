"""Sweep LAPACK guard repair rows and local RR rank."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def guarded(data, repair_rows, repair_rank):
    vectors, values, risk = sub._lapack_even_fast_solver(
        data, child_low_precision_sign=False, child_range=16,
        return_risk=True,
    )
    batch, n, _ = data.shape
    row_indices = risk[:, 1].topk(min(batch, repair_rows)).indices
    local_data = data[row_indices]
    local_vectors = vectors[row_indices]
    local_values = values[row_indices]
    products = local_data @ local_vectors
    residual_energy = (
        products - local_vectors * local_values[:, None, :]
    ).square().sum(dim=1)
    column_indices = residual_energy.topk(repair_rank, dim=1).indices
    gather = column_indices[:, None, :].expand(-1, n, -1)
    selected = local_vectors.gather(2, gather)
    selected_products = products.gather(2, gather)
    projected = selected.mT @ selected_products
    projected = 0.5 * (projected + projected.mT)
    if repair_rank == 128:
        rotation, repaired_values = sub._e196_lapack_n128_leaf_eigh(projected)
    elif repair_rank == 96:
        rotation, repaired_values = sub._e204_rankdef_n96_eigh(projected)
    else:
        repaired_values, rotation = torch.linalg.eigh(projected)
    local_vectors = local_vectors.clone()
    local_vectors.scatter_(2, gather, selected @ rotation)
    local_values = local_values.clone()
    local_values.scatter_(1, column_indices, repaired_values)
    local_values, order = local_values.sort(dim=1)
    local_vectors = local_vectors.gather(
        2, order[:, None, :].expand(-1, n, -1)
    )
    repaired_products = local_data @ local_vectors
    repaired_residual = (
        repaired_products - local_vectors * local_values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1e-20)
    scaled = repaired_residual / (
        torch.finfo(torch.float32).eps * n * matrix_scale
    )
    hard = scaled > 140.0
    if bool(hard.any().item()):
        q, l = sub._lapack_even_safe_solver(local_data[hard].contiguous())
        local_vectors[hard] = q
        local_values[hard] = l
    vectors = vectors.clone(); values = values.clone()
    vectors[row_indices] = local_vectors
    values[row_indices] = local_values
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    return vectors, values


ORIGINAL = sub._lapack_even_guarded_fast


def make_candidate(rows, rank):
    return lambda data, **_: guarded(data, rows, rank)


@contextmanager
def patched(function):
    sub._lapack_even_guarded_fast = function
    try: yield
    finally: sub._lapack_even_guarded_fast = ORIGINAL


def parent(data, function=None):
    if function is None: return sub.custom_kernel(data)
    with patched(function): return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum")
    variants=[("production",None)] + [
        (f"r{rows}_k{rank}",make_candidate(rows,rank))
        for rows,rank in ((16,128),(16,96),(24,96),(16,64),(24,64))
    ]
    valid=[]
    for name,function in variants:
        try: parent(data,function); valid.append((name,function))
        except Exception as error:
            torch.cuda.synchronize(); print(f"warm {name} ERROR {type(error).__name__}: {error}",flush=True)
    torch.cuda.synchronize(); samples={name:[] for name,_ in valid}
    for repeat in range(12):
        order=valid if repeat%2==0 else reversed(valid)
        for name,function in order:
            clear_l2_cache(); a=torch.cuda.Event(True); b=torch.cuda.Event(True)
            a.record(); output=parent(data,function); b.record(); b.synchronize(); samples[name].append(a.elapsed_time(b)); del output
    baseline=statistics.median(samples["production"])
    for name,function in valid:
        output=parent(data,function); median=statistics.median(samples[name])
        print(
            f"{name} median={median:.6f} speedup={baseline/median:.6f} "
            f"samples={samples[name]} check={check_implementation(data,output)}",flush=True,
        )


if __name__ == "__main__": main()
