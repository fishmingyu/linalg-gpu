"""E835: cp.async tile staging for E549 safe-quad updates.

Unlike E827, each warp asynchronously stages exactly the rows that it owns,
waits only at warp scope, and then reuses those FP32 values for projection and
update.  Existing CTA/cluster barriers and arithmetic order are unchanged.
The four-byte copies are valid for every moving band-column alignment.
"""

from __future__ import annotations

import contextlib, hashlib, json, statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research import b200_band32_safe_quad as quad
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="b41cbeabd53fb5bac9ec0277b60520bf67e5a81c9af58679b340b792c3c3c3e7"
OUTPUT=ROOT/"results/e835_e549_cpasync_tile_reuse.json"
NAME="e835_e549_cpasync_tile_reuse"
ORIGINAL=sub._e549_band32_to_tridiagonal_n1024


def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
def once(s,o,n):
    if s.count(o)!=1:raise RuntimeError(f"anchor {s.count(o)} {o[:80]!r}")
    return s.replace(o,n,1)


def candidate_source():
    s=quad.safe_source(NAME,quad=True)
    s=once(s,"    __shared__ float scalar[4];",
           "    __shared__ float scalar[4];\n"
           "    __shared__ float diagonal_tile[4][32][32];\n"
           "    __shared__ float upper_tile[4][32][32];\n"
           "    __shared__ float lower_tile[4][32][32];")
    marker="""            // Diagonal tile H_k A_kk H_k.
            for (int row = local_warp; row < length; row += local_warps) {"""
    prefetch="""            // Every eight-warp subgroup stages its four owned rows.
            if (quad) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = local_warp + q * 8;
                    if (row < length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &diagonal_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncwarp();
            }

            // Diagonal tile H_k A_kk H_k.
            for (int row = local_warp; row < length; row += local_warps) {"""
    s=once(s,marker,prefetch)
    old="""                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] * vectors[block][j];"""
    new="""                    const float tile_value = quad
                        ? diagonal_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j];
                    dot += tile_value * vectors[block][j];"""
    s=once(s,old,new)
    old="""                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;"""
    new="""                    const float tile_value = quad
                        ? diagonal_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);"""
    s=once(s,old,new)

    marker="""            // Both projections of the neighboring off-diagonal tile.  Read
            // upper and lower copies row-wise so every transaction coalesces.
            for (int row = local_warp; row < length; row += local_warps) {"""
    prefetch="""            if (quad) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = local_warp + q * 8;
                    if (row < length && lane < next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                    if (row < next_length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &lower_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncwarp();
            }

            // Both projections of the neighboring off-diagonal tile.  Read
            // upper and lower copies row-wise so every transaction coalesces.
            for (int row = local_warp; row < length; row += local_warps) {"""
    s=once(s,marker,prefetch)
    old="""                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] * vectors[block + 1][j];"""
    new="""                    const float tile_value = quad
                        ? upper_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + next_start + j];
                    dot += tile_value * vectors[block + 1][j];"""
    s=once(s,old,new)
    old="""                    dot += matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] * vectors[block][j];"""
    new="""                    const float tile_value = quad
                        ? lower_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + j];
                    dot += tile_value * vectors[block][j];"""
    s=once(s,old,new)
    old="""                    const float updated = matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]"""
    new="""                    const float updated = (quad
                        ? upper_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + next_start + j])
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]"""
    s=once(s,old,new)
    old="""                    const float updated = matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]"""
    new="""                    const float updated = (quad
                        ? lower_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + j])
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]"""
    return once(s,old,new)


_KERNEL=None
def kernel():
    global _KERNEL
    if _KERNEL is None:_KERNEL=sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(),NAME),NAME)
    return _KERNEL
@torch.no_grad()
def chase(matrix):
    output=matrix.clone();reflectors=torch.empty((matrix.shape[0],1024,32,64),device=matrix.device,dtype=torch.float32)
    kernel().launch((matrix.shape[0]*4,1,1),(1024,1,1),(output,reflectors));return output,reflectors
@contextlib.contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024=chase if candidate else ORIGINAL
    try:yield
    finally:sub._e549_band32_to_tridiagonal_n1024=ORIGINAL
def matrix_for(rotation=None):
    declared=770002 if rotation is None else _combine(770002,rotation)
    return generate_input(60,1024,2,benchmark_input_seed(declared),"mixed")
@torch.no_grad()
def parent(matrix,candidate):
    with patched(candidate):return sub.custom_kernel(matrix)
@torch.no_grad()
def common_band(matrix):
    exact=matrix[quad.exact_mask(matrix)].contiguous();return quad.common_band(exact)[0]
def elapsed(fn):
    clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(old,new,pairs=20):
    for _ in range(12):old();new()
    aa=[];bb=[];ss=[]
    for i in range(pairs):
        v=[elapsed(old),elapsed(new),elapsed(new),elapsed(old)];a=.5*(v[0]+v[3]);b=.5*(v[1]+v[2]);aa.append(a);bb.append(b);ss.append(a-b);print(i,v,ss[-1],flush=True)
    return {"old_median_ms":statistics.median(aa),"new_median_ms":statistics.median(bb),"paired_saving_median_ms":statistics.median(ss),"new_wins":sum(x>0 for x in ss),"paired_savings_ms":ss}
@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH:raise RuntimeError(source_hash())
    matrix=matrix_for();band=common_band(matrix);old=ORIGINAL(band);new=chase(band)
    equality={"tridiagonal_bitwise":bool(torch.equal(old[0],new[0])),"reflectors_bitwise":bool(torch.equal(old[1],new[1])),"max_tri":float((old[0]-new[0]).abs().amax()),"max_ref":float((old[1]-new[1]).abs().amax())}
    stage=paired(lambda:ORIGINAL(band),lambda:chase(band));checker=list(check_implementation(matrix,parent(matrix,True)))
    parent_timing=paired(lambda:parent(matrix,False),lambda:parent(matrix,True),12) if checker[0] and stage["paired_saving_median_ms"]>=.2 else None
    rotations=[]
    if parent_timing and parent_timing["paired_saving_median_ms"]>=.15:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local=matrix_for(rotation);c=list(check_implementation(local,parent(local,True)));rotations.append({"rotation":rotation,"checker":c});print(rotations[-1],flush=True)
            if not c[0]:break
    result={"experiment":"E835 E549 cp.async tile reuse","submission_sha256":EXPECTED_HASH,"equality":equality,"stage":stage,"checker":checker,"parent":parent_timing,"rotations":rotations,"submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
