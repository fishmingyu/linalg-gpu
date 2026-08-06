"""E841: fuse diagonal/cross projection, scalar, and update phases."""

from __future__ import annotations
import contextlib,hashlib,json,statistics
from pathlib import Path
import torch
import submission as sub
from reference import check_implementation
from research import e835_e549_cpasync_tile_reuse as helper
from research import e839_e549_two_group_pipeline as base
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="c7986aee614ea1a89837cf3285795688e00937ab3c0936290ed8aed9ea7099ef"
OUTPUT=ROOT/"results/e841_e549_fused_diag_cross_phases.json";NAME="e841_e549_fused_diag_cross_phases";ORIGINAL=sub._e549_band32_to_tridiagonal_n1024
def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
FAST=r'''            if (block + 1 < block_count) {
                const int fused_next_start = support_start + bandwidth;
                const int fused_next_length = min(bandwidth, n - fused_next_start);

                // Form all three projection vectors before one CTA barrier.
                for (int row = local_warp; row < length; row += local_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32)
                        dot += diagonal_tile[subgroup][row][j] * vectors[block][j];
                    dot = warp_sum(dot);
                    if (lane == 0) fused_diagonal_projection[subgroup][row] = dot;
                }
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncwarp();
                for (int row = local_warp; row < length; row += local_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < fused_next_length; j += 32)
                        dot += upper_tile[subgroup][row][j] * vectors[block + 1][j];
                    dot = warp_sum(dot);
                    if (lane == 0) right_projection[subgroup][row] = dot;
                }
                for (int row = local_warp; row < fused_next_length; row += local_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32)
                        dot += lower_tile[subgroup][row][j] * vectors[block][j];
                    dot = warp_sum(dot);
                    if (lane == 0) left_projection[subgroup][row] = dot;
                }
                __syncthreads();

                // One warp forms both scalars; publish them together.
                if (local_warp == 0) {
                    float diagonal_value = lane < length
                        ? vectors[block][lane]
                            * fused_diagonal_projection[subgroup][lane] : 0.0f;
                    diagonal_value = warp_sum(diagonal_value);
                    float cross_value = lane < length
                        ? vectors[block][lane] * right_projection[subgroup][lane]
                        : 0.0f;
                    cross_value = warp_sum(cross_value);
                    if (lane == 0) {
                        fused_scalar[subgroup][0] = diagonal_value;
                        fused_scalar[subgroup][1] = cross_value;
                    }
                }
                __syncthreads();
                const float fused_diagonal_scalar = fused_scalar[subgroup][0];
                const float fused_cross_scalar = fused_scalar[subgroup][1];

                // Diagonal and cross tiles are disjoint; update both before
                // the single wave-final barrier.
                for (int row = local_warp; row < length; row += local_warps) {
                    const float u_row = vectors[block][row];
                    const float w_row = 2.0f * (
                        fused_diagonal_projection[subgroup][row]
                        - u_row * fused_diagonal_scalar);
                    for (int j = lane; j < length; j += 32) {
                        const float w_j = 2.0f * (
                            fused_diagonal_projection[subgroup][j]
                            - vectors[block][j] * fused_diagonal_scalar);
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j]
                            = diagonal_tile[subgroup][row][j]
                            - (w_row * vectors[block][j] + u_row * w_j);
                    }
                }
                for (int row = local_warp; row < length; row += local_warps) {
                    for (int j = lane; j < fused_next_length; j += 32) {
                        const float updated = upper_tile[subgroup][row][j]
                            - 2.0f * vectors[block][row]
                                * left_projection[subgroup][j]
                            - 2.0f * right_projection[subgroup][row]
                                * vectors[block + 1][j]
                            + 4.0f * vectors[block][row] * fused_cross_scalar
                                * vectors[block + 1][j];
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + fused_next_start + j] = updated;
                    }
                }
                for (int row = local_warp; row < fused_next_length; row += local_warps) {
                    for (int j = lane; j < length; j += 32) {
                        const float updated = lower_tile[subgroup][row][j]
                            - 2.0f * left_projection[subgroup][row]
                                * vectors[block][j]
                            - 2.0f * vectors[block + 1][row]
                                * right_projection[subgroup][j]
                            + 4.0f * vectors[block + 1][row] * fused_cross_scalar
                                * vectors[block][j];
                        matrices[matrix_base
                            + (long long)(fused_next_start + row) * n
                            + support_start + j] = updated;
                    }
                }
                __syncthreads();
                continue;
            }

'''
def candidate_source():
 s=base.candidate_source().replace(base.NAME,NAME)
 s=s.replace("    __shared__ float lower_tile[4][32][32];",
             "    __shared__ float lower_tile[4][32][32];\n    __shared__ float fused_diagonal_projection[4][64];\n    __shared__ float fused_scalar[4][2];",1)
 marker="            // Diagonal tile H_k A_kk H_k.\n"
 if s.count(marker)!=1:raise RuntimeError("phase marker")
 return s.replace(marker,FAST+marker,1)
_K=None
def kernel():
 global _K
 if _K is None:_K=sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(),NAME),NAME)
 return _K
@torch.no_grad()
def chase(m):
 o=m.clone();r=torch.empty((m.shape[0],1024,32,64),device=m.device,dtype=torch.float32);kernel().launch((m.shape[0]*4,1,1),(1024,1,1),(o,r));return o,r
@contextlib.contextmanager
def patched(c):
 sub._e549_band32_to_tridiagonal_n1024=chase if c else ORIGINAL
 try:yield
 finally:sub._e549_band32_to_tridiagonal_n1024=ORIGINAL
@torch.no_grad()
def parent(m,c):
 with patched(c):return sub.custom_kernel(m)
def elapsed(f):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=f();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(a,b,p=16):
 for _ in range(12):a();b()
 ss=[];aa=[];bb=[]
 for i in range(p):
  v=[elapsed(a),elapsed(b),elapsed(b),elapsed(a)];x=.5*(v[0]+v[3]);y=.5*(v[1]+v[2]);aa.append(x);bb.append(y);ss.append(x-y);print(i,v,ss[-1],flush=True)
 return {"old_median_ms":statistics.median(aa),"new_median_ms":statistics.median(bb),"paired_saving_median_ms":statistics.median(ss),"new_wins":sum(x>0 for x in ss),"paired_savings_ms":ss}
@torch.no_grad()
def main():
 if source_hash()!=EXPECTED_HASH:raise RuntimeError(source_hash())
 m=helper.matrix_for();band=helper.common_band(m);a=ORIGINAL(band);b=chase(band);eq={"tri":bool(torch.equal(a[0],b[0])),"ref":bool(torch.equal(a[1],b[1])),"max_tri":float((a[0]-b[0]).abs().amax()),"max_ref":float((a[1]-b[1]).abs().amax())};stage=paired(lambda:ORIGINAL(band),lambda:chase(band),20);checker=list(check_implementation(m,parent(m,True)));pt=paired(lambda:parent(m,False),lambda:parent(m,True),12) if checker[0] and stage["paired_saving_median_ms"]>=.3 else None;result={"experiment":"E841 E549 fused diagonal cross phases","submission_sha256":EXPECTED_HASH,"equality":eq,"stage":stage,"checker":checker,"parent":pt,"submission_sha256_at_finish":source_hash(),"submission_modified":False};OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
