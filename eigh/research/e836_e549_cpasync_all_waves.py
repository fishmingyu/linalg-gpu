"""E836: extend E835 cp.async staging to non-quad tail waves."""

from __future__ import annotations

import contextlib, json
from pathlib import Path
import torch
import submission as sub
from reference import check_implementation
from research import e835_e549_cpasync_tile_reuse as base


ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"results/e836_e549_cpasync_all_waves.json"
NAME="e836b_e549_cpasync_all_waves"
ORIGINAL=sub._e549_band32_to_tridiagonal_n1024


def candidate_source():
    s=base.candidate_source().replace(base.NAME,NAME)
    old="""            if (quad) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {"""
    new="""            {
                #pragma unroll
                for (int q = 0; q < (quad ? 4 : 1); ++q) {"""
    if s.count(old)!=2:raise RuntimeError(f"prefetch anchor {s.count(old)}")
    s=s.replace(old,new)
    old="""                    const float tile_value = quad
                        ? diagonal_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j];"""
    new="""                    const float tile_value =
                        diagonal_tile[subgroup][row][j];"""
    if s.count(old)!=2:raise RuntimeError(f"diagonal anchor {s.count(old)}")
    s=s.replace(old,new)
    old="""                    const float tile_value = quad
                        ? upper_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + next_start + j];"""
    new="""                    const float tile_value =
                        upper_tile[subgroup][row][j];"""
    if s.count(old)!=1:raise RuntimeError(f"upper projection anchor {s.count(old)}")
    s=s.replace(old,new)
    old="""                    const float tile_value = quad
                        ? lower_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + j];"""
    new="""                    const float tile_value =
                        lower_tile[subgroup][row][j];"""
    if s.count(old)!=1:raise RuntimeError(f"lower projection anchor {s.count(old)}")
    s=s.replace(old,new)
    old="""                    const float updated = (quad
                        ? upper_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + next_start + j])"""
    new="""                    const float updated =
                        upper_tile[subgroup][row][j]"""
    if s.count(old)!=1:raise RuntimeError(f"upper update anchor {s.count(old)}")
    s=s.replace(old,new)
    old="""                    const float updated = (quad
                        ? lower_tile[subgroup][row][j]
                        : matrices[matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + j])"""
    new="""                    const float updated =
                        lower_tile[subgroup][row][j]"""
    if s.count(old)!=1:raise RuntimeError(f"lower update anchor {s.count(old)}")
    return s.replace(old,new)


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
@torch.no_grad()
def parent(matrix,candidate):
    with patched(candidate):return sub.custom_kernel(matrix)
@torch.no_grad()
def main():
    if base.source_hash()!=base.EXPECTED_HASH:raise RuntimeError(base.source_hash())
    matrix=base.matrix_for();band=base.common_band(matrix);old=ORIGINAL(band);new=chase(band)
    equality={"tridiagonal_bitwise":bool(torch.equal(old[0],new[0])),"reflectors_bitwise":bool(torch.equal(old[1],new[1])),"max_tri":float((old[0]-new[0]).abs().amax()),"max_ref":float((old[1]-new[1]).abs().amax())}
    stage=base.paired(lambda:ORIGINAL(band),lambda:chase(band),20);checker=list(check_implementation(matrix,parent(matrix,True)))
    parent_timing=base.paired(lambda:parent(matrix,False),lambda:parent(matrix,True),12) if checker[0] and stage["paired_saving_median_ms"]>=.5 else None
    rotations=[]
    if parent_timing and parent_timing["paired_saving_median_ms"]>=.5:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local=base.matrix_for(rotation);c=list(check_implementation(local,parent(local,True)));rotations.append({"rotation":rotation,"checker":c});print(rotations[-1],flush=True)
            if not c[0]:break
    result={"experiment":"E836 E549 cp.async all waves","submission_sha256":base.EXPECTED_HASH,"equality":equality,"stage":stage,"checker":checker,"parent":parent_timing,"rotations":rotations,"submission_sha256_at_finish":base.source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
