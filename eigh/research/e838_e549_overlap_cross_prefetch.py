"""E838: overlap E836 cross-tile cp.async with diagonal-tile math."""

from __future__ import annotations

import contextlib, hashlib, json, statistics
from pathlib import Path
import torch
import submission as sub
from reference import check_implementation
from research import e835_e549_cpasync_tile_reuse as helper
from research import e836_e549_cpasync_all_waves as e836
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98"
OUTPUT=ROOT/"results/e838_e549_overlap_cross_prefetch.json"
NAME="e838_e549_overlap_cross_prefetch"
ORIGINAL=sub._e549_band32_to_tridiagonal_n1024


def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
def candidate_source():
    s=e836.candidate_source().replace(e836.NAME,NAME)
    anchor="            const int next_length = min(bandwidth, n - next_start);\n\n"
    begin=s.index("            {\n                #pragma unroll",s.index(anchor)+len(anchor))
    end=s.index("\n\n            // Both projections",begin)
    late=s[begin:end]
    if "upper_tile" not in late or "cp.async.wait_group 0" not in late:raise RuntimeError("cross block changed")
    issue=late.replace("next_start","prefetch_next_start").replace("next_length","prefetch_next_length")
    issue=issue.replace(
        '                asm volatile("cp.async.wait_group 0;" ::: "memory");\n                __syncwarp();\n',"")
    early=("            if (block + 1 < block_count) {\n"
           "                const int prefetch_next_start = support_start + bandwidth;\n"
           "                const int prefetch_next_length = min(bandwidth, n - prefetch_next_start);\n"
           + issue.replace("            {\n","                {\n",1)
           + "\n            }\n\n")
    diagonal_comment="            // Diagonal tile H_k A_kk H_k.\n"
    if s.count(diagonal_comment)!=1:raise RuntimeError("diagonal comment")
    wait='''            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();'''
    s=s[:begin]+wait+s[end:]
    return s.replace(diagonal_comment,early+diagonal_comment,1)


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
def elapsed(fn):
    clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(old,new,pairs=16):
    for _ in range(12):old();new()
    aa=[];bb=[];ss=[]
    for i in range(pairs):
        v=[elapsed(old),elapsed(new),elapsed(new),elapsed(old)];a=.5*(v[0]+v[3]);b=.5*(v[1]+v[2]);aa.append(a);bb.append(b);ss.append(a-b);print(i,v,ss[-1],flush=True)
    return {"old_median_ms":statistics.median(aa),"new_median_ms":statistics.median(bb),"paired_saving_median_ms":statistics.median(ss),"new_wins":sum(x>0 for x in ss),"paired_savings_ms":ss}
@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH:raise RuntimeError(source_hash())
    matrix=helper.matrix_for();band=helper.common_band(matrix);old=ORIGINAL(band);new=chase(band)
    equality={"tri":bool(torch.equal(old[0],new[0])),"ref":bool(torch.equal(old[1],new[1])),"max_tri":float((old[0]-new[0]).abs().amax()),"max_ref":float((old[1]-new[1]).abs().amax())}
    stage=paired(lambda:ORIGINAL(band),lambda:chase(band),20);checker=list(check_implementation(matrix,parent(matrix,True)))
    timing=paired(lambda:parent(matrix,False),lambda:parent(matrix,True),12) if checker[0] and stage["paired_saving_median_ms"]>=.2 else None
    result={"experiment":"E838 E549 overlap cross prefetch","submission_sha256":EXPECTED_HASH,"equality":equality,"stage":stage,"checker":checker,"parent":timing,"submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
