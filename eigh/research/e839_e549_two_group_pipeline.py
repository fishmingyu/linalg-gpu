"""E839: submit diagonal and cross cp.async groups before wait_group 1."""

from __future__ import annotations
import contextlib,hashlib,json,statistics
from pathlib import Path
import torch
import submission as sub
from reference import check_implementation
from research import e835_e549_cpasync_tile_reuse as helper
from research import e838_e549_overlap_cross_prefetch as base
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="9fd41c30c0a2c75bd62fc904ea717cda1e7c66b9312c5c47f352d99def51e79f"
OUTPUT=ROOT/"results/e839_e549_two_group_pipeline.json";NAME="e839_e549_two_group_pipeline";ORIGINAL=sub._e549_band32_to_tridiagonal_n1024
def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
def candidate_source():
 s=base.candidate_source().replace(base.NAME,NAME)
 cross_begin=s.index("            if (block + 1 < block_count) {",s.index("diagonal_tile[subgroup]"))
 cross_end=s.index("            // Diagonal tile H_k A_kk H_k.",cross_begin)
 cross=s[cross_begin:cross_end]
 s=s[:cross_begin]+s[cross_end:]
 old='''                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncwarp();
            }

'''
 new='''                asm volatile("cp.async.commit_group;");
            }

'''+cross+'''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();

'''
 if s.count(old)!=1:raise RuntimeError(f"diagonal wait anchor {s.count(old)}")
 return s.replace(old,new,1)
_KERNEL=None
def kernel():
 global _KERNEL
 if _KERNEL is None:_KERNEL=sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(),NAME),NAME)
 return _KERNEL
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
 from utils import clear_l2_cache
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
 m=helper.matrix_for();band=helper.common_band(m);a=ORIGINAL(band);b=chase(band);eq={"tri":bool(torch.equal(a[0],b[0])),"ref":bool(torch.equal(a[1],b[1])),"max_tri":float((a[0]-b[0]).abs().amax()),"max_ref":float((a[1]-b[1]).abs().amax())};stage=paired(lambda:ORIGINAL(band),lambda:chase(band),20);checker=list(check_implementation(m,parent(m,True)));pt=paired(lambda:parent(m,False),lambda:parent(m,True),12) if checker[0] and stage["paired_saving_median_ms"]>=.15 else None;result={"experiment":"E839 E549 two-group pipeline","submission_sha256":EXPECTED_HASH,"equality":eq,"stage":stage,"checker":checker,"parent":pt,"submission_sha256_at_finish":source_hash(),"submission_modified":False};OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
