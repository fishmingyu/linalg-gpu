"""E1262: one persistent Triton launch for all 31 dense n1024 WY panels."""

from contextlib import contextmanager
import hashlib, json, statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED="42aae324a1392099c99cff1bc4ca6e4a3f07b53a574f59714b92e734f059a573"
OUTPUT=ROOT/"results/e1262_persistent_dense_panel_replay.json"
ORIGINAL_DENSE=sub.dense_to_band32
ORIGINAL_REPLAY=sub.dense_panel_backtransform
STATE=None


class PackedPanels(list):
    def __init__(self, rows, panel_storage, triangular_storage, batch):
        super().__init__(rows)
        self.panel_storage=panel_storage
        self.triangular_storage=triangular_storage
        self.batch=batch


@triton.jit
def persistent_replay(q,panels,triangular,batch_count:tl.constexpr,
                      BLOCK_COLS:tl.constexpr,BLOCK_ROWS:tl.constexpr):
    batch=tl.program_id(0)
    cols=tl.program_id(1)*BLOCK_COLS+tl.arange(0,BLOCK_COLS)
    col_mask=cols<1024
    rank=tl.arange(0,32)
    for reverse in tl.static_range(31):
        panel_id=30-reverse
        active_start=(panel_id+1)*32
        panel_rows=1024-active_start
        prefix=32*(panel_id*1024-16*panel_id*(panel_id+1))
        panel_base=(prefix*batch_count+batch*32*panel_rows)
        projection=tl.zeros((32,BLOCK_COLS),tl.float32)
        for current in tl.range(0,panel_rows,BLOCK_ROWS,num_stages=2):
            local=current+tl.arange(0,BLOCK_ROWS)
            v_transpose=tl.load(
                panels+panel_base+rank[:,None]*panel_rows+local[None,:],
                mask=local[None,:]<panel_rows,other=0.0)
            tile=tl.load(
                q+batch*1024*1024+(active_start+local[:,None])*1024+cols[None,:],
                mask=(local[:,None]<panel_rows)&col_mask[None,:],other=0.0)
            projection+=tl.dot(v_transpose,tile,input_precision="ieee")
        t=tl.load(
            triangular+(panel_id*batch_count+batch)*32*32
            +rank[None,:]*32+rank[:,None])
        transformed=tl.dot(t,projection,input_precision="ieee")
        for current in tl.range(0,panel_rows,BLOCK_ROWS):
            local=current+tl.arange(0,BLOCK_ROWS)
            v=tl.load(
                panels+panel_base+local[:,None]+rank[None,:]*panel_rows,
                mask=local[:,None]<panel_rows,other=0.0)
            address=q+batch*1024*1024+(active_start+local[:,None])*1024+cols[None,:]
            tile=tl.load(address,mask=(local[:,None]<panel_rows)&col_mask[None,:],other=0.0)
            tile-=tl.dot(v,transformed,input_precision="ieee")
            tl.store(address,tile,mask=(local[:,None]<panel_rows)&col_mask[None,:])


@torch.no_grad()
def packed_dense_to_band(matrix,*,precision="tf32x3",save_panels=True,
                         symmetric_update=False,cluster_gram=False):
    global STATE
    if matrix.shape[-1]!=1024 or not symmetric_update or not cluster_gram:
        return ORIGINAL_DENSE(matrix,precision=precision,save_panels=save_panels,
                              symmetric_update=symmetric_update,cluster_gram=cluster_gram)
    batch,n,_=matrix.shape
    total_per_matrix=32*32*(31*32)//2  # 32 * sum(32, ..., 992)
    panel_storage=torch.empty(batch*total_per_matrix,device=matrix.device,dtype=torch.float32)
    half_storage=torch.empty(batch*total_per_matrix,device=matrix.device,dtype=torch.float16)
    triangular_storage=torch.empty((31,batch,32,32),device=matrix.device,dtype=torch.float32)
    reduced=matrix.clone();qr_output=torch.empty_like(matrix)
    tau=torch.empty((batch,n),device=matrix.device,dtype=torch.float32)
    rows_list=[];offset=0
    for panel_id,panel_start in enumerate(range(0,n-32,32)):
        active_start=panel_start+32;rows=n-active_start;elements=batch*32*rows
        v32=panel_storage[offset:offset+elements].view(batch,32,rows).transpose(1,2)
        v16=half_storage[offset:offset+elements].view(batch,32,rows).transpose(1,2)
        triangular=triangular_storage[panel_id]
        sub._panel_kernels(n)[panel_id].launch(
            (batch*2,1,1),(128,1,1),
            (reduced[:,active_start:,panel_start:panel_start+32],
             qr_output[:,active_start:,panel_start:panel_start+32],
             tau[:,panel_start:panel_start+32],v32,v16),
            shared_mem=(rows*16+32)*4+32*8)
        if rows==32:
            factored=qr_output[:,active_start:,panel_start:panel_start+32]
            identity=torch.eye(32,device=matrix.device).expand(batch,-1,-1)
            reconstructed=torch.tril(factored,diagonal=-1)+identity
            v32.copy_(reconstructed.mT.contiguous().mT)
        gram=sub._e834_entry_sharded_gram_t32_kernel()
        gram.launch((batch*4,1,1),(512,1,1),
                    (v32,tau[:,panel_start:panel_start+32],triangular,rows,n),
                    shared_mem=(32*31//2+2*32*32+16*16)*4)
        reduced=sub._e549_symmetric_compact_block_update(
            reduced,v32,triangular,active_start=active_start,precision=precision)
        rows_list.append((active_start,v32,triangular));offset+=elements
    panels=PackedPanels(rows_list,panel_storage,triangular_storage,batch)
    STATE=panels
    return reduced,panels


@torch.no_grad()
def packed_replay(q,panels,*,precision="high"):
    if not isinstance(panels,PackedPanels) or precision!="highest":
        return ORIGINAL_REPLAY(q,panels,precision=precision)
    persistent_replay[(q.shape[0],triton.cdiv(1024,32))](
        q,panels.panel_storage,panels.triangular_storage,
        batch_count=q.shape[0],BLOCK_COLS=32,BLOCK_ROWS=32,
        num_warps=4,num_stages=2)
    return q


@contextmanager
def patched(value):
    sub.dense_to_band32=packed_dense_to_band if value else ORIGINAL_DENSE
    sub.dense_panel_backtransform=packed_replay if value else ORIGINAL_REPLAY
    try:yield
    finally:
        sub.dense_to_band32=ORIGINAL_DENSE;sub.dense_panel_backtransform=ORIGINAL_REPLAY


def elapsed(fn):
    clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(a,b,pairs=24):
    a();b();torch.cuda.synchronize();x=[];y=[];d=[]
    for i in range(pairs):
        order=((0,a),(1,b)) if not i&1 else ((1,b),(0,a));local={}
        for k,f in order:local[k]=elapsed(f)
        x.append(local[0]);y.append(local[1]);d.append(local[0]-local[1])
    return {"base_median_ms":statistics.median(x),"candidate_median_ms":statistics.median(y),
            "paired_saving_median_ms":statistics.median(d),"wins":sum(v>0 for v in d),"pairs":pairs}


@torch.no_grad()
def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED:raise RuntimeError(digest)
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    def parent(value):
        with patched(value):return sub.custom_kernel(data)
    reference=parent(False);candidate=parent(True)
    result={"experiment":"E1262 persistent dense-panel replay","submission_sha256":EXPECTED,
            "q_bitwise":bool(torch.equal(reference[0],candidate[0])),
            "l_bitwise":bool(torch.equal(reference[1],candidate[1])),
            "q_max_abs":float((reference[0]-candidate[0]).abs().amax()),
            "l_max_abs":float((reference[1]-candidate[1]).abs().amax()),
            "checker":list(check_implementation(data,candidate)),
            "parent_timing":paired(lambda:parent(False),lambda:parent(True)),
            "submission_modified":False}
    result["decision"]="PROMOTE_TO_ROTATIONS" if result["q_bitwise"] and result["l_bitwise"] and result["parent_timing"]["paired_saving_median_ms"]>0 else "NO_GO"
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
