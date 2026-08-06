"""E1351: pack dense2048 certificate RHS into three GEMMs."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib,json,statistics,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1350_dense2048_certificate_profile import RAW,certificate as production_guard
from utils import clear_l2_cache
EXPECTED="cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT=ROOT/"results/e1353_dense2048_probe8_boundary_split.json"
ORIGINAL=sub._guarded_large_eigh
P=8
@torch.no_grad()
def packed_guard(data,vectors,values):
 _,n,_=data.shape;probes=sub._rademacher_probes(n,P,data.device);rhs=probes[None].expand(data.shape[0],-1,-1);scaled=values[:,:,None]*rhs
 q_products=vectors@torch.cat((rhs,scaled),2);compressed=q_products[:,:,:P];compressed_scaled=q_products[:,:,P:]
 centers=torch.tensor((n//4,n//2,3*n//4),device=data.device);offsets=torch.arange(-2,2,device=data.device);indices=(centers[:,None]+offsets[None,:]).reshape(-1);boundary=vectors.index_select(2,indices);boundary_values=values.index_select(1,indices)
 products=data@torch.cat((rhs,compressed),2);source=products[:,:,:P];compressed_residual=products[:,:,P:]-compressed_scaled;boundary_residual=data@boundary-boundary*boundary_values[:,None,:]
 eigen=compressed_residual.square().sum(1).sqrt().amax(1)/source.square().sum(1).sqrt().amax(1).clamp_min(1.e-30);orth=(vectors.mT@compressed-rhs).square().sum(1).sqrt().amax(1);scale=data.abs().sum(1).amax(1).clamp_min(1.e-30);boundary_score=boundary_residual.abs().sum(1).amax(1)/scale
 safe=(eigen<=.025)&(orth<=6.6e-4)&(boundary_score<=.03)&(scale>=32.*n*torch.finfo(torch.float32).eps)
 return safe,{"eigen":eigen,"orth":orth,"boundary":boundary_score,"scale":scale}
@torch.no_grad()
def candidate(data,low_precision_sign=True):
 vectors,values=RAW(data,low_precision_sign=low_precision_sign);safe,_=packed_guard(data,vectors,values)
 if bool(safe.all().item()):return vectors,values
 fallback=~safe;ev,eq=torch.linalg.eigh(data[fallback].contiguous());vectors=vectors.clone();values=values.clone();vectors[fallback]=eq;values[fallback]=ev;return vectors,values
@contextmanager
def enabled(flag):
 sub._guarded_large_eigh=candidate if flag else ORIGINAL
 try:yield
 finally:sub._guarded_large_eigh=ORIGINAL
@torch.no_grad()
def run(data,flag):
 with enabled(flag):return sub.custom_kernel(data)
def elapsed(fn):
 clear_l2_cache();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();o=fn();b.record();b.synchronize();t=float(a.elapsed_time(b));del o;return t
def paired(old,new,pairs):
 for fn in (old,new,new,old):o=fn();del o
 torch.cuda.synchronize();samples={"production":[],"candidate":[]};s=[]
 for i in range(pairs):
  order=(("production",old),("candidate",new));order=tuple(reversed(order)) if i&1 else order;row={}
  for label,fn in order:row[label]=elapsed(fn);samples[label].append(row[label])
  s.append(row["production"]-row["candidate"])
 return {"production_median_ms":statistics.median(samples["production"]),"candidate_median_ms":statistics.median(samples["candidate"]),"paired_saving_median_ms":statistics.median(s),"wins":sum(x>0 for x in s),"samples_ms":samples,"savings_ms":s}
@torch.no_grad()
def main():
 if hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()!=EXPECTED:raise RuntimeError("source drift")
 screens=[];actual=None
 for rotation in (None,17,5907,99173,20260703,3,123,1729,271828):
  declared=224466 if rotation is None else _combine(224466,rotation);data=generate_input(8,2048,1,benchmark_input_seed(declared),"dense");vectors,values=RAW(data);old_safe,_,old_scores=production_guard(data,vectors,values);new_safe,new_scores=packed_guard(data,vectors,values);old=run(data,False);new=run(data,True);torch.cuda.synchronize();row={"rotation":rotation,"same_safe":bool(torch.equal(old_safe,new_safe)),"old_safe_count":int(old_safe.sum()),"new_safe_count":int(new_safe.sum()),"production":list(check_implementation(data,old)),"candidate":list(check_implementation(data,new)),"bitwise_vectors":bool(torch.equal(old[0],new[0])),"bitwise_values":bool(torch.equal(old[1],new[1])),"score_delta":{"eigen":float((old_scores["eigen_max"]-new_scores["eigen"].amax()).abs()),"orth":float((old_scores["orth_max"]-new_scores["orth"].amax()).abs()),"boundary":float((old_scores["boundary_max"]-new_scores["boundary"].amax()).abs())}};screens.append(row);print(rotation,{"same":row["same_safe"],"safe":row["new_safe_count"],"pass":row["candidate"][0],"bitwise":row["bitwise_vectors"]},flush=True)
  if rotation is None:actual=(data,vectors,values)
 data,vectors,values=actual;guard_timing=paired(lambda:production_guard(data,vectors,values),lambda:packed_guard(data,vectors,values),32);parent_timing=paired(lambda:run(data,False),lambda:run(data,True),24)
 promote=all(r["same_safe"] and r["candidate"][0] and r["bitwise_vectors"] and r["bitwise_values"] for r in screens) and parent_timing["paired_saving_median_ms"]>=.20 and parent_timing["wins"]>=18
 result={"experiment":"E1353 dense2048 probe8 plus split boundary certificate","submission_sha256":EXPECTED,"screens":screens,"guard_timing":guard_timing,"parent_timing":parent_timing,"decision":"PROMOTE" if promote else "NO_GO","submission_modified":False};OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps({"guard":{k:v for k,v in guard_timing.items() if k not in ("samples_ms","savings_ms")},"parent":{k:v for k,v in parent_timing.items() if k not in ("samples_ms","savings_ms")},"decision":result["decision"]},indent=2))
if __name__=="__main__":main()
