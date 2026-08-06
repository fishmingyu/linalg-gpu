"""E1350: current dense2048 final-certificate phase profile."""
from __future__ import annotations
import hashlib,inspect,json,statistics,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
EXPECTED="cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT=ROOT/"results/e1350_dense2048_certificate_profile.json"
def build_raw():
 source=inspect.getsource(sub._guarded_large_eigh).replace("_guarded_large_eigh","e1350_raw_large_eigh",1);cut=source.index("    _ ,n ,_ =data .shape")
 source=source[:cut]+"    return vectors ,values\n";ns=dict(sub.__dict__);exec(compile(source,__file__,"exec"),ns);return ns["e1350_raw_large_eigh"]
RAW=build_raw()
@torch.no_grad()
def certificate(data,vectors,values,phases=False):
 marks=[]
 def mark(name):
  e=torch.cuda.Event(enable_timing=True);e.record();marks.append((name,e))
 mark("start");_,n,_=data.shape;probes=sub._rademacher_probes(n,16,data.device);source_probe=data@probes;mark("source_probe")
 compressed_vectors=vectors@probes;compressed_scaled=(vectors*values[:,None,:])@probes;mark("q_compress")
 compressed_residual=data@compressed_vectors-compressed_scaled;eigen_score=compressed_residual.square().sum(1).sqrt().amax(1)/source_probe.square().sum(1).sqrt().amax(1).clamp_min(1.e-30);mark("a_compress_reduce")
 orth=(vectors.mT@compressed_vectors-probes).square().sum(1).sqrt().amax(1);mark("orthogonality")
 centers=torch.tensor((n//4,n//2,3*n//4),device=data.device);offsets=torch.arange(-2,2,device=data.device);idx=(centers[:,None]+offsets[None,:]).reshape(-1);bv=vectors.index_select(2,idx);bl=values.index_select(1,idx);br=data@bv-bv*bl[:,None,:];mark("boundary_product")
 scale=data.abs().sum(1).amax(1).clamp_min(1.e-30);bs=br.abs().sum(1).amax(1)/scale;safe=(eigen_score<=.025)&(orth<=6.6e-4)&(bs<=.03)&(scale>=32.*n*torch.finfo(torch.float32).eps);mark("scale_decision");marks[-1][1].synchronize()
 rows=[]
 for (left,a),(right,b) in zip(marks,marks[1:]):rows.append({"phase":right,"ms":float(a.elapsed_time(b))})
 return safe,rows,{"eigen_max":float(eigen_score.amax()),"orth_max":float(orth.amax()),"boundary_max":float(bs.amax())}
def elapsed(fn):
 clear_l2_cache();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();o=fn();b.record();b.synchronize();t=float(a.elapsed_time(b));del o;return t
def timing(fn,n=16):
 for _ in range(3):o=fn();del o
 torch.cuda.synchronize();x=[elapsed(fn) for _ in range(n)];return {"median_ms":statistics.median(x),"samples_ms":x}
@torch.no_grad()
def main():
 if hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()!=EXPECTED:raise RuntimeError("source drift")
 data=generate_input(8,2048,1,benchmark_input_seed(224466),"dense");vectors,values=RAW(data);torch.cuda.synchronize();safe,phases,scores=certificate(data,vectors,values,True)
 result={"experiment":"E1350 dense2048 certificate profile","submission_sha256":EXPECTED,"raw_checker":list(check_implementation(data,(vectors,values))),"safe_count":int(safe.sum()),"scores":scores,"phases":phases,"timing":{"parent":timing(lambda:sub.custom_kernel(data),9),"raw_solver":timing(lambda:RAW(data),9),"certificate":timing(lambda:certificate(data,vectors,values),24)},"submission_modified":False};OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps({"raw_checker":result["raw_checker"],"safe_count":result["safe_count"],"scores":scores,"phases":phases,"timing":{k:v["median_ms"] for k,v in result["timing"].items()}},indent=2))
if __name__=="__main__":main()
