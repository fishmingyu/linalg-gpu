"""E578: one rank320 wave for mixed512 dense + PSD rows."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ORIGINAL=sub._mixed512_eigh_scheduled
PSD_NEWTON_STEPS=0
UNIFIED_SOLVER=None
PSD_GUARD=False

@torch.no_grad()
def scheduler(data,stats):
 batch,n,_=data.shape
 route_ids=torch.empty((batch,),device=data.device,dtype=torch.int32);counts_device=torch.zeros((9,),device=data.device,dtype=torch.int32)
 sub._e185_mixed512_route_ids_kernel[(1,)](stats,route_ids,counts_device,batch=batch,BLOCK=sub.triton.next_power_of_2(batch),num_warps=8,num_stages=1)
 _,order=torch.sort(route_ids);packed=data.index_select(0,order);counts=[int(v) for v in counts_device.cpu().tolist()];starts=[0]
 for count in counts:starts.append(starts[-1]+count)
 groups=[packed[starts[i]:starts[i+1]] for i in range(9)]
 lowrank_input,unknown_input,spectrum_input,band_input,dense_input,repeated_input,clustered_input,psd_input,rowscale_input=groups
 dense_exact_output,band_output=sub._mixed512_owned_exact_packed(unknown_input,band_input,counts[1])
 lowrank_output=sub._e212_mixed_lowrank512(lowrank_input) if lowrank_input.shape[0] else (lowrank_input,data.new_empty((0,n)))
 if spectrum_input.shape[0]:spectrum_leaves,spectrum_state=sub._e484_mixed_spectrum_pre(spectrum_input)
 else:spectrum_leaves=spectrum_state=None

 # One regular rank320 wave replaces the former dense wave plus PSD CQR/QR.
 unified=torch.cat((dense_input,psd_input),dim=0)
 if unified.shape[0]:
  if UNIFIED_SOLVER is None:uq,ul=sub.mixed_dense_fast(unified,hybrid_solver=sub.hybrid_eigh_512)
  else:uq,ul=UNIFIED_SOLVER(dense_input,psd_input)
  dc=dense_input.shape[0]
  dense_output=(uq[:dc],ul[:dc]);pq=uq[dc:]
  if PSD_NEWTON_STEPS and pq.shape[0]:
   previous=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("highest")
   for _ in range(PSD_NEWTON_STEPS):
    gram=pq.mT@pq;gram.mul_(-0.5);gram.diagonal(dim1=-2,dim2=-1).add_(1.5);pq=pq@gram
   torch.set_float32_matmul_precision(previous)
  psd_output=(pq,ul[dc:])
 else:
  empty=data.new_empty((0,n));dense_output=(dense_input,empty);psd_output=(psd_input,empty)
 if PSD_GUARD and psd_input.shape[0]:
  previous=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("highest")
  pgram=psd_output[0].mT@psd_output[0];pgram.diagonal(dim1=-2,dim2=-1).sub_(1.0)
  risk=pgram.abs().sum(dim=1).amax(dim=1)>5.0e-3
  torch.set_float32_matmul_precision(previous)
  if bool(risk.any().item()):
   safe,_=sub.mixed_psd_rowscale_fused(psd_input[risk].contiguous(),rowscale_input[:0].contiguous(),qr_module=None)
   pq,pl=psd_output;pq=pq.clone();pl=pl.clone();pq[risk]=safe[0];pl[risk]=safe[1];psd_output=(pq,pl)

 repeated_output=sub.mixed_repeated_krylov_eigh(repeated_input,seed_width=40) if repeated_input.shape[0] else (repeated_input,data.new_empty((0,n)))
 clustered_output=sub._clustered512_eigh_qr(clustered_input) if clustered_input.shape[0] else (clustered_input,data.new_empty((0,n)))

 # Rowscale retains its stable block solver and stays pooled with spectrum.
 row_leaves=rowscale_input[:,:256,:256].contiguous() if rowscale_input.shape[0] else None
 if spectrum_leaves is not None and row_leaves is not None:
  sc=spectrum_leaves.shape[0];leaves=torch.cat((spectrum_leaves,row_leaves),dim=0);lv,lq=sub._e208_dense1024_leaf_eigh(leaves)
  spectrum_output=sub._e484_mixed_spectrum_post(spectrum_state,lv[:sc],lq[:sc]);row_values,row_vectors=lv[sc:],lq[sc:]
 elif spectrum_leaves is not None:
  lv,lq=sub._e208_dense1024_leaf_eigh(spectrum_leaves);spectrum_output=sub._e484_mixed_spectrum_post(spectrum_state,lv,lq);row_values=row_vectors=None
 elif row_leaves is not None:
  row_values,row_vectors=sub._e208_dense1024_leaf_eigh(row_leaves);spectrum_output=(spectrum_input,data.new_empty((0,n)))
 else:
  spectrum_output=(spectrum_input,data.new_empty((0,n)));row_values=row_vectors=None
 if row_vectors is not None:
  rv=torch.eye(n,device=data.device).expand(rowscale_input.shape[0],-1,-1).clone();rv[:,:256,:256]=row_vectors
  rl=torch.cat((row_values,torch.zeros((rowscale_input.shape[0],256),device=data.device)),dim=1);rl,ro=rl.sort(dim=1);rv=rv.gather(2,ro[:,None,:].expand(-1,n,-1));rowscale_output=(rv,rl)
  rowscale_output=sub._mixed512_rowscale_input_guard(rowscale_input,*rowscale_output)
 else:rowscale_output=(rowscale_input,data.new_empty((0,n)))

 vectors=torch.empty_like(data);values=torch.empty((batch,n),device=data.device)
 outputs=((0,starts[1],lowrank_output),(starts[1],starts[2],dense_exact_output),(starts[2],starts[3],spectrum_output),(starts[3],starts[4],band_output),(starts[4],starts[5],dense_output),(starts[5],starts[6],repeated_output),(starts[6],starts[7],clustered_output),(starts[7],starts[8],psd_output),(starts[8],starts[9],rowscale_output))
 for begin,end,out in outputs:
  destination=order[begin:end];vectors[destination]=out[0];values[destination]=out[1]
 return vectors,values

@torch.no_grad()
def call(data,candidate=True):
 if not candidate:return sub.custom_kernel(data)
 old=sub._mixed512_eigh_scheduled;sub._mixed512_eigh_scheduled=scheduler
 try:return sub.custom_kernel(data)
 finally:sub._mixed512_eigh_scheduled=old

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");out=call(data);torch.cuda.synchronize();print("check",check_implementation(data,out),flush=True)
 masks=sub.mixed_profile_masks(data)
 for name in ("dense","psd","rowscale"):
  m=masks[name];print(name,int(m.sum()),check_implementation(data[m].contiguous(),(out[0][m].contiguous(),out[1][m].contiguous())),flush=True)
 funcs={"production":lambda:call(data,False),"candidate":lambda:call(data,True)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};deltas=[];outputs={}
 for pair in range(32):
  order=("production","candidate") if pair%2==0 else ("candidate","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["candidate"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
