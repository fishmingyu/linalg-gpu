"""Paired affected-parent timings for empty-buffer mixed_qr_active."""
from __future__ import annotations
import argparse,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e343_qr_empty_buffers import candidate_qr

SPECS={
 "dense":(640,512,2,1029,"dense"),
 "mixed":(640,512,2,770001,"mixed"),
 "lapack":(640,512,0,780001,"lapack_dense_even_spectrum"),
}
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument("route",choices=SPECS);a=p.parse_args();b,n,c,s,k=SPECS[a.route]
 x=generate_input(b,n,c,benchmark_input_seed(s),k);original=sub.mixed_qr_active
 def candidate():
  sub.mixed_qr_active=candidate_qr
  try:return sub.custom_kernel(x)
  finally:sub.mixed_qr_active=original
 funcs={"baseline":lambda:sub.custom_kernel(x),"candidate":candidate};funcs["baseline"]();candidate();torch.cuda.synchronize();samples={k:[] for k in funcs}
 for repeat in range(12):
  order=("baseline","candidate") if repeat%2==0 else ("candidate","baseline")
  for name in order:
   begin=torch.cuda.Event(True);end=torch.cuda.Event(True);begin.record();out=funcs[name]();end.record();end.synchronize();samples[name].append(begin.elapsed_time(end))
 med={k:statistics.median(v) for k,v in samples.items()};out=candidate();print(f"route={a.route} samples={samples}");print(f"medians={med} speedup={med['baseline']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
