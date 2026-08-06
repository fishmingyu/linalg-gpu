"""Accurate allocation-free forms of dense512's outer Newton update."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

base=inspect.getsource(sub._e083_dense512)
def make(name,body,drop_eye=False):
 src=base.replace("def _e083_dense512(",f"def {name}(",1)
 old="        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)"
 assert old in src;src=src.replace(old,body)
 if drop_eye:src=src.replace("        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)\n","")
 exec(src,sub.__dict__);return sub.__dict__[name]
matrix_form=make("matrix_form","""        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram""",True)
fused_ieee_gram=make("fused_ieee_gram","""        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        torch.set_float32_matmul_precision("high")
        vectors = torch.baddbmm(
            vectors, vectors, gram, beta=1.5, alpha=-0.5
        )""",True)
fused_ieee_update=make("fused_ieee_update","""        gram = vectors.mT @ vectors
        torch.set_float32_matmul_precision("highest")
        vectors = torch.baddbmm(
            vectors, vectors, gram, beta=1.5, alpha=-0.5
        )
        torch.set_float32_matmul_precision("high")""",True)

def timed(fn,repeats=9):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(1029),"dense");orig=sub._e083_dense512
 for name,impl in (("baseline",orig),("matrix",matrix_form),("ieee_gram",fused_ieee_gram),("ieee_update",fused_ieee_update)):
  sub._e083_dense512=impl
  try:med,s,out=timed(lambda:sub.custom_kernel(x))
  finally:sub._e083_dense512=orig
  print(f"name={name} median={med:.4f} samples={s} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
