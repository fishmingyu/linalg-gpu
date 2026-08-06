"""Combined matrix-form Newton candidates for all mixed512 specialists."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e358_mixed_shared_newton_forms import truncated_matrix,leaf_matrix

def build(fn,name,repls):
 src=inspect.getsource(fn).replace(f"def {fn.__name__}(",f"def {name}(",1)
 for old,new in repls:assert old in src;src=src.replace(old,new)
 exec(src,sub.__dict__);return sub.__dict__[name]
positive=build(sub._e212_mixed_positive384_eigh,"mixed_positive_matrix",[( '''    eye192 = torch.eye(192, device=data.device).expand(
        2 * batch, -1, -1
    )
    child_vectors = 0.5 * child_vectors @ (
        3.0 * eye192 - child_vectors.mT @ child_vectors
    )
''','''    child_gram = child_vectors.mT @ child_vectors
    child_gram.mul_(-0.5)
    child_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    child_vectors = child_vectors @ child_gram
'''),('''    eye384 = torch.eye(384, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (
        3.0 * eye384 - vectors.mT @ vectors
    )
''','''    root_gram = vectors.mT @ vectors
    root_gram.mul_(-0.5)
    root_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ root_gram
''')])
lowrank=build(sub._e212_mixed_lowrank512,"mixed_lowrank_matrix",[( '''        vectors = 0.5 * vectors @ (
            3.0 * eye - vectors.mT @ vectors
        )
''','''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
''')])
spectrum=build(sub._e211_mixed_spectrum512,"mixed_spectrum_matrix",[( '''        vectors = 0.5 * vectors @ (
            3.0 * eye - vectors.mT @ vectors
        )
''','''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
''')])
repeated=build(sub.mixed_repeated_krylov_eigh,"mixed_repeated_matrix",[( '''        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        vectors = 0.5 * vectors @ (
            3.0 * eye - vectors.mT @ vectors
        )
''','''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
''')])

NAMES=("truncated_range_eigh","_e208_dense1024_leaf_eigh","_e212_mixed_positive384_eigh","_e212_mixed_lowrank512","_e211_mixed_spectrum512","mixed_repeated_krylov_eigh")
CANDS=(truncated_matrix,leaf_matrix,positive,lowrank,spectrum,repeated)
@torch.no_grad()
def call(x,candidate):
 old=[getattr(sub,n) for n in NAMES]
 if candidate:
  for n,f in zip(NAMES,CANDS):setattr(sub,n,f)
 try:return sub.custom_kernel(x)
 finally:
  for n,f in zip(NAMES,old):setattr(sub,n,f)
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(18):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=call(x,1);print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
