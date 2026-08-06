"""Delete the exact P^4 @ leading-identity GEMM in the LAPACK root."""
from __future__ import annotations
import inspect,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

source=inspect.getsource(sub.reuse_zero_root_split).replace("def reuse_zero_root_split(","def candidate_root(",1)
old='''    low = eye[:, :, :rank].clone()
    for iteration in range(range_steps):
        low = low_projector @ low
        if root_range_iterations == 12 and iteration == 0:
            # P^4 applied to coordinate columns is still well conditioned;
            # scaling its columns is sufficient before the two later CQRs.
            normalize_columns_(low)
        elif root_range_iterations == 12 and iteration + 1 == range_steps:
            # The complete Householder QR below is the authoritative final
            # range factorization, so do not form a second low Gram/POTRF/
            # TRSM immediately before it.
            pass
        elif iteration == 0 or (
            (iteration + 1) % checkpoint_every == 0
        ):
            low = cholesky_fn(
                low, passes=1, ridge=1e-6, inverse_precision="high"
            )
        else:
            normalize_fn(low)
'''
new='''    if root_range_iterations == 12:
        # P^4 @ I[:, :, :rank] is exactly the leading column slice.
        low = low_projector[:, :, :rank].contiguous()
        normalize_columns_(low)
        for iteration in range(1, range_steps):
            low = low_projector @ low
            if iteration + 1 == range_steps:
                pass
            else:
                low = cholesky_fn(
                    low, passes=1, ridge=1e-6, inverse_precision="high"
                )
    else:
        low = eye[:, :, :rank].clone()
        for iteration in range(range_steps):
            low = low_projector @ low
            if iteration == 0 or (
                (iteration + 1) % checkpoint_every == 0
            ):
                low = cholesky_fn(
                    low, passes=1, ridge=1e-6, inverse_precision="high"
                )
            else:
                normalize_fn(low)
'''
assert old in source
exec(source.replace(old,new),sub.__dict__);candidate_root=sub.__dict__["candidate_root"]

@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");orig=sub.reuse_zero_root_split
 def candidate():
  sub.reuse_zero_root_split=candidate_root
  try:return sub.custom_kernel(x)
  finally:sub.reuse_zero_root_split=orig
 funcs={"baseline":lambda:sub.custom_kernel(x),"candidate":candidate};funcs["baseline"]();candidate();torch.cuda.synchronize();samples={k:[] for k in funcs}
 for repeat in range(16):
  order=("baseline","candidate") if repeat%2==0 else ("candidate","baseline")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=candidate();print(f"samples={samples}");print(f"medians={med} speedup={med['baseline']/med['candidate']:.5f} check={check_implementation(x,out)}")

if __name__=="__main__":main()
