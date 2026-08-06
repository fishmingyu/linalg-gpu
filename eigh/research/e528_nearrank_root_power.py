"""Use a projector-power DAG only at nearrank1024's n768 root."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL=sub.spectral_split_fast_cholesky


CONFIG = None


def split_power(matrix,*args,**kwargs):
    if matrix.shape[-1]==768 and CONFIG is not None:
        ranges,reorth,use_power,skip_first=CONFIG
        kwargs["range_iterations"]=ranges
        kwargs["reorthogonalize_every"]=reorth
        kwargs["power_range_iteration"]=use_power
        if skip_first:
            original_orthogonalize=kwargs["orthogonalize_fn"]
            state={"calls":0}
            def scheduled_orthogonalize(local,**local_kwargs):
                call=state["calls"]
                state["calls"]+=1
                if call==0:
                    return sub.normalize_columns_(local)
                return original_orthogonalize(local,**local_kwargs)
            kwargs["orthogonalize_fn"]=scheduled_orthogonalize
    return ORIGINAL(matrix,*args,**kwargs)


def raw_nearrank(data):
    return sub._nearrank1024_eigh(
        data,low_precision_projector=False,low_precision_sign=True,
    )


def call(data,config):
    global CONFIG
    if config is None:return raw_nearrank(data)
    CONFIG=config
    original=sub.spectral_split_fast_cholesky
    sub.spectral_split_fast_cholesky=split_power
    try:return raw_nearrank(data)
    finally:
        sub.spectral_split_fast_cholesky=original
        CONFIG=None


def timed(function,repeats=8):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    data=generate_input(60,1024,0,benchmark_input_seed(770005),"nearrank")
    for name,config in (
        ("production",None),
        ("iterative_r8_e4",(8,4,False,False)),
    ):
        try:
            median,samples,output=timed(lambda c=config:call(data,c))
            print(f"{name} median={median:.6f} samples={samples} check={check_implementation(data,output)}",flush=True)
        except Exception as error:
            torch.cuda.synchronize();print(f"{name} ERROR {type(error).__name__}: {error}",flush=True)


if __name__=="__main__":main()
