"""E1260: fuse per-panel compact control and companion application."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "6a7e424ba5689fb8f2dbb35808b9f844ce3f3c89083283022d7870834fb4b70f"
OUTPUT = ROOT / "results/e1260_combined_companion.json"
ORIGINAL = sub._e549_symmetric_compact_block_update


@torch.no_grad()
def candidate_update(matrix, panel, triangular, *, active_start, precision):
    batch, n, _ = matrix.shape
    panel_rows = n - active_start
    tiles = (n + 63) // 64
    product = torch.empty((batch, n, sub.BLOCK), device=matrix.device)
    sub._compact_matrix_panel_kernel[(batch, tiles)](
        matrix, panel, product, n, active_start, panel_rows,
        block_m=64, block_k=64, use_tf32x3=precision == "tf32x3",
        num_warps=8, num_stages=3,
    )
    companion = torch.empty_like(product)
    sub._compact_companion_kernel[(batch, tiles)](
        product, panel, triangular, companion, n, active_start, panel_rows,
        block_m=64, block_k=64, num_warps=8, num_stages=2,
    )
    device_index = matrix.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    pair_rows, pair_columns = sub._e549_upper_tile_pairs(
        device_index, tiles, active_start // 64
    )
    sub._e549_symmetric_update_upper_kernel[(batch, pair_rows.numel())](
        matrix, panel, companion, matrix, pair_rows, pair_columns, n,
        active_start, panel_rows, block=64,
        use_tf32x3=precision == "tf32x3", num_warps=8, num_stages=2,
    )
    return matrix


@contextmanager
def patched(candidate):
    sub._e549_symmetric_compact_block_update = candidate_update if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_symmetric_compact_block_update = ORIGINAL


def elapsed(function):
    clear_l2_cache(); a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record(); output = function(); b.record(); b.synchronize()
    value = float(a.elapsed_time(b)); del output
    return value


def paired(base, candidate, pairs=24):
    base(); candidate(); torch.cuda.synchronize(); old=[]; new=[]; savings=[]
    for i in range(pairs):
        order=((False,base),(True,candidate)) if not i&1 else ((True,candidate),(False,base))
        local={}
        for label,function in order: local[label]=elapsed(function)
        old.append(local[False]);new.append(local[True]);savings.append(local[False]-local[True])
    return {"base_median_ms":statistics.median(old),"candidate_median_ms":statistics.median(new),
            "paired_saving_median_ms":statistics.median(savings),"wins":sum(x>0 for x in savings),"pairs":pairs}


@torch.no_grad()
def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED: raise RuntimeError(digest)
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    captured=[];old_exact=sub._e549_owned_exact1024
    def capture(matrix): captured.append(matrix);return old_exact(matrix)
    sub._e549_owned_exact1024=capture
    try: sub.custom_kernel(data);torch.cuda.synchronize()
    finally: sub._e549_owned_exact1024=old_exact
    exact=captured[0];native=sub._e549_native_band32_mask(exact);dense=exact[~native].contiguous()
    def stage(candidate):
        with patched(candidate):
            return sub.dense_to_band32(dense,precision="tf32",save_panels=True,symmetric_update=True,cluster_gram=True)
    reference,_=stage(False);proposed,_=stage(True)
    def parent(candidate):
        with patched(candidate): return sub.custom_kernel(data)
    output=parent(True)
    result={"experiment":"E1260 combined control companion","submission_sha256":EXPECTED,
            "reduced_bitwise":bool(torch.equal(reference,proposed)),
            "max_abs":float((reference-proposed).abs().amax()),
            "checker":list(check_implementation(data,output)),
            "stage_timing":paired(lambda:stage(False),lambda:stage(True)),
            "parent_timing":paired(lambda:parent(False),lambda:parent(True)),
            "submission_modified":False}
    result["decision"]="PROMOTE_TO_ROTATIONS" if result["reduced_bitwise"] and result["checker"][0] and result["parent_timing"]["paired_saving_median_ms"]>0 else "NO_GO"
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
