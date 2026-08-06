"""E1495: row-start swizzles for the stride-180 dense-shared n176 reducer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1495_n176_dense_row_swizzle.json"
STRIDE = 180
MASKS = (0, 1, 3, 7, 15, 31)


def build(mask):
    name = f"e1495_reduce176_dense_swizzle{mask}"
    skew = "0" if mask == 0 else f"(ROW&{mask})"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        f"constexpr int N=176,STRIDE={STRIDE},TRI=N*STRIDE+{mask},B=4;\n"
        f"#define A(ROW,COL) a[(ROW)*STRIDE+{skew}+(COL)]",
        1,
    )
    source = source.replace(
        " for(int row=0;row<N;++row)if(tid<=row)\n"
        "   a[row*(row+1)/2+tid]=src[row*N+tid];",
        " for(int index=tid;index<N*N;index+=blockDim.x){\n"
        "   int row=index/N,col=index-row*N;\n"
        "   if(col<=row)A(row,col)=src[index];\n"
        " }",
        1,
    )
    replacements = {
        "a[row*(row+1)/2+col]": "A(row,col)",
        "a[col*(col+1)/2+col]": "A(col,col)",
        "a[rr*(rr+1)/2+cc]": "A(rr,cc)",
        "a[packed]": "A(gr,gc)",
        "a[packed+1]": "A(gr,gc+1)",
        "a[(N-1)*N/2+N-2]": "A(N-1,N-2)",
        "a[(N-2)*(N-1)/2+N-2]": "A(N-2,N-2)",
        "a[(N-1)*N/2+N-1]": "A(N-1,N-1)",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)
    source = source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {mask: build(mask) for mask in MASKS}


def shared_bytes(mask):
    return (176 * STRIDE + mask + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4


@torch.no_grad()
def allocate(data):
    values = torch.empty(data.shape[:-1], device=data.device)
    return (
        torch.empty_like(data),
        values,
        torch.empty_like(values),
        torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(data, mask, work):
    saved, diagonal, off, timers = work
    KERNELS[mask].launch(
        (data.shape[0], 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=shared_bytes(mask),
    )
    return saved


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    works = {mask: allocate(data) for mask in MASKS}
    for mask in MASKS:
        for _ in range(4):
            launch(data, mask, works[mask])
    torch.cuda.synchronize()
    samples = {mask: [] for mask in MASKS}
    for repeat in range(40):
        order = MASKS if not repeat & 1 else tuple(reversed(MASKS))
        for mask in order:
            samples[mask].append(
                elapsed(lambda mask=mask: launch(data, mask, works[mask]))
            )
    medians = {mask: statistics.median(values) for mask, values in samples.items()}
    selected = min(medians, key=medians.get)
    saved, diagonal, off, timers = works[selected]
    launch(data, selected, works[selected])
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (data.shape[0] * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    result = {
        "experiment": "E1495 n176 dense shared row swizzle",
        "submission_sha256": digest,
        "medians_ms": {str(key): value for key, value in medians.items()},
        "samples_ms": {str(key): value for key, value in samples.items()},
        "selected_mask": selected,
        "selected_checker": list(check_implementation(data, (vectors, values))),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
