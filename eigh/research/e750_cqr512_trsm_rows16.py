"""Opposite tiling screen: one 16-row RHS tile per CQR256 CTA."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
OUTPUT = ROOT / "results/e750_cqr512_trsm_rows16.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source16(warps):
    name = f"e750_right_trsm256_rows16_w{warps}"
    source = (
        sub._E084_TENSOR_TRSM256_SOURCE
        .replace("constexpr int ROWS = 32;", "constexpr int ROWS = 16;")
        .replace("constexpr int WARPS = 4;", f"constexpr int WARPS = {warps};")
        .replace("right_trsm256_wmma_tf32x1_w4", name)
        .replace("__launch_bounds__(512, 1)", f"__launch_bounds__({warps * 32}, 1)")
    )
    source = source.replace(
        "        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n"
        "        a_hi[index] = wmma::__float_to_tf32(av);\n"
        "        b0_hi[index] = -wmma::__float_to_tf32(b0);\n"
        "        b1_hi[index] = -wmma::__float_to_tf32(b1);",
        "        a_hi[index] = wmma::__float_to_tf32(av);\n"
        "        b0_hi[index] = -wmma::__float_to_tf32(b0);",
    ).replace(
        "      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;",
        "      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0;",
    ).replace(
        "      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n"
        "                             ROWS, wmma::mem_row_major);\n",
        "",
    ).replace(
        "                       wmma::precision::tf32, wmma::row_major> b0h, b1h;",
        "                       wmma::precision::tf32, wmma::row_major> b0h;",
    ).replace(
        "        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n"
        "        wmma::mma_sync(c0, ah, b0h, c0);\n"
        "        wmma::mma_sync(c1, ah, b1h, c1);",
        "        wmma::mma_sync(c0, ah, b0h, c0);",
    ).replace(
        "      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n"
        "                              c1, ROWS, wmma::mem_row_major);\n",
        "",
    )
    return source, name


@functools.cache
def kernel16(warps):
    source, name = source16(warps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def trsm16(
    matrix, lower, *, source_rows, source_columns,
    row_offset, column_offset, rows, destination,
    destination_column_offset, warps,
):
    kernel16(warps).launch(
        (matrix.shape[0], (rows + 15) // 16, 1),
        (warps * 32, 1, 1),
        (
            matrix, lower, destination, matrix.shape[0],
            source_rows, source_columns, row_offset, column_offset, rows,
            destination.shape[-1], destination_column_offset,
        ),
        shared_mem=(256 * 16 + warps * 3 * 256) * 4,
    )
    return destination[:, :, destination_column_offset:destination_column_offset + 256]


@torch.no_grad()
def solve16(matrix, factors, warps):
    l00, l10, l11 = factors; rows = matrix.shape[1]
    output = torch.empty((matrix.shape[0], rows, 512), device=matrix.device)
    y0 = trsm16(
        matrix, l00, source_rows=rows, source_columns=512,
        row_offset=0, column_offset=0, rows=rows, destination=output,
        destination_column_offset=0, warps=warps,
    )
    residual = torch.baddbmm(
        matrix[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0
    )
    trsm16(
        residual, l11, source_rows=rows, source_columns=256,
        row_offset=0, column_offset=0, rows=rows, destination=output,
        destination_column_offset=256, warps=warps,
    )
    return output


def elapsed(fn):
    clear_l2_cache(); a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record(); output = fn(); b.record(); b.synchronize()
    value = float(a.elapsed_time(b)); del output; return value


def paired(old, new, pairs=24):
    for fn in (old, new, new, old): output = fn(); del output
    torch.cuda.synchronize(); old_samples=[]; new_samples=[]; savings=[]
    for index in range(pairs):
        order=(("old",old),("new",new))
        if index & 1: order=tuple(reversed(order))
        row={name:elapsed(fn) for name,fn in order}
        old_samples.append(row["old"]); new_samples.append(row["new"])
        savings.append(row["old"]-row["new"])
    return {
        "pairs":pairs,"old_ms":statistics.median(old_samples),
        "new_ms":statistics.median(new_samples),
        "saving_ms":statistics.median(savings),
        "wins":sum(x>0 for x in savings),"old_samples":old_samples,
        "new_samples":new_samples,"savings":savings,
    }


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH: raise RuntimeError(source_hash())
    data=generate_input(60,1024,2,benchmark_input_seed(75342),"dense")
    rhs=data[:,:,:512].contiguous(); previous=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    factors=sub._e084_factor512(rhs.mT@rhs,1.0e-6)
    torch.set_float32_matmul_precision(previous)
    reference=sub._e084_solve512(rhs,factors); screens={}
    for warps in (1,2,4,8):
        candidate=solve16(rhs,factors,warps)
        screens[str(warps)]={
            "max_abs_diff":float((reference-candidate).abs().amax()),
            "timing":paired(
                lambda:sub._e084_solve512(rhs,factors),
                lambda warps=warps:solve16(rhs,factors,warps),
            ),
        }
        print(warps,screens[str(warps)],flush=True)
    result={"experiment":"E750 CQR512 TRSM ROWS16","hash":source_hash(),
            "screens":screens,"decision":"GO" if any(
                x["timing"]["saving_ms"]>=0.1 and x["timing"]["wins"]>=18
                for x in screens.values()) else "NO_GO"}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
