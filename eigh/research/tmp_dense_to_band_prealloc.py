"""Research-only dense_to_band32 launch-gap/preallocation prototype."""

from __future__ import annotations

import statistics

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input


@torch.no_grad()
def dense_to_band32_prealloc(
    matrix: torch.Tensor,
    *,
    precision: str = "tf32x3",
    save_panels: bool = True,
):
    batch, n, _ = matrix.shape
    reduced = matrix.clone()
    outputs = [torch.empty_like(matrix), torch.empty_like(matrix)]
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device, dtype=torch.float32)
    product = torch.empty((batch, n, 32), device=matrix.device)
    companion = torch.empty_like(product)
    gram = torch.empty((batch, 32, 32), device=matrix.device)
    panel_starts = list(range(0, n - 32, 32))
    v32s = []
    triangulars = []
    for panel_start in panel_starts:
        rows = n - panel_start - 32
        v32s.append(torch.empty(
            (batch, 32, rows), device=matrix.device, dtype=torch.float32
        ).transpose(1, 2))
        triangulars.append(torch.empty(
            (batch, 32, 32), device=matrix.device, dtype=torch.float32
        ))
    # v16 is consumed only by the QR panel producer.  A packed scratch for
    # each row count preserves the raw-pointer layout expected by that CUDA
    # asset, but allocating all scratch before the dependency chain lets the
    # allocator work overlap the already-enqueued parent work.
    v16s = [torch.empty(
        (batch, 32, n - p - 32), device=matrix.device, dtype=torch.float16
    ).transpose(1, 2) for p in panel_starts]
    panels = []
    for panel_id, panel_start in enumerate(panel_starts):
        active_start = panel_start + 32
        rows = n - active_start
        v32 = v32s[panel_id]
        v16 = v16s[panel_id]
        sub._panel_kernels(n)[panel_id].launch(
            grid=(batch * 2, 1, 1),
            block=(128, 1, 1),
            shared_mem=(rows * 16 + 32) * 4 + 32 * 8,
            args=(
                reduced[:, active_start:, panel_start:panel_start + 32],
                qr_output[:, active_start:, panel_start:panel_start + 32],
                tau[:, panel_start:panel_start + 32],
                v32,
                v16,
            ),
        )
        if rows == 32:
            factored = qr_output[:, active_start:, panel_start:panel_start + 32]
            identity = torch.eye(32, device=matrix.device).expand(batch, -1, -1)
            reconstructed = torch.tril(factored, diagonal=-1) + identity
            v32 = reconstructed.mT.contiguous().mT
            v32s[panel_id] = v32
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        torch.bmm(v32.transpose(1, 2), v32, out=gram)
        torch.set_float32_matmul_precision(previous)
        triangular = triangulars[panel_id]
        sub._t32_kernel().launch(
            grid=(batch, 1, 1),
            block=(512, 1, 1),
            shared_mem=(32 * 32 * 2 + 16 * 16) * 4,
            args=(gram, tau[:, panel_start:panel_start + 32], triangular, n),
        )
        tiles = triton.cdiv(n, 64)
        sub._compact_matrix_panel_kernel[(batch, tiles)](
            reduced, v32, product, n, active_start, rows,
            block_m=64, block_k=64,
            use_tf32x3=precision == "tf32x3",
            num_warps=8, num_stages=3,
        )
        sub._compact_companion_kernel[(batch, tiles)](
            product, v32, triangular, companion,
            n, active_start, rows,
            block_m=64, block_k=64,
            num_warps=8, num_stages=2,
        )
        output = outputs[panel_id & 1]
        sub._compact_symmetric_update_kernel[(batch, tiles, tiles)](
            reduced, v32, companion, output,
            n, active_start, rows,
            block=64, use_tf32x3=precision == "tf32x3",
            num_warps=8, num_stages=2,
        )
        reduced = output
        if save_panels:
            panels.append((active_start, v32, triangular))
    return reduced, panels


def timing(fn, warmup=3, repeat=15):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts=[]
    for _ in range(repeat):
        a=torch.cuda.Event(True); b=torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return ts


def main():
    data = generate_input(60, 1024, 0, 780007,
                          "lapack_dense_geometric_spectrum")
    captured=[]; original_leaf=sub.owned_eigh_n352
    def capture(x): captured.append(x.clone()); return original_leaf(x)
    sub.owned_eigh_n352=capture; sub.custom_kernel(data.clone())
    sub.owned_eigh_n352=original_leaf
    leaf=captured[0]
    old_band, old_panels=sub.dense_to_band32(leaf, precision="tf32x3")
    new_band, new_panels=dense_to_band32_prealloc(leaf, precision="tf32x3")
    torch.cuda.synchronize()
    print("band_exact", torch.equal(old_band,new_band),
          (old_band-new_band).abs().max().item())
    print("panels_exact", all(torch.equal(a[1],b[1]) and torch.equal(a[2],b[2])
                              for a,b in zip(old_panels,new_panels)))
    bt=timing(lambda:sub.dense_to_band32(leaf,precision="tf32x3"))
    nt=timing(lambda:dense_to_band32_prealloc(leaf,precision="tf32x3"))
    print("base",bt,"median",statistics.median(bt))
    print("new",nt,"median",statistics.median(nt))
    original_dense=sub.dense_to_band32
    sub.dense_to_band32=dense_to_band32_prealloc
    out=sub.custom_kernel(data.clone())
    print("check",check_implementation(data,out))
    ft=timing(lambda:sub.custom_kernel(data.clone()),warmup=2,repeat=12)
    print("full",ft,"median",statistics.median(ft))
    sub.dense_to_band32=original_dense


if __name__ == "__main__": main()
