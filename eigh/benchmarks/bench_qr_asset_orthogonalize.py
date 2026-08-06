from __future__ import annotations

import importlib.util
import sys
import time

import torch


QR_ASSET = "/home/zhongmingy/repos/qr2-submission/submission.py"


def load_qr_asset():
    spec = importlib.util.spec_from_file_location("qr2_asset", QR_ASSET)
    if spec is None or spec.loader is None:
        raise ImportError(QR_ASSET)
    module = importlib.util.module_from_spec(spec)
    sys.modules["qr2_asset"] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def active256_q(module, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch = matrix.shape[0]
    data = torch.zeros((batch, 512, 512), device=matrix.device)
    data[:, :, :256] = matrix
    h = torch.zeros_like(data)
    tau = torch.zeros((batch, 512), device=matrix.device)
    panels = module._n512_gau_panel_kernels()
    active320, active192 = module._n512_gau_active_kernels()
    _, t96 = module._n352_gau_t_kernels()
    source = data
    offset = 0
    nodes = []
    torch.set_float32_matmul_precision("high")
    for index, width in enumerate((96, 96, 64)):
        rows = 512 - offset
        v32 = h.new_empty(batch, width, rows).transpose(1, 2)
        v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
        panel = (active320 if rows == 320 else active192) if width == 64 else panels[index]
        panel.launch(
            grid=(batch, 1, 1),
            block=(width * 4, 1, 1),
            shared_mem=(rows * width + width) * 4 + width * 8,
            args=[
                source[:, offset:, offset : offset + width],
                h[:, offset:, offset : offset + width],
                tau[:, offset : offset + width],
                v32,
                v16,
            ],
        )
        gram = torch.zeros((batch, 96, 96), device=matrix.device)
        gram[:, :width, :width] = torch.bmm(
            v16.mT, v16, out_dtype=torch.float32
        )
        triangular = torch.empty_like(gram)
        t96.launch(
            grid=(batch, 1, 1),
            block=(512, 1, 1),
            shared_mem=36864,
            args=[gram, tau[:, offset : offset + 96], triangular, int(tau.stride(0))],
        )
        middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
        torch.baddbmm(
            triangular[:, 64:, :64],
            triangular[:, 64:, 64:],
            middle,
            beta=0.0,
            alpha=-1.0,
            out=triangular[:, 64:, :64],
        )
        triangular = triangular[:, :width, :width]
        nodes.append((offset, v32, triangular))
        if offset + width < 256:
            trailing_input = source[:, offset:, offset + width : 256]
            trailing_output = h[:, offset:, offset + width : 256]
            transformed = triangular @ (v32.mT @ trailing_input)
            torch.baddbmm(
                trailing_input,
                v16,
                transformed.half(),
                beta=1.0,
                alpha=-1.0,
                out=trailing_output,
                out_dtype=torch.float32,
            )
        source = h
        offset += width

    q = torch.eye(512, device=matrix.device)[:, :256].expand(batch, -1, -1).clone()
    for offset, v32, triangular in reversed(nodes):
        active = q[:, offset:, :]
        transformed = triangular.mT @ (v32.mT @ active)
        torch.baddbmm(
            active,
            v32,
            transformed,
            beta=1.0,
            alpha=-1.0,
            out=active,
        )
    return q, h


def main() -> None:
    module = load_qr_asset()
    for batch in (64, 640):
        matrix = torch.randn((batch, 512, 256), device="cuda")
        active256_q(module, matrix)
        torch.cuda.synchronize()
        samples = []
        for _ in range(4):
            start = time.perf_counter()
            q, h = active256_q(module, matrix)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        r = torch.triu(h[:, :256, :256])
        relative = (q @ r - matrix).norm() / matrix.norm()
        orthogonality = (
            q.mT @ q - torch.eye(256, device=matrix.device)
        ).abs().max()
        print(batch, sum(samples) / len(samples), relative.item(), orthogonality.item())


if __name__ == "__main__":
    main()
