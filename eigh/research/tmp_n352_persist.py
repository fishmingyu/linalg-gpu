import statistics

import torch
import triton
import triton.language as tl

from reference import generate_input
import submission as s


@triton.jit
def persist(
    data,
    center,
    radius,
    x,
    tmp,
    N: tl.constexpr,
    T: tl.constexpr,
    KBLKS: tl.constexpr,
    IT: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    ar = tl.arange(0, B)
    ak = tl.arange(0, BK)
    base = pid * N * N
    for tile in tl.range(0, T * T):
        br = tile // T
        bc = tile - br * T
        rr = br * B + ar[:, None]
        cc = bc * B + ar[None, :]
        mask = (rr < N) & (cc < N)
        value = tl.load(
            data + base + rr * N + cc, mask=mask, other=0.0
        ).to(tl.float32)
        local_center = tl.load(center + pid)
        local_radius = tl.load(radius + pid)
        value = (value - tl.where(rr == cc, local_center, 0.0)) / local_radius
        tl.store(x + base + rr * N + cc, value, mask=mask)
    tl.debug_barrier()
    for _ in tl.static_range(IT):
        for tile in tl.range(0, T * T):
            br = tile // T
            bc = tile - br * T
            rr = br * B + ar
            cc = bc * B + ar
            accumulator = tl.zeros((B, B), tl.float32)
            for kb in tl.range(0, KBLKS):
                kk = kb * BK + ak
                left = tl.load(
                    x + base + rr[:, None] * N + kk[None, :],
                    mask=(rr[:, None] < N) & (kk[None, :] < N),
                    other=0.0,
                )
                right = tl.load(
                    x + base + kk[:, None] * N + cc[None, :],
                    mask=(kk[:, None] < N) & (cc[None, :] < N),
                    other=0.0,
                )
                accumulator += tl.dot(left, right, input_precision="tf32")
            tl.store(
                tmp + base + rr[:, None] * N + cc[None, :],
                accumulator,
                mask=(rr[:, None] < N) & (cc[None, :] < N),
            )
        tl.debug_barrier()
        for tile in tl.range(0, T * T):
            br = tile // T
            bc = tile - br * T
            rr = br * B + ar
            cc = bc * B + ar
            accumulator = tl.zeros((B, B), tl.float32)
            for kb in tl.range(0, KBLKS):
                kk = kb * BK + ak
                left = tl.load(
                    x + base + rr[:, None] * N + kk[None, :],
                    mask=(rr[:, None] < N) & (kk[None, :] < N),
                    other=0.0,
                )
                right = tl.load(
                    tmp + base + kk[:, None] * N + cc[None, :],
                    mask=(kk[:, None] < N) & (cc[None, :] < N),
                    other=0.0,
                )
                accumulator += tl.dot(left, right, input_precision="tf32")
            old = tl.load(
                x + base + rr[:, None] * N + cc[None, :],
                mask=(rr[:, None] < N) & (cc[None, :] < N),
                other=0.0,
            )
            tl.store(
                x + base + rr[:, None] * N + cc[None, :],
                1.5 * old - 0.5 * accumulator,
                mask=(rr[:, None] < N) & (cc[None, :] < N),
            )
        tl.debug_barrier()


def main():
    matrix = generate_input(40, 352, 1, 123456, "dense")
    stats = s._e096_fused_lanczos3(matrix)
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(-1)
    radius = torch.maximum(
        (stats[1] - center).abs(), (stats[2] - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    output = torch.empty_like(matrix)
    temporary = torch.empty_like(matrix)
    for _ in range(2):
        persist[(40,)](
            matrix,
            center,
            radius,
            output,
            temporary,
            N=352,
            T=6,
            KBLKS=11,
            IT=7,
            B=64,
            BK=32,
            num_warps=8,
            num_stages=1,
        )
        torch.cuda.synchronize()
    times = []
    for _ in range(10):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        persist[(40,)](
            matrix,
            center,
            radius,
            output,
            temporary,
            N=352,
            T=6,
            KBLKS=11,
            IT=7,
            B=64,
            BK=32,
            num_warps=8,
            num_stages=1,
        )
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end))
    reference = (
        matrix
        - center[:, None, None] * torch.eye(352, device=matrix.device)
    ) / radius[:, None, None]
    for _ in range(7):
        square = reference @ reference
        reference = torch.baddbmm(
            reference, reference, square, beta=1.5, alpha=-0.5
        )
    print(
        times,
        statistics.median(times),
        (output - reference).abs().max().item(),
        (output - reference).abs().mean().item(),
        torch.isfinite(output).all().item(),
    )


if __name__ == "__main__":
    main()
