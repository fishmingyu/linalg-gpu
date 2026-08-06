"""Screen ordinary-pipeline case-9 history parameters on the frozen root.

This calls the exact n=2048,batch=8 production route directly while varying
only the TMA history K tile, software-pipeline depth, and launch warp count.
It never edits or copies the formal submission.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics

import torch

import submission as s
from reference import generate_input
from task import check_implementation


N = 2048
BATCH = 8


def route(data, warps: int, k_tile: int, stages: int):
    output = s._empty_output(data)
    return s._leftlooking_cholesky(
        data,
        output,
        256,
        factor_tile=128,
        trsm_row_tile=64,
        factor_num_warps=8,
        recursive_potrf16=True,
        split_factor_trsm=True,
        split_trsm_num_warps=4,
        hybrid_potrf8=False,
        hybrid_potrf4=False,
        full_inverse64=True,
        overlap_factor128=False,
        jacobi_factor64_steps=1,
        jacobi_factor64_gain=1.0,
        jacobi_inverse64_order=2,
        jacobi_refinement_fp16=False,
        jacobi_inverse_fp16=True,
        jacobi_refinement_fp8_steps=0,
        jacobi_trailing_solve_precision=1,
        jacobi_owner_solve_precision=1,
        fuse_jacobi_factor64=True,
        pdl_jacobi128_owner=True,
        fuse_inner_pair_update=True,
        bf16_trsm64=False,
        incomplete_microblock=2,
        use_bf16=False,
        inner_use_bf16=True,
        use_packed_fp8=False,
        packed_fp8_scale=64.0,
        high_precision=False,
        use_tma=True,
        tma_warp_specialize=True,
        tma_row_tile=128,
        tma_column_tile=128,
        tma_num_warps=warps,
        tma_pipeline_stages=stages,
        tma_k_tile=k_tile,
        fuse_panel_upper_zero=False,
        direct_panel_source=True,
    )


def parse_config(text: str) -> tuple[int, int, int]:
    fields = text.lower().replace("w", "").split("k")
    warps = int(fields[0])
    k_text, stage_text = fields[1].split("s")
    return warps, int(k_text), int(stage_text)


def label(config: tuple[int, int, int]) -> str:
    warps, k_tile, stages = config
    return f"w{warps}k{k_tile}s{stages}"


def capture(function):
    output = function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = function()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def flush_l2(mebibytes: int) -> None:
    elements = mebibytes * 1024 * 1024 // 4
    perturbation = torch.empty(
        elements, dtype=torch.float32, device="cuda"
    )
    perturbation.zero_()
    del perturbation


def sample(graph, mebibytes: int) -> float:
    flush_l2(mebibytes)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000.0


def resources(kernel) -> list[tuple[int, int, int, int, int]]:
    device = torch.cuda.current_device()
    device_caches = kernel.device_caches.get(device, ())
    if not device_caches:
        return []
    cache = device_caches[0]
    result = set()
    for compiled in cache.values():
        metadata = compiled.metadata
        result.add(
            (
                metadata.shared,
                compiled.n_regs,
                compiled.n_spills,
                metadata.num_warps,
                getattr(metadata, "tmem_size", 0),
            )
        )
    return sorted(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        nargs="+",
        default=("w4k32s7",),
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--flush-mib", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=512048)
    args = parser.parse_args()

    configs = [(4, 32, 7)]
    for text in args.configs:
        config = parse_config(text)
        if config not in configs:
            configs.append(config)

    with open(s.__file__, "rb") as handle:
        print("ROOT_SHA", hashlib.sha256(handle.read()).hexdigest())
    print(
        "DEVICE",
        torch.cuda.get_device_name(),
        "sms",
        torch.cuda.get_device_properties(0).multi_processor_count,
        "configs",
        [label(config) for config in configs],
        flush=True,
    )

    data = generate_input(BATCH, N, 2, args.seed, case="dense")
    graphs = {}
    outputs = {}
    for config in configs:
        name = label(config)
        function = lambda config=config: route(data, *config)
        graph, output = capture(function)
        check = check_implementation(data, output)
        parity = (
            True
            if not outputs
            else torch.equal(next(iter(outputs.values())), output)
        )
        print("CHECK", name, check, "base_bitwise", parity, flush=True)
        if not check[0]:
            raise AssertionError((name, check))
        graphs[name] = graph
        outputs[name] = output
        print(
            "RESOURCES",
            name,
            "packed",
            resources(s._case9_history139_packed_kernel),
            "integrated",
            resources(s._case9_history139_integrated_kernel),
            "final",
            resources(s._final_history_owner_tma_kernel),
            flush=True,
        )

    samples = {name: [] for name in graphs}
    names = list(graphs)
    for iteration in range(args.rounds):
        shift = iteration % len(names)
        order = names[shift:] + names[:shift]
        if iteration & 1:
            order.reverse()
        for name in order:
            samples[name].append(
                sample(graphs[name], args.flush_mib)
            )

    baseline = statistics.mean(samples[label(configs[0])])
    for name, values in samples.items():
        mean = statistics.mean(values)
        print(
            "TIME",
            name,
            f"mean={mean:.3f}",
            f"median={statistics.median(values):.3f}",
            f"best={min(values):.3f}",
            f"stdev={statistics.stdev(values):.3f}",
            f"gain_us={baseline - mean:.3f}",
            f"gain_pct={100.0 * (baseline / mean - 1.0):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
