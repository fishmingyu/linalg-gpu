"""Dense extension, resources, and long replay for the case-9 retune."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import torch

import submission as production
from reference import check_implementation, generate_input


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = (
    ROOT / "research" / "candidate_current_case9_nonws_w8s5_root.py"
)


def load_candidate():
    spec = importlib.util.spec_from_file_location(
        "case9_nonws_w8s5_candidate", CANDIDATE
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(CANDIDATE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture(function):
    output = function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = function()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def resources(kernel) -> list[tuple[int, int, int, int, int]]:
    cache = kernel.device_caches[torch.cuda.current_device()][0]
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


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replays", type=int, default=5000)
    parser.add_argument("--dense-seeds", type=int, default=8)
    args = parser.parse_args()
    candidate = load_candidate()

    for batch, seeds in (
        (8, range(args.dense_seeds)),
        (16, range(2)),
    ):
        for index in seeds:
            seed = 512048 + 42 * index
            data = generate_input(batch, 2048, 2, seed, case="dense")
            baseline = production.custom_kernel(data)
            output = candidate.custom_kernel(data)
            torch.cuda.synchronize()
            baseline_check = check_implementation(data, baseline)
            candidate_check = check_implementation(data, output)
            parity = torch.equal(baseline, output)
            print(
                "DENSE",
                f"batch={batch}",
                f"seed={seed}",
                "production",
                baseline_check,
                "candidate",
                candidate_check,
                "bitwise",
                parity,
                flush=True,
            )
            if (
                not baseline_check[0]
                or not candidate_check[0]
                or not parity
            ):
                raise AssertionError(
                    (
                        batch,
                        seed,
                        baseline_check,
                        candidate_check,
                        parity,
                    )
                )

    records = []
    for seed in (512048, 512090):
        data = generate_input(8, 2048, 2, seed, case="dense")
        graph, output = capture(
            lambda data=data: candidate.custom_kernel(data)
        )
        reference = output.clone()
        records.append((seed, data, graph, output, reference))
    for _ in range(args.replays):
        for _, _, graph, _, _ in records:
            graph.replay()
    torch.cuda.synchronize()
    for seed, data, _, output, reference in records:
        check = check_implementation(data, output)
        parity = torch.equal(output, reference)
        print(
            "REPLAY",
            seed,
            args.replays,
            check,
            "bitwise",
            parity,
            flush=True,
        )
        if not check[0] or not parity:
            raise AssertionError((seed, check, parity))

    for name in (
        "_case9_history139_packed_kernel",
        "_case9_history139_integrated_kernel",
        "_final_history_owner_tma_kernel",
    ):
        print(
            "RESOURCE",
            name,
            resources(getattr(candidate, name)),
            flush=True,
        )


if __name__ == "__main__":
    main()
