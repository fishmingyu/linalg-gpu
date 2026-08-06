"""Broad robustness campaign for the research rankdef512 candidate."""

from __future__ import annotations

import re
import sys

import torch

sys.path.insert(0, "/home/zhongmingy/repos/eigh-submission")

from reference import check_implementation, generate_input
from research.tmp_rankdef512_perf import complete_best_packed


def scaled(message: str, key: str) -> float:
    match = re.search(rf"{key}=([0-9.eE+-]+)", message)
    return float(match.group(1)) if match else float("nan")


@torch.no_grad()
def main():
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid) == "98a64eff-8576-c204-4c2a-bd1ded23cc72"
    assert properties.pci_bus_id == 0x9C
    print(
        f"verified_physical_gpu2 uuid={properties.uuid} "
        f"pci_bus_id=0x{properties.pci_bus_id:02x}",
        flush=True,
    )

    original_eigh = torch.linalg.eigh
    fallback = {"rows": 0, "calls": 0}

    def counted_eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 512:
            fallback["rows"] += matrix.shape[0]
            fallback["calls"] += 1
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted_eigh
    try:
        # Full official batch, not a prefix-only check.
        official = generate_input(640, 512, 0, 770003, "rankdef")
        output = complete_best_packed(official)
        good, message = check_implementation(official, output)
        print(
            f"official_b640 good={good} fallback={fallback.copy()} {message}",
            flush=True,
        )
        if not good:
            raise RuntimeError(message)
        del official, output

        seeds = [770003] + [310_013 + 7_919 * index for index in range(23)]
        summary = {}
        for cond in (0, 1, 2, 4):
            passes = 0
            start_rows = fallback["rows"]
            start_calls = fallback["calls"]
            worst = {
                "eigen": 0.0,
                "recon": 0.0,
                "diag": 0.0,
                "orth": 0.0,
            }
            for index, seed in enumerate(seeds):
                data = generate_input(16, 512, cond, seed, "rankdef")
                output = complete_best_packed(data)
                good, message = check_implementation(data, output)
                passes += int(good)
                if good:
                    worst["eigen"] = max(
                        worst["eigen"], scaled(message, "scaled_eigen_residual")
                    )
                    worst["recon"] = max(
                        worst["recon"],
                        scaled(message, "scaled_reconstruction_residual"),
                    )
                    worst["diag"] = max(
                        worst["diag"],
                        scaled(message, "scaled_diagonalization_residual"),
                    )
                    worst["orth"] = max(
                        worst["orth"],
                        scaled(message, "scaled_orthogonality_residual"),
                    )
                print(
                    f"cond={cond} seed[{index:02d}]={seed} good={good} {message}",
                    flush=True,
                )
                if not good:
                    raise RuntimeError(
                        f"cond={cond} seed={seed} failed: {message}"
                    )
                del data, output
            summary[cond] = {
                "passes": f"{passes}/{len(seeds)}",
                "fallback_rows": fallback["rows"] - start_rows,
                "fallback_calls": fallback["calls"] - start_calls,
                "worst": worst,
            }
        print(f"validation_summary={summary}", flush=True)
    finally:
        torch.linalg.eigh = original_eigh


if __name__ == "__main__":
    main()
