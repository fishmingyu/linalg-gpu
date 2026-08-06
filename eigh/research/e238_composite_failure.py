"""Isolate the E236 failure on mixed512 declared seed 20260703."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e236_mixed512_composite import variant


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(20260703), "mixed"
    )
    masks = sub.mixed_profile_masks(data)
    configs = (
        ("baseline", False, False, False),
        ("dual", True, False, False),
        ("wy", False, True, False),
        ("sign19", False, False, True),
        ("dual_sign19", True, False, True),
        ("composite", True, True, True),
    )
    for name, dual, wy, sign19 in configs:
        with variant(dual=dual, wy=wy, sign19=sign19):
            output = sub.custom_kernel(data)
        good, message = check_implementation(data, output)
        q = output[0]
        eye = torch.eye(512, device=data.device)
        orth = (q.mT @ q - eye).abs().sum(dim=1).amax(dim=1)
        worst = int(orth.argmax())
        profiles = [
            profile for profile, mask in masks.items() if bool(mask[worst])
        ]
        print(
            f"variant={name} correct={good} worst={worst} "
            f"profiles={profiles} orth_l1={float(orth[worst]):.6g} "
            f"{message}",
            flush=True,
        )
        if name == "baseline":
            local_q = q[worst]
            local_values = output[1][worst]
            gram_error = local_q.mT @ local_q - eye
            column_orth = gram_error.abs().sum(dim=0)
            aq = data[worst] @ local_q
            column_eigen = (
                aq - local_q * local_values[None, :]
            ).abs().sum(dim=0)
            print(
                "baseline_top_orth="
                + str(
                    [
                        (int(index), float(value))
                        for value, index in zip(
                            *column_orth.topk(12)
                        )
                    ]
                ),
                flush=True,
            )
            print(
                "baseline_top_eigen="
                + str(
                    [
                        (int(index), float(value))
                        for value, index in zip(
                            *column_eigen.topk(12)
                        )
                    ]
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
