"""Local Cholesky smoke gate that does not require the external evaluator."""

from __future__ import annotations

import torch

from submission import custom_kernel
from task import check_implementation, generate_input


def main() -> None:
    cases = ((16, 32, 2, 53124, "dense"), (8, 128, 5, 1200, "spectrum"))
    for batch, n, cond, seed, case in cases:
        data = generate_input(batch=batch, n=n, cond=cond, seed=seed, case=case)
        original = data.clone()
        output = custom_kernel(data)
        torch.cuda.synchronize()
        if not torch.equal(data, original):
            raise RuntimeError(f"{case} n={n}: custom_kernel modified input")
        good, message = check_implementation(data, output)
        if not good:
            raise RuntimeError(f"{case} n={n}: {message}")
        print(f"{case} b={batch} n={n}: pass; {message}")


if __name__ == "__main__":
    main()
