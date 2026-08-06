"""E1006b phase/spectrum profile for current LAPACK-even512 CQR DAG.

Research-only, source locked, default CUDA queue, no custom streams/events.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006b_lapack_cqr_profile_5d7b5c06.json"
ORIGINAL_ROOT_CQR = sub.cholesky_orthonormalize
ORIGINAL_CHILD_CQR = sub._lapack_child_cqr128


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix():
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )


def synchronized_ms(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def measure(function, repeats=20):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [synchronized_ms(function) for _ in range(repeats)]
    return {
        "repeats": repeats,
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


@contextmanager
def capture_and_profile(records, captures):
    originals = {}

    def wrap(name):
        original = getattr(sub, name)
        originals[name] = original

        def function(*args, **kwargs):
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            output = original(*args, **kwargs)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - begin) / 1.0e6
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            records.append({"name": name, "shape": shape, "milliseconds": elapsed})
            return output

        setattr(sub, name, function)

    for name in (
        "reuse_zero_root_split",
        "_lapack_active256_complete",
        "_lapack_even_child_one_sided256",
        "_lapack_child_active128_complete",
        "_quintic_sign_corrected_step",
        "_e483_shifted_sign_projector",
        "_lapack_child_shift_scale",
        "_lapack_child_projector",
    ):
        wrap(name)

    def root_cqr(value, **kwargs):
        if value.shape[-2:] == (512, 256):
            captures["root"].append((value.detach().clone(), dict(kwargs)))
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        output = ORIGINAL_ROOT_CQR(value, **kwargs)
        torch.cuda.synchronize()
        records.append(
            {
                "name": "cholesky_orthonormalize",
                "shape": list(value.shape),
                "milliseconds": (time.perf_counter_ns() - begin) / 1.0e6,
            }
        )
        return output

    def child_cqr(value):
        captures["child"].append(value.detach().clone())
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        output = ORIGINAL_CHILD_CQR(value)
        torch.cuda.synchronize()
        records.append(
            {
                "name": "_lapack_child_cqr128",
                "shape": list(value.shape),
                "milliseconds": (time.perf_counter_ns() - begin) / 1.0e6,
            }
        )
        return output

    sub.cholesky_orthonormalize = root_cqr
    sub._lapack_child_cqr128 = child_cqr
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_ROOT_CQR
        sub._lapack_child_cqr128 = ORIGINAL_CHILD_CQR
        for name, original in originals.items():
            setattr(sub, name, original)


def gram_for(value, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = value.mT @ value
    torch.set_float32_matmul_precision(previous)
    return gram


@torch.no_grad()
def spectrum(value, precision, ridge):
    gram = gram_for(value, precision)
    raw = torch.linalg.eigvalsh((gram + gram.mT) * 0.5)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge * scale[:, None])
    ridged = torch.linalg.eigvalsh((gram + gram.mT) * 0.5)
    condition = ridged[:, -1] / ridged[:, 0]
    quantiles = torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], device=value.device)
    return {
        "raw_min": float(raw[:, 0].min()),
        "raw_max": float(raw[:, -1].max()),
        "ridged_min": float(ridged[:, 0].min()),
        "ridged_max": float(ridged[:, -1].max()),
        "condition_quantiles": [
            float(x) for x in torch.quantile(condition, quantiles).cpu()
        ],
        "diagonal_mean_min": float(scale.min()),
        "diagonal_mean_max": float(scale.max()),
    }


@torch.no_grad()
def root_components(value, kwargs):
    gram = gram_for(value, "highest")
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(
        float(kwargs.get("ridge", 1.0e-5)) * scale[:, None]
    )
    lower = torch.linalg.cholesky(gram)
    return {
        "complete_cqr": measure(lambda: ORIGINAL_ROOT_CQR(value, **kwargs)),
        "gram_highest": measure(lambda: gram_for(value, "highest")),
        "potrf": measure(lambda: torch.linalg.cholesky(gram)),
        "right_solve": measure(
            lambda: sub.block_inverse_triangular_solve(
                value, lower, precision=kwargs.get("inverse_precision", "highest")
            )
        ),
    }


@torch.no_grad()
def child_components(value):
    gram = gram_for(value, "high")
    lower = torch.empty_like(gram)

    def potrf():
        sub._e095_potrf128_kernel().launch(
            (value.shape[0], 1, 1),
            (128, 1, 1),
            (gram, lower, value.shape[0], 1.0e-6),
            shared_mem=(sub._E095_N128_TRI + 1) * 4,
        )
        return lower

    potrf()
    torch.cuda.synchronize()
    inverse = sub._e959_lapack_inverse_lt128(lower)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")

    def apply():
        return value @ inverse

    result = {
        "complete_cqr": measure(lambda: ORIGINAL_CHILD_CQR(value)),
        "gram_high": measure(lambda: gram_for(value, "high")),
        "owned_potrf": measure(potrf),
        "owned_inverse": measure(lambda: sub._e959_lapack_inverse_lt128(lower)),
        "apply_high": measure(apply),
    }
    torch.set_float32_matmul_precision(previous)
    return result


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    data = matrix()
    captures = {"root": [], "child": []}
    records = []
    with capture_and_profile(records, captures):
        output = sub.custom_kernel(data)
    checker = list(check_implementation(data, output))
    del output
    if len(captures["root"]) != 1 or len(captures["child"]) != 2:
        raise RuntimeError(
            f"unexpected CQR schedule root={len(captures['root'])} "
            f"child={len(captures['child'])}"
        )
    root, root_kwargs = captures["root"][0]
    result = {
        "experiment": "E1006b LAPACK-even512 CQR phase/spectrum profile",
        "source_sha256": observed,
        "checker": checker,
        "parent_phase_records": records,
        "root": {
            "shape": list(root.shape),
            "kwargs": root_kwargs,
            "spectrum": spectrum(
                root, "highest", float(root_kwargs.get("ridge", 1.0e-5))
            ),
            "components": root_components(root, root_kwargs),
        },
        "children": [],
    }
    for index, child in enumerate(captures["child"]):
        result["children"].append(
            {
                "index": index,
                "shape": list(child.shape),
                "spectrum": spectrum(child, "high", 1.0e-6),
                "components": child_components(child),
            }
        )
    result["source_sha256_at_finish"] = digest()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
