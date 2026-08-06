"""E1149: one full A@B product followed by two diagonal child Gram GEMMs."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "16aaca2ba0fdb1a2b4dd72dfd07ff03c7153edb877b523047c942f9bf58a81e2"
OUTPUT = ROOT / "results/e1149_shared_product_diagonal_children.json"
FUNCTIONS = (
    "_rankdef_positive384_root_split_one_sided",
    "_rankdef_positive192_child_split_one_sided",
    "reuse_zero_root_split",
    "_lapack_even_child_one_sided256",
)
ORIGINALS = {name: getattr(sub, name) for name in FUNCTIONS}


def build_candidate(name, function):
    source = inspect.getsource(function).replace(
        f"def {name} ", f"def e1149_{name} ", 1
    )
    matrix_name = "data" if "rankdef" in name else "matrix"
    basis_name = (
        "split_basis"
        if name == "_rankdef_positive384_root_split_one_sided"
        else "basis"
    )
    output_name = "leaves" if "child_split" in name else "children"
    tuple_tail = (
        "transformed [:,rank :,rank :]),dim =0 "
        if name == "reuse_zero_root_split"
        else "transformed [:,rank :,rank :],),dim =0 ,"
    )
    old = (
        f"    transformed ={basis_name} .mT @{matrix_name} @{basis_name} \n"
        f"    {output_name} =torch .cat ((transformed [:,:rank ,:rank ],"
        f"{tuple_tail}).contiguous ()\n"
    )
    new = (
        f"    product ={matrix_name} @{basis_name} \n"
        f"    low_child ={basis_name} [:,:,:rank ].mT @product [:,:,:rank ]\n"
        f"    high_child ={basis_name} [:,:,rank :].mT @product [:,:,rank :]\n"
        f"    {output_name} =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()\n"
    )
    if source.count(old) != 1:
        raise RuntimeError(f"projection anchor changed for {name}")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e1149_{name}"]


CANDIDATES = {
    name: build_candidate(name, function)
    for name, function in ORIGINALS.items()
}


@contextmanager
def patched(enabled):
    selected = CANDIDATES if enabled else ORIGINALS
    for name, function in selected.items():
        setattr(sub, name, function)
    try:
        yield
    finally:
        for name, function in ORIGINALS.items():
            setattr(sub, name, function)


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, repeats=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(
                lambda enabled=enabled: parent(data, enabled)
            )
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
        "base_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    specs = {
        "rankdef512": (640, 512, 0, 770003, "rankdef"),
        "lapack_even512": (
            640, 512, 0, 780001, "lapack_dense_even_spectrum"
        ),
    }
    result = {
        "experiment": "E1149 shared-product diagonal children",
        "submission_sha256": digest,
        "cases": {},
    }
    for name, (batch, n, cond, seed, case) in specs.items():
        data = generate_input(
            batch, n, cond, benchmark_input_seed(seed), case
        )
        base = parent(data, False)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        row = {
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
            "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
        }
        del base, candidate
        if row["candidate_checker"][0]:
            row["timing"] = paired(data)
        result["cases"][name] = row
        print(name, row, flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
