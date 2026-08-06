"""E1148: screen GEMM-epilogue reassociation for every live Newton correction."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import re
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "16aaca2ba0fdb1a2b4dd72dfd07ff03c7153edb877b523047c942f9bf58a81e2"
OUTPUT = ROOT / "results/e1148_newton_baddbmm_reassociation.json"
FUNCTIONS = (
    "_active352_completion",
    "compact_wy_orthogonalize_1024x384",
    "nearrank1024_qr_candidate",
    "spectral_split_eigh_2048",
    "dense512_manual_eigh",
    "mixed_repeated_krylov_eigh",
    "_rankdef_eigh_512_guarded",
    "_e484_mixed_spectrum_post",
    "_e212_mixed_lowrank512",
    "_clustered512_eigh_qr",
    "_lapack_even_guarded_fast",
    "truncated_range_eigh",
    "_e208_dense1024_leaf_eigh",
    "_e549_owned_exact1024",
    "_e083_dense512_impl",
)
ORIGINALS = {name: getattr(sub, name) for name in FUNCTIONS}


PATTERN = re.compile(
    r"(?P<indent> +)gram =(?P<variable>[A-Za-z_][A-Za-z0-9_]*) \.mT @(?P=variable) \n"
    r"(?P=indent)gram \.mul_ \(-0\.5 \)\n"
    r"(?P=indent)gram \.diagonal \(dim1 =-2 ,dim2 =-1 \)\.add_ \(1\.5 \)\n"
    r"(?P=indent)(?P=variable) =(?P=variable) @gram \n"
)


def transform(name, function):
    source = inspect.getsource(function)
    source = source.replace(f"def {name} ", f"def e1148_{name} ", 1)

    def replacement(match):
        indent = match.group("indent")
        variable = match.group("variable")
        return (
            f"{indent}gram ={variable} .mT @{variable} \n"
            f"{indent}{variable} =torch .baddbmm "
            f"({variable} ,{variable} ,gram ,beta =1.5 ,alpha =-0.5 ,)\n"
        )

    source, count = PATTERN.subn(replacement, source)
    if count == 0:
        raise RuntimeError(f"Newton anchor missing in {name}")
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[f"e1148_{name}"], count


CANDIDATES = {}
COUNTS = {}
for _name, _function in ORIGINALS.items():
    CANDIDATES[_name], COUNTS[_name] = transform(_name, _function)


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


def paired(data, repeats=12):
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
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    specs = {
        "dense512": (640, 512, 2, 1029, "dense"),
        "dense1024": (60, 1024, 2, 75342, "dense"),
        "dense2048": (8, 2048, 1, 224466, "dense"),
        "mixed512": (640, 512, 2, 770001, "mixed"),
        "mixed1024": (60, 1024, 2, 770002, "mixed"),
        "rankdef512": (640, 512, 0, 770003, "rankdef"),
        "clustered512": (640, 512, 0, 770004, "clustered"),
        "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
        "lapack_even512": (
            640, 512, 0, 780001, "lapack_dense_even_spectrum"
        ),
        "geometric1024": (
            60, 1024, 0, 780007, "lapack_dense_geometric_spectrum"
        ),
    }
    result = {
        "experiment": "E1148 all live Newton baddbmm reassociation",
        "submission_sha256": digest,
        "transformed_counts": COUNTS,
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
