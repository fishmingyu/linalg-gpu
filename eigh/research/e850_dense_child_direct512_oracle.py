"""E850 actual mixed1024 dense-child direct-n512 substitution oracle."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import e850_mixed1024_context_profile as base
from reference import check_implementation


sub = base.sub
ROOT = base.ROOT
OUTPUT = ROOT / "results/e850_dense_child_direct512_oracle.json"
LOG = ROOT / "results/e850_dense_child_direct512_oracle.log"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
PAIRS = 8


@torch.no_grad()
def capture_root_children(dense):
    captured = []

    def wrapper(matrix, *args, **kwargs):
        basis, children = ORIGINAL_SPLIT(matrix, *args, **kwargs)
        if matrix.shape[-1] == 1024 and not captured:
            captured.append(children.detach().clone())
        return basis, children

    sub.spectral_split_fast_cholesky = wrapper
    try:
        output = sub._dense_1024_specialized(
            dense, low_precision_sign=True
        )
        torch.cuda.synchronize()
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
    if len(captured) != 1:
        raise RuntimeError(f"capture count {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def production_child(children):
    cqr_call = 0

    def orthogonalize(matrix, **kwargs):
        nonlocal cqr_call
        kwargs["gram_precision"] = "highest" if cqr_call == 0 else "high"
        cqr_call += 1
        return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

    basis, leaves = ORIGINAL_SPLIT(
        children,
        sign_iterations=8,
        range_iterations=8,
        reorthogonalize_every=8,
        lanczos_steps=5,
        lanczos_probes=2,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        fused_sign_update=True,
        power_range_iteration=False,
        orthogonalize_fn=orthogonalize,
        lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
        low_precision_sign=True,
        asymmetric_high_iterations=0,
        asymmetric_direct_complement=True,
        asymmetric_normalize_high=False,
        asymmetric_complete_qr=False,
        asymmetric_skip_final_low_cqr=False,
    )
    leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(leaves)
    batch = children.shape[0]
    vectors = torch.empty_like(children)
    torch.bmm(
        basis[:, :, :256], leaf_vectors[:batch], out=vectors[:, :, :256]
    )
    torch.bmm(
        basis[:, :, 256:], leaf_vectors[batch:], out=vectors[:, :, 256:]
    )
    window = vectors[:, :, 208:304]
    boundary_values, rotation = torch.linalg.eigh(
        window.mT @ children @ window
    )
    vectors = vectors.clone()
    vectors[:, :, 208:304] = window @ rotation
    values = torch.cat((leaf_values[:batch], leaf_values[batch:]), dim=1)
    values = values.clone()
    values[:, 208:304] = boundary_values
    return vectors, values


@torch.no_grad()
def direct_child(children):
    return sub._e095_owned_exact512(children)


@torch.no_grad()
def rayleigh_check(matrix, output):
    vectors = output[0]
    values = (vectors * (matrix @ vectors)).sum(dim=1)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, matrix.shape[-1], -1)
    )
    return list(check_implementation(matrix, (vectors, values)))


@torch.no_grad()
def main():
    start = base.environment("e850_direct512_start")
    data = base.matrix_for()
    masks = base.route_masks(data)
    dense = data[masks["dense"]].contiguous()
    parent_output, children = capture_root_children(dense)
    parent_check = list(check_implementation(dense, parent_output))
    if tuple(children.shape) != (34, 512, 512):
        raise RuntimeError(f"unexpected children {children.shape}")
    production_output = production_child(children)
    direct_output = direct_child(children)
    checks = {
        "captured_parent": parent_check,
        "production_child_rayleigh": rayleigh_check(children, production_output),
        "direct512_rayleigh": rayleigh_check(children, direct_output),
    }
    for function in (production_child, direct_child):
        function(children)
        function(children)
    torch.cuda.synchronize()
    samples = {"production": [], "direct512": []}
    savings = []
    lines = []
    for index in range(PAIRS):
        order = ("production", "direct512") if index % 2 == 0 else ("direct512", "production")
        functions = {"production": production_child, "direct512": direct_child}
        row = {}
        for name in order:
            row[name] = base.elapsed(lambda name=name: functions[name](children))
            samples[name].append(row[name])
        saving = row["production"] - row["direct512"]
        savings.append(saving)
        line = (
            f"pair={index + 1:02d}/{PAIRS} production={row['production']:.6f} "
            f"direct512={row['direct512']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
    timing = {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(samples["production"]),
        "direct512_median_ms": statistics.median(samples["direct512"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "direct512_samples_ms": samples["direct512"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E850 actual mixed1024 dense child direct-n512 oracle",
        "environment_start": start,
        "children_shape": list(children.shape),
        "removed_dependency": "n512 sign/range finish + 68 direct n256 leaves + merge + boundary96 RR",
        "replacement": "existing owned exact n512 solver on 34 children",
        "checks": checks,
        "timing": timing,
        "decision": "NO_GO" if timing["paired_saving_median_ms"] < 3.0 or not checks["direct512_rayleigh"][0] else "ORACLE_GO",
        "environment_finish": base.environment("e850_direct512_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
