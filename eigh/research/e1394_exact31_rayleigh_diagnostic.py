"""E1394: determine whether exact31 dense-recursion failure is Q or lambda."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1394_exact31_rayleigh_diagnostic.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = screen.exact_input_and_profiles()
    vectors, inherited = screen.run(exact, screen.VARIANTS["fast"])
    product = exact @ vectors
    rayleigh = (vectors * product).sum(dim=1)
    rayleigh, order = rayleigh.sort(dim=1)
    rayleigh_vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 1024, -1)
    )
    groups = []
    for profile in sorted(set(profiles)):
        indices = torch.tensor(
            [i for i, value in enumerate(profiles) if value == profile],
            device=exact.device,
        )
        local_data = exact.index_select(0, indices)
        q0 = vectors.index_select(0, indices)
        l0 = inherited.index_select(0, indices)
        qr = rayleigh_vectors.index_select(0, indices)
        lr = rayleigh.index_select(0, indices)
        finite = bool(torch.isfinite(q0).all() and torch.isfinite(l0).all())
        row = {
            "profile": profile,
            "count": len(indices),
            "finite": finite,
            "inherited_checker": list(check_implementation(local_data, (q0, l0))),
            "rayleigh_checker": list(check_implementation(local_data, (qr, lr))),
        }
        if finite:
            local_product = product.index_select(0, indices)
            transformed = q0.mT @ local_product
            diagonal = transformed.diagonal(dim1=-2, dim2=-1).clone()
            transformed.diagonal(dim1=-2, dim2=-1).zero_()
            gram = q0.mT @ q0
            gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
            scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
            row.update({
                "inherited_value_max_abs_error_vs_rayleigh": float(
                    (l0 - diagonal).abs().amax()
                ),
                "offdiag_max_abs": float(transformed.abs().amax()),
                "offdiag_row_l1_relative_max": float(
                    (transformed.abs().sum(dim=1).amax(dim=1) / scale).amax()
                ),
                "gram_row_l1_max": float(gram.abs().sum(dim=1).amax()),
            })
        groups.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1394 exact31 dense-owned Rayleigh diagnostic",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "groups": groups,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
