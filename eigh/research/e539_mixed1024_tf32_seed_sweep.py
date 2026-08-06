"""Correctness sweep for the E538 low-precision mixed1024 parent."""

from __future__ import annotations

import torch

import reference as ref

from reference import check_implementation, generate_input
from research.e538_mixed1024_tf32_owned import candidate, masks
from research.tmp_mixed1024_owned import mixed_labels


@torch.no_grad()
def main():
    failures = []
    for index in range(12):
        seed = 770044 + 104729 * index
        data = generate_input(60, 1024, 2, seed, "mixed")
        labels = mixed_labels(60, 1024, seed)
        dense, repeated, clustered, exact, _, _ = masks(data)
        try:
            output = candidate(data)
            good, message = check_implementation(data, output)
        except Exception as error:
            good = False
            message = f"{type(error).__name__}: {error}"
        print(
            f"seed={seed} counts=({int(dense.sum())},"
            f"{int(repeated.sum())},{int(clustered.sum())},"
            f"{int(exact.sum())}) good={good} {message}",
            flush=True,
        )
        if not good:
            failures.append((seed, message))
            vectors, values = output
            for profile_index, profile in enumerate(ref._MIXED_PROFILES):
                group = labels == profile_index
                if bool(group.any()):
                    profile_good, profile_message = check_implementation(
                        data[group].contiguous(),
                        (
                            vectors[group].contiguous(),
                            values[group].contiguous(),
                        ),
                    )
                    print(
                        f"  profile={profile:10s} count={int(group.sum())} "
                        f"good={profile_good} {profile_message}",
                        flush=True,
                    )
        del data
    if failures:
        raise SystemExit(f"{len(failures)} failures: {failures}")


if __name__ == "__main__":
    main()
