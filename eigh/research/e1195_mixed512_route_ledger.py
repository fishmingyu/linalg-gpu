"""E1195: refresh the route-inclusive mixed512 ledger on E1194."""

from research import e1008b_mixed512_route_ledger as profile


def current_route_masks(data):
    """Reconstruct route masks removed by production dead-code elimination."""
    _, stats = profile.sub._e154_fused_n512_route(data)
    batch = data.shape[0]
    route_ids = profile.torch.empty(
        (batch,), device=data.device, dtype=profile.torch.int32
    )
    counts = profile.torch.zeros(
        (9,), device=data.device, dtype=profile.torch.int32
    )
    profile.sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts,
        batch=batch,
        BLOCK=1 << (batch - 1).bit_length(),
        num_warps=8,
        num_stages=1,
    )
    return {f"route_{route}": route_ids == route for route in range(9)}


profile.EXPECTED = (
    "2ebe7feef61aa23885a7a45d19c4a285a01c1c61d67ad5dea816ad910783b25b"
)
profile.OUTPUT = (
    profile.ROOT / "results/e1195_mixed512_route_ledger_2ebe7fee.json"
)
profile.sub.mixed_profile_masks = current_route_masks


if __name__ == "__main__":
    profile.main()
