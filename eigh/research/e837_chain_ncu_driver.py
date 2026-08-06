"""Launch E837's archive-isolated chain pipeline once for NCU."""

from __future__ import annotations

import os

import torch

from research import e837_e838_chain_cpasync_double_buffer as experiment


@torch.no_grad()
def main() -> None:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(properties.uuid).removeprefix("GPU-")
    if uuid != experiment.GPU_UUID:
        raise RuntimeError(f"expected physical GPU3, got {uuid}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default stream required")
    batch = int(os.environ.get("E837_BATCH", "31"))
    matrix = torch.randn((batch, 1024, 1024), device="cuda", dtype=torch.float32)
    if os.environ.get("E837_BASE") == "1":
        experiment.base_chase(matrix)
    else:
        experiment.chase(matrix)
    torch.cuda.synchronize()
    print(
        {
            "archive_sha256": experiment.LINEAGE_HASH,
            "active_submission_sha256_ignored": experiment.source_hash(),
            "device": properties.name,
            "uuid": uuid,
            "default_stream": True,
            "batch": int(matrix.shape[0]),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
