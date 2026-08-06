"""E372: generate the n512/B32 reflector chain once per cluster.

The production cluster8 kernel redundantly forms the identical reflector
chain in all eight ranks.  This candidate lets rank zero form and publish the
chain, then gives every rank a coalesced local-shared copy before the tile
updates.  It is intentionally isolated here until full-parent timing wins.
"""

from functools import lru_cache
import importlib.util
from pathlib import Path

if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e372_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


_BASE_SOURCE = sub._e214_n512_cluster8_source
_CANDIDATE_NAME = "e372_band32_n512_cluster8_rank0_reflectors"


def _candidate_source() -> str:
    source = _BASE_SOURCE().replace(
        sub._E214_N512_CLUSTER8_NAME, _CANDIDATE_NAME
    )
    begin_marker = "        // Generate v_0 directly from the target band column."
    end_marker = "        // Only rank 0 owns the prefix row/column."
    begin = source.index(begin_marker)
    end = source.index(end_marker, begin)
    generation = source[begin:end]
    publish = r"""
        // Publish one cluster-owned chain, then stage it once into each
        // rank's local shared memory.  Rank zero keeps its already-current
        // local copy.
        if (rank == 0) __threadfence();
        cluster.sync();
        if (rank != 0) {
            const long long source_offset = reflector_base
                + (long long)output_column * max_blocks * storage_band;
            const int count = block_count * storage_band;
            for (int index = tid; index < count; index += blockDim.x) {
                vectors[index / storage_band][index % storage_band] =
                    reflectors[source_offset + index];
            }
        }
        __syncthreads();

"""
    source = (
        source[:begin]
        + "        if (rank == 0) {\n"
        + generation
        + "        }\n"
        + publish
        + source[end:]
    )
    return source


@lru_cache(maxsize=1)
def _candidate_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(_candidate_source(), _CANDIDATE_NAME),
        _CANDIDATE_NAME,
    )


sub._e214_n512_cluster8_kernel = _candidate_kernel
custom_kernel = sub.custom_kernel
