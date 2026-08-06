"""E1141: overlap the full n320 reduce/solve window with mixed512 band chase."""

import inspect
from pathlib import Path

from research import e1031_mixed512_cross_route_pdl_parent as experiment


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e1224ddf811ca84d2dc81abebb5845dba863b808ba3a32658ffc992b4b1cfb8"


source = inspect.getsource(experiment.overlap_exact_dense)
source = source.replace(
    "def overlap_exact_dense(", "def overlap_exact_dense_full_window(", 1
)
old = """    if state is not None:
        vectors320, values320, saved320, diagonal320, off320, timers320 = (
            n320_workspaces(state[3])
        )
        sub._e147_reduce320_kernel().launch(
            (state[3].shape[0], 1, 1), (1024, 1, 1),
            (state[3], saved320, diagonal320, off320, timers320),
            shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
        )
    if count:
        band_output = common_band.clone()
        reflectors = torch.empty(
            (count, 512, 16, 64), device=common_band.device
        )
        BAND.launch(
            (count * 8, 1, 1), (512, 1, 1),
            (band_output, reflectors),
        )
    if state is not None:
        solve_launch = (
            sub._e147_solve320_kernel().launch_pdl
            if count else sub._e147_solve320_kernel().launch
        )
"""
new = """    if state is not None:
        vectors320, values320, saved320, diagonal320, off320, timers320 = (
            n320_workspaces(state[3])
        )
    if count:
        band_output = common_band.clone()
        reflectors = torch.empty(
            (count, 512, 16, 64), device=common_band.device
        )
        BAND.launch(
            (count * 8, 1, 1), (512, 1, 1),
            (band_output, reflectors),
        )
    if state is not None:
        reduce_launch = (
            sub._e147_reduce320_kernel().launch_pdl
            if count else sub._e147_reduce320_kernel().launch
        )
        reduce_launch(
            (state[3].shape[0], 1, 1), (1024, 1, 1),
            (state[3], saved320, diagonal320, off320, timers320),
            shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
        )
        solve_launch = (
            sub._e147_solve320_kernel().launch_pdl
            if count else sub._e147_solve320_kernel().launch
        )
"""
if source.count(old) != 1:
    raise RuntimeError("E1031 launch sequence changed")
source = source.replace(old, new, 1)
namespace = dict(experiment.__dict__)
exec(source, namespace)

experiment.overlap_exact_dense = namespace[
    "overlap_exact_dense_full_window"
]
experiment.CANDIDATE = experiment.build_scheduler()
experiment.EXPECTED = EXPECTED
experiment.OUTPUT = ROOT / "results/e1141_mixed512_full_window_pdl.json"


if __name__ == "__main__":
    experiment.main()
