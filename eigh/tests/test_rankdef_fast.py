import pytest

from reference import check_implementation, generate_input
from submission import custom_kernel


@pytest.mark.parametrize("case,seed", [("rankdef", 32526), ("nearrank", 32527)])
def test_rankdef_fast_eigh(case: str, seed: int) -> None:
    matrix = generate_input(batch=4, n=512, cond=0, seed=seed, case=case)
    good, message = check_implementation(matrix, custom_kernel(matrix))
    assert good, message
