"""Job scheduling (M3): the dimod QUBO equals M3's energy function on every bitstring."""

from itertools import product
from pathlib import Path

import pytest

from common.qubo_utils import verify_formulation
from domains.scheduling.problem import build_bqm, decode, is_feasible, load_instance, makespan, objective, x

ROOT = Path(__file__).resolve().parents[1]


def m3_energy(bits, times, penalty):
    """Copied from M3's brute_force_check.py (bit order J0_M1, J0_M2, J1_M1, ...)."""
    balance = sum(p * (bits[2 * j] - bits[2 * j + 1]) for j, p in enumerate(times))
    rule = sum((bits[2 * j] + bits[2 * j + 1] - 1) ** 2 for j in range(len(times)))
    return balance ** 2 + penalty * rule


@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("penalty", [10, 50])
def test_energy_equals_m3_brute_force(name: str, penalty: int) -> None:
    inst = load_instance(ROOT / f"data/scheduling/instance_{name}.yaml")
    bqm = build_bqm(inst, {"one_machine": penalty})
    order = [x(j, m) for j in inst.jobs for m in (1, 2)]
    for bits in product((0, 1), repeat=len(order)):
        assert bqm.energy(dict(zip(order, bits))) == pytest.approx(m3_energy(bits, inst.job_hours, penalty))


def test_instance_b_optima_match_m3() -> None:
    inst = load_instance(ROOT / "data/scheduling/instance_B.yaml")
    check = verify_formulation(build_bqm(inst, {"one_machine": 50}), lambda s: is_feasible(decode(s, inst)))
    order = [x(j, m) for j in inst.jobs for m in (1, 2)]
    optima = sorted("".join(str(s[v]) for v in order) for s in check["ground_states"])
    assert optima == ["01101001", "10010110"]  # M3's brute_force_check.py
    assert check["n_feasible"] == 16 and check["ground_energy"] == 0
    sol = decode(check["ground_states"][0], inst)
    assert objective(sol) == 0 and makespan(sol) == 7
