"""Supply chain (M1): the contract wrapper reproduces M1's QUBO and its verified optimum."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from common.qubo_utils import verify_formulation
from domains.supply_chain import onni_qaoa
from domains.supply_chain.problem import (
    VAR_NAMES, build_bqm, build_qubo, decode, is_feasible, load_instance, objective, qubo_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = load_instance(ROOT / "data/supply_chain/sc_2w3c.yaml")
PEN = {"demand": 10.0, "activation": 10.0}


def feasible(s: dict[str, int]) -> bool:
    return is_feasible(decode(s, INSTANCE))


def test_instance_matches_m1_default() -> None:
    assert INSTANCE.m1 == onni_qaoa.DEFAULT_INSTANCE


def test_bqm_energy_equals_m1_qubo_on_all_states() -> None:
    bqm = build_bqm(INSTANCE, PEN)
    Q, c0 = qubo_matrix(INSTANCE, PEN)
    for bits in product((0, 1), repeat=len(VAR_NAMES)):
        sample = dict(zip(VAR_NAMES, bits))
        assert bqm.energy(sample) == pytest.approx(onni_qaoa.evaluate_qubo(np.array(bits), Q, c0))


def test_formulation_check_and_known_optimum() -> None:
    check = verify_formulation(build_bqm(INSTANCE, PEN), feasible)
    assert check["n_feasible"] == 10 and check["gap"] == pytest.approx(3.0)
    (ground,) = check["ground_states"]
    assert "".join(str(ground[n]) for n in VAR_NAMES) == "11100011"
    sol = decode(ground, INSTANCE)
    assert objective(sol) == 18.0 and sol.open_warehouses == [1, 2]


def test_penalty_seven_fails_check() -> None:
    with pytest.raises(ValueError):
        verify_formulation(build_bqm(INSTANCE, {"demand": 7.0, "activation": 7.0}), feasible)


def test_qubo_keeps_contract_names() -> None:
    assert [v.name for v in build_qubo(INSTANCE, PEN).variables] == list(VAR_NAMES)
