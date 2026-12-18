"""Supply chain (M1) problem definition on the group contract.

Fixed-charge warehouse opening with single-sourcing routes (M1's formulation, unchanged):
    w_i   = 1 if warehouse i is opened                       (i = 1, 2)
    r_i_j = 1 if customer j is served from warehouse i       (j = 1, 2, 3)
    E(x) = sum_i F_i w_i + sum_ij c_ij r_ij
           + P_demand     * sum_j (r_1j + r_2j - 1)^2          (each customer served exactly once)
           + P_activation * sum_ij r_ij (1 - w_i)              (only open warehouses serve)
The QUBO coefficients come from M1's own builder (onni_qaoa.build_qubo_matrix), so the matrix is the
one M1 derived and verified; this module only renames the variables and wraps it as a dimod BQM.
"""

from dataclasses import dataclass
from pathlib import Path

import dimod
import numpy as np
import yaml
from qiskit_optimization import QuadraticProgram

from common.qubo_utils import bqm_to_qp
from domains.supply_chain import onni_qaoa

# Contract names, in M1's variable order [w1, w2, r11, r12, r13, r21, r22, r23].
VAR_NAMES = ("w_1", "w_2", "r_1_1", "r_1_2", "r_1_3", "r_2_1", "r_2_2", "r_2_3")


@dataclass(frozen=True)
class Instance:
    name: str
    fixed_costs: tuple[float, float]
    route_costs: tuple[tuple[float, ...], ...]

    @property
    def m1(self) -> onni_qaoa.SupplyChainInstance:
        """The same instance as M1's own class (his original variable names)."""
        return onni_qaoa.SupplyChainInstance(
            var_names=("w1", "w2", "r11", "r12", "r13", "r21", "r22", "r23"),
            fixed_costs=self.fixed_costs,
            route_costs=self.route_costs,
        )


@dataclass(frozen=True)
class Solution:
    instance: Instance
    x: tuple[int, ...]  # bits in VAR_NAMES order

    @property
    def open_warehouses(self) -> list[int]:
        return [i + 1 for i in range(2) if self.x[i]]

    @property
    def assignment(self) -> dict[int, list[int]]:
        """customer -> warehouses serving it (feasible: exactly one, and it is open)."""
        return {j: [i for i in (1, 2) if self.x[2 + 3 * (i - 1) + (j - 1)]] for j in (1, 2, 3)}


def load_instance(path: str | Path) -> Instance:
    d = yaml.safe_load(Path(path).read_text())
    if len(d["fixed_costs"]) != 2 or any(len(row) != 3 for row in d["route_costs"]) or len(d["route_costs"]) != 2:
        raise ValueError("M1's QUBO builder is written for exactly 2 warehouses and 3 customers")
    return Instance(d["name"], tuple(map(float, d["fixed_costs"])), tuple(tuple(map(float, r)) for r in d["route_costs"]))


def qubo_matrix(instance: Instance, penalties: dict[str, float]) -> tuple[np.ndarray, float]:
    """M1's upper-triangular Q and constant c0: E(x) = x^T Q x + c0."""
    return onni_qaoa.build_qubo_matrix(instance.m1, penalty_demand=penalties["demand"], penalty_act=penalties["activation"])


def build_bqm(instance: Instance, penalties: dict[str, float]) -> dimod.BinaryQuadraticModel:
    Q, c0 = qubo_matrix(instance, penalties)
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    for i, name in enumerate(VAR_NAMES):
        bqm.add_variable(name, Q[i, i])
    for i in range(len(VAR_NAMES)):
        for j in range(i + 1, len(VAR_NAMES)):
            if Q[i, j]:
                bqm.add_interaction(VAR_NAMES[i], VAR_NAMES[j], Q[i, j])
    bqm.offset = c0
    return bqm


def build_qubo(instance: Instance, penalties: dict[str, float]) -> QuadraticProgram:
    return bqm_to_qp(build_bqm(instance, penalties))


def decode(sample: dict[str, int], instance: Instance) -> Solution:
    return Solution(instance, tuple(int(sample[n]) for n in VAR_NAMES))


def is_feasible(solution: Solution) -> bool:
    return solution.instance.m1.is_feasible(np.array(solution.x))


def objective(solution: Solution) -> float:
    """Total cost (opening + routes) in k EUR, without penalties."""
    return solution.instance.m1.objective_cost(np.array(solution.x))
