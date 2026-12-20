"""Job scheduling (M3) problem definition on the group contract.

M3's formulation, rewritten explicitly in dimod (her code let qiskit-optimization's
MinimumEigenOptimizer add the penalty; the energies are identical, see tests/test_scheduling_problem.py):
    x_j_m = 1 if job j runs on machine m                 (j = 0..n-1, m = 1, 2; M3's names J{j}_M{m})
    E(x) = (sum_j p_j (x_j_1 - x_j_2))^2                 (load imbalance squared: 0 = perfectly balanced)
           + P * sum_j (x_j_1 + x_j_2 - 1)^2              (each job on exactly one machine)
"""

from dataclasses import dataclass
from pathlib import Path

import dimod
import yaml
from qiskit_optimization import QuadraticProgram

from common.qubo_utils import bqm_to_qp

MACHINES = (1, 2)


@dataclass(frozen=True)
class Instance:
    name: str
    job_hours: tuple[int, ...]

    @property
    def jobs(self) -> range:
        return range(len(self.job_hours))


@dataclass(frozen=True)
class Solution:
    instance: Instance
    machines: tuple[tuple[int, ...], ...]  # per job, the machines it was assigned to (feasible: exactly one)

    def load(self, m: int) -> int:
        return sum(h for h, ms in zip(self.instance.job_hours, self.machines) if m in ms)


def x(j: int, m: int) -> str:
    """Variable name: job j on machine m (M3's J{j}_M{m})."""
    return f"x_{j}_{m}"


def load_instance(path: str | Path) -> Instance:
    d = yaml.safe_load(Path(path).read_text())
    if d.get("n_machines", 2) != 2:
        raise ValueError("M3's balance objective is written for 2 machines")
    return Instance(d["name"], tuple(int(h) for h in d["job_hours"]))


def build_bqm(instance: Instance, penalties: dict[str, float]) -> dimod.BinaryQuadraticModel:
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    for j in instance.jobs:
        for m in MACHINES:
            bqm.add_variable(x(j, m))
    # (sum_j p_j x_j1 - p_j x_j2 + 0)^2 with weight 1: dimod adds lagrange * (sum a_i x_i + C)^2
    balance = [(x(j, m), h if m == 1 else -h) for j, h in enumerate(instance.job_hours) for m in MACHINES]
    bqm.add_linear_equality_constraint(balance, lagrange_multiplier=1.0, constant=0.0)
    for j in instance.jobs:
        bqm.add_linear_equality_constraint(
            [(x(j, m), 1) for m in MACHINES], lagrange_multiplier=penalties["one_machine"], constant=-1
        )
    return bqm


def build_qubo(instance: Instance, penalties: dict[str, float]) -> QuadraticProgram:
    return bqm_to_qp(build_bqm(instance, penalties))


def decode(sample: dict[str, int], instance: Instance) -> Solution:
    return Solution(instance, tuple(tuple(m for m in MACHINES if sample[x(j, m)]) for j in instance.jobs))


def is_feasible(solution: Solution) -> bool:
    return all(len(ms) == 1 for ms in solution.machines)


def objective(solution: Solution) -> float:
    """Squared load imbalance (L_1 - L_2)^2, M3's score; 0 means both machines finish together."""
    return float((solution.load(1) - solution.load(2)) ** 2)


def makespan(solution: Solution) -> int:
    """Finishing time of the busier machine (for the report; feasible solutions only)."""
    return max(solution.load(m) for m in MACHINES)
