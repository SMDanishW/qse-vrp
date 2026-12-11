"""Sweep planning: one-factor-at-a-time grid, shared baseline run only once."""

import itertools
from pathlib import Path

import dimod
import numpy as np
import yaml
from qiskit.circuit.library import qaoa_ansatz
from qiskit_aer.primitives import EstimatorV2

from common.qubo_utils import bqm_to_qp
from common.solvers import normalised_cost
from domains.vrp.sweep import p1_landscape, plan

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/vrp.yaml").read_text())


def test_baseline_runs_once_and_serves_every_experiment() -> None:
    runs = plan(CFG)
    q = CFG["qaoa"] | CFG["sweep"]["baseline"]
    for qubo in ("stage1", "stage2"):
        penalty = next(iter(CFG[qubo]["penalties"].values()))
        base = (qubo, (q["reps"], q["optimizer"], q["maxiter"], q["initial_gamma"], penalty))
        assert runs[base] == {"reps", "maxiter", "initial_gamma", "penalty"}


def test_every_requested_setting_is_planned() -> None:
    runs = plan(CFG)
    sw = CFG["sweep"]
    for qubo in ("stage1", "stage2"):
        planned = [s for (name, s) in runs if name == qubo]
        assert {s[0] for s in planned} >= set(sw["reps"])
        assert {s[1] for s in planned} == set(sw["optimizers"])
        assert {s[2] for s in planned} >= set(sw["maxiter"])
        assert {s[3] for s in planned} >= set(sw["initial_gamma"])
        assert {s[4] for s in planned} == set(sw[f"{qubo}_penalty"])


def test_landscape_matches_qiskit_circuit() -> None:
    """p1_landscape reproduces Aer's exact <H> for the reps = 1 qaoa_ansatz that run_qaoa uses."""
    bqm = dimod.BinaryQuadraticModel(
        {"a": 3.0, "b": -2.0, "c": 1.5}, {("a", "b"): 4.0, ("b", "c"): -5.0, ("a", "c"): 2.5}, 1.0, "BINARY"
    )
    cost_op, offset, scale = normalised_cost(bqm_to_qp(bqm))
    ansatz = qaoa_ansatz(cost_op, reps=1)
    variables = list(bqm.variables)
    states = np.array(list(itertools.product((0, 1), repeat=3)))
    energies = np.asarray(bqm.energies((states, variables)), dtype=float)
    optimal = np.isclose(energies, energies.min())
    for gamma, beta in [(0.3, 1.1), (1.7, 0.4), (2.9, 2.5)]:
        bound = ansatz.assign_parameters({p: gamma if p.name.startswith("γ") else beta for p in ansatz.parameters})
        exact = scale * float(EstimatorV2().run([(bound, cost_op)]).result()[0].data.evs) + offset
        expected, p_opt = p1_landscape(energies, optimal, scale, np.array([gamma]), np.array([beta]))
        assert np.isclose(expected[0, 0], exact)
        assert 0 <= p_opt[0, 0] <= 1
