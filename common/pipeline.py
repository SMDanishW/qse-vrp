"""Shared run step for any domain: formulation check -> solve -> statistics -> save.

Same sequence as domains/vrp/run.py (solve / solve_stage), with the domain name as a parameter, so
supply chain and scheduling save results in the same format. VRP is not changed to use it yet.
"""

from collections.abc import Callable
from pathlib import Path

import dimod

from common.qubo_utils import bqm_to_qp, verify_formulation
from common.results import distribution_stats, save_result
from common.solvers import run_qaoa, run_sa


def solve(solver: str, bqm: dimod.BinaryQuadraticModel, cfg: dict) -> dict:
    """Run the shared QAOA (`qaoa` block of cfg) or simulated annealing (`sa` block) on one BQM."""
    if solver == "qaoa":
        q = cfg["qaoa"]
        return run_qaoa(
            bqm_to_qp(bqm),
            reps=q["reps"],
            initial_gammas=[q["initial_gamma"]] * q["reps"],
            initial_betas=[q["initial_beta"]] * q["reps"],
            optimizer=q["optimizer"],
            maxiter=q["maxiter"],
            shots=q["shots"],
            seed_transpiler=q["seed_transpiler"],
            seed_simulator=q["seed_simulator"],
        )
    if solver == "sa":
        s = cfg["sa"]
        return run_sa(bqm, num_reads=s["num_reads"], num_sweeps=s["num_sweeps"], seed=s["seed"])
    raise ValueError(f"unknown solver {solver!r}")


def check_solve_save(
    domain: str,
    solver: str,
    bqm: dimod.BinaryQuadraticModel,
    feasible: Callable[[dict[str, int]], bool],
    cfg: dict,
    meta: dict,
    solve_fn: Callable[[str, dimod.BinaryQuadraticModel, dict], dict] = solve,
) -> tuple[dict, dict, Path]:
    """Formulation check, solve, stats, save one JSON. Returns (record, best feasible row, path).

    `solve_fn` lets a domain plug in its own solver (supply chain keeps M1's multi-start QAOA) as long
    as it returns {"solver": ..., "distribution": [{"sample", "count", "energy"}, ...], ...}.
    """
    check = verify_formulation(bqm, feasible)
    result = solve_fn(solver, bqm, cfg)
    stats = distribution_stats(result["distribution"], feasible, check["ground_energy"])
    for r in result["distribution"]:
        r["feasible"] = feasible(r["sample"])
    rows = [r for r in result["distribution"] if r["feasible"]]
    best = min(rows, key=lambda r: r["energy"]) if rows else None

    record = {"domain": domain, "instance": cfg["instance"], "n_vars": bqm.num_variables} | meta | result
    record |= {"formulation_check": check, "stats": stats, "best_feasible": best}
    tag = meta.get("stage", "")
    name = f"{domain}_{tag + '_' if tag else ''}{solver}"
    return record, best, save_result(record, cfg["results_dir"], name)
