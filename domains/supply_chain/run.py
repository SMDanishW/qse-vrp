"""Supply chain (M1) CLI: python -m domains.supply_chain.run --config configs/supply_chain.yaml

For each solver in the config: formulation check -> solve -> stats -> one JSON in results_dir.
QAOA is M1's own multi-start loop (onni_qaoa.run_qaoa, group decision 2026-12-13); simulated
annealing is the shared common.solvers.run_sa. Both report the full distribution in the group format.
"""

import argparse
from pathlib import Path

import dimod
import yaml

from common.pipeline import check_solve_save, solve
from domains.supply_chain import onni_qaoa
from domains.supply_chain.problem import (
    VAR_NAMES,
    build_bqm,
    decode,
    is_feasible,
    load_instance,
    objective,
    qubo_matrix,
)


def m1_qaoa(instance, penalties: dict, bqm: dimod.BinaryQuadraticModel, q: dict) -> dict:
    """Run M1's multi-start QAOA and convert its output to the shared result shape."""
    Q, c0 = qubo_matrix(instance, penalties)
    run = onni_qaoa.run_qaoa(
        instance.m1, Q, c0,
        reps=q["reps"],
        optimizer_name=q["optimizer"],
        init_strategy=q["init_strategy"],
        n_restarts=q["n_restarts"],
        maxiter=q["maxiter"],
        in_loop_shots=q.get("in_loop_shots"),
        final_shots=q["shots"],
        seed=q["seed"],
        seed_transpiler=q["seed_transpiler"],
    )
    rows = []
    for bitstring, count in run["shot_counts"].items():
        bits = onni_qaoa.decode_bitstring(bitstring)  # little-endian -> [x0..x7] in M1's order
        sample = {name: int(b) for name, b in zip(VAR_NAMES, bits)}
        rows.append({"sample": sample, "count": int(count), "energy": float(bqm.energy(sample))})
    rows.sort(key=lambda r: (r["energy"], -r["count"]))
    extra = {k: run[k] for k in ("init_strategy", "n_restarts", "in_loop_shots", "optimal_gammas", "optimal_betas",
                                 "best_nfev", "restart_energies", "convergence_history", "circuit_metrics")}
    return {
        "solver": "qaoa",
        "backend": "qiskit-aer AerSimulator (M1 multi-start loop: statevector expectation, shot sampling)",
        "n_qubits": len(VAR_NAMES),
        "reps": run["reps"],
        "optimizer": run["optimizer"],
        "maxiter": q["maxiter"],
        "expected_energy": run["exact_eval"]["expected_energy"],
        "approx_ratio": run["shot_eval"]["approx_ratio"],
        "shots": run["final_shots"],
        "seeds": {"m1_seed": q["seed"], "initial_points": q["seed"] + q["reps"], "simulator": q["seed"],
                  "transpiler": q["seed_transpiler"]},
        "distribution": rows,
        "runtime_s": run["runtime_sec"],
    } | extra


def run(cfg: dict) -> list[dict]:
    instance = load_instance(cfg["instance"])
    pen = cfg["penalties"]
    bqm = build_bqm(instance, pen)

    def feasible(s: dict[str, int]) -> bool:
        return is_feasible(decode(s, instance))

    def solve_fn(solver: str, b: dimod.BinaryQuadraticModel, c: dict) -> dict:
        return m1_qaoa(instance, pen, b, c["qaoa"]) if solver == "qaoa" else solve(solver, b, c)

    out = []
    for solver in cfg["solvers"]:
        record, best, path = check_solve_save("supply_chain", solver, bqm, feasible, cfg, {"penalties": pen}, solve_fn)
        sol = decode(best["sample"], instance) if best else None
        out.append({
            "solver": solver,
            "path": str(path),
            "p_optimal": record["stats"]["p_optimal"],
            "p_feasible": record["stats"]["p_feasible"],
            "best": sol and {"open": sol.open_warehouses, "assignment": sol.assignment, "objective": objective(sol)},
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    cfg = yaml.safe_load(parser.parse_args().config.read_text())
    for s in run(cfg):
        print(f"{s['solver']}: p_optimal {s['p_optimal']:.4f} p_feasible {s['p_feasible']:.4f} best {s['best']} -> {s['path']}")


if __name__ == "__main__":
    main()
