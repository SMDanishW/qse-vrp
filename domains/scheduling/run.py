"""Job scheduling (M3) CLI: python -m domains.scheduling.run --config configs/scheduling.yaml

For each solver in the config: formulation check -> shared QAOA (common.solvers.run_qaoa) or simulated
annealing -> stats -> one JSON in results_dir. M3's original 800-run study (qiskit 1.2.4) is kept as an
archive and quoted as is; these runs use the group environment (qiskit 2.6), so numbers differ somewhat.
"""

import argparse
from pathlib import Path

import yaml

from common.pipeline import check_solve_save
from domains.scheduling.problem import build_bqm, decode, is_feasible, load_instance, makespan, objective


def run(cfg: dict) -> list[dict]:
    instance = load_instance(cfg["instance"])
    pen = cfg["penalties"]
    bqm = build_bqm(instance, pen)

    def feasible(s: dict[str, int]) -> bool:
        return is_feasible(decode(s, instance))

    out = []
    for solver in cfg["solvers"]:
        record, best, path = check_solve_save(
            "scheduling", solver, bqm, feasible, cfg, {"stage": instance.name, "penalties": pen}
        )
        sol = decode(best["sample"], instance) if best else None
        out.append({
            "solver": solver,
            "path": str(path),
            "p_optimal": record["stats"]["p_optimal"],
            "p_feasible": record["stats"]["p_feasible"],
            "best": sol and {"machines": [ms[0] for ms in sol.machines], "imbalance_sq": objective(sol),
                             "makespan": makespan(sol)},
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
