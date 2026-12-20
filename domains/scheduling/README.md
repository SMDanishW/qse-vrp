# Job scheduling (M3): balance 3 or 4 jobs over 2 machines

Owner M3. Moved onto the group structure by M4 (integration) on 2026-12-13. The formulation is M3's;
it is rewritten in dimod so it runs in the group environment with the shared QAOA and annealing code.
M3's original study (18 scripts, CSVs, figures, qiskit 1.2.4 + qiskit-algorithms) stays in her archive
and is quoted as is in her report section.

## Files
| File | What |
|---|---|
| `problem.py` | group contract; variables `x_j_m` (job j on machine m; M3: `J{j}_M{m}`, same order) |
| `run.py` | formulation check -> shared `run_qaoa` / `run_sa` -> shared result JSON |
| `../../configs/scheduling.yaml` | all settings and seeds |
| `../../data/scheduling/instance_{A,B}.yaml` | A: 3, 5, 2 h (6 variables); B: 3, 5, 2, 4 h (8 variables, default) |

## Formulation (M3)
$E = \left(\sum_j p_j (x_{j1} - x_{j2})\right)^2 + P \sum_j (x_{j1} + x_{j2} - 1)^2$.
The first term is the squared load imbalance (0 = both machines finish together), the second puts every
job on exactly one machine. M3 let qiskit-optimization add the penalty term; here it is written out, and
`tests/test_scheduling_problem.py` checks the energy equals M3's `brute_force_check.py` on every bitstring.
Instance B has two optimal schedules, `01101001` and `10010110` (the same split with machines swapped),
makespan 7. A perfectly balanced schedule exists, so any $P \ge 1$ keeps the ground state feasible; $P$
only shapes the landscape. $P = 50$ is M3's headline choice from her sweep over 10 to 200.

## What changed against M3's runs
- QAOA: shared hand-written loop (qiskit 2.6, V2 primitives) instead of `qiskit_algorithms.QAOA` +
  `MinimumEigenOptimizer` (qiskit 1.2.4, V1 Sampler).
- Scaling: shared loop divides the Ising operator by its largest coefficient; M3's "normalized" mode
  divided the QUBO by max(P, 25). Same idea, different units for gamma.
- Seeds: one fixed seed (1) per run, as in VRP; M3 reports means over seeds 1 to 20.
- Optional, M3's call: fix job 0 to machine 1 (as VRP fixes customer 1) to remove the machine-swap
  duplicate and save 2 qubits. Not done.

## Reproduce
```
python -m domains.scheduling.run --config configs/scheduling.yaml     # ~1 s: QAOA p = 1 + SA
```

## Results (2026-12-13, group environment)
| Solver | p_optimal | p_feasible | Circuit (p = 1) |
|---|---|---|---|
| QAOA p = 1, P = 50 | 0.174 | 0.674 | depth 15; 47 on cx/rz/sx/x, 56 CX |
| Simulated annealing | 0.500 | 1.000 | |

M3's headline (report draft: rescaled, P = 50, p = 1, mean of 20 seeds): p_optimal 0.164 ± 0.009,
p_feasible 0.640. M3 confirmed p = 1 (with P = 50, rescaled, instance B) as her headline setting.
