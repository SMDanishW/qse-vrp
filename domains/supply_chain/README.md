# Supply chain (M1): warehouse opening and single-sourcing routes

Owner M1. Moved onto the group structure by M4 (integration) on 2026-12-13. The formulation, QUBO and
QAOA loop are M1's; only the wrapping is new. M1's full write-up: his report section (not in this repo).

## Files
| File | What |
|---|---|
| `onni_qaoa.py` | M1's `supply_chain_qaoa.py`, unchanged except: optional `seed_transpiler`, `run_qaoa` also returns the full shot counts, study output goes to `results/supply_chain/study/`. `git log -p` on it shows the exact diff. |
| `problem.py` | group contract (`load_instance`, `build_qubo`, `decode`, `is_feasible`, `objective`) around M1's builder; contract names `w_1`, `r_1_1` (M1: `w1`, `r11`) |
| `run.py` | formulation check -> M1's multi-start QAOA or shared SA -> shared result JSON |
| `../../configs/supply_chain.yaml` | all settings and seeds |
| `../../data/supply_chain/sc_2w3c.yaml` | the instance (was `DEFAULT_INSTANCE` in M1's code) |

## Formulation (M1)
8 variables: `w_i` warehouse i open, `r_i_j` customer j served from warehouse i.
$E = \sum_i F_i w_i + \sum_{ij} c_{ij} r_{ij} + P_d \sum_j (r_{1j}+r_{2j}-1)^2 + P_a \sum_{ij} r_{ij}(1-w_i)$.
Penalties $P_d = P_a = 10$: enumeration shows $P \le 7$ lets an infeasible state win, $P = 8$ is the smallest
that passes, and 10 leaves a gap of 3. Optimum `11100011` (both warehouses open, customer 1 from W1,
customers 2 and 3 from W2), cost 18. 10 of 256 states are feasible.

## QAOA: M1's own loop (group decision 2026-12-13)
M1's loop differs from the shared `common.solvers.run_qaoa` on purpose and is kept:
- 6 starts (one adiabatic ramp + 5 random), best kept; the shared loop uses one start.
- exact statevector expectation inside the optimizer, 4096 shots at the end (same as shared).
- no normalisation of the cost operator (the shared loop divides by max |coefficient|).
- seed 42 (simulator, start points 42 + p); transpiler seed added for integration.

## Reproduce
```
python -m domains.supply_chain.run --config configs/supply_chain.yaml     # ~15 s: QAOA p = 3 + SA
python -m domains.supply_chain.onni_qaoa                                    # M1's full study + figures (minutes)
```

## Results (2026-12-13, group environment: qiskit 2.6.0, qiskit-aer 0.17.2)
| Solver | p_optimal | p_feasible | Best feasible |
|---|---|---|---|
| QAOA p = 3 (M1 loop) | 0.057 | 0.258 | cost 18 (optimum) |
| Simulated annealing | 0.731 | 0.985 | cost 18 (optimum) |

### Reproducing M1's reported numbers (checked 2026-12-16)
M1's JSON reports p_optimal 0.059 (p = 3) and 0.065 (p = 4). M1 sent his `pip freeze` (qiskit 2.6.2,
qiskit-aer 0.18.4, numpy 2.5.5). His unmodified script, run with exactly those versions, gives 0.057 (p = 3)
and 0.055 (p = 4) from 4096 shots, and the same numbers on the group pins (qiskit 2.6.0, aer 0.17.2).
So the package versions are not the cause. The exact (noise-free) p = 3 probability is 0.059, which matches
M1's number; a 4096-shot sample of it varies around 0.057. The p = 4 gap is larger than shot noise and is not
explained (guess: different machine or an earlier version of the script). The group environment is therefore
the VRP pins, and the report quotes the rerun numbers with one sentence on this.
