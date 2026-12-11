# Cross-domain method comparison (M1, M2, M3)

Sources: `S1/` (M1 supply chain: `supply_chain_qaoa.py`, `outputs/supply_chain_results.json`, report PDF),
`S3/` (M3 scheduling: report draft `.docx` only, no code in the folder), and this repository (M2 VRP).
Snapshot of 2026-12-11. The brief (Sections 5, 6.8, 10.1–10.3) asks for a consistent implementation
structure, simulator configuration, parameter documentation, result collection and reproducibility,
and for common conventions on variables, penalty terms, QAOA parameters, measurements and result reporting.

## Side-by-side

| Aspect | M1 supply chain | M2 VRP | M3 scheduling |
|---|---|---|---|
| Problem | Open 2 warehouses + assign 3 customers (fixed charge, single sourcing) | CVRP P-n6_1: 5 customers, 2 vehicles, C = 3; cluster first, route second | Assign jobs to 2 machines, balance loads (makespan proxy) |
| Variables per QUBO | 8 | 8 (assignment), 9 and 4 (routes) | 6 (instance A), 8 (instance B) |
| Instance source | Hand-made costs | QOPTLib benchmark file | Hand-made processing times |
| Brute-force formulation check | Yes, all 256 states | Yes, every QUBO, enforced in code before QAOA | Yes, 64 and 256 states |
| How penalties are built | Hand-written Q matrix; activation r ≤ w without slack | dimod BQM, converted with `bqm_to_qp` | Qiskit converter (equality constraints, weight P) |
| Penalty choice | Derived bound, P = 10 | Derived bound, P = 162 / 102, plus sweep | Chosen by sweep, P = 25–50 best |
| Cost scaling | None | Cost operator always normalised (max abs coefficient = 1) | Rescaling studied as the main finding (÷ max(P, 25)) |
| QAOA implementation | Hand-written circuit, `AerSimulator` with `save_statevector`, `scipy.optimize.minimize` | Hand-written loop: `qaoa_ansatz` + Aer `EstimatorV2` / `SamplerV2` + `scipy.optimize.minimize` | Black box: `qiskit-algorithms` QAOA via `MinimumEigenOptimizer` |
| Energy during optimisation | Exact (statevector) | Exact (EstimatorV2, noiseless) | Shot-based Sampler (4096 shots) |
| Optimiser | COBYLA (Powell ablation) | Powell (final); COBYLA, Nelder-Mead, Powell in sweep | COBYLA only, max 100 iterations |
| Depth p | 1–4, best p = 3 | 1–5, final p = 4 | 1–2 (3 in pilot) |
| Initial point | "Hybrid", 6 restarts, keep best | Fixed γ = 1, β = 0.4, one start | 0.1 fixed or uniform random |
| Seeds / repeats | Seed 42, one run per setting | Seed 1, one run per setting | Seeds 1–20 per setting, Mann-Whitney tests |
| Shots (final sample) | 4096 | 4096 | 4096 |
| Annealing (neal) | No | Yes (`dwave-samplers`) | No |
| Headline metric names | `optimal_prob`, `feasibility_prob`, `approx_ratio` | `p_optimal`, `p_feasible`, lift over uniform | P(perfect), P(feasible) |
| Headline result | p = 3: 0.059 optimal, 0.258 feasible (uniform 0.004) | p = 4: 0.052 / 0.296 (assignment), 0.177 / 0.582 (route) | Instance B rescaled: 0.10–0.17 optimal (uniform 0.008) |
| Bitstring decoding | By position, explicit reversal of Qiskit order | By variable name | By position (`J0_M1, J0_M2, ...`) |
| Settings location | Hard-coded in `main()` | `configs/vrp.yaml` | Hard-coded in about 15 scripts |
| Result files | One JSON with every experiment | One JSON per solver run + package versions; sweep CSV | CSV per experiment (scripts not in folder) |
| Software | qiskit ≥ 1.0, unpinned (`>=`) | qiskit 2.6.0, full pinned freeze, Python 3.12–3.14 | qiskit 1.2.4, qiskit-algorithms 0.3.1, numpy < 2, Python 3.12 |
| Report format | PDF / ODT | Markdown (`docs/report_vrp.md`) | Word draft |

## What is already consistent
- All three run QAOA on noiseless Qiskit Aer, use 4096 shots, and check the QUBO by enumerating every bitstring.
- All three report the share of shots on an optimal bitstring and on any feasible bitstring, and compare with uniform sampling.
- All three QUBOs (except M3 instance A) sit in the brief's 8–12 variable range.
- Two domains (M2, M3) found independently that scaling the cost Hamiltonian is the biggest lever. M1's small
  penalties (P = 10) mean it never needed scaling. This is a good cross-domain finding for the report.

## Gaps against the brief's consistency requirement
1. **Two Qiskit generations.** M3 runs Qiskit 1.2.4 with `qiskit-algorithms` and numpy < 2; M2 runs Qiskit 2.6
   with numpy 2.5; M1 is unpinned. There is no single environment that runs all three as delivered.
   Collective responsibility 2 (execute and reproduce with the selected simulators) is not met yet.
2. **M3 code is not in the shared folder.** Only the report draft is present; its Section 8 names scripts that are missing.
3. **Metric names and definitions differ** for the same quantities (optimal / feasible probability).
   M1 also reports an approximation ratio, which the others do not.
4. **Settings and seeds are hard-coded** in M1 and M3; only M2 has a config file.
5. **Result formats differ** (one JSON, JSON per run, CSVs), which makes the cross-domain results table manual work for M4.
6. **Statistics differ:** M3 uses 20 seeds with significance tests; M1 and M2 use one seed per setting.
   Cross-domain claims about depth or optimiser are therefore not comparable in strength.
7. **Different QAOA code paths** (hand-written statevector loop, hand-written V2-primitive loop, black-box
   `MinimumEigenOptimizer`) and different energy evaluation (exact vs shot-based) mean that differences in
   results across domains partly come from the implementation, not the problem.
8. **Variable decoding:** two domains decode by position. This works but contradicts the agreed rule of decoding by name.

## Differences that are fine if documented
Problem-specific choices (penalty values, depth, optimiser, initial point) may differ by domain; the brief asks
that they are documented consistently, not that they are identical. Simulated annealing is optional ("QAOA or
quantum annealing").

## Suggested minimum common convention (for agreement in the group; M4 owns integration)
- One pinned environment on Qiskit 2.x with V2 primitives. M3's stack (qiskit 1.2.4, qiskit-algorithms 0.3.1, numpy < 2) would need porting; check which qiskit-algorithms release, if any, supports Qiskit 2.x before choosing that route.
- One metric vocabulary: `p_optimal`, `p_feasible`, `lift = p_optimal / uniform`; same definitions in every report section.
- One result JSON schema (the fields in M2's `save_result` already cover the brief), plus settings and seeds in `configs/<domain>.yaml`.
- One shared statement of the cost scaling used (normalise the cost operator before QAOA), since two domains show it matters most.
- At least a few seeds for each domain's reported configuration, so the cross-domain table carries spread, not single values.
