"""Onni's (M1) supply chain QUBO and multi-start QAOA, moved here from supply_chain_qaoa.py.

Integration changes only: optional seed_transpiler, run_qaoa also returns the full shot counts,
study output goes to results/supply_chain/study/. Run the full study: python -m domains.supply_chain.onni_qaoa
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

try:
    from qiskit_optimization import QuadraticProgram
    HAS_QISKIT_OPT = True
except ImportError:
    HAS_QISKIT_OPT = False


# 1. Problem Definition & Analytical QUBO / Ising Formulation

@dataclass(frozen=True)
class SupplyChainInstance:
    var_names: Tuple[str, ...]
    fixed_costs: Tuple[float, float]                 # (F1, F2)
    route_costs: Tuple[Tuple[float, ...], ...]       # c[i][j]

    @property
    def n_vars(self) -> int:
        return len(self.var_names)

    def objective_cost(self, x: np.ndarray) -> float:
        f1, f2 = self.fixed_costs
        c = self.route_costs
        return float(
            f1 * x[0] + f2 * x[1]
            + c[0][0] * x[2] + c[0][1] * x[3] + c[0][2] * x[4]
            + c[1][0] * x[5] + c[1][1] * x[6] + c[1][2] * x[7]
        )

    def demand_violations(self, x: np.ndarray) -> int:
        return int(
            (x[2] + x[5] - 1) ** 2
            + (x[3] + x[6] - 1) ** 2
            + (x[4] + x[7] - 1) ** 2
        )

    def activation_violations(self, x: np.ndarray) -> int:
        return int(
            x[2] * (1 - x[0]) + x[3] * (1 - x[0]) + x[4] * (1 - x[0])
            + x[5] * (1 - x[1]) + x[6] * (1 - x[1]) + x[7] * (1 - x[1])
        )

    def is_feasible(self, x: np.ndarray) -> bool:
        return self.demand_violations(x) == 0 and self.activation_violations(x) == 0


DEFAULT_INSTANCE = SupplyChainInstance(
    var_names=("w1", "w2", "r11", "r12", "r13", "r21", "r22", "r23"),
    fixed_costs=(5.0, 6.0),
    route_costs=((2.0, 6.0, 7.0), (9.0, 2.0, 3.0)),
)


def build_qubo_matrix(
    inst: SupplyChainInstance, penalty_demand: float = 10.0, penalty_act: float = 10.0
) -> Tuple[np.ndarray, float]:
    """
    Construct upper-triangular QUBO matrix Q and constant c0 such that
    E(x) = x^T Q x + c0 for binary x in {0, 1}^8.
    """
    n = inst.n_vars
    Q = np.zeros((n, n), dtype=float)
    f1, f2 = inst.fixed_costs
    c = inst.route_costs

    # Linear objective cost
    Q[0, 0] += f1
    Q[1, 1] += f2
    route_linear = [c[0][0], c[0][1], c[0][2], c[1][0], c[1][1], c[1][2]]
    for idx, cost in enumerate(route_linear, start=2):
        Q[idx, idx] += cost

    # Demand constraints: P1 * sum_j (r1j + r2j - 1)^2
    c0 = 3.0 * penalty_demand
    for j in range(3):
        u, v = 2 + j, 5 + j
        Q[u, u] -= penalty_demand
        Q[v, v] -= penalty_demand
        Q[u, v] += 2.0 * penalty_demand

    # Activation constraints: P2 * sum_{i,j} r_ij * (1 - w_i)
    for j in range(3):
        u1, u2 = 2 + j, 5 + j
        Q[u1, u1] += penalty_act
        Q[0, u1] -= penalty_act
        Q[u2, u2] += penalty_act
        Q[1, u2] -= penalty_act

    return Q, c0


def qubo_to_ising(
    Q: np.ndarray, c0: float
) -> Tuple[np.ndarray, Dict[Tuple[int, int], float], float, SparsePauliOp]:
    """
    Convert upper-triangular QUBO (Q, c0) into Ising parameters (h, J, offset)
    under x_k = (1 - Z_k) / 2, plus Qiskit SparsePauliOp.
    """
    n = Q.shape[0]
    h = np.zeros(n, dtype=float)
    J: Dict[Tuple[int, int], float] = {}
    offset = float(c0)

    for i in range(n):
        a_i = Q[i, i]
        if abs(a_i) > 1e-12:
            offset += 0.5 * a_i
            h[i] -= 0.5 * a_i
        for j in range(i + 1, n):
            b_ij = Q[i, j]
            if abs(b_ij) > 1e-12:
                offset += 0.25 * b_ij
                h[i] -= 0.25 * b_ij
                h[j] -= 0.25 * b_ij
                J[(i, j)] = J.get((i, j), 0.0) + 0.25 * b_ij

    pauli_terms = []
    for i, hi in enumerate(h):
        if abs(hi) > 1e-12:
            pauli_terms.append(("Z", [i], float(hi)))
    for (i, j), Jij in sorted(J.items()):
        if abs(Jij) > 1e-12:
            pauli_terms.append(("ZZ", [i, j], float(Jij)))

    ising_op = SparsePauliOp.from_sparse_list(pauli_terms, num_qubits=n)
    return h, J, offset, ising_op


def decode_bitstring(bitstring: str) -> np.ndarray:
    """Decode Qiskit little-endian bitstring ('q7...q0') into [x0, ..., x7]."""
    return np.array([int(ch) for ch in bitstring[::-1]], dtype=int)


def encode_bitstring(x: np.ndarray) -> str:
    """Encode [x0, ..., x7] into Qiskit little-endian bitstring ('q7...q0')."""
    return "".join(str(int(v)) for v in x[::-1])


def evaluate_qubo(x: np.ndarray, Q: np.ndarray, c0: float) -> float:
    return float(x @ Q @ x + c0)


def enumerate_qubo_ground_truth(
    inst: SupplyChainInstance, Q: np.ndarray, c0: float
) -> dict:
    """
    Exact enumeration over all 2^8 = 256 states strictly for post-hoc
    validation of QUBO penalty validity, bitstring decoding, and optimality gaps.
    """
    n = inst.n_vars
    all_states = []
    for idx in range(1 << n):
        x = np.array([(idx >> k) & 1 for k in range(n)], dtype=int)
        energy = evaluate_qubo(x, Q, c0)
        feas = inst.is_feasible(x)
        all_states.append({
            "x_str": "".join(str(int(v)) for v in x),
            "qiskit_bitstring": encode_bitstring(x),
            "energy": energy,
            "cost": inst.objective_cost(x),
            "feasible": feas,
            "demand_viol": inst.demand_violations(x),
            "act_viol": inst.activation_violations(x),
        })

    all_states.sort(key=lambda d: d["energy"])
    feasible_states = [s for s in all_states if s["feasible"]]
    infeasible_states = [s for s in all_states if not s["feasible"]]
    energies = np.array([s["energy"] for s in all_states])

    return {
        "total_states": len(all_states),
        "num_feasible": len(feasible_states),
        "random_feasibility_prob": len(feasible_states) / len(all_states),
        "random_optimal_prob": 1.0 / len(all_states),
        "random_expected_energy": float(np.mean(energies)),
        "global_min_energy": all_states[0]["energy"],
        "global_max_energy": all_states[-1]["energy"],
        "global_min_state": all_states[0],
        "feasible_optimum": feasible_states[0],
        "second_best_feasible": feasible_states[1],
        "lowest_infeasible": infeasible_states[0],
        "penalty_valid": all_states[0]["feasible"] and (
            infeasible_states[0]["energy"] > feasible_states[0]["energy"]
        ),
        "all_feasible_sorted": feasible_states,
    }


def verify_encoding(inst: SupplyChainInstance, Q: np.ndarray, c0: float) -> None:
    """
    Verify:
    1. Exact match with qiskit_optimization.QuadraticProgram.to_ising() (if installed).
    2. Exact match between Statevector Ising expectation value and evaluate_qubo()
       across all 256 basis bitstrings (catches any sign or endianness bug).
    """
    h, J, offset, ising_op = qubo_to_ising(Q, c0)
    n = inst.n_vars

    if HAS_QISKIT_OPT:
        qp = QuadraticProgram(name="supply_chain_warehouse_routing")
        for name in inst.var_names:
            qp.binary_var(name=name)
        linear_dict = {inst.var_names[i]: float(Q[i, i]) for i in range(n)}
        quad_dict = {
            (inst.var_names[i], inst.var_names[j]): float(Q[i, j])
            for i in range(n)
            for j in range(i + 1, n)
            if abs(Q[i, j]) > 1e-12
        }
        qp.minimize(constant=float(c0), linear=linear_dict, quadratic=quad_dict)
        qp_op, qp_offset = qp.to_ising()
        assert np.isclose(qp_offset, offset), f"Offset mismatch: {qp_offset} vs {offset}"
        assert np.allclose(qp_op.to_matrix(), ising_op.to_matrix()), "Ising op mismatch!"

    diag_ising = np.real(np.diag(ising_op.to_matrix())) + offset
    for idx in range(1 << n):
        qiskit_bits = format(idx, f"0{n}b")
        x = decode_bitstring(qiskit_bits)
        e_qubo = evaluate_qubo(x, Q, c0)
        assert np.isclose(diag_ising[idx], e_qubo), (
            f"Mismatch at {qiskit_bits}: Ising={diag_ising[idx]} vs QUBO={e_qubo}"
        )


# 2. QAOA Circuit Builder & Qiskit Aer Execution

# Optimal 3-edge-coloring order for the 9 interaction edges (parallel layers)
THREE_COLOR_EDGE_LAYERS: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    ((0, 2), (1, 6), (4, 7)),
    ((0, 3), (1, 7), (2, 5)),
    ((0, 4), (1, 5), (3, 6)),
)


def build_qaoa_circuit(
    n_qubits: int,
    h: np.ndarray,
    J: Dict[Tuple[int, int], float],
    reps: int,
    mode: str = "statevector",
) -> Tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """
    Build parameterized p-layer QAOA circuit with 3-edge-colored RZZ layers.
    mode in {'logic', 'statevector', 'measure'}.
    """
    gamma = ParameterVector("gamma", reps)
    beta = ParameterVector("beta", reps)
    qc = QuantumCircuit(n_qubits)

    qc.h(range(n_qubits))
    for layer in range(reps):
        for edge_group in THREE_COLOR_EDGE_LAYERS:
            for edge in edge_group:
                if edge in J and abs(J[edge]) > 1e-12:
                    qc.rzz(2.0 * J[edge] * gamma[layer], edge[0], edge[1])
        # Catch any extra edges if J topology is generalized
        covered = {e for grp in THREE_COLOR_EDGE_LAYERS for e in grp}
        for edge, j_val in sorted(J.items()):
            if edge not in covered and abs(j_val) > 1e-12:
                qc.rzz(2.0 * j_val * gamma[layer], edge[0], edge[1])

        for k in range(n_qubits):
            if abs(h[k]) > 1e-12:
                qc.rz(2.0 * h[k] * gamma[layer], k)

        for k in range(n_qubits):
            qc.rx(2.0 * beta[layer], k)

    if mode == "statevector":
        qc.save_statevector()
    elif mode == "measure":
        qc.measure_all()
    elif mode != "logic":
        raise ValueError(f"Unknown mode: {mode}")

    return qc, gamma, beta


def inspect_circuit_metrics(
    n_qubits: int, h: np.ndarray, J: Dict[Tuple[int, int], float], reps: int
) -> dict:
    qc_logic, _, _ = build_qaoa_circuit(n_qubits, h, J, reps=reps, mode="logic")
    decomposed = transpile(
        qc_logic, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1
    )
    ops = decomposed.count_ops()
    return {
        "reps": reps,
        "logical_depth": qc_logic.depth(),
        "logical_gate_count": sum(qc_logic.count_ops().values()),
        "basis_cx_depth": decomposed.depth(),
        "cx_count": int(ops.get("cx", 0)),
        "single_qubit_gate_count": int(
            ops.get("rz", 0) + ops.get("sx", 0) + ops.get("x", 0)
        ),
        "num_parameters": 2 * reps,
    }


def bind_qaoa_params(
    tqc: QuantumCircuit,
    gamma: ParameterVector,
    beta: ParameterVector,
    theta: np.ndarray,
) -> QuantumCircuit:
    reps = len(gamma)
    mapping = {}
    for layer in range(reps):
        mapping[gamma[layer]] = float(theta[layer])
        mapping[beta[layer]] = float(theta[reps + layer])
    return tqc.assign_parameters(mapping)


def evaluate_distribution(
    probs: Dict[str, float],
    inst: SupplyChainInstance,
    Q: np.ndarray,
    c0: float,
    e_min: float,
    e_max: float,
    opt_x_str: str,
) -> dict:
    expected_energy = 0.0
    feas_prob = 0.0
    opt_prob = 0.0
    cond_feas_cost = 0.0
    decoded_entries = []

    for qbits, prob in probs.items():
        x = decode_bitstring(qbits)
        x_str = "".join(str(int(v)) for v in x)
        energy = evaluate_qubo(x, Q, c0)
        feas = inst.is_feasible(x)
        cost = inst.objective_cost(x)

        expected_energy += prob * energy
        if feas:
            feas_prob += prob
            cond_feas_cost += prob * cost
        if x_str == opt_x_str:
            opt_prob += prob

        decoded_entries.append({
            "x_str": x_str,
            "qiskit_bitstring": qbits,
            "prob": float(prob),
            "energy": float(energy),
            "cost": float(cost),
            "feasible": bool(feas),
        })

    decoded_entries.sort(key=lambda d: d["prob"], reverse=True)
    approx_ratio = (e_max - expected_energy) / (e_max - e_min)
    feas_entries = [d for d in decoded_entries if d["feasible"]]

    return {
        "expected_energy": float(expected_energy),
        "approx_ratio": float(approx_ratio),
        "feasibility_prob": float(feas_prob),
        "optimal_prob": float(opt_prob),
        "cond_feasible_cost": float(cond_feas_cost / feas_prob) if feas_prob > 1e-12 else None,
        "most_probable_state": decoded_entries[0],
        "best_feasible_sampled": min(feas_entries, key=lambda d: d["cost"]) if feas_entries else None,
        "top_10_states": decoded_entries[:10],
    }


def make_initial_points(
    reps: int, strategy: str, n_restarts: int, seed: int
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    points: List[np.ndarray] = []

    if strategy in ("adiabatic", "hybrid"):
        # Adiabatic ramp for MINIMIZATION with U_B = exp(-i * beta * sum X):
        # ground state of (-sum X) evolves with gamma > 0 increasing, beta < 0 decreasing.
        dt = 0.16
        s = (np.arange(reps) + 0.5) / reps
        gammas = dt * s
        betas = -dt * (1.0 - s)
        points.append(np.concatenate([gammas, betas]))

    while len(points) < n_restarts:
        gammas = rng.uniform(0.0, np.pi, size=reps)
        betas = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=reps)
        points.append(np.concatenate([gammas, betas]))

    return points


def run_qaoa(
    inst: SupplyChainInstance,
    Q: np.ndarray,
    c0: float,
    reps: int,
    optimizer_name: str = "COBYLA",
    init_strategy: str = "hybrid",
    n_restarts: int = 6,
    maxiter: int = 250,
    in_loop_shots: int | None = None,
    final_shots: int = 4096,
    seed: int = 42,
    seed_transpiler: int | None = None,
) -> dict:
    """
    Optimize QAOA parameters on AerSimulator, then sample the optimal circuit
    with `final_shots` shots on shot-based AerSimulator.
    """
    t0 = time.perf_counter()
    h, J, _, _ = qubo_to_ising(Q, c0)
    gt = enumerate_qubo_ground_truth(inst, Q, c0)
    e_min = gt["global_min_energy"]
    e_max = gt["global_max_energy"]
    opt_x_str = gt["feasible_optimum"]["x_str"]

    if in_loop_shots is None:
        opt_sim = AerSimulator(method="statevector")
        qc_opt, g_vec, b_vec = build_qaoa_circuit(inst.n_vars, h, J, reps, mode="statevector")
    else:
        opt_sim = AerSimulator()
        qc_opt, g_vec, b_vec = build_qaoa_circuit(inst.n_vars, h, J, reps, mode="measure")
    tqc_opt = transpile(qc_opt, backend=opt_sim, optimization_level=1, seed_transpiler=seed_transpiler)

    sample_sim = AerSimulator()
    qc_meas, g_m, b_m = build_qaoa_circuit(inst.n_vars, h, J, reps, mode="measure")
    tqc_meas = transpile(qc_meas, backend=sample_sim, optimization_level=1, seed_transpiler=seed_transpiler)

    starts = make_initial_points(reps, init_strategy, n_restarts, seed=seed + reps)
    best_res = None
    best_history: List[float] = []
    restart_energies: List[float] = []

    for r_idx, theta0 in enumerate(starts):
        history: List[float] = []

        def objective(theta: np.ndarray) -> float:
            bound = bind_qaoa_params(tqc_opt, g_vec, b_vec, theta)
            if in_loop_shots is None:
                res = opt_sim.run(bound).result()
                sv = Statevector(res.get_statevector(0))
                probs = sv.probabilities_dict()
            else:
                res = opt_sim.run(
                    bound, shots=in_loop_shots, seed_simulator=seed + r_idx
                ).result()
                counts = res.get_counts()
                probs = {k: v / in_loop_shots for k, v in counts.items()}

            exp_e = sum(
                p * evaluate_qubo(decode_bitstring(k), Q, c0)
                for k, p in probs.items()
            )
            history.append(float(exp_e))
            return float(exp_e)

        res = minimize(
            objective,
            theta0,
            method=optimizer_name,
            options={"maxiter": maxiter},
        )
        restart_energies.append(float(res.fun))
        if best_res is None or res.fun < best_res.fun:
            best_res = res
            best_history = history

    # Exact statevector evaluation of the best parameters found
    sv_sim = AerSimulator(method="statevector")
    qc_sv, g_s, b_s = build_qaoa_circuit(inst.n_vars, h, J, reps, mode="statevector")
    tqc_sv = transpile(qc_sv, backend=sv_sim, optimization_level=1, seed_transpiler=seed_transpiler)
    sv_res = sv_sim.run(bind_qaoa_params(tqc_sv, g_s, b_s, best_res.x)).result()
    exact_probs = Statevector(sv_res.get_statevector(0)).probabilities_dict()
    exact_metrics = evaluate_distribution(
        exact_probs, inst, Q, c0, e_min, e_max, opt_x_str
    )

    # Shot-based AerSimulator measurement of the optimized circuit
    bound_meas = bind_qaoa_params(tqc_meas, g_m, b_m, best_res.x)
    meas_res = sample_sim.run(
        bound_meas, shots=final_shots, seed_simulator=seed
    ).result()
    counts = meas_res.get_counts()
    shot_probs = {k: v / final_shots for k, v in counts.items()}
    shot_metrics = evaluate_distribution(
        shot_probs, inst, Q, c0, e_min, e_max, opt_x_str
    )

    elapsed = time.perf_counter() - t0
    return {
        "reps": reps,
        "optimizer": optimizer_name,
        "init_strategy": init_strategy,
        "n_restarts": n_restarts,
        "in_loop_shots": in_loop_shots,
        "final_shots": final_shots,
        "runtime_sec": round(elapsed, 3),
        "circuit_metrics": inspect_circuit_metrics(inst.n_vars, h, J, reps),
        "optimal_gammas": [float(v) for v in best_res.x[:reps]],
        "optimal_betas": [float(v) for v in best_res.x[reps:]],
        "best_nfev": int(best_res.nfev),
        "restart_energies": restart_energies,
        "convergence_history": best_history,
        "exact_eval": exact_metrics,
        "shot_eval": shot_metrics,
        "shot_counts": dict(counts),  # integration: full measured distribution (Qiskit bitstrings)
    }


def scan_p1_landscape(
    inst: SupplyChainInstance, Q: np.ndarray, c0: float, grid_size: int = 33
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, J, _, _ = qubo_to_ising(Q, c0)
    sim = AerSimulator(method="statevector")
    qc, g_vec, b_vec = build_qaoa_circuit(inst.n_vars, h, J, reps=1, mode="statevector")
    tqc = transpile(qc, backend=sim, optimization_level=1)

    # Precompute energy lookup table indexed by Qiskit basis index 0..255
    e_vec = np.array([
        evaluate_qubo(decode_bitstring(format(idx, f"0{inst.n_vars}b")), Q, c0)
        for idx in range(1 << inst.n_vars)
    ])

    gammas = np.linspace(0.0, np.pi, grid_size)
    betas = np.linspace(-0.5 * np.pi, 0.5 * np.pi, grid_size)
    Z = np.zeros((grid_size, grid_size), dtype=float)

    for i, b in enumerate(betas):
        for j, g in enumerate(gammas):
            bound = bind_qaoa_params(tqc, g_vec, b_vec, np.array([g, b]))
            sv = Statevector(sim.run(bound).result().get_statevector(0))
            Z[i, j] = float(np.dot(sv.probabilities(), e_vec))

    return gammas, betas, Z


# 3. Plotting Utilities

def save_figures(
    out_dir: Path,
    gammas: np.ndarray,
    betas: np.ndarray,
    Z: np.ndarray,
    depth_runs: List[dict],
    penalty_runs: List[dict],
    opt_runs: List[dict],
    gt_baseline: dict,
) -> None:
    # Fig 1: p=1 Energy Landscape
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        extent=[gammas[0], gammas[-1], betas[0], betas[-1]],
        cmap="viridis",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"Expected QUBO Energy $\langle E(\gamma_0, \beta_0) \rangle$")
    best_p1 = depth_runs[0]
    g_star = best_p1["optimal_gammas"][0] % np.pi
    b_star = ((best_p1["optimal_betas"][0] + 0.5 * np.pi) % np.pi) - 0.5 * np.pi
    ax.scatter([g_star], [b_star], color="red", marker="*", s=140, label="COBYLA optimum")
    ax.set_xlabel(r"$\gamma_0$ (rad)")
    ax.set_ylabel(r"$\beta_0$ (rad)")
    ax.set_title(r"Supply Chain QAOA ($p=1$) Energy Landscape ($P=10$)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_p1_landscape.png", dpi=200)
    plt.close(fig)

    # Fig 2: Convergence & Depth Scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for run in depth_runs:
        ax1.plot(run["convergence_history"], label=f"p={run['reps']}")
    ax1.axhline(gt_baseline["global_min_energy"], ls="--", color="black", label="Optimum (18)")
    ax1.axhline(gt_baseline["random_expected_energy"], ls=":", color="gray", label="Random (50)")
    ax1.set_xlabel("Optimizer Evaluation")
    ax1.set_ylabel(r"Expected Energy $\langle E \rangle$")
    ax1.set_title("COBYLA Convergence by Depth $p$")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ps = [r["reps"] for r in depth_runs]
    p_feas = [100.0 * r["shot_eval"]["feasibility_prob"] for r in depth_runs]
    p_opt = [100.0 * r["shot_eval"]["optimal_prob"] for r in depth_runs]
    ax2.plot(ps, p_feas, "o-", lw=2, label="Feasible Prob (%)")
    ax2.plot(ps, p_opt, "s-", lw=2, label=r"Optimal $x^*$ Prob (%)")
    ax2.axhline(100.0 * gt_baseline["random_feasibility_prob"], ls="--", color="tab:blue", alpha=0.5, label="Random Feas (3.9%)")
    ax2.axhline(100.0 * gt_baseline["random_optimal_prob"], ls=":", color="tab:orange", alpha=0.5, label="Random Opt (0.4%)")
    ax2.set_xticks(ps)
    ax2.set_xlabel("QAOA Depth $p$")
    ax2.set_ylabel("Probability (%) [4096 shots]")
    ax2.set_title("Solution Concentration vs. Depth $p$")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_depth_and_convergence.png", dpi=200)
    plt.close(fig)

    # Fig 3: Top Measured Bitstrings at Best Depth
    best_depth_run = min(depth_runs, key=lambda r: r["exact_eval"]["expected_energy"])
    top_states = best_depth_run["shot_eval"]["top_10_states"]
    labels = [f"{s['x_str']}\n(E={s['energy']:.0f})" for s in top_states]
    probs_pct = [100.0 * s["prob"] for s in top_states]
    colors = []
    for s in top_states:
        if s["x_str"] == gt_baseline["feasible_optimum"]["x_str"]:
            colors.append("#2ca02c")   # Green: optimal feasible
        elif s["feasible"]:
            colors.append("#1f77b4")   # Blue: suboptimal feasible
        else:
            colors.append("#d62728")   # Red: infeasible

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(range(len(top_states)), probs_pct, color=colors)
    ax.set_xticks(range(len(top_states)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Measured Probability (%)")
    ax.set_title(
        f"Top 10 Measured Bitstrings at p={best_depth_run['reps']} "
        f"(AerSimulator, 4096 shots) | Green=Optimum, Blue=Feasible, Red=Infeasible"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_bitstring_distribution.png", dpi=200)
    plt.close(fig)

    # Fig 4: Penalty & Optimizer/Init Ablations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    p_labels = [f"P={r['penalty']}" for r in penalty_runs]
    p_feas_vals = [100.0 * r["run"]["shot_eval"]["feasibility_prob"] for r in penalty_runs]
    p_opt_vals = [100.0 * r["run"]["shot_eval"]["optimal_prob"] for r in penalty_runs]
    x_pos = np.arange(len(p_labels))
    ax1.bar(x_pos - 0.18, p_feas_vals, width=0.35, label="Feasible (%)")
    ax1.bar(x_pos + 0.18, p_opt_vals, width=0.35, label="Optimal (%)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(p_labels)
    ax1.set_ylabel("Probability (%)")
    ax1.set_title("Penalty Scaling Sensitivity (p=2)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    o_labels = [r["label"] for r in opt_runs]
    o_opt_vals = [100.0 * r["run"]["shot_eval"]["optimal_prob"] for r in opt_runs]
    o_feas_vals = [100.0 * r["run"]["shot_eval"]["feasibility_prob"] for r in opt_runs]
    x_pos2 = np.arange(len(o_labels))
    ax2.bar(x_pos2 - 0.18, o_feas_vals, width=0.35, label="Feasible (%)")
    ax2.bar(x_pos2 + 0.18, o_opt_vals, width=0.35, label="Optimal (%)")
    ax2.set_xticks(x_pos2)
    ax2.set_xticklabels(o_labels, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Probability (%)")
    ax2.set_title("Initialization & Optimizer Comparison (p=2)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_ablation_penalty_and_optimizer.png", dpi=200)
    plt.close(fig)


# 4. Main Experiment Pipeline

def main() -> None:
    out_dir = Path("results/supply_chain/study")  # integration: was outputs/
    out_dir.mkdir(parents=True, exist_ok=True)

    inst = DEFAULT_INSTANCE
    Q, c0 = build_qubo_matrix(inst, penalty_demand=10.0, penalty_act=10.0)
    verify_encoding(inst, Q, c0)

    h, J, offset, _ = qubo_to_ising(Q, c0)
    gt = enumerate_qubo_ground_truth(inst, Q, c0)

    print("=== Supply Chain QUBO Verification ===")
    print(f"Variables ({inst.n_vars}): {inst.var_names}")
    print(f"Feasible states: {gt['num_feasible']}/{gt['total_states']} "
          f"({100*gt['random_feasibility_prob']:.2f}%)")
    print(f"Unique optimum: {gt['feasible_optimum']['x_str']} "
          f"(cost={gt['feasible_optimum']['cost']:.1f}, E={gt['feasible_optimum']['energy']:.1f})")
    print(f"2nd best feasible: {gt['second_best_feasible']['x_str']} "
          f"(E={gt['second_best_feasible']['energy']:.1f})")
    print(f"Lowest infeasible: {gt['lowest_infeasible']['x_str']} "
          f"(E={gt['lowest_infeasible']['energy']:.1f})")
    print(f"Ising offset: {offset:.1f}, h={np.round(h, 2).tolist()}")

    # 1. Depth sweep p = 1..4
    depth_runs = []
    print("\n=== Depth Sweep (p=1..4, COBYLA, hybrid init, 6 restarts) ===")
    for p in (1, 2, 3, 4):
        run = run_qaoa(
            inst, Q, c0, reps=p, optimizer_name="COBYLA", init_strategy="hybrid",
            n_restarts=6, maxiter=250 + 50 * p, in_loop_shots=None, final_shots=4096, seed=42
        )
        depth_runs.append(run)
        se = run["shot_eval"]
        cm = run["circuit_metrics"]
        print(
            f"p={p} | CX={cm['cx_count']:2d}, depth={cm['basis_cx_depth']:2d} | "
            f"<E>={se['expected_energy']:6.2f} | ratio={se['approx_ratio']:.3f} | "
            f"P(feas)={100*se['feasibility_prob']:5.2f}% | "
            f"P(opt)={100*se['optimal_prob']:5.2f}% | "
            f"mode={se['most_probable_state']['x_str']} (E={se['most_probable_state']['energy']:.0f})"
        )

    # 2. p=1 Landscape
    gammas, betas, Z = scan_p1_landscape(inst, Q, c0, grid_size=33)

    # 3. Penalty sensitivity ablation (p=2)
    penalty_runs = []
    print("\n=== Penalty Sensitivity Ablation (p=2) ===")
    for pen in (4.0, 10.0, 40.0):
        Qp, c0p = build_qubo_matrix(inst, penalty_demand=pen, penalty_act=pen)
        gt_p = enumerate_qubo_ground_truth(inst, Qp, c0p)
        run_p = run_qaoa(
            inst, Qp, c0p, reps=2, optimizer_name="COBYLA", init_strategy="hybrid",
            n_restarts=6, maxiter=300, in_loop_shots=None, final_shots=4096, seed=42
        )
        penalty_runs.append({
            "penalty": pen,
            "ground_truth_valid": gt_p["penalty_valid"],
            "global_min_x": gt_p["global_min_state"]["x_str"],
            "global_min_E": gt_p["global_min_state"]["energy"],
            "run": run_p,
        })
        se = run_p["shot_eval"]
        print(
            f"P={pen:4.1f} | QUBO GS valid={gt_p['penalty_valid']} ({gt_p['global_min_state']['x_str']}) | "
            f"P(feas)={100*se['feasibility_prob']:5.2f}% | P(opt)={100*se['optimal_prob']:5.2f}%"
        )

    # 4. Initialization & Optimizer ablation (p=2)
    opt_configs = [
        ("COBYLA + Hybrid", "COBYLA", "hybrid", None),
        ("COBYLA + Random", "COBYLA", "random", None),
        ("Powell + Hybrid", "Powell", "hybrid", None),
        ("Noisy COBYLA (1024 shots)", "COBYLA", "hybrid", 1024),
    ]
    opt_runs = []
    print("\n=== Initialization & Optimizer Ablation (p=2) ===")
    for label, opt_name, init_strat, loop_shots in opt_configs:
        run_o = run_qaoa(
            inst, Q, c0, reps=2, optimizer_name=opt_name, init_strategy=init_strat,
            n_restarts=6, maxiter=250, in_loop_shots=loop_shots, final_shots=4096, seed=42
        )
        opt_runs.append({"label": label, "run": run_o})
        se = run_o["shot_eval"]
        print(
            f"{label:26s} | <E>={se['expected_energy']:6.2f} | "
            f"P(feas)={100*se['feasibility_prob']:5.2f}% | "
            f"P(opt)={100*se['optimal_prob']:5.2f}%"
        )

    save_figures(out_dir, gammas, betas, Z, depth_runs, penalty_runs, opt_runs, gt)

    # Export standardized JSON artifact
    best_run = min(depth_runs, key=lambda r: r["exact_eval"]["expected_energy"])
    export_payload = {
        "metadata": {
            "domain": "supply_chain",
            "owner": "Onni K.",
            "problem_name": "Warehouse and Route Selection (2 Warehouses, 3 Customers)",
            "backend": "qiskit_aer.AerSimulator",
            "num_variables": inst.n_vars,
            "num_qubits": inst.n_vars,
            "variable_order": list(inst.var_names),
            "bitstring_convention": "x_str ordered [w1,w2,r11,r12,r13,r21,r22,r23]; reversed from Qiskit q7..q0",
            "seed": 42,
            "final_shots": 4096,
        },
        "qubo": {
            "penalty_demand": 10.0,
            "penalty_activation": 10.0,
            "constant_c0": c0,
            "Q_upper": Q.tolist(),
            "ising_offset": offset,
            "ising_h": h.tolist(),
            "ising_J": {f"{i},{j}": val for (i, j), val in sorted(J.items())},
        },
        "ground_truth_validation": gt,
        "depth_sweep": depth_runs,
        "ablation_penalty": penalty_runs,
        "ablation_optimizer_and_init": opt_runs,
        "best_solution": {
            "reps": best_run["reps"],
            "expected_energy": best_run["shot_eval"]["expected_energy"],
            "approx_ratio": best_run["shot_eval"]["approx_ratio"],
            "feasibility_prob": best_run["shot_eval"]["feasibility_prob"],
            "optimal_prob": best_run["shot_eval"]["optimal_prob"],
            "best_feasible_sampled": best_run["shot_eval"]["best_feasible_sampled"],
            "most_probable_state": best_run["shot_eval"]["most_probable_state"],
        },
    }

    json_path = out_dir / "supply_chain_results.json"
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(export_payload, fp, indent=2)

    print(f"\nSaved figures and JSON report to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()