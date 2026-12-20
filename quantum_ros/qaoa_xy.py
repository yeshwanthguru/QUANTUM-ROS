"""Feasibility-preserving QAOA: each robot's row stays one-hot throughout the circuit.

Construction (per layer):
  cost layer   exp(-i gamma C), with C the full Ising operator (row and column penalties included)
  mixer layer  XX+YY (XY) gates on every pair inside each robot's row. These conserve the
               number of 1s in the row, so a row that starts one-hot stays one-hot.

Initial state: each row is prepared as a W state (equal superposition of its one-hot
patterns), so the whole circuit starts inside the row-feasible subspace.

Column constraints (one robot per waypoint) are not enforced by the mixer. They stay in the cost
operator as a penalty, so they are only satisfied in the optimum, not guaranteed.
"""

import time
from typing import Optional

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import PauliEvolutionGate, StatePreparation, XXPlusYYGate
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from quantum_ros.problem import Instance, total_cost
from quantum_ros.qaoa import QAOAResult, _Executor
from quantum_ros.qubo import bits_from_bitstring, build_qubo, decode, to_ising


def _w_state_vector(n: int) -> np.ndarray:
    """Local statevector on n qubits: equal superposition of the n one-hot basis states."""
    v = np.zeros(2 ** n, dtype=complex)
    for k in range(n):
        v[1 << k] = 1.0 / np.sqrt(n)
    return v


def build_xy_ansatz(instance: Instance, reps: int, penalty: Optional[float] = None):
    """Return (circuit, cost_operator, gamma_params, beta_params) for the XY-mixer QAOA."""
    n = instance.size
    qubo = build_qubo(instance, penalty=penalty)
    cost_op = to_ising(qubo)
    num_q = qubo.num_qubits

    qc = QuantumCircuit(num_q)
    for r in range(n):
        row = [r * n + w for w in range(n)]
        qc.append(StatePreparation(_w_state_vector(n)), row)

    gammas = ParameterVector("g", reps)
    betas = ParameterVector("b", reps)
    for layer in range(reps):
        qc.append(PauliEvolutionGate(cost_op, time=gammas[layer]), list(range(num_q)))
        for r in range(n):
            row = [r * n + w for w in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    qc.append(XXPlusYYGate(2 * betas[layer]), [row[i], row[j]])
    return qc, cost_op, list(gammas), list(betas)


def energy_vector(qubo) -> np.ndarray:
    """f(x) for every basis index i, where qubit k is bit k of i (Qiskit little-endian)."""
    N = qubo.num_qubits
    idx = np.arange(2 ** N, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(N)) & 1).astype(float)
    e = np.full(2 ** N, qubo.constant, dtype=float)
    for q, a in qubo.linear.items():
        e += a * bits[:, q]
    for (q, p), b in qubo.quadratic.items():
        e += b * bits[:, q] * bits[:, p]
    return e


def _row_feasible(bits, n: int) -> bool:
    for r in range(n):
        if sum(bits[r * n:(r + 1) * n]) != 1:
            return False
    return True


def solve_xy_qaoa(instance: Instance, reps: int = 1, shots: int = 128, noisy: bool = False,
                  maxiter: int = 60, seed: int = 0, penalty: Optional[float] = None,
                  opt_shots: int = 512) -> QAOAResult:
    start = time.perf_counter()
    qubo = build_qubo(instance, penalty=penalty)
    circuit, _, gammas, betas = build_xy_ansatz(instance, reps, penalty=penalty)
    params_order = gammas + betas
    circuit = circuit.decompose(reps=3)

    executor = _Executor(noisy)
    isa_opt = executor.prepare(circuit.measure_all(inplace=False)) if noisy else None

    evals = {"n": 0}
    energies = energy_vector(qubo)

    def objective(theta):
        evals["n"] += 1
        mapping = dict(zip(params_order, theta))
        if not noisy:
            probs = Statevector(circuit.assign_parameters(mapping)).probabilities()
            return float(probs @ energies)
        counts = executor.counts(isa_opt.assign_parameters(mapping), opt_shots)
        total = sum(c * qubo.energy(bits_from_bitstring(b, qubo.num_qubits)) for b, c in counts.items())
        return total / max(1, sum(counts.values()))

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, np.pi, size=len(params_order))
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    theta = tuple(float(t) for t in res.x)

    isa_final = executor.prepare(circuit.measure_all(inplace=False))
    counts = executor.counts(isa_final.assign_parameters(dict(zip(params_order, theta))), shots)

    valid, valid_shots, total_shots = [], 0, 0
    for bitstring, c in counts.items():
        total_shots += c
        bits = bits_from_bitstring(bitstring, qubo.num_qubits)
        a = decode(bits, instance.size)
        if a is not None:
            valid_shots += c
            valid.append((total_cost(instance, a), a, c))
    valid.sort(key=lambda t: t[0])
    samples = []
    for _, a, c in valid:
        samples.extend([a] * c)

    return QAOAResult(
        samples=tuple(samples),
        shots=total_shots,
        valid_fraction=valid_shots / max(1, total_shots),
        num_qubits=qubo.num_qubits,
        depth=isa_final.depth(),
        noisy=noisy,
        evaluations=evals["n"],
        compute_s=time.perf_counter() - start,
        params=theta,
        best_expectation=float(res.fun),
    )


def row_feasibility_of_state(instance: Instance, state: Statevector) -> float:
    """Probability mass on row-feasible basis states. 1.0 means the mixer kept every row one-hot."""
    n = instance.size
    mass = 0.0
    for bitstring, p in state.probabilities_dict().items():
        bits = bits_from_bitstring(bitstring, n * n)
        if _row_feasible(bits, n):
            mass += p
    return mass
