"""QAOA solver for waypoint assignment, runnable on an ideal or IBM-noise-calibrated Aer simulator.

Ideal runs use exact statevector expectations. Noisy runs use shot counts from an
AerSimulator built from an IBM fake backend (FakeKingston, 156-qubit Heron r2), so
the optimiser sees the same kind of noise a real device adds.
"""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from quantum_ros.problem import Assignment, Instance, total_cost
from quantum_ros.qubo import QUBO, bits_from_bitstring, build_qubo, decode, to_ising


@dataclass(frozen=True)
class QAOAResult:
    samples: Tuple[Assignment, ...]  # valid assignments only, lowest cost first
    shots: int
    valid_fraction: float
    num_qubits: int
    depth: int
    noisy: bool
    evaluations: int
    compute_s: float  # wall-clock time of the classical simulation, not QPU time
    params: Tuple[float, ...]
    best_expectation: float


class _Executor:
    def __init__(self, noisy: bool, seed: int = 0):
        self.noisy = noisy
        self._seed = seed  # fixes the sampler, so a solve with the same seed gives the same plan
        if noisy:
            from qiskit_ibm_runtime.fake_provider import FakeKingston

            self._fake = FakeKingston()
            self._sim = AerSimulator.from_backend(self._fake)
            self._pm = generate_preset_pass_manager(optimization_level=1, backend=self._fake)
        else:
            self._sim = AerSimulator()

    def prepare(self, circuit):
        if self.noisy:
            return self._pm.run(circuit)
        return transpile(circuit, self._sim, optimization_level=1)

    def counts(self, isa_circuit, shots: int) -> dict:
        return self._sim.run(isa_circuit, shots=shots, seed_simulator=self._seed).result().get_counts()


def _expectation_exact(ansatz, params, qubo: QUBO) -> float:
    bound = ansatz.assign_parameters(params)
    probs = Statevector(bound).probabilities_dict()
    total = 0.0
    for bitstring, p in probs.items():
        bits = bits_from_bitstring(bitstring, qubo.num_qubits)
        total += p * qubo.energy(bits)
    return total


def solve_qaoa(instance: Instance, reps: int = 2, shots: int = 128, noisy: bool = False,
               maxiter: int = 60, seed: int = 0, penalty: Optional[float] = None,
               opt_shots: int = 512) -> QAOAResult:
    start = time.perf_counter()
    qubo = build_qubo(instance, penalty=penalty)
    cost_op = to_ising(qubo)
    # Decompose once, so each optimiser step only rebinds angles instead of re-expanding Pauli gates.
    ansatz = QAOAAnsatz(cost_operator=cost_op, reps=reps).decompose(reps=3)
    executor = _Executor(noisy, seed)
    params_order = list(ansatz.parameters)
    # Shot-based objective needs a measured circuit; the exact objective uses the bare ansatz.
    isa_opt = executor.prepare(ansatz.measure_all(inplace=False)) if noisy else None

    evals = {"n": 0}

    def objective(theta):
        evals["n"] += 1
        if not noisy:
            return _expectation_exact(ansatz, theta, qubo)
        mapping = dict(zip(params_order, theta))
        bound = isa_opt.assign_parameters(mapping)
        counts = executor.counts(bound, opt_shots)
        total = sum(c * qubo.energy(bits_from_bitstring(b, qubo.num_qubits)) for b, c in counts.items())
        return total / max(1, sum(counts.values()))

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, np.pi, size=len(params_order))
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    theta = tuple(float(t) for t in res.x)

    measured = ansatz.measure_all(inplace=False)
    isa_measured = executor.prepare(measured)
    bound = isa_measured.assign_parameters(dict(zip(params_order, theta)))
    counts = executor.counts(bound, shots)

    valid = []
    total_shots = sum(counts.values())
    valid_shots = 0
    for bitstring, c in counts.items():
        bits = bits_from_bitstring(bitstring, qubo.num_qubits)
        a = decode(bits, instance.size)
        if a is None:
            continue
        valid_shots += c
        valid.append((total_cost(instance, a), a, c))
    valid.sort(key=lambda t: t[0])
    samples = []
    for _, a, c in valid:
        samples.extend([a] * c)

    depth = isa_measured.depth()
    return QAOAResult(
        samples=tuple(samples),
        shots=total_shots,
        valid_fraction=valid_shots / max(1, total_shots),
        num_qubits=qubo.num_qubits,
        depth=depth,
        noisy=noisy,
        evaluations=evals["n"],
        compute_s=time.perf_counter() - start,
        params=theta,
        best_expectation=float(res.fun),
    )
