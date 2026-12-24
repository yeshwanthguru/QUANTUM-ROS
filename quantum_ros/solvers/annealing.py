"""QUBO solvers that need no quantum hardware: simulated bifurcation and Grover adaptive search.

Both work on the same QUBO as QAOA (quantum_ros.qubo.build_qubo), so they can be compared
directly on the same instances.

- SBSolver: ballistic simulated bifurcation (Goto et al.). A classical, quantum-inspired
  dynamical solver. Several restarts; the best valid rounded sample is returned.
- GASSolver: Grover adaptive search (Dürr and Høyer threshold search). The Grover amplitudes
  are computed exactly in closed form over all 2^(n*n) bitstrings. This is a simulation of the
  algorithm, not a circuit, and it is only practical up to about 4 robots (16 qubits).
"""

import math
from typing import Optional

import numpy as np

from quantum_ros.problem import Assignment, Instance, total_cost
from quantum_ros.qubo import build_qubo, decode
from quantum_ros.solvers import register


def _energies(qubo, bits: np.ndarray) -> np.ndarray:
    """f(x) for every row of `bits` (shape [N, num_qubits]), vectorised."""
    f = np.full(bits.shape[0], qubo.constant, dtype=float)
    for q, a in qubo.linear.items():
        f += a * bits[:, q]
    for (q, p), b in qubo.quadratic.items():
        f += b * bits[:, q] * bits[:, p]
    return f


@register
class SBSolver:
    """Ballistic simulated bifurcation on the QUBO (classical, quantum-inspired)."""

    name = "sb"

    def __init__(self, steps: int = 1000, restarts: int = 8, dt: float = 0.5, a0: float = 1.0):
        self.steps = steps
        self.restarts = restarts
        self.dt = dt
        self.a0 = a0

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        qubo = build_qubo(instance)
        nq = qubo.num_qubits
        # Symmetric matrix A with f(x) = x^T A x + const for binary x.
        A = np.zeros((nq, nq))
        for q, a in qubo.linear.items():
            A[q, q] = a
        for (q, p), b in qubo.quadratic.items():
            A[q, p] = A[p, q] = b / 2.0
        # Continuous relaxation x in [-1, 1] with binary x = (s + 1) / 2.
        # grad g(x) = (1/2) A (x + 1), and bifurcation pushes x towards +-1.
        scale = np.sqrt(nq) * max(np.sqrt(np.mean(A * A)), 1e-12)
        c0 = 0.5 / scale
        rng = np.random.default_rng(seed)
        best, best_cost = None, math.inf
        for _ in range(self.restarts):
            x = 0.02 * rng.standard_normal(nq)
            y = np.zeros(nq)
            for t in range(self.steps):
                p = self.a0 * t / max(1, self.steps - 1)
                grad = 0.5 * A @ (x + 1.0)
                y += self.dt * (-(self.a0 - p) * x - c0 * grad)
                x += self.dt * self.a0 * y
                hit = np.abs(x) > 1.0
                x[hit] = np.sign(x[hit])
                y[hit] = 0.0
            bits = ((np.sign(x) + 1) // 2).astype(int).tolist()
            assignment = decode(bits, instance.size)
            if assignment is not None:
                cost = total_cost(instance, assignment)
                if cost < best_cost:
                    best, best_cost = assignment, cost
        return best


@register
class GASSolver:
    """Grover adaptive search: Dürr-Høyer threshold search over all bitstrings of the QUBO."""

    name = "gas"

    def __init__(self, lam: float = 6.0 / 5.0):
        self.lam = lam  # growth factor of the Grover iteration bound (Dürr and Høyer)

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        qubo = build_qubo(instance)
        nq = qubo.num_qubits
        if nq > 16:
            raise ValueError("GAS is a state-vector simulation: use at most 16 qubits (4 robots)")
        N = 2 ** nq
        idx = np.arange(N)
        bits = ((idx[:, None] >> np.arange(nq)) & 1).astype(float)
        f = _energies(qubo, bits)

        rng = np.random.default_rng(seed)
        best_idx = int(rng.integers(N))
        threshold = f[best_idx]
        budget = 22.5 * math.sqrt(N)  # total Grover iterations, as in Dürr and Høyer
        spent, bound = 0.0, 1.0
        while spent < budget:
            marked = np.flatnonzero(f < threshold - 1e-12)
            if marked.size == 0:
                break  # no state below the threshold: the current one is optimal
            k = int(rng.integers(0, max(1, int(math.ceil(bound)))))
            spent += k + 1
            theta = math.asin(math.sqrt(marked.size / N))
            p_success = math.sin((2 * k + 1) * theta) ** 2
            if rng.random() < p_success:
                best_idx = int(marked[rng.integers(marked.size)])
                threshold = f[best_idx]
                bound = 1.0
            else:
                bound = min(bound * self.lam, math.sqrt(N))

        bits_best = [int(b) for b in ((best_idx >> np.arange(nq)) & 1)]
        return decode(bits_best, instance.size)
