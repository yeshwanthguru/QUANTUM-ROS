"""Permutation-subspace QAOA: the state never leaves the set of valid assignments.

For a square instance (one robot per waypoint) the valid assignments are exactly the n! permutations.

Mixer: M = sum over robot pairs (i < j) of the operator that swaps the waypoints of robots i and j.
A swap maps a permutation to a permutation, so M never moves weight onto invalid assignments.
Row and column constraints therefore hold exactly, not as penalties.

Initial state: uniform superposition over all n! permutations.

Layer:  |psi> <- exp(-i beta M) exp(-i gamma C) |psi>,  C = total assignment cost (no penalty).

This is a classical simulation on the n!-dimensional valid subspace. It tests whether a
feasibility-preserving mixer helps, independently of circuit synthesis. It is not a circuit: a
gate-level mixer for these swaps still has to be built and costed before any hardware run.
"""

import itertools
import time
from functools import lru_cache
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from quantum_ros.problem import Instance, total_cost


@dataclass(frozen=True)
class PermResult:
    samples: Tuple[Tuple[int, ...], ...]
    shots: int
    valid_fraction: float
    num_states: int
    layers: int
    evaluations: int
    compute_s: float
    params: Tuple[float, ...]
    best_expectation: float
    p_optimal: float  # exact single-shot probability of sampling an optimal permutation


def permutation_basis(n: int):
    perms = list(itertools.permutations(range(n)))
    index = {p: k for k, p in enumerate(perms)}
    return perms, index


def swap_mixer(n: int) -> np.ndarray:
    """Real symmetric M: sum of the robot-swap operators over all pairs, on the permutation basis."""
    perms, index = permutation_basis(n)
    d = len(perms)
    M = np.zeros((d, d))
    for k, p in enumerate(perms):
        for i in range(n):
            for j in range(i + 1, n):
                q = list(p)
                q[i], q[j] = q[j], q[i]
                M[index[tuple(q)], k] += 1.0
    return M


@lru_cache(maxsize=None)
def _mixer_eig(n: int):
    """Eigendecomposition of the swap mixer. It depends only on n, so it is computed once per size."""
    return eigh(swap_mixer(n))


def _evolve(theta, layers, costs, V, w):
    d = costs.size
    psi = np.full(d, 1.0 / np.sqrt(d), dtype=complex)
    for layer in range(layers):
        gamma, beta = theta[layer], theta[layers + layer]
        psi = psi * np.exp(-1j * gamma * costs)
        psi = V @ (np.exp(-1j * beta * w) * (V.T @ psi))
    return psi


def solve_perm_qaoa(instance: Instance, layers: int = 1, shots: int = 256, maxiter: int = 60,
                    seed: int = 0) -> PermResult:
    start = time.perf_counter()
    n = instance.size
    perms, _ = permutation_basis(n)
    costs = np.array([total_cost(instance, p) for p in perms])
    w, V = _mixer_eig(n)

    evals = {"n": 0}

    def objective(theta):
        evals["n"] += 1
        psi = _evolve(theta, layers, costs, V, w)
        return float(np.abs(psi) ** 2 @ costs)

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, np.pi, size=2 * layers)
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    theta = tuple(float(t) for t in res.x)

    probs = np.abs(_evolve(theta, layers, costs, V, w)) ** 2
    probs = probs / probs.sum()
    p_opt = float(probs[costs <= costs.min() + 1e-9].sum())
    draws = rng.choice(costs.size, size=shots, p=probs)
    idx, counts = np.unique(draws, return_counts=True)
    order = np.argsort(costs[idx], kind="stable")

    samples = []
    for k in order:
        samples.extend([perms[idx[k]]] * int(counts[k]))

    return PermResult(
        samples=tuple(samples),
        shots=shots,
        valid_fraction=1.0,
        num_states=costs.size,
        layers=layers,
        evaluations=evals["n"],
        compute_s=time.perf_counter() - start,
        params=theta,
        best_expectation=float(res.fun),
        p_optimal=p_opt,
    )


def random_feasible_best(instance: Instance, shots: int = 256, seed: int = 0) -> Tuple[Tuple[int, ...], float]:
    """Control: best of `shots` uniformly random permutations, with the same classical cost check."""
    n = instance.size
    perms, _ = permutation_basis(n)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(perms), size=shots, replace=True)
    best = min((perms[k] for k in picks), key=lambda p: total_cost(instance, p))
    costs = np.array([total_cost(instance, p) for p in perms])
    return best, float(np.mean(costs <= costs.min() + 1e-9))
