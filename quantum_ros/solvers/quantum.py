"""QAOA variants as solvers. Each returns the lowest-cost valid sample of a seeded local run.

No hardware and no QPU quota. Standard QAOA, the XY-mixer variant and the permutation-subspace
variant are registered as "qaoa", "qaoa_xy" and "qaoa_perm".
"""

from typing import Optional

from quantum_ros.problem import Assignment, Instance, is_valid, total_cost
from quantum_ros.qaoa import solve_qaoa
from quantum_ros.qaoa_perm import solve_perm_qaoa
from quantum_ros.qaoa_xy import solve_xy_qaoa
from quantum_ros.solvers import register


def _best_valid(instance: Instance, samples) -> Optional[Assignment]:
    valid = [s for s in samples if is_valid(instance, s)]
    return min(valid, key=lambda s: total_cost(instance, s)) if valid else None


@register
class QAOASolver:
    name = "qaoa"

    def __init__(self, reps: int = 1, shots: int = 128, maxiter: int = 40, noisy: bool = False):
        self.reps = reps
        self.shots = shots
        self.maxiter = maxiter
        self.noisy = noisy

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        res = solve_qaoa(instance, reps=self.reps, shots=self.shots, noisy=self.noisy,
                         maxiter=self.maxiter, seed=seed)
        return _best_valid(instance, res.samples)


@register
class XYQAOASolver:
    name = "qaoa_xy"

    def __init__(self, reps: int = 1, shots: int = 128, maxiter: int = 40):
        self.reps = reps
        self.shots = shots
        self.maxiter = maxiter

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        res = solve_xy_qaoa(instance, reps=self.reps, shots=self.shots, maxiter=self.maxiter,
                            seed=seed)
        return _best_valid(instance, res.samples)


@register
class PermQAOASolver:
    name = "qaoa_perm"

    def __init__(self, layers: int = 1, shots: int = 256, maxiter: int = 60):
        self.layers = layers
        self.shots = shots
        self.maxiter = maxiter

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        res = solve_perm_qaoa(instance, layers=self.layers, shots=self.shots,
                              maxiter=self.maxiter, seed=seed)
        return _best_valid(instance, res.samples)
