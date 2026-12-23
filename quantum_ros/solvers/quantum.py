"""QAOA as a solver: the best valid sample of a seeded local run. No hardware, no QPU quota."""

from typing import Optional

from quantum_ros.problem import Assignment, Instance, is_valid
from quantum_ros.qaoa import solve_qaoa
from quantum_ros.solvers import register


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
        for sample in res.samples:  # best first; keep the first valid one
            if is_valid(instance, sample):
                return sample
        return None
