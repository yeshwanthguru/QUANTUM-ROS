"""Classical solvers: the greedy fallback, an exact reference, and two heuristics."""

import math
import random
from typing import Optional

from quantum_ros.problem import Assignment, Instance, greedy, optimum, total_cost
from quantum_ros.solvers import register


@register
class GreedySolver:
    name = "greedy"

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        return greedy(instance)


@register
class ExactSolver:
    """Brute force over permutations. Reference only: use it up to about 8 robots."""

    name = "exact"

    def __init__(self, max_size: int = 8):
        self.max_size = max_size

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        return optimum(instance, max_size=self.max_size)


@register
class AnnealSolver:
    """Simulated annealing over permutations, moves are swaps of two robots' waypoints."""

    name = "anneal"

    def __init__(self, steps: int = 2000, t0: float = 1.0, t1: float = 0.01):
        self.steps = steps
        self.t0 = t0
        self.t1 = t1

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        rng = random.Random(seed)
        n = instance.size
        cur = list(range(n))
        rng.shuffle(cur)
        cur_cost = total_cost(instance, tuple(cur))
        best, best_cost = tuple(cur), cur_cost
        for k in range(self.steps):
            temp = self.t0 * (self.t1 / self.t0) ** (k / max(1, self.steps - 1))
            i, j = rng.sample(range(n), 2)
            cur[i], cur[j] = cur[j], cur[i]
            new_cost = total_cost(instance, tuple(cur))
            if new_cost <= cur_cost or rng.random() < math.exp(-(new_cost - cur_cost) / temp):
                cur_cost = new_cost
                if cur_cost < best_cost:
                    best, best_cost = tuple(cur), cur_cost
            else:
                cur[i], cur[j] = cur[j], cur[i]
        return best


@register
class RandomBestSolver:
    """Best of k uniformly random permutations. The control that any method must beat."""

    name = "random_best"

    def __init__(self, samples: int = 256):
        self.samples = samples

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        rng = random.Random(seed)
        n = instance.size
        best, best_cost = None, math.inf
        for _ in range(self.samples):
            perm = list(range(n))
            rng.shuffle(perm)
            c = total_cost(instance, tuple(perm))
            if c < best_cost:
                best, best_cost = tuple(perm), c
        return best
