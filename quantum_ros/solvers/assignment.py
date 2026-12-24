"""Classical assignment solvers for the sum-of-costs objective.

For one waypoint per robot with a sum objective the problem is a linear assignment problem, so
the Hungarian algorithm returns the optimum in polynomial time. It is the reference any quantum
method has to beat. The swap search is a local search that starts from the greedy plan.
"""

from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from quantum_ros.problem import Assignment, Instance, greedy, total_cost
from quantum_ros.solvers import register


@register
class HungarianSolver:
    """Exact optimum of the sum objective (Kuhn-Munkres, via scipy)."""

    name = "hungarian"

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        costs = np.asarray(instance.costs, dtype=float)
        rows, cols = linear_sum_assignment(costs)
        assignment = [0] * instance.size
        for r, w in zip(rows, cols):
            assignment[int(r)] = int(w)
        return tuple(assignment)


@register
class SwapSearchSolver:
    """Best-improvement local search over pairwise swaps of two robots' waypoints.

    Starts from the greedy plan. Every swap of two entries of the permutation is a 2-opt move
    for the assignment, so this stops at a local optimum with respect to that neighbourhood.
    """

    name = "two_opt"

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        cur = list(greedy(instance))
        cur_cost = total_cost(instance, tuple(cur))
        n = instance.size
        improved = True
        while improved:
            improved = False
            best_gain, best_pair = 0.0, None
            for i in range(n):
                for j in range(i + 1, n):
                    cur[i], cur[j] = cur[j], cur[i]
                    gain = cur_cost - total_cost(instance, tuple(cur))
                    cur[i], cur[j] = cur[j], cur[i]
                    if gain > best_gain + 1e-12:
                        best_gain, best_pair = gain, (i, j)
            if best_pair is not None:
                i, j = best_pair
                cur[i], cur[j] = cur[j], cur[i]
                cur_cost -= best_gain
                improved = True
        return tuple(cur)
