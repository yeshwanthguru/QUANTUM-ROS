"""Multi-robot waypoint assignment: one robot per waypoint, minimise total cost."""

from dataclasses import dataclass
from itertools import permutations
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Instance:
    """costs[r][w] is the cost for robot r to visit waypoint w. Square matrix."""

    costs: Tuple[Tuple[float, ...], ...]

    def __post_init__(self):
        n = len(self.costs)
        if n == 0 or any(len(row) != n for row in self.costs):
            raise ValueError("costs must be a non-empty square matrix")

    @property
    def size(self) -> int:
        return len(self.costs)


Assignment = Tuple[int, ...]  # assignment[r] = waypoint index for robot r


def total_cost(instance: Instance, assignment: Assignment) -> float:
    return sum(instance.costs[r][w] for r, w in enumerate(assignment))


def is_valid(instance: Instance, assignment: Assignment) -> bool:
    return len(assignment) == instance.size and sorted(assignment) == list(range(instance.size))


def greedy(instance: Instance) -> Assignment:
    """Classical fallback: each robot in turn takes its cheapest free waypoint."""
    free = set(range(instance.size))
    result: List[int] = []
    for r in range(instance.size):
        best = min(free, key=lambda w: (instance.costs[r][w], w))
        result.append(best)
        free.remove(best)
    return tuple(result)


def optimum(instance: Instance, max_size: int = 8) -> Optional[Assignment]:
    """Exact optimum by enumeration. Only for small instances used as a baseline."""
    if instance.size > max_size:
        return None
    best: Optional[Tuple[float, Assignment]] = None
    for perm in permutations(range(instance.size)):
        cost = total_cost(instance, perm)
        if best is None or cost < best[0]:
            best = (cost, perm)
    return best[1] if best else None


def cost_of(instance: Instance, assignment: Optional[Sequence[int]]) -> Optional[float]:
    if assignment is None:
        return None
    return total_cost(instance, tuple(assignment))
