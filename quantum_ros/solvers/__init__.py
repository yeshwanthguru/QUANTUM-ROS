"""Solver registry: any algorithm that maps a waypoint instance to a plan can be plugged in.

A solver has a `name` and a `solve(instance, seed)` method that returns an assignment, or None
when it has no plan. Register it with `@register`, then select it by name, for example with
the node parameter `fallback_solver`. See docs/writing_a_solver.md.
"""

from typing import Callable, Dict, Optional, Protocol

from quantum_ros.problem import Assignment, Instance


class Solver(Protocol):
    name: str

    def solve(self, instance: Instance, seed: int = 0) -> Optional[Assignment]:
        ...


_REGISTRY: Dict[str, Callable[..., Solver]] = {}


def register(factory: Callable[..., Solver]) -> Callable[..., Solver]:
    """Class decorator. The class's `name` attribute is the registry key."""
    name = factory.name  # type: ignore[attr-defined]
    if name in _REGISTRY:
        raise ValueError(f"solver {name!r} is already registered")
    _REGISTRY[name] = factory
    return factory


def get_solver(name: str, **kwargs) -> Solver:
    if name not in _REGISTRY:
        raise ValueError(f"unknown solver {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available() -> list:
    return sorted(_REGISTRY)


from quantum_ros.solvers import classical  # noqa: E402,F401  (registers the built-in classical solvers)
from quantum_ros.solvers import quantum  # noqa: E402,F401  (registers the QAOA solver)

from quantum_ros.solvers import assignment, annealing  # noqa: E402,F401  (register)
