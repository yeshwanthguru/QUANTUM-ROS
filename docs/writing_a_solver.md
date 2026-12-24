# Writing a solver

A solver maps a waypoint instance to an assignment: `assignment[r]` is the waypoint for robot `r`.
Solvers plug into the package in two places: as the planner's classical fallback, selected with
the node parameter `fallback_solver`, and in the benchmarks (`examples/bench_solvers.py`).

## The interface

```python
from quantum_ros.problem import Instance, total_cost
from quantum_ros.solvers import register

@register
class MySolver:
    name = "my_solver"                      # the registry key, used by fallback_solver

    def __init__(self, budget: int = 500):  # keyword arguments are tuning knobs
        self.budget = budget

    def solve(self, instance: Instance, seed: int = 0):
        ...                                  # return a tuple of length instance.size, or None
```

Rules:

- **Seeded.** The same `seed` must give the same plan. Use `random.Random(seed)`, or pass the seed
  to every library sampler. The benchmarks depend on this.
- **Valid or None.** Return a permutation of the waypoints, or `None` when there is no plan. The
  benchmark and the planner check validity with `is_valid`, so an invalid plan counts as no plan.
- **No ROS.** The solver lives in `quantum_ros/solvers/`, which imports nothing from ROS.
- **Classical solvers only as the fallback.** The node refuses any name starting with `qaoa`
  as `fallback_solver`, because a slow solve would block the 20 Hz control loop.

## Test it

Add a case to `tests/test_solvers.py`, following `test_classical_solver_returns_valid_plan`:
the solver must return a valid plan on a small instance, and the same plan for the same seed.

## Benchmark it

```bash
PYTHONPATH=. python3 examples/bench_solvers.py --count 300 --robots 3 --solvers my_solver greedy exact random_best
```

Report it against `random_best`, not only against greedy. Random sampling reaches the optimum on
every three-robot instance, so a method that does not beat it shows no advantage.
