"""Robot scenario: three robots, three waypoints, planner on a simulated 20 Hz clock.

Robots and waypoints are points in the plane, and the cost of robot i serving waypoint j is
their distance. Each check below is an invariant the architecture must keep:

  1. every plan the robots act on is a valid one-to-one assignment
  2. the plan's cost is never worse than the greedy fallback's
  3. a fast backend gets its quantum plan applied, and it matches the optimum
  4. a backend slower than its deadline never gets applied: the robots keep greedy
"""

import math
import random

import pytest

from quantum_ros.backends.simulator import SimulatedBackend
from quantum_ros.gate import Queue
from quantum_ros.planner import AsyncPlanner
from quantum_ros.problem import Instance, greedy, is_valid, optimum, total_cost

TICK_S = 0.05  # 20 Hz control loop
BATCH_S = 1.0  # one batch of robot motion
REQUESTS_EVERY_S = 1.0


def _scenario_instances(seed: int, count: int):
    """Random robot and waypoint positions, cost = distance robot to waypoint."""
    rng = random.Random(seed)
    for _ in range(count):
        robots = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(3)]
        waypoints = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(3)]
        costs = tuple(tuple(math.dist(r, w) for w in waypoints) for r in robots)
        yield Instance(costs)


def _run(backend, instances, duration_s: float = 6.0):
    """Drive the planner on a simulated clock. Yields (time, plan, instance) at each tick."""
    planner = AsyncPlanner(backend, batch_duration_s=BATCH_S, queue=Queue.PARALLEL)
    instances = list(instances)
    t = 0.0
    next_request = 0.0
    k = 0
    while t <= duration_s:
        if t + 1e-9 >= next_request and k < len(instances):
            planner.request(instances[k], now=t)
            current = instances[k]
            k += 1
            next_request += REQUESTS_EVERY_S
        else:
            current = instances[max(0, k - 1)]
        plan = planner.tick(now=t)
        yield t, plan, current
        t += TICK_S
    yield from ()  # keep the generator shape stable


def test_every_plan_is_valid_and_never_worse_than_greedy():
    instances = list(_scenario_instances(seed=1, count=5))
    backend = SimulatedBackend(latency_s=0.3, shots=128, seed=1)
    seen = 0
    for _, plan, inst in _run(backend, instances):
        assert is_valid(inst, plan.assignment)
        assert plan.cost <= total_cost(inst, greedy(inst)) + 1e-9
        seen += 1
    assert seen > 100  # the loop really ran at 20 Hz for the whole scenario


def test_fast_backend_applies_quantum_plan_at_the_optimum():
    instances = list(_scenario_instances(seed=2, count=4))
    backend = SimulatedBackend(latency_s=0.3, shots=128, seed=2)
    applied_quantum = 0
    for t, plan, inst in _run(backend, instances):
        if plan.source == "quantum":
            applied_quantum += 1
            best = optimum(inst)
            assert best is not None
            assert plan.cost == pytest.approx(total_cost(inst, best), abs=1e-9)
    assert applied_quantum > 0  # the quantum plan was used, not only the fallback


def test_slow_backend_never_applies_a_late_plan():
    instances = list(_scenario_instances(seed=3, count=3))
    # Latency beyond the batch deadline: every result arrives too late to be applied.
    backend = SimulatedBackend(latency_s=5.0, shots=128, seed=3)
    for _, plan, inst in _run(backend, instances):
        assert plan.source == "greedy"


def test_late_results_still_teach_the_planner_the_latency():
    # A backend slower than the 1 s cold-start deadline: every result is late, but each one
    # must still be measured, or the planner never learns the latency and never recovers.
    from quantum_ros.planner import Plan  # noqa: F401  (import check)

    instances = list(_scenario_instances(seed=4, count=3))
    backend = SimulatedBackend(latency_s=5.0, shots=64, seed=4)
    planner = AsyncPlanner(backend, batch_duration_s=BATCH_S, queue=Queue.PARALLEL)
    t = 0.0
    for k, inst in enumerate(instances):
        planner.request(inst, now=t)
        for _ in range(int(REQUESTS_EVERY_S / TICK_S)):
            t += TICK_S
            planner.tick(now=t)
    t += 6.0  # let the last job finish
    planner.tick(now=t)
    assert len(planner.monitor.samples) >= 2
    assert all(abs(x - 5.0) < 0.3 for x in planner.monitor.samples)


def test_results_log_says_why_a_result_was_not_applied():
    instances = list(_scenario_instances(seed=4, count=2))
    backend = SimulatedBackend(latency_s=5.0, shots=64, seed=4)
    planner = AsyncPlanner(backend, batch_duration_s=BATCH_S, queue=Queue.PARALLEL)
    t = 0.0
    planner.request(instances[0], now=t)
    while t < 12.0:
        t += TICK_S
        planner.tick(now=t)
    assert planner.results_log, "a returned result must be logged"
    entry = planner.results_log[0]
    assert entry["outcome"].startswith("late")
    assert entry["returned_at"] - entry["submitted_at"] > 4.0
