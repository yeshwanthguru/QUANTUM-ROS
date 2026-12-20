"""Qubit and planner performance metrics.

All costs are minimised. Approximation ratio is optimum / cost, so 1.0 is optimal.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

from quantum_ros.problem import Assignment, Instance, total_cost

TOL = 1e-9


def approximation_ratio(cost: float, optimum_cost: float) -> float:
    if cost <= TOL:
        return 1.0 if optimum_cost <= TOL else 0.0
    return min(1.0, optimum_cost / cost)


def p_optimal(instance: Instance, samples: Sequence[Assignment], optimum_cost: float) -> float:
    """Fraction of valid samples that reach the optimum (the paper's best-of-shots quantity)."""
    if not samples:
        return 0.0
    hits = sum(1 for a in samples if total_cost(instance, a) <= optimum_cost + TOL)
    return hits / len(samples)


@dataclass(frozen=True)
class RunMetrics:
    plan_source: str
    plan_cost: float
    greedy_cost: float
    optimum_cost: Optional[float]
    approx_ratio: Optional[float]
    gain_over_greedy: float  # (greedy - plan) / greedy, positive when the plan is better
    valid_fraction: Optional[float]
    p_optimal: Optional[float]


def summarise(instance: Instance, plan: Assignment, plan_source: str, greedy_plan: Assignment,
              optimum_plan: Optional[Assignment], samples: Sequence[Assignment] = (),
              valid_fraction: Optional[float] = None) -> RunMetrics:
    plan_cost = total_cost(instance, plan)
    greedy_cost = total_cost(instance, greedy_plan)
    opt_cost = total_cost(instance, optimum_plan) if optimum_plan is not None else None
    ratio = approximation_ratio(plan_cost, opt_cost) if opt_cost is not None else None
    gain = (greedy_cost - plan_cost) / greedy_cost if greedy_cost > TOL else 0.0
    po = p_optimal(instance, samples, opt_cost) if (samples and opt_cost is not None) else None
    return RunMetrics(
        plan_source=plan_source,
        plan_cost=plan_cost,
        greedy_cost=greedy_cost,
        optimum_cost=opt_cost,
        approx_ratio=ratio,
        gain_over_greedy=gain,
        valid_fraction=valid_fraction,
        p_optimal=po,
    )
