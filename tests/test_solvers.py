import pytest

from quantum_ros.problem import Instance, is_valid, optimum, total_cost
from quantum_ros.solvers import available, get_solver


def small_instance():
    costs = ((1.0, 4.0, 3.0), (2.0, 1.0, 5.0), (3.0, 2.0, 1.5))
    return Instance(tuple(tuple(r) for r in costs))


def test_builtin_solvers_registered():
    assert {"greedy", "exact", "anneal", "random_best", "qaoa"} <= set(available())


@pytest.mark.parametrize("name", ["greedy", "exact", "anneal", "random_best"])
def test_classical_solver_returns_valid_plan(name):
    inst = small_instance()
    plan = get_solver(name).solve(inst, seed=1)
    assert plan is not None and is_valid(inst, plan)


def test_exact_is_optimal_and_anneal_reaches_it_on_small_instance():
    inst = small_instance()
    opt = total_cost(inst, optimum(inst))
    assert total_cost(inst, get_solver("exact").solve(inst)) == pytest.approx(opt)
    assert total_cost(inst, get_solver("anneal").solve(inst, seed=3)) == pytest.approx(opt)


def test_solver_is_seeded_and_repeatable():
    inst = small_instance()
    a = get_solver("random_best").solve(inst, seed=7)
    b = get_solver("random_best").solve(inst, seed=7)
    assert a == b


def test_unknown_solver_name_raises():
    with pytest.raises(ValueError, match="unknown solver"):
        get_solver("does_not_exist")


@pytest.mark.slow
def test_qaoa_solver_returns_valid_plan_or_none():
    inst = small_instance()
    plan = get_solver("qaoa", maxiter=10).solve(inst, seed=0)
    assert plan is None or is_valid(inst, plan)
