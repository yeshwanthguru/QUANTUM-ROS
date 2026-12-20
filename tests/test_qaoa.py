import pytest

from quantum_ros.problem import Instance, is_valid, total_cost
from quantum_ros.qaoa import solve_qaoa


def _inst():
    return Instance(((1.0, 2.0, 9.0), (2.0, 9.0, 1.0), (9.0, 1.0, 2.0)))


def test_ideal_qaoa_runs_and_returns_consistent_fields():
    res = solve_qaoa(_inst(), reps=1, shots=64, maxiter=15, seed=0)
    assert res.num_qubits == 9
    assert res.depth > 0
    assert res.evaluations > 0
    assert 0.0 <= res.valid_fraction <= 1.0
    assert len(res.params) == 2  # gamma and beta for one layer
    assert res.noisy is False


def test_every_returned_sample_is_a_valid_assignment():
    inst = _inst()
    res = solve_qaoa(inst, reps=1, shots=64, maxiter=15, seed=0)
    for a in res.samples:
        assert is_valid(inst, a)


def test_samples_sorted_by_cost():
    inst = _inst()
    res = solve_qaoa(inst, reps=1, shots=128, maxiter=15, seed=2)
    costs = [total_cost(inst, a) for a in res.samples]
    assert costs == sorted(costs)


def test_seed_is_reproducible():
    a = solve_qaoa(_inst(), reps=1, shots=64, maxiter=10, seed=5)
    b = solve_qaoa(_inst(), reps=1, shots=64, maxiter=10, seed=5)
    assert a.params == pytest.approx(b.params)


@pytest.mark.slow
def test_noisy_qaoa_runs_on_fake_backend():
    # Heavy: builds a 156-qubit noise model and simulates. Run with: pytest -m slow
    res = solve_qaoa(_inst(), reps=1, shots=64, noisy=True, maxiter=3, seed=0, opt_shots=64)
    assert res.noisy is True
    assert 0.0 <= res.valid_fraction <= 1.0
