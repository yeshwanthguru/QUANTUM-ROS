"""Tests for the classical solvers, the warm-start option and the D-Wave backend."""

import itertools
import random

import pytest

from quantum_ros.backends.dwave import DWaveQUBOBackend
from quantum_ros.problem import Instance, is_valid, total_cost
from quantum_ros.qaoa import warm_start_circuit
from quantum_ros.qubo import build_qubo
from quantum_ros.solvers import get_solver


def _instance(n, seed):
    rng = random.Random(seed)
    return Instance(costs=tuple(tuple(round(rng.uniform(0, 10), 2) for _ in range(n)) for _ in range(n)))


def _brute_optimum(inst):
    return min(total_cost(inst, p) for p in itertools.permutations(range(inst.size)))


@pytest.mark.parametrize("seed", range(5))
def test_hungarian_is_exact(seed):
    inst = _instance(5, seed)
    sol = get_solver("hungarian").solve(inst)
    assert is_valid(inst, sol)
    assert total_cost(inst, sol) == pytest.approx(_brute_optimum(inst))


@pytest.mark.parametrize("seed", range(5))
def test_two_opt_is_valid_and_no_worse_than_greedy(seed):
    inst = _instance(5, seed)
    sol = get_solver("two_opt").solve(inst)
    assert is_valid(inst, sol)
    assert total_cost(inst, sol) <= total_cost(inst, get_solver("greedy").solve(inst)) + 1e-9


@pytest.mark.parametrize("name", ["sb", "gas"])
def test_qubo_solvers_return_valid_plans(name):
    inst = _instance(3, 11)
    sol = get_solver(name).solve(inst, seed=1)
    assert sol is not None and is_valid(inst, sol)
    assert total_cost(inst, sol) >= _brute_optimum(inst) - 1e-9


def test_gas_rejects_instances_too_big_to_simulate():
    with pytest.raises(ValueError):
        get_solver("gas").solve(_instance(5, 0))


def test_warm_start_circuit_encodes_the_classical_plan():
    inst = _instance(3, 2)
    qubo = build_qubo(inst)
    warm = (2, 0, 1)
    qc = warm_start_circuit(qubo, warm, eps=0.25)
    assert qc.num_qubits == qubo.num_qubits
    # One rotation per qubit, each angle set by whether that qubit encodes the warm bit.
    assert len(qc.data) == qubo.num_qubits
    thetas = [inst_.operation.params[0] for inst_ in qc.data]
    import math
    base = 2 * math.asin(math.sqrt(0.25))
    for q, theta in enumerate(thetas):
        r, j = divmod(q, inst.size)
        expected = math.pi - base if j == warm[r] else base
        assert theta == pytest.approx(expected)


def test_backends_accept_warm_start_keyword():
    from quantum_ros.backends.simulator import SimulatedBackend
    inst = _instance(3, 4)
    b = SimulatedBackend(latency_s=0.0, shots=4, seed=1)
    b.submit("j", inst, now=0.0, warm_start=(0, 1, 2))  # accepted, ignored by the stand-in
    assert len(b.poll(0.0)) == 1


def test_dwave_backend_returns_valid_samples_near_optimum():
    inst = _instance(3, 7)
    b = DWaveQUBOBackend(latency_s=0.0, num_reads=200, seed=3)
    b.submit("j", inst, now=0.0)
    (res,) = b.poll(0.0)
    assert res.samples and all(is_valid(inst, s) for s in res.samples)
    assert total_cost(inst, res.samples[0]) == pytest.approx(_brute_optimum(inst))


def test_dwave_backend_refuses_warm_start():
    b = DWaveQUBOBackend(latency_s=0.0, num_reads=10, seed=1)
    with pytest.raises(NotImplementedError):
        b.submit("j", _instance(3, 1), now=0.0, warm_start=(0, 1, 2))
