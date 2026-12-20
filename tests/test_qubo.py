import itertools

import numpy as np
import pytest

from quantum_ros.problem import Instance, optimum, total_cost
from quantum_ros.qubo import build_qubo, decode, to_ising


def _inst(n=3):
    return Instance(tuple(tuple(float((r * 3 + w * 5) % 7 + 1) for w in range(n)) for r in range(n)))


@pytest.mark.parametrize("n", [2, 3])
def test_ising_diagonal_matches_qubo_energy(n):
    inst = _inst(n)
    q = build_qubo(inst)
    op = to_ising(q)
    mat = op.to_matrix(sparse=False)
    dim = 2 ** q.num_qubits
    for idx in range(dim):
        bits = [(idx >> k) & 1 for k in range(q.num_qubits)]
        assert mat[idx, idx].real == pytest.approx(q.energy(bits), abs=1e-9)
        assert abs(mat[idx, idx].imag) < 1e-12


def test_ising_is_diagonal():
    q = build_qubo(_inst(2))
    mat = to_ising(q).to_matrix(sparse=False)
    off = mat - np.diag(np.diag(mat))
    assert np.allclose(off, 0)


def test_ground_state_decodes_to_optimum():
    inst = _inst(3)
    q = build_qubo(inst)
    best = min(
        (q.energy([(i >> k) & 1 for k in range(q.num_qubits)]), i)
        for i in range(2 ** q.num_qubits)
    )
    bits = [(best[1] >> k) & 1 for k in range(q.num_qubits)]
    assignment = decode(bits, inst.size)
    assert assignment is not None
    assert total_cost(inst, assignment) == pytest.approx(total_cost(inst, optimum(inst)))


def test_valid_assignments_have_energy_equal_to_cost():
    # With the penalty large enough, feasible states carry exactly the assignment cost.
    inst = _inst(3)
    q = build_qubo(inst)
    for perm in itertools.permutations(range(3)):
        bits = [0] * q.num_qubits
        for r, w in enumerate(perm):
            bits[r * 3 + w] = 1
        assert q.energy(bits) == pytest.approx(total_cost(inst, perm))


def test_violations_cost_more_than_any_feasible_state():
    inst = _inst(3)
    q = build_qubo(inst)
    feasible_max = max(
        q.energy([1 if (r * 3 + w) in {r2 * 3 + p[r2] for r2 in range(3)} else 0
                  for r in range(3) for w in range(3)])
        for p in itertools.permutations(range(3))
    )
    bad = [0] * q.num_qubits  # all zeros violates every constraint
    assert q.energy(bad) > feasible_max


def test_decode_rejects_invalid():
    assert decode([1, 1, 0, 0, 0, 0, 0, 0, 0], 3) is None
    assert decode([0] * 9, 3) is None
    assert decode([1, 0, 0, 0, 1, 0, 0, 0, 1], 3) == (0, 1, 2)
