import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quantum_ros.problem import Instance, is_valid
from quantum_ros.qaoa_xy import build_xy_ansatz, row_feasibility_of_state, solve_xy_qaoa


def _inst(n=3):
    return Instance(tuple(tuple(float((r * 3 + w * 5) % 7 + 1) for w in range(n)) for r in range(n)))


def test_initial_state_is_row_feasible():
    inst = _inst(3)
    qc, _, gammas, betas = build_xy_ansatz(inst, reps=1)
    init = Statevector(qc.assign_parameters({p: 0.0 for p in gammas + betas}))
    assert row_feasibility_of_state(inst, init) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("reps", [1, 2])
def test_mixer_keeps_every_row_one_hot_for_random_angles(reps):
    inst = _inst(3)
    qc, _, gammas, betas = build_xy_ansatz(inst, reps=reps)
    rng = np.random.default_rng(7)
    for _ in range(4):
        values = rng.uniform(0, np.pi, len(gammas) + len(betas))
        state = Statevector(qc.assign_parameters(dict(zip(gammas + betas, values))))
        assert row_feasibility_of_state(inst, state) == pytest.approx(1.0, abs=1e-9)


def test_xy_solver_returns_valid_assignments():
    inst = _inst(3)
    res = solve_xy_qaoa(inst, reps=1, shots=128, maxiter=20, seed=0)
    assert res.valid_fraction > 0
    for a in res.samples:
        assert is_valid(inst, a)


def test_xy_solver_beats_standard_validity_on_small_instance():
    from quantum_ros.qaoa import solve_qaoa

    inst = _inst(3)
    xy = solve_xy_qaoa(inst, reps=1, shots=256, maxiter=40, seed=1)
    std = solve_qaoa(inst, reps=1, shots=256, maxiter=40, seed=1)
    assert xy.valid_fraction > std.valid_fraction
