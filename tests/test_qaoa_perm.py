import itertools

import numpy as np

from quantum_ros.problem import Instance, optimum, total_cost
from quantum_ros.qaoa_perm import _evolve, permutation_basis, solve_perm_qaoa, swap_mixer


def _instance(n, seed):
    rng = np.random.default_rng(seed)
    return Instance(tuple(tuple(round(float(x), 2) for x in rng.uniform(1, 10, n)) for _ in range(n)))


def test_mixer_is_symmetric():
    M = swap_mixer(4)
    assert np.allclose(M, M.T)


def test_qubit_level_swap_mixer_never_leaves_valid_subspace():
    """Full 2^(n*n) check for n=3: the robot-swap operators map valid bitstrings to valid bitstrings,
    so the valid subspace is invariant and the mixer restricted to it is the permutation-basis M."""
    n = 3
    N = n * n
    perms, index = permutation_basis(n)

    def bits_of(perm):
        b = 0
        for r, w in enumerate(perm):
            b |= 1 << (r * n + w)
        return b

    valid = {bits_of(p): k for k, p in enumerate(perms)}

    M_full = np.zeros((2 ** N, 2 ** N))
    for x in range(2 ** N):
        for i in range(n):
            for j in range(i + 1, n):
                y = x
                for w in range(n):
                    bi = (x >> (i * n + w)) & 1
                    bj = (x >> (j * n + w)) & 1
                    y &= ~((1 << (i * n + w)) | (1 << (j * n + w)))
                    y |= (bj << (i * n + w)) | (bi << (j * n + w))
                M_full[y, x] += 1.0

    for x in valid:
        col = np.nonzero(M_full[:, x])[0]
        assert all(y in valid for y in col), "mixer leaked out of the valid subspace"

    M = swap_mixer(n)
    sub = np.array([[M_full[a, b] for b in valid] for a in valid])
    assert np.allclose(sub, M)


def test_samples_are_valid_permutations():
    inst = _instance(4, 1)
    res = solve_perm_qaoa(inst, layers=2, shots=64, maxiter=20, seed=3)
    assert res.valid_fraction == 1.0
    assert all(sorted(s) == list(range(4)) for s in res.samples)


def test_best_sample_is_sorted_by_cost():
    inst = _instance(4, 2)
    res = solve_perm_qaoa(inst, layers=1, shots=64, maxiter=20, seed=4)
    costs = [total_cost(inst, s) for s in res.samples]
    assert costs == sorted(costs)


def test_zero_angles_give_uniform_state_and_mean_cost():
    inst = _instance(3, 5)
    perms, _ = permutation_basis(3)
    costs = np.array([total_cost(inst, p) for p in perms])
    w, V = np.linalg.eigh(swap_mixer(3))
    psi = _evolve(np.zeros(2), 1, costs, V, w)
    assert np.allclose(np.abs(psi) ** 2, 1.0 / len(perms))
    assert np.isclose(np.abs(psi) ** 2 @ costs, costs.mean())


def test_finds_optimum_on_small_instance():
    inst = _instance(3, 7)
    opt = total_cost(inst, optimum(inst))
    res = solve_perm_qaoa(inst, layers=2, shots=256, maxiter=200, seed=0)
    assert total_cost(inst, res.samples[0]) <= opt + 1.0
