import pytest

from quantum_ros.problem import Instance, greedy, is_valid, optimum, total_cost


def _instance(n, seed_costs=None):
    if seed_costs is not None:
        return Instance(tuple(tuple(r) for r in seed_costs))
    return Instance(tuple(tuple(float((r * 7 + w * 3) % 5 + 1) for w in range(n)) for r in range(n)))


def test_rejects_non_square():
    with pytest.raises(ValueError):
        Instance(((1.0, 2.0), (3.0,)))


def test_rejects_empty():
    with pytest.raises(ValueError):
        Instance(())


def test_greedy_returns_valid_assignment():
    inst = _instance(6)
    assert is_valid(inst, greedy(inst))


def test_greedy_takes_cheapest_when_unique():
    inst = Instance(((1.0, 9.0), (9.0, 2.0)))
    assert greedy(inst) == (0, 1)


def test_optimum_never_worse_than_greedy():
    for n in range(2, 7):
        inst = _instance(n)
        assert total_cost(inst, optimum(inst)) <= total_cost(inst, greedy(inst))


def test_optimum_finds_known_best():
    # Greedy picks (0, 1) with cost 1 + 9 = 10; the best is (1, 0) with cost 2 + 2 = 4.
    inst = Instance(((1.0, 2.0), (2.0, 9.0)))
    assert optimum(inst) == (1, 0)


def test_optimum_skipped_above_max_size():
    assert optimum(_instance(9), max_size=8) is None


def test_is_valid_rejects_duplicates():
    inst = _instance(3)
    assert not is_valid(inst, (0, 0, 1))
