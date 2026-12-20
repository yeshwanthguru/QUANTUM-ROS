from quantum_ros.backends.qaoa_backend import QAOASimulatorBackend
from quantum_ros.gate import Mode, Queue
from quantum_ros.metrics import approximation_ratio, p_optimal, summarise
from quantum_ros.planner import AsyncPlanner, LatencyMonitor
from quantum_ros.problem import Instance, greedy, optimum


def _inst():
    return Instance(((1.0, 2.0, 9.0), (2.0, 9.0, 1.0), (9.0, 1.0, 2.0)))


def test_approximation_ratio_bounds():
    assert approximation_ratio(10.0, 10.0) == 1.0
    assert approximation_ratio(20.0, 10.0) == 0.5
    assert approximation_ratio(0.0, 0.0) == 1.0


def test_p_optimal_counts_only_optimal_samples():
    from itertools import permutations
    from quantum_ros.problem import total_cost
    inst = _inst()
    opt = optimum(inst)
    opt_cost = total_cost(inst, opt)
    worst = max(permutations(range(inst.size)), key=lambda a: total_cost(inst, a))
    assert total_cost(inst, worst) > opt_cost
    assert p_optimal(inst, [opt, worst, worst, worst], opt_cost) == 0.25


def test_summarise_gain_is_zero_when_plan_is_greedy():
    inst = _inst()
    g = greedy(inst)
    m = summarise(inst, plan=g, plan_source="greedy", greedy_plan=g, optimum_plan=optimum(inst))
    assert m.gain_over_greedy == 0.0
    assert m.approx_ratio <= 1.0


def test_qaoa_backend_holds_result_until_latency_passes():
    backend = QAOASimulatorBackend(latency_s=5.0, reps=1, shots=64, maxiter=10, seed=1)
    backend.submit("j1", _inst(), now=0.0)
    assert backend.poll(now=4.0) == []
    done = backend.poll(now=5.0)
    assert [r.job_id for r in done] == ["j1"]
    assert backend.last_result is not None


def test_planner_with_qaoa_backend_never_applies_worse_than_greedy():
    inst = _inst()
    backend = QAOASimulatorBackend(latency_s=0.2, reps=1, shots=64, maxiter=10, seed=3)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL,
                           monitor=LatencyMonitor(initial_s=0.2))
    planner.request(inst, now=0.0)
    plan = planner.tick(now=1.0)
    from quantum_ros.problem import total_cost
    assert total_cost(inst, plan.assignment) <= total_cost(inst, greedy(inst))
    assert planner.decision.mode in (Mode.BLOCKING, Mode.ASYNC)
