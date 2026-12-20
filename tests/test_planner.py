from quantum_ros.backends.simulator import SimulatedBackend
from quantum_ros.gate import Mode, Queue
from quantum_ros.planner import AsyncPlanner, LatencyMonitor
from quantum_ros.problem import Instance, greedy, optimum, total_cost


def _inst():
    # Greedy gets trapped: cheapest first pick forces an expensive second pick.
    return Instance(((1.0, 2.0, 9.0), (2.0, 9.0, 1.0), (9.0, 1.0, 2.0)))


def test_fallback_is_applied_immediately():
    backend = SimulatedBackend(latency_s=5.0, seed=1)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL)
    plan = planner.request(_inst(), now=0.0)
    assert plan.source == "greedy"
    assert plan.assignment == greedy(_inst())


def test_quantum_plan_not_applied_before_it_arrives():
    backend = SimulatedBackend(latency_s=2.0, seed=1)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL)
    planner.request(_inst(), now=0.0)
    assert planner.tick(now=1.0).source == "greedy"


def test_quantum_plan_applied_after_arrival_when_better():
    backend = SimulatedBackend(latency_s=0.5, shots=256, seed=3)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL)
    inst = _inst()
    planner.request(inst, now=0.0)
    plan = planner.tick(now=1.0)
    if plan.source == "quantum":
        assert plan.cost < total_cost(inst, greedy(inst))
        assert plan.cost >= total_cost(inst, optimum(inst))
    else:
        # 256 random shots can miss an improvement; the planner must then keep greedy.
        assert plan.assignment == greedy(inst)


def test_late_result_is_discarded_and_logged():
    # L = 10 s, T = 1 s gives lookahead 10, so the deadline is t = 10 s.
    # The result is ready at t = 10 s, but the planner only polls at t = 10.5 s.
    backend = SimulatedBackend(latency_s=10.0, seed=1)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL)
    planner.request(_inst(), now=0.0)
    plan = planner.tick(now=10.5)
    assert plan.source == "greedy"
    assert len(planner.late_results) == 1
    assert planner.late_results[0].startswith("job-")


def test_serial_queue_skips_quantum_call():
    backend = SimulatedBackend(latency_s=10.0, queue="serial", seed=1)
    planner = AsyncPlanner(backend, batch_duration_s=3.3, queue=Queue.SERIAL,
                           monitor=LatencyMonitor(initial_s=10.0))
    plan = planner.request(_inst(), now=0.0)
    assert planner.decision.mode is Mode.SKIP
    assert plan.source == "greedy"
    assert planner.tick(now=100.0).source == "greedy"


def test_blocking_mode_records_stall():
    monitor = LatencyMonitor(initial_s=0.1)
    backend = SimulatedBackend(latency_s=0.1, seed=1)
    planner = AsyncPlanner(backend, batch_duration_s=3.3, queue=Queue.PARALLEL, monitor=monitor)
    planner.request(_inst(), now=0.0)
    assert planner.decision.mode is Mode.BLOCKING
    assert planner.stall_s == 0.1


def test_cold_start_never_blocks():
    backend = SimulatedBackend(latency_s=0.01, seed=1)
    planner = AsyncPlanner(backend, batch_duration_s=3.3, queue=Queue.PARALLEL)
    planner.request(_inst(), now=0.0)
    assert planner.decision.mode is Mode.ASYNC


def test_latency_monitor_uses_median_of_recent_samples():
    m = LatencyMonitor(window=3, initial_s=99.0)
    assert m.estimate() == 99.0
    for v in (1.0, 100.0, 2.0):
        m.observe(v)
    assert m.estimate() == 2.0


def test_serial_backend_chains_jobs():
    backend = SimulatedBackend(latency_s=2.0, queue="serial", seed=1)
    backend.submit("a", _inst(), now=0.0)
    backend.submit("b", _inst(), now=0.0)
    assert [r.job_id for r in backend.poll(now=2.0)] == ["a"]
    assert [r.job_id for r in backend.poll(now=4.0)] == ["b"]
