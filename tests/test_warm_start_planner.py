"""Opt-in warm start in AsyncPlanner: default behaviour, what is passed, and that the apply rule still holds."""

from quantum_ros.backends.base import Result
from quantum_ros.gate import Queue
from quantum_ros.planner import AsyncPlanner
from quantum_ros.problem import Instance, greedy, is_valid, optimum, total_cost


def _inst():
    # Greedy costs 41, the optimum 31, so a better quantum plan can be applied.
    return Instance(((13.0, 14.0, 2.0, 9.0), (17.0, 16.0, 13.0, 10.0),
                     (16.0, 12.0, 19.0, 7.0), (17.0, 5.0, 10.0, 5.0)))


class RecordingBackend:
    """Records each submit call and returns a canned result after `delay` seconds."""

    def __init__(self, samples, delay=0.5):
        self.samples = tuple(samples)
        self.delay = delay
        self.calls = []  # list of (job_id, kwargs)
        self._pending = []

    def submit(self, job_id, instance, now, **kwargs):
        self.calls.append((job_id, kwargs))
        self._pending.append((job_id, now + self.delay))

    def poll(self, now):
        done = [j for j, t in self._pending if t <= now]
        self._pending = [(j, t) for j, t in self._pending if t > now]
        return [Result(job_id=j, samples=self.samples, finished_at=t) for j, t in
                [(j, now) for j in done]]


def test_default_submit_call_is_unchanged():
    backend = RecordingBackend(samples=[])
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL)
    planner.request(_inst(), now=0.0)
    assert len(backend.calls) == 1
    _, kwargs = backend.calls[0]
    assert kwargs == {}  # no warm_start keyword at all


def test_warm_start_passes_the_fallback_plan():
    backend = RecordingBackend(samples=[])
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL, warm_start=True)
    inst = _inst()
    planner.request(inst, now=0.0)
    (job_id, kwargs), = backend.calls
    assert kwargs == {"warm_start": greedy(inst)}


def test_warm_started_plan_is_applied_only_when_valid_and_better():
    inst = _inst()
    better = optimum(inst)
    backend = RecordingBackend(samples=[better], delay=0.5)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL, warm_start=True)
    planner.request(inst, now=0.0)
    plan = planner.tick(now=1.0)
    assert plan.source == "quantum"
    assert plan.cost < total_cost(inst, greedy(inst))


def test_warm_started_plan_no_better_than_fallback_is_rejected():
    inst = _inst()
    worse = greedy(inst)  # equal to the fallback, so not strictly better
    backend = RecordingBackend(samples=[worse], delay=0.5)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL, warm_start=True)
    planner.request(inst, now=0.0)
    plan = planner.tick(now=1.0)
    assert plan.source == "greedy"
    assert planner.results_log[-1]["outcome"] == "no better than greedy"


def test_warm_started_invalid_plan_is_rejected():
    inst = _inst()
    invalid = (0, 0, 0)  # every robot takes waypoint 0: not one-per-column
    assert not is_valid(inst, invalid)
    backend = RecordingBackend(samples=[invalid], delay=0.5)
    planner = AsyncPlanner(backend, batch_duration_s=1.0, queue=Queue.PARALLEL, warm_start=True)
    planner.request(inst, now=0.0)
    plan = planner.tick(now=1.0)
    assert plan.source == "greedy"
    assert planner.results_log[-1]["outcome"] == "no valid sample"


def test_ibm_backend_refuses_warm_start():
    import pytest
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend
    # The refusal is the first statement of submit, so no device or account is touched.
    backend = object.__new__(IBMRuntimeBackend)
    with pytest.raises(NotImplementedError):
        backend.submit("job-1", _inst(), 0.0, warm_start=greedy(_inst()))
