"""Exercises the IBM backend's submit/poll path with a 20-qubit fake device and an ideal Aer sampler.

No account, token or QPU is used. The angles are injected into the parameter cache, so the
noisy training step (slow) is skipped. This tests the code path, not the hardware.
"""

import numpy as np
import pytest

from quantum_ros.problem import Instance, is_valid

pytest.importorskip("qiskit_ibm_runtime")
pytest.importorskip("qiskit_aer")


class _AerJobAdapter:
    """Gives an Aer job the status()/result()/usage() interface that IBMRuntimeBackend polls."""

    def __init__(self, job):
        self._job = job

    def status(self):
        return "DONE"

    def result(self):
        return self._job.result()

    def usage(self):
        return 0.0


class _AerSamplerAdapter:
    def __init__(self):
        from qiskit_aer.primitives import SamplerV2

        self._sampler = SamplerV2()

    def run(self, pubs, shots):
        return _AerJobAdapter(self._sampler.run(pubs, shots=shots))


def test_submit_and_poll_return_valid_assignments(tmp_path):
    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    inst = Instance(((2.0, 5.0, 7.0), (4.0, 1.0, 6.0), (3.0, 8.0, 2.5)))
    backend = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_AerSamplerAdapter(), shots=256, reps=1,
                                 ledger_path=str(tmp_path / "budget.json"))
    backend._param_cache[backend._angle_key(inst, backend.reps)] = (0.4, 0.3)  # angles fixed; no noisy training in the test

    backend.submit("job-1", inst, now=0.0)
    results = backend.poll(now=1.0)

    assert [r.job_id for r in results] == ["job-1"]
    assert backend.remaining_budget_s() <= backend.budget_s
    assert all(is_valid(inst, a) for a in results[0].samples)
    assert results[0].samples  # at least one valid assignment was measured


def test_poll_skips_unfinished_jobs(tmp_path):
    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    class _Pending(_AerJobAdapter):
        def status(self):
            return "RUNNING"

    class _PendingSampler:
        def run(self, pubs, shots):
            return _Pending(_AerSamplerAdapter().run(pubs, shots)._job)

    inst = Instance(((2.0, 5.0), (4.0, 1.0)))
    backend = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_PendingSampler(), shots=64, reps=1,
                                 ledger_path=str(tmp_path / "budget.json"))
    backend._param_cache[backend._angle_key(inst, backend.reps)] = (0.2, 0.1)
    backend.submit("job-2", inst, now=0.0)
    assert backend.poll(now=0.5) == []


def test_submit_refuses_when_budget_is_spent(tmp_path):
    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.budget import BudgetExhausted
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    inst = Instance(((2.0, 5.0), (4.0, 1.0)))
    backend = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_AerSamplerAdapter(), shots=64, reps=1,
                                budget_s=15.0, job_estimate_s=10.0, ledger_path=str(tmp_path / "budget.json"))
    backend._param_cache[backend._angle_key(inst, backend.reps)] = (0.2, 0.1)
    backend.submit("job-a", inst, now=0.0)  # reserves 10 s of 15 s
    with pytest.raises(BudgetExhausted):
        backend.submit("job-b", inst, now=0.1)  # 10 s more would exceed 15 s


def test_failed_submit_releases_its_reservation(tmp_path):
    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    class _Broken:
        def run(self, pubs, shots):
            raise RuntimeError("device unavailable")

    inst = Instance(((2.0, 5.0), (4.0, 1.0)))
    backend = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_Broken(), shots=64, reps=1,
                                ledger_path=str(tmp_path / "budget.json"))
    backend._param_cache[backend._angle_key(inst, backend.reps)] = (0.2, 0.1)
    with pytest.raises(RuntimeError):
        backend.submit("job-x", inst, now=0.0)
    assert backend.remaining_budget_s() == backend.budget_s
    assert backend.ledger.pending_jobs() == []


class _FakeMetricsJob:
    def __init__(self, status="DONE", seconds=3):
        self._status = status
        self._seconds = seconds

    def status(self):
        return self._status

    def metrics(self):
        return {"usage": {"qpu_charge_time_seconds": self._seconds, "value": 0.04}}


def test_actual_usage_is_read_from_metrics():
    from quantum_ros.backends.ibm_runtime import _actual_usage_s

    assert _actual_usage_s(_FakeMetricsJob(seconds=3)) == 3.0
    assert _actual_usage_s(object()) is None


def test_startup_settles_finished_jobs_from_an_earlier_run(tmp_path):
    import json
    import time

    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    path = tmp_path / "budget.json"
    path.write_text(json.dumps({
        "charges": [], "pending": {"job-1": [time.time(), 10.0, "ibm-abc"]}
    }))

    class _Service:
        def job(self, job_id):
            assert job_id == "ibm-abc"
            return _FakeMetricsJob(status="DONE", seconds=3)

    backend = IBMRuntimeBackend(device=FakeAlmadenV2(), service=_Service(), ledger_path=str(path))
    assert backend.reconciled == ["job-1"]
    assert backend.ledger.pending_jobs() == []
    assert backend.remaining_budget_s() == pytest.approx(597.0)


def test_startup_keeps_reservation_for_jobs_still_running(tmp_path):
    import json
    import time

    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    path = tmp_path / "budget.json"
    path.write_text(json.dumps({
        "charges": [], "pending": {"job-2": [time.time(), 10.0, "ibm-def"]}
    }))

    class _Service:
        def job(self, job_id):
            return _FakeMetricsJob(status="RUNNING")

    backend = IBMRuntimeBackend(device=FakeAlmadenV2(), service=_Service(), ledger_path=str(path))
    assert backend.reconciled == []
    assert backend.ledger.pending_jobs() == ["job-2"]


def test_angles_are_cached_on_disk_across_restarts(tmp_path, monkeypatch):
    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends import ibm_runtime
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    calls = []

    class _Result:
        params = (0.7, 0.2)

    def _fake_solve(instance, reps, noisy, maxiter):
        calls.append(1)
        return _Result()

    monkeypatch.setattr(ibm_runtime, "solve_qaoa", _fake_solve)
    inst = Instance(((2.0, 5.0), (4.0, 1.0)))
    cache = str(tmp_path / "angles.json")
    first = IBMRuntimeBackend(device=FakeAlmadenV2(), ledger_path=str(tmp_path / "b.json"),
                              angle_cache_path=cache)
    assert first.precompute(inst) == (0.7, 0.2)
    second = IBMRuntimeBackend(device=FakeAlmadenV2(), ledger_path=str(tmp_path / "b.json"),
                               angle_cache_path=cache)
    assert second.precompute(inst) == (0.7, 0.2)
    assert len(calls) == 1  # the restart reused the saved angles


def test_job_names_from_a_new_run_do_not_overwrite_pending_charges(tmp_path):
    from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    inst = Instance(((2.0, 5.0), (4.0, 1.0)))
    ledger = str(tmp_path / "budget.json")
    first = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_AerSamplerAdapter(), shots=64,
                              reps=1, ledger_path=ledger)
    first._param_cache[first._angle_key(inst, 1)] = (0.2, 0.1)
    first.submit("job-1", inst, now=0.0)  # left in flight, as after a restart
    second = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_AerSamplerAdapter(), shots=64,
                               reps=1, ledger_path=ledger)
    second._param_cache[second._angle_key(inst, 1)] = (0.2, 0.1)
    second.submit("job-1", inst, now=0.0)  # a new run reuses the name job-1
    assert len(second.ledger.pending_jobs()) == 2  # neither reservation was overwritten


def test_ibm_timestamps_are_read_from_metrics():
    from quantum_ros.backends.ibm_runtime import _ibm_timestamps

    class FakeJob:
        def metrics(self):
            return {"timestamps": {"created": "2026-12-21T10:00:00Z", "finished": "2026-12-21T10:01:05Z"}}

    stamps = _ibm_timestamps(FakeJob())
    assert stamps["created"].startswith("2026-12-21T10:00:00")
    assert _ibm_timestamps(object()) == {}
