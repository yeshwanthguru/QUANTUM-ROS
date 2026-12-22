"""In async mode, poll() returns at once; IBM status checks run on a watcher thread."""
import threading
import time

from quantum_ros.backends import ibm_runtime
from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend


class _Ledger:
    def __init__(self):
        self.settled = []

    def settle(self, key, usage):
        self.settled.append((key, usage))


class _Job:
    """Reports RUNNING twice, then ERROR, so no decoding is needed."""
    def __init__(self):
        self.calls = 0
        self.threads = set()

    def status(self):
        self.calls += 1
        self.threads.add(threading.get_ident())
        time.sleep(0.2)
        return "RUNNING" if self.calls <= 2 else "ERROR"


def _backend(job):
    b = IBMRuntimeBackend.__new__(IBMRuntimeBackend)
    b.async_submit = True
    b._jobs = {"job-1": {"job": job, "instance": None, "qubo": None,
                         "ledger_key": "k", "submitted_wall": 0.0, "ibm_job_id": "x"}}
    b.ledger = _Ledger()
    b.job_timings = []
    return b


def test_poll_does_not_wait_for_ibm(monkeypatch):
    monkeypatch.setattr(ibm_runtime, "_actual_usage_s", lambda job: 1.0)
    monkeypatch.setattr(ibm_runtime, "_ibm_timestamps", lambda job: {})
    b = _backend(_Job())
    t0 = time.perf_counter()
    out = b.poll(now=0.0)
    assert time.perf_counter() - t0 < 0.1
    assert out == []


def test_status_checks_run_off_the_main_thread_and_settle_once(monkeypatch):
    monkeypatch.setattr(ibm_runtime, "_actual_usage_s", lambda job: 1.0)
    monkeypatch.setattr(ibm_runtime, "_ibm_timestamps", lambda job: {})
    job = _Job()
    b = _backend(job)
    b.poll(now=0.0)                                   # starts the watcher
    b._jobs["job-1"]["watch"].result(timeout=10)      # wait for the watcher to finish
    out = b.poll(now=1.0)
    assert out == []                                  # ERROR yields no assignment
    assert b.ledger.settled == [("k", 1.0)]
    assert "job-1" not in b._jobs
    assert threading.get_ident() not in job.threads
