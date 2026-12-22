import pytest
from quantum_ros.backends import ibm_runtime as ir


class _Job:
    def __init__(self, status):
        self._status = status
        self.cancelled = False

    def status(self):
        return self._status

    def cancel(self):
        self.cancelled = True
        self._status = "CANCELLED"


class _Ledger:
    def __init__(self):
        self.settled = {}

    def settle(self, key, usage):
        self.settled[key] = usage


def _backend(jobs):
    b = ir.IBMRuntimeBackend.__new__(ir.IBMRuntimeBackend)
    b.ledger = _Ledger()
    b._jobs = {}
    b.job_timings = []
    b.async_submit = True
    for jid, (job, key) in jobs.items():
        b._jobs[jid] = {"job": job, "instance": None, "qubo": None, "ledger_key": key,
                        "submitted_at": 0.0, "ibm_job_id": f"ibm-{jid}"}
    return b


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(ir, "STATUS_CHECK_S", 0.01)
    monkeypatch.setattr(ir, "_actual_usage_s", lambda job: 2.0)
    monkeypatch.setattr(ir, "_ibm_timestamps", lambda job: {})


def test_running_job_is_cancelled_and_settled():
    job = _Job("RUNNING")
    b = _backend({"job-1": (job, "k1")})
    records = b.shutdown(wait_s=0.05)
    assert job.cancelled
    assert records[0]["outcome"] == "ended at shutdown: CANCELLED"
    assert b.ledger.settled == {"k1": 2.0}
    assert b._jobs == {}


def test_job_already_in_error_is_settled_without_cancel():
    job = _Job("ERROR")
    b = _backend({"job-1": (job, "k1")})
    records = b.shutdown(wait_s=1.0)
    assert not job.cancelled
    assert records[0]["outcome"] == "ended at shutdown: ERROR"
    assert b.ledger.settled == {"k1": 2.0}


def test_no_jobs_returns_empty_list():
    b = _backend({})
    assert b.shutdown(wait_s=0.01) == []
