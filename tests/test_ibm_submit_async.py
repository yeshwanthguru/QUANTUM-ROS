"""With async_submit set, submit() returns at once and the work runs on a worker thread."""
import time

import pytest

from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend


class _Stub(IBMRuntimeBackend):
    def __init__(self):
        self.calls = []
        self.async_submit = True

    def _submit_blocking(self, job_id, instance, now):
        time.sleep(0.5)
        if job_id == "bad":
            raise RuntimeError("boom")
        self.calls.append(job_id)


def test_submit_returns_before_the_work_finishes():
    b = _Stub()
    t0 = time.perf_counter()
    b.submit("job-1", None, 0.0)
    assert time.perf_counter() - t0 < 0.1
    assert b.calls == []
    time.sleep(1.0)
    b._reap_submissions()
    assert b.calls == ["job-1"]


def test_submissions_run_in_order():
    b = _Stub()
    b.submit("job-1", None, 0.0)
    b.submit("job-2", None, 0.0)
    time.sleep(1.5)
    b._reap_submissions()
    assert b.calls == ["job-1", "job-2"]


def test_worker_error_is_raised_by_reap():
    b = _Stub()
    b.submit("bad", None, 0.0)
    time.sleep(1.0)
    with pytest.raises(RuntimeError, match="boom"):
        b._reap_submissions()


def test_default_submit_is_still_blocking():
    b = _Stub()
    b.async_submit = False
    b.submit("job-1", None, 0.0)
    assert b.calls == ["job-1"]
