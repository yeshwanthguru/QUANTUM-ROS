"""Blocking and async submission must return the same samples for the same counts."""
import time
from types import SimpleNamespace

from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2

from quantum_ros.backends import ibm_runtime
from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend
from quantum_ros.problem import Instance

COUNTS = {format(i, "04b"): 1 for i in range(16)}  # every 4-bit string once


class _Pub:
    def __init__(self, counts):
        self.data = SimpleNamespace(meas=SimpleNamespace(get_counts=lambda: counts))


class _FakeJob:
    def job_id(self):
        return "fake"

    def status(self):
        return "DONE"

    def result(self):
        return [_Pub(COUNTS)]


class _FakeSampler:
    def run(self, pubs, shots):
        return _FakeJob()


def _samples(tmp_path, monkeypatch, async_mode):
    monkeypatch.setattr(ibm_runtime, "_actual_usage_s", lambda job: 1.0)
    monkeypatch.setattr(ibm_runtime, "_ibm_timestamps", lambda job: {})
    inst = Instance(((2.0, 5.0), (4.0, 1.0)))
    b = IBMRuntimeBackend(device=FakeAlmadenV2(), sampler=_FakeSampler(), shots=64, reps=1,
                          ledger_path=str(tmp_path / f"budget_{async_mode}.json"))
    b._param_cache[b._angle_key(inst, b.reps)] = (0.2, 0.1)
    b.async_submit = async_mode
    b.submit("job-1", inst, now=0.0)
    for _ in range(200):
        out = b.poll(now=1.0)
        if out:
            return [r.samples for r in out]
        time.sleep(0.05)
    raise AssertionError("no result")


def test_async_and_blocking_return_the_same_samples(tmp_path, monkeypatch):
    blocking = _samples(tmp_path, monkeypatch, False)
    async_ = _samples(tmp_path, monkeypatch, True)
    assert blocking == async_
    assert len(blocking[0]) > 0
