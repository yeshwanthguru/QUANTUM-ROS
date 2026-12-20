import time

from quantum_ros.backends.threaded import ThreadedQAOABackend
from quantum_ros.problem import Instance


def _inst():
    return Instance(((1.0, 2.0, 9.0), (2.0, 9.0, 1.0), (9.0, 1.0, 2.0)))


def test_submit_returns_before_solve_finishes():
    backend = ThreadedQAOABackend(reps=1, shots=64, maxiter=10, seed=0)
    start = time.monotonic()
    backend.submit("j1", _inst(), now=0.0)
    elapsed = time.monotonic() - start
    # The solve takes well over a few milliseconds, so a non-blocking submit returns at once.
    assert elapsed < 0.05
    backend.shutdown()


def test_result_arrives_through_poll():
    backend = ThreadedQAOABackend(reps=1, shots=64, maxiter=10, seed=0)
    backend.submit("j1", _inst(), now=0.0)
    deadline = time.monotonic() + 60
    results = []
    while not results and time.monotonic() < deadline:
        results = backend.poll(now=0.0)
        time.sleep(0.05)
    assert [r.job_id for r in results] == ["j1"]
    assert backend.last_result is not None
    backend.shutdown()
