"""Non-blocking QAOA backend: the solve runs on a worker thread, so submit() returns at once.

Use this inside a ROS 2 node. The synchronous QAOASimulatorBackend blocks the caller for the
whole solve, which is seconds for ideal runs and minutes for noisy ones.

Latency here is real wall-clock time, so the planner sees the actual compute time of the
simulation. It is not QPU time and must not be reported as such.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, List, Optional

from quantum_ros.backends.base import Result
from quantum_ros.problem import Instance
from quantum_ros.qaoa import solve_qaoa


class ThreadedQAOABackend:
    def __init__(self, reps: int = 1, shots: int = 128, noisy: bool = False, maxiter: int = 40,
                 seed: Optional[int] = None, workers: int = 1, clock=None):
        import time

        self.reps = reps
        self.shots = shots
        self.noisy = noisy
        self.maxiter = maxiter
        self.seed = seed or 0
        self._clock = clock or time.monotonic
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qaoa")
        self._futures: Dict[str, Future] = {}
        self.last_result = None
        self.job_timings: List[dict] = []  # one per finished solve: measured inside the worker

    def submit(self, job_id: str, instance: Instance, now: float, warm_start=None) -> None:
        self._futures[job_id] = self._pool.submit(self._solve, job_id, instance, warm_start)

    def _solve(self, job_id: str, instance: Instance, warm_start=None):
        import time

        t0 = time.perf_counter()
        result = solve_qaoa(instance, self.reps, self.shots, self.noisy, self.maxiter, self.seed,
                            warm_start=warm_start)
        self.job_timings.append({"job_id": job_id, "solve_s": round(time.perf_counter() - t0, 4)})
        return result

    def poll(self, now: float) -> List[Result]:
        out = []
        for job_id in list(self._futures):
            fut = self._futures[job_id]
            if not fut.done():
                continue
            del self._futures[job_id]
            result = fut.result()  # re-raises worker errors in the caller
            self.last_result = result
            # Stamp with the planner's clock (now), not the backend's monotonic clock: the planner
            # measures latency as finished_at - submitted_at on that clock.
            out.append(Result(job_id=job_id, samples=result.samples, finished_at=now))
        return out

    def shutdown(self, wait_s: float = 30.0) -> List[dict]:
        """Cancel queued solves and report the ones that were still unfinished, as records."""
        self._pool.shutdown(wait=False, cancel_futures=True)
        unfinished = [{"job_id": job_id, "status": "unfinished_at_shutdown"}
                      for job_id in self._futures]
        self._futures.clear()
        return unfinished
