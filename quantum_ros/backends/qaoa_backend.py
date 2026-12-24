"""QuantumBackend that runs QAOA on a local Aer simulator.

submit() computes the job eagerly on this machine, then holds the result until
`latency_s` of simulated time has passed, so the planner sees the same timing
behaviour as a remote QPU. The `compute_s` field is classical simulation time and
must not be reported as QPU time.
"""

from typing import List, Optional

from quantum_ros.backends.base import Result
from quantum_ros.problem import Instance
from quantum_ros.qaoa import solve_qaoa


class QAOASimulatorBackend:
    def __init__(self, latency_s: float, queue: str = "parallel", reps: int = 1, shots: int = 128,
                 noisy: bool = False, maxiter: int = 40, seed: Optional[int] = None):
        if queue not in ("parallel", "serial"):
            raise ValueError("queue must be 'parallel' or 'serial'")
        self.latency_s = latency_s
        self.queue = queue
        self.reps = reps
        self.shots = shots
        self.noisy = noisy
        self.maxiter = maxiter
        self.seed = seed or 0
        self.last_result = None  # QAOAResult of the most recent job, for logging
        self._pending: List[tuple] = []
        self._busy_until = float("-inf")

    def submit(self, job_id: str, instance: Instance, now: float, warm_start=None) -> None:
        start = max(now, self._busy_until) if self.queue == "serial" else now
        ready_at = start + self.latency_s
        if self.queue == "serial":
            self._busy_until = ready_at
        result = solve_qaoa(instance, reps=self.reps, shots=self.shots, noisy=self.noisy,
                            maxiter=self.maxiter, seed=self.seed, warm_start=warm_start)
        self.last_result = result
        self._pending.append((job_id, ready_at, result.samples))

    def poll(self, now: float) -> List[Result]:
        done = [p for p in self._pending if p[1] <= now]
        self._pending = [p for p in self._pending if p[1] > now]
        return [Result(job_id=j, samples=s, finished_at=t) for j, t, s in done]
