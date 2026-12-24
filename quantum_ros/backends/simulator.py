"""Local stand-in for a cloud QPU.

Samples come from random assignments of the instance, so the backend is a
baseline: it lets the planner, gate and logger run end to end with no cloud
account. Latency is simulated: a job becomes ready `latency_s` after it is
submitted. With `queue="serial"` jobs wait for the previous one to finish,
which is how the paper models a single QPU queue.
"""

import random
from typing import List, Optional

from quantum_ros.backends.base import Result
from quantum_ros.problem import Assignment, Instance


class SimulatedBackend:
    def __init__(self, latency_s: float, queue: str = "parallel", shots: int = 128, seed: Optional[int] = None):
        if queue not in ("parallel", "serial"):
            raise ValueError("queue must be 'parallel' or 'serial'")
        self.latency_s = latency_s
        self.queue = queue
        self.shots = shots
        self._rng = random.Random(seed)
        self._pending: List[tuple] = []  # (job_id, ready_at, samples)
        self._busy_until = float("-inf")

    def submit(self, job_id: str, instance: Instance, now: float, warm_start=None) -> None:
        # The stand-in ignores warm_start: its samples are random, so there is nothing to start from.
        start = max(now, self._busy_until) if self.queue == "serial" else now
        ready_at = start + self.latency_s
        if self.queue == "serial":
            self._busy_until = ready_at
        samples = tuple(self._sample(instance) for _ in range(self.shots))
        samples = tuple(sorted(samples, key=lambda a: (self._cost(instance, a))))
        self._pending.append((job_id, ready_at, samples))

    def poll(self, now: float) -> List[Result]:
        done = [p for p in self._pending if p[1] <= now]
        self._pending = [p for p in self._pending if p[1] > now]
        return [Result(job_id=j, samples=s, finished_at=t) for j, t, s in done]

    def _sample(self, instance: Instance) -> Assignment:
        perm = list(range(instance.size))
        self._rng.shuffle(perm)
        return tuple(perm)

    @staticmethod
    def _cost(instance: Instance, a: Assignment) -> float:
        return sum(instance.costs[r][w] for r, w in enumerate(a))
