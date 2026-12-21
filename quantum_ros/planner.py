"""Planner that runs a classical fallback every cycle and applies a quantum plan only when it arrives in time."""

from dataclasses import dataclass
from statistics import median
from typing import Deque, Dict, List, Optional
from collections import deque
import itertools

from quantum_ros.backends.base import QuantumBackend
from quantum_ros.gate import Decision, Mode, Queue, decide
from quantum_ros.problem import Assignment, Instance, greedy, is_valid, total_cost


@dataclass(frozen=True)
class Plan:
    assignment: Assignment
    source: str  # "greedy" or "quantum"
    cost: float
    made_at: float


@dataclass
class _Pending:
    job_id: str
    instance: Instance
    submitted_at: float
    deadline: float
    fallback_cost: float


class LatencyMonitor:
    """Rolling median of observed round-trip latencies.

    With no samples and no initial value, estimate() returns None. The planner
    then treats the service as asynchronous only, never blocking, until it has evidence.
    """

    def __init__(self, window: int = 10, initial_s: Optional[float] = None):
        self._samples: Deque[float] = deque(maxlen=window)
        self._initial = initial_s

    def observe(self, latency_s: float) -> None:
        self._samples.append(latency_s)

    @property
    def samples(self) -> list:
        return list(self._samples)

    def estimate(self) -> Optional[float]:
        if self._samples:
            return median(self._samples)
        return self._initial


class AsyncPlanner:
    """Fallback-first planner.

    request(): called when a new plan is needed. Starts a quantum job if the gate allows one.
    tick():    called every control cycle. Returns the plan the robots should follow now.
               A quantum plan replaces the fallback only if it arrives before its deadline
               and beats the fallback's cost.
    """

    _job_ids = itertools.count(1)

    def __init__(self, backend: QuantumBackend, batch_duration_s: float, queue: Queue,
                 monitor: Optional[LatencyMonitor] = None):
        if batch_duration_s <= 0:
            raise ValueError("batch duration must be positive")
        self.backend = backend
        self.batch_duration_s = batch_duration_s
        self.queue = queue
        self.monitor = monitor or LatencyMonitor()
        self.current: Optional[Plan] = None
        self.decision: Optional[Decision] = None
        self.stall_s: float = 0.0  # total time robots waited on blocking calls
        self._pending: Optional[_Pending] = None
        # Submit time of every job, including ones whose deadline has passed. A late result
        # still measures the backend's latency, so the planner can learn how slow it is.
        self._submitted: Dict[str, float] = {}
        self.late_results: List[str] = []  # job ids that arrived after their deadline

    def request(self, instance: Instance, now: float) -> Plan:
        fallback = greedy(instance)
        fallback_cost = total_cost(instance, fallback)
        self.current = Plan(fallback, "greedy", fallback_cost, now)

        latency = self.monitor.estimate()
        if latency is None:
            # No measurements yet: asynchronous with one batch of lookahead, never blocking.
            self.decision = Decision(Mode.ASYNC, lookahead=1)
        else:
            self.decision = decide(latency, self.batch_duration_s, self.queue)
        if self.decision.mode is Mode.SKIP:
            self._pending = None
            return self.current

        job_id = f"job-{next(self._job_ids)}"
        self.backend.submit(job_id, instance, now)
        self._submitted[job_id] = now
        if self.decision.mode is Mode.BLOCKING:
            # The robots wait for the result, so the stall is the expected round trip.
            self.stall_s += latency or 0.0
            deadline = now + (latency or 0.0)
        else:
            deadline = now + max(1, self.decision.lookahead) * self.batch_duration_s
        self._pending = _Pending(job_id, instance, now, deadline, fallback_cost)
        return self.current

    def tick(self, now: float) -> Plan:
        if self._pending is None or self.current is None:
            return self.current  # type: ignore[return-value]

        for result in self.backend.poll(now):
            submitted_at = self._submitted.pop(result.job_id, None)
            if submitted_at is not None:
                self.monitor.observe(result.finished_at - submitted_at)
            if self._pending is None or result.job_id != self._pending.job_id:
                continue  # superseded or already late: measured above, not applied
            pending = self._pending
            self._pending = None

            if now > pending.deadline:
                self.late_results.append(result.job_id)
                continue

            best = result.samples[0] if result.samples else None
            if best is not None and is_valid(pending.instance, best):
                cost = total_cost(pending.instance, best)
                if cost < pending.fallback_cost:
                    self.current = Plan(best, "quantum", cost, now)

        if self._pending is not None and now > self._pending.deadline:
            self.late_results.append(self._pending.job_id)
            self._pending = None
        return self.current
