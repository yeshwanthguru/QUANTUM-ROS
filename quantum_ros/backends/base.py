"""Backend interface shared by simulators and cloud QPUs."""

from dataclasses import dataclass, field
from typing import List, Protocol, Tuple

from quantum_ros.problem import Assignment, Instance


@dataclass(frozen=True)
class Result:
    """Outcome of one quantum job: sampled assignments, best first."""

    job_id: str
    samples: Tuple[Assignment, ...]
    finished_at: float  # clock time when the result became available


@dataclass
class JobQueue:
    """Bookkeeping shared by backends: submitted jobs waiting for their results."""

    pending: List[Tuple[str, float]] = field(default_factory=list)  # (job_id, ready_at)


class QuantumBackend(Protocol):
    def submit(self, job_id: str, instance: Instance, now: float) -> None:
        """Start a job at clock time `now`. Must not block."""
        ...

    def poll(self, now: float) -> List[Result]:
        """Return every job whose result is available at clock time `now`."""
        ...
