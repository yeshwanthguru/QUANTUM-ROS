"""Backend interface shared by simulators and cloud QPUs."""

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Tuple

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
    def submit(self, job_id: str, instance: Instance, now: float,
               warm_start: Optional[Assignment] = None) -> None:
        """Start a job at clock time `now`. Must not block.

        `warm_start`, when given, is a classical plan to start the quantum search from. Backends that cannot
        use one must raise rather than ignore it.
        """
        ...

    def poll(self, now: float) -> List[Result]:
        """Return every job whose result is available at clock time `now`."""
        ...
