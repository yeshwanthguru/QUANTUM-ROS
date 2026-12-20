"""Latency gate: decides how a quantum planning call may be used.

Thresholds come from the decision rule in Section 5.15 of the paper:
- if the round trip L is at most ~15% of the batch duration T, blocking is tolerable;
- otherwise run asynchronously with a classical fallback;
- with a serial queue, once L >= T the quantum call is skipped entirely;
- with a parallel queue, lookahead depth D >= L / T hides the latency.
"""

from dataclasses import dataclass
from enum import Enum
import math

BLOCKING_THRESHOLD = 0.15  # fraction of T, measured in the paper (10-30% on a coarse grid)


class Queue(Enum):
    PARALLEL = "parallel"
    SERIAL = "serial"


class Mode(Enum):
    BLOCKING = "blocking"
    ASYNC = "async"
    SKIP = "skip"


@dataclass(frozen=True)
class Decision:
    mode: Mode
    lookahead: int  # batches of lookahead needed; 0 when not asynchronous


def decide(latency_s: float, batch_duration_s: float, queue: Queue) -> Decision:
    """Return how the planner should call the quantum backend.

    latency_s: measured round-trip latency L of the QPU service.
    batch_duration_s: duration T of one batch of robot motion.
    """
    if latency_s < 0 or batch_duration_s <= 0:
        raise ValueError("latency must be >= 0 and batch duration > 0")

    ratio = latency_s / batch_duration_s

    if queue is Queue.SERIAL and ratio >= 1.0:
        return Decision(Mode.SKIP, lookahead=0)
    if ratio <= BLOCKING_THRESHOLD:
        return Decision(Mode.BLOCKING, lookahead=0)
    return Decision(Mode.ASYNC, lookahead=math.ceil(ratio))
